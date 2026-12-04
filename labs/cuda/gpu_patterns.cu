// Illustrative CUDA kernels and tests. Small exact integer cases, no benchmarks.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T> class Buffer {
    T* ptr = nullptr;
    size_t count;
public:
    explicit Buffer(size_t n) : count(n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data() { return ptr; }
    void upload(const std::vector<T>& host) {
        if (host.size() != count) throw std::logic_error("upload size");
        check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void clear() { check(cudaMemset(ptr, 0, count * sizeof(T))); }
    std::vector<T> download() {
        std::vector<T> host(count);
        check(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

__global__ void add_vectors(const int* a, const int* b, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void histogram8(const int* keys, unsigned* bins, int n) {
    __shared__ unsigned local[8];
    for (int b = threadIdx.x; b < 8; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        int key = keys[i];
        if (0 <= key && key < 8) atomicAdd(&local[key], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 8; b += blockDim.x) {
        if (local[b]) atomicAdd(&bins[b], local[b]);
    }
}

constexpr int block_size = 128;
__global__ void partial_sum(const int* input, int* partial, int n) {
    // Exactly block_size threads; out-of-range lanes still participate.
    __shared__ int sums[block_size];
    int lane = threadIdx.x;
    int i = blockIdx.x * blockDim.x + lane;
    sums[lane] = i < n ? input[i] : 0;
    __syncthreads();
    for (int step = block_size / 2; step > 0; step /= 2) {
        if (lane < step) sums[lane] += sums[lane + step];
        __syncthreads();
    }
    if (lane == 0) partial[blockIdx.x] = sums[0];
}

__global__ void csr_rows(const int* row, const int* col, const int* val,
                         const int* x, int* y, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        int sum = 0;
        for (int p = row[r]; p < row[r+1]; ++p) sum += val[p] * x[col[p]];
        y[r] = sum;
    }
}

constexpr int tile = 16;
__global__ void tiled_gemm(const int* a, const int* b, int* c, int m, int k, int n) {
    __shared__ int at[tile][tile], bt[tile][tile];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * tile + ty, col = blockIdx.x * tile + tx;
    int sum = 0;
    for (int base = 0; base < k; base += tile) {
        at[ty][tx] = row < m && base + tx < k ? a[row*k + base + tx] : 0;
        bt[ty][tx] = col < n && base + ty < k ? b[(base+ty)*n + col] : 0;
        __syncthreads();
        for (int t = 0; t < tile; ++t) sum += at[ty][t] * bt[t][tx];
        __syncthreads();
    }
    if (row < m && col < n) c[row*n + col] = sum;
}

template<class T> void expect(const std::vector<T>& actual, const std::vector<T>& expected,
                               const char* label) {
    if (actual != expected) throw std::runtime_error(label);
}

int main() {
    int devices = 0;
    auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        std::cerr << "SKIP: no usable CUDA device or driver\n";
        return 77;
    }
    try {
        check(status);
        const int n = 259, blocks = (n + block_size - 1) / block_size;
        std::vector<int> a(n), b(n), expected(n);
        for (int i = 0; i < n; ++i) {
            a[i] = (i % 15) - 7;
            b[i] = i % 8;
            expected[i] = a[i] + b[i];
        }
        Buffer<int> da(n), db(n), output(n), sums(blocks);
        da.upload(a);
        db.upload(b);
        add_vectors<<<blocks,block_size>>>(da.data(), db.data(), output.data(), n);
        check(cudaGetLastError());
        expect(output.download(), expected, "vector-add mismatch");
        partial_sum<<<blocks,block_size>>>(da.data(), sums.data(), n);
        check(cudaGetLastError());
        const auto parts = sums.download();
        if (std::accumulate(parts.begin(),parts.end(),0) != std::accumulate(a.begin(),a.end(),0))
            throw std::runtime_error("reduction mismatch");

        Buffer<unsigned> bins(8);
        for (bool skew : {false,true}) {
            if (skew) std::fill(b.begin(),b.end(),2);
            db.upload(b);
            bins.clear();
            std::vector<unsigned> expected_bins(8);
            for (int v : b) ++expected_bins[v];
            histogram8<<<blocks,block_size>>>(db.data(), bins.data(), n);
            check(cudaGetLastError());
            expect(bins.download(), expected_bins, "histogram mismatch");
        }

        Buffer<int> rows(4), cols(3), vals(3), x(3), y(3);
        rows.upload({0,2,2,3});
        cols.upload({0,2,1});
        vals.upload({2,1,4});
        x.upload({3,5,7});
        csr_rows<<<1,block_size>>>(rows.data(),cols.data(),vals.data(),x.data(),y.data(),3);
        check(cudaGetLastError());
        expect(y.download(), {13,0,20}, "CSR mismatch");

        const int m = 19, k = 21, width = 17;
        std::vector<int> aa(m*k), bb(k*width), cc(m*width);
        for (int i = 0; i < m*k; ++i) aa[i] = (i % 7) - 3;
        for (int i = 0; i < k*width; ++i) bb[i] = (i % 11) - 5;
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < k; ++t)
                for (int j = 0; j < width; ++j)
                    cc[i*width+j] += aa[i*k+t] * bb[t*width+j];
        Buffer<int> ma(m*k), mb(k*width), mc(m*width);
        ma.upload(aa);
        mb.upload(bb);
        dim3 threads(tile,tile);
        dim3 grid((width+tile-1)/tile, (m+tile-1)/tile);
        tiled_gemm<<<grid,threads>>>(ma.data(),mb.data(),mc.data(),m,k,width);
        check(cudaGetLastError());
        expect(mc.download(), cc, "tiled GEMM mismatch");
        std::cout << "PASS: vector add, reduction, histogram, CSR, tiled GEMM\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
