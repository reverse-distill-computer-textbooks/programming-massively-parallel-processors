# Memory traffic and tiled reuse

## Concept and reasoning

Adjacent threads accessing adjacent words can combine memory requests efficiently. Shared memory is scoped to one block and can stage values reused by several threads. A barrier separates producers from consumers. Its placement matters: the entire block must reach a block-wide barrier. Boundary tiles need guarded loads. Local, shared, and global storage differ in visibility and physical implementation.

## Why, when and tradeoffs

Stage data if a kernel can reuse it or rearrange accesses to avoid wasteful global transactions. Unlike repeated global accesses, shared staging can reduce traffic but costs barriers and resources. Do not assume shared memory is faster without measuring.

## Original code example

~~~cpp
__global__ void copy_tile(const float* a,float* b,int n){
    __shared__ float tile[256];
    int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;
    tile[t]=i<n?a[i]:0.0f;
    __syncthreads();
    if(i<n)b[i]=tile[t];
}
// Launch exactly 256 threads per block.
// Illustrates synchronization; this copy does not benefit from staging.
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** Why is the barrier outside the bounds check?

**Answer:** All threads in a block must participate; skipping it may be invalid.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
