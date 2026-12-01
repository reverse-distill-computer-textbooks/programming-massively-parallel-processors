# Mapping work to GPU threads

## Concept and reasoning

CUDA launches a grid of blocks, each containing threads. A global index maps a logical thread to an element; block scheduling order is not guaranteed. A bounds guard handles a final partially occupied block. A kernel is a function executed by many threads, not a guarantee of simultaneous physical execution. Separate host and device allocations need explicit management unless a suitable managed memory mechanism is used.

## Why, when and tradeoffs

Use a GPU for large independent workloads whose parallel work amortizes transfer and launch costs. Small or latency-sensitive workloads may favor the CPU. Unlike CPU threading, GPU launches normally describe thousands of lightweight logical threads.

## Original code example

~~~cpp
__global__ void add(const float* a,const float* b,float* c,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)c[i]=a[i]+b[i];
}
// Host launch with device buffers and n>0:
// add<<<(n+255)/256,256>>>(a,b,c,n);
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** For n=1000 and 256 threads per block, how many threads skip the body?

**Answer:** 24, since four blocks launch 1024 threads.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
