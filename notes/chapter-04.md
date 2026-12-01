# Stencil, filtering and wavefronts

## Concept and reasoning

A stencil reads neighboring values and writes a separate output. In-place updates can race with other threads' reads. Wavefront computations have true dependencies: when a cell uses its top and left predecessors, all cells on the same antidiagonal may be evaluated concurrently after the prior diagonal finishes. A kernel boundary in a stream can separate global phases.

## Why, when and tradeoffs

Use double buffering for iterative stencils and wavefront schedules for dynamic programming. Unlike elementwise addition, dependency structure dictates phase ordering. Tiling can reduce repeated global traffic and increase reuse.

## Original code example

~~~python
def paths(n,m):
    a=[[1]*m for _ in range(n)]
    for k in range(2,n+m-1):
        for i in range(1,n):
            j=k-i
            if 1<=j<m:a[i][j]=a[i-1][j]+a[i][j-1]
    return a[-1][-1]
assert paths(3,3)==6
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** Why are cells on one antidiagonal independent?

**Answer:** Their top and left predecessors have index sum one less.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
