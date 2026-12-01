# Matrix multiplication and multi-GPU communication

## Concept and reasoning

Matrix multiplication computes dot products. Tiling raises arithmetic intensity by reusing operands in fast storage. Matrix sharding over devices can require collectives: an all-reduce combines contributions and distributes the result; an all-gather collects disjoint data segments. Network topology, transfer size and synchronization affect scaling. Mixed precision requires an error budget.

## Why, when and tradeoffs

Use tuned BLAS libraries before custom kernels. Multiple GPUs make sense when capacity or parallel compute justifies communication. Compared with replicating every operand on each device, sharding saves storage but introduces communication.

## Original code example

~~~python
def matmul(a,b):
    return [[sum(x*y for x,y in zip(row,col))
             for col in zip(*b)] for row in a]
assert matmul([[1,2],[3,4]],[[5,6],[7,8]])==[[19,22],[43,50]]
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** If each GPU computes a partial sum and all need the combined result, what collective is appropriate?

**Answer:** All-reduce.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
