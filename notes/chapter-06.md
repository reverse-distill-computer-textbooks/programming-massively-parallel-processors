# Historical bonus: dynamic kernel launches

## Concept and reasoning

Device-side kernel launches allow GPU code to schedule another kernel. This can express adaptive decomposition but has launch overhead and resource constraints. Persistent kernels with device work queues and host-controlled batches are other approaches. The fourth edition (2022) listed a dedicated CUDA dynamic parallelism chapter, which is absent as a standalone heading from the fifth edition (2026). The publisher does not establish complete removal or an individual reason.

## Why, when and tradeoffs

Use device launches for sufficiently coarse unpredictable tasks, or batch small tasks to amortize overhead. Work queues and batching are alternatives, not a documented one-to-one replacement.

## Original code example

~~~python
def subdivide(n):
    pending=[n]; leaves=[]
    while pending:
        x=pending.pop()
        if x<=2: leaves.append(x)
        else: pending.extend([x//2,x-x//2])
    return leaves
assert sum(subdivide(17))==17
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** Why can batching beat launching a separate kernel per tiny task?

**Answer:** It amortizes fixed overhead across multiple tasks.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
