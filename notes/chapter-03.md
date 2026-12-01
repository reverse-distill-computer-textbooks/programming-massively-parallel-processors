# Reduction, scan and compaction

## Concept and reasoning

A reduction combines many inputs into one aggregate; a scan produces prefix aggregates. An exclusive scan of flags assigns unique output positions to retained elements. Associative operators support tree algorithms: a balanced reduction uses n-1 operations with logarithmic depth. Floating-point arithmetic may change when the grouping changes.

## Why, when and tradeoffs

Use reductions for aggregates and scans for deterministic allocation and filtering. A single atomic counter can be simpler but may serialize heavy contention and produce nondeterministic output ordering. Hierarchical scans separate block-local work from global offsets.

## Original code example

~~~python
def compact(a,pred):
    flags=[int(pred(x)) for x in a]
    offsets=[]; total=0
    for f in flags:
        offsets.append(total); total+=f
    out=[None]*total
    for x,f,i in zip(a,flags,offsets):
        if f: out[i]=x
    return out
assert compact([3,2,5,4],lambda x:x%2==0)==[2,4]
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** Why does a rejected element not consume an output position?

**Answer:** Its flag is zero, so the following prefix count does not increase.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
