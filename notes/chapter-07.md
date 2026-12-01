# Historical bonus: inverse problems and numerical accuracy

## Concept and reasoning

Iterative reconstruction seeks a signal whose predicted measurements agree with observed data. Updates may require transforms and reductions. Floating-point addition is not associative; different reduction orders can change rounding. The fourth edition (2022) listed dedicated MRI reconstruction and numerical appendix headings. The fifth edition (2026) does not list these standalone headings; this is not proof of total deletion.

## Why, when and tradeoffs

Use iterative methods for large inverse problems and validate convergence and accuracy. Optimized FFT libraries and mixed-precision solvers can accelerate the workload, but the publisher does not establish these as replacements or provide specific removal motives.

## Original code example

~~~python
def reconstruct(y,a,steps=40):
    x=0.0
    for _ in range(steps): x-=0.1*a*(a*x-y)
    return x
assert abs(reconstruct(6,2)-3)<1e-6
~~~

Trace this example by hand. Assertions document expected results rather than an executed test report.

## Exam practice

**Question:** Does a small residual establish the reconstructed signal is correct?

**Answer:** Not necessarily: ill-conditioned inverse problems can have multiple nearly indistinguishable solutions.

## References

[Current edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1) · [Earlier edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0).
