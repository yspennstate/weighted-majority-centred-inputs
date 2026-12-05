# Numerical check

- `check_finite_variance.py`: a numerical check of Theorem 1.1(b), the finite-variance bound, for two centred
  non-symmetric laws:
  - X = q − Bernoulli(q) with q = 1/10, computed exactly, with equal weights only and a finite list of dimensions n;
  - X = Exponential(1) − 1, by Monte Carlo.

  It prints the largest value of sup_t p_ε / (√ε · σ/E|X|) over ε ∈ [0.002, 0.2] and a range of dimensions and
  weights.
- `check_finite_variance.out`: the output of `python3 check_finite_variance.py 100000`.

## Running the check

```
python3 check_finite_variance.py 100000 > check_finite_variance.out
```

The script needs Python 3 and NumPy. It runs in one process and one thread, since it sets the BLAS/OpenMP thread
variables to 1 before importing NumPy, and it takes about 20 seconds. The random seed is fixed (20261205).

The check is an illustration. The constant in Theorem 1.1(b) is not explicit, so the script tests only that the ratio
stays bounded as ε decreases and n grows. No proof in the paper uses it.
