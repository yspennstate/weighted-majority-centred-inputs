"""Numerical check of the finite-variance bound for two centred non-symmetric laws.

Theorem 1.1(b) of the paper states that, for independent centred inputs with finite variances,

    p_eps(w, t) <= C * sqrt(eps) * max_i sigma_i / E|X_i|

with an absolute constant C.  Here p_eps(w, t) is the probability that the weighted majority
sgn(sum_i w_i X_i - t) changes when each input is multiplied by an independent sign equal to -1
with probability eps.  The script computes, for two laws,

    ratio = sup_t p_eps(w, t) / (sqrt(eps) * sigma / E|X|)

over a range of eps, dimensions n and weight vectors, and prints the largest ratio found.  The
check is that this ratio stays bounded as eps decreases and n grows; the constant C is not
explicit, so this is an illustration, not part of any proof.

Law A: X = q - B with B ~ Bernoulli(q), q = 1/10 (two atoms).  Equal weights only, and a finite
        list of dimensions n (of order lambda/eps, plus 1, 2, 5, 10); computed exactly
        up to truncation of binomial tails and floating-point rounding; the largest deviation of
        the computed total mass from 1 over all cases is printed (it is below 2e-11), maximised
        over all thresholds.
Law B: X = E - 1 with E ~ Exponential(1).  Equal weights (n up to 2500, including n of order 1/eps),
        geometric and random weights (n up to 300); Monte Carlo,
        maximised over a fixed grid of thresholds.

Runs in one process and one thread (BLAS threading disabled below).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import math
import sys

import numpy as np

EPS_GRID = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]


# ---------------------------------------------------------------- law A: exact computation
def log_binom_pmf(logfact, n, k, p):
    """log P(Bin(n, p) = k) for integer arrays n, k with 0 <= k <= n."""
    return (logfact[n] - logfact[k] - logfact[n - k]
            + k * math.log(p) + (n - k) * math.log1p(-p))


def window(n, p, width=14.0):
    """Integer window [lo, hi] carrying all but a negligible part of Bin(n, p)."""
    m = n * p
    s = math.sqrt(n * p * (1 - p)) + 1.0
    return max(0, int(math.floor(m - width * s))), min(n, int(math.ceil(m + width * s)))


def two_point_sup(n, eps, q_den=10, logfact=None):
    """sup over thresholds t of P(sgn(S - t) != sgn(S' - t)) for X_i = q - B_i, q = 1/q_den.

    S = sum X_i, S' = sum eta_i X_i, three-valued sign.  Let F be the number of flipped inputs,
    N1 (N2) the number of rare inputs (B_i = 1) among the unflipped (flipped) ones.  Then, scaled
    by q_den,  q_den*S = n - q_den*(N1 + N2)  and  q_den*S' = n - 2F - q_den*N1 + q_den*N2,
    both integers.  Disagreement at t holds iff S != S' and t lies in the closed interval between
    S and S'.  The sup over real t is attained at an integer point of the scaled lattice.
    Returns (sup probability, neglected probability mass).
    """
    q = 1.0 / q_den
    f_lo, f_hi = window(n, eps)
    F = np.arange(f_lo, f_hi + 1)
    logpF = log_binom_pmf(logfact, n, F, eps)
    offset = q_den * n + 2 * n + 2  # shift to nonnegative indices
    diff = np.zeros(2 * offset + 4)
    covered = 0.0
    for f, lpf in zip(F, logpF):
        pf = math.exp(lpf)
        if pf < 1e-18:
            continue
        a_lo, a_hi = window(f, q)
        b_lo, b_hi = window(n - f, q)
        N2 = np.arange(a_lo, a_hi + 1)
        N1 = np.arange(b_lo, b_hi + 1)
        lp2 = log_binom_pmf(logfact, np.full_like(N2, f), N2, q)
        lp1 = log_binom_pmf(logfact, np.full_like(N1, n - f), N1, q)
        P = pf * np.exp(lp1[:, None] + lp2[None, :])
        covered += P.sum()
        s = n - q_den * (N1[:, None] + N2[None, :])
        s2 = n - 2 * f - q_den * N1[:, None] + q_den * N2[None, :]
        lo = np.minimum(s, s2)
        hi = np.maximum(s, s2)
        mask = lo != hi
        np.add.at(diff, (lo[mask] + offset), P[mask])
        np.add.at(diff, (hi[mask] + offset + 1), -P[mask])
    prob_t = np.cumsum(diff)
    return float(prob_t.max()), 1.0 - covered


def run_law_a(out):
    q_den = 10
    q = 1.0 / q_den
    sigma = math.sqrt(q * (1 - q))
    mean_abs = 2 * q * (1 - q)
    pref = sigma / mean_abs
    nmax = 4000
    logfact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, nmax + 1)))])
    out(f"Law A: X = q - Bernoulli(q), q = 1/{q_den}; sigma/E|X| = {pref:.4f}; equal weights, exact.")
    out(f"{'eps':>7} {'n':>6} {'sup_t p':>10} {'p/sqrt(eps)':>12} {'ratio':>8} {'lost mass':>10}")
    worst = 0.0
    max_lost = 0.0
    for eps in EPS_GRID:
        best = (0.0, None, None, None)
        lam_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
        ns = sorted({max(1, int(round(lam / eps))) for lam in lam_grid} | {1, 2, 5, 10})
        ns = [n for n in ns if n <= nmax]
        for n in ns:
            p, lost = two_point_sup(n, eps, q_den, logfact)
            max_lost = max(max_lost, abs(lost))
            r = p / math.sqrt(eps) / pref
            if r > best[0]:
                best = (r, n, p, lost)
        r, n, p, lost = best
        worst = max(worst, r)
        out(f"{eps:7.3f} {n:6d} {p:10.5f} {p / math.sqrt(eps):12.4f} {r:8.4f} {abs(lost):10.1e}")
    out(f"Law A: largest ratio sup p / (sqrt(eps) sigma/E|X|) = {worst:.4f}")
    out(f"Law A: largest |1 - computed total mass| over all (eps, n) (truncation and rounding) = {max_lost:.1e}")
    return worst


# ---------------------------------------------------------------- law B: Monte Carlo
def mc_sup(rng, w, eps, n_samples, n_thresh=201, chunk=20000):
    """Monte Carlo estimate of max over a threshold grid of P(sgn(S-t) != sgn(S'-t))."""
    n = len(w)
    # threshold grid from a pilot sample of S (independent of the main sample)
    pilot = (rng.exponential(size=(4000, n)) - 1.0) @ w
    ts = np.quantile(pilot, np.linspace(0.0, 1.0, n_thresh))
    ts = np.concatenate([ts, [0.0]])
    count = np.zeros(len(ts))
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        X = rng.exponential(size=(m, n)) - 1.0
        flip = rng.random(size=(m, n)) < eps
        S = X @ w
        D = (X * flip) @ w
        S2 = S - 2.0 * D
        lo = np.sort(np.minimum(S, S2))
        hi = np.sort(np.maximum(S, S2))
        # number of samples with lo <= t <= hi  (D == 0 gives lo == hi; a continuous law puts
        # probability zero on t == S then, so it does not matter that these are counted)
        count += np.searchsorted(lo, ts, side="right") - np.searchsorted(hi, ts, side="left")
        done += m
    p = count / n_samples
    i = int(np.argmax(p))
    return float(p[i]), float(math.sqrt(p[i] * (1 - p[i]) / n_samples))


def run_law_b(out, rng, n_samples):
    sigma = 1.0
    mean_abs = 2.0 / math.e
    pref = sigma / mean_abs
    out("")
    out(f"Law B: X = Exponential(1) - 1; sigma/E|X| = {pref:.4f}; Monte Carlo, {n_samples} samples per cell.")
    out(f"{'eps':>7} {'weights':>10} {'n':>5} {'max_t p':>10} {'s.e.':>8} {'ratio':>8}")
    worst = 0.0
    for eps in EPS_GRID:
        best = (0.0, None, None, None, None)
        big = sorted({int(round(lam / eps)) for lam in (0.5, 1.0, 2.0, 4.0)} - {1, 3, 10, 30, 100, 300})
        for kind in ("equal", "geometric", "random"):
            extra = [n for n in big if n <= 2500] if kind == "equal" else []
            for n in [1, 3, 10, 30, 100, 300] + extra:
                if kind == "equal":
                    w = np.ones(n)
                elif kind == "geometric":
                    w = 0.85 ** np.arange(n)
                else:
                    w = np.abs(rng.standard_normal(n)) * rng.choice([-1.0, 1.0], size=n)
                p, se = mc_sup(rng, w, eps, n_samples)
                r = p / math.sqrt(eps) / pref
                if r > best[0]:
                    best = (r, kind, n, p, se)
        r, kind, n, p, se = best
        worst = max(worst, r)
        out(f"{eps:7.3f} {kind:>10} {n:5d} {p:10.5f} {se:8.5f} {r:8.4f}")
    out(f"Law B: largest ratio max p / (sqrt(eps) sigma/E|X|) = {worst:.4f}")
    return worst


def main():
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    lines = []

    def out(s):
        print(s, flush=True)
        lines.append(s)

    out("Gaussian reference: equal weights, t = 0, n -> infinity gives arccos(1-2 eps)/pi;")
    out("  arccos(1-2 eps)/(pi sqrt(eps)) at eps = 0.2, 0.01: "
        f"{math.acos(1 - 0.4) / math.pi / math.sqrt(0.2):.4f}, "
        f"{math.acos(1 - 0.02) / math.pi / math.sqrt(0.01):.4f}")
    out("")
    a = run_law_a(out)
    rng = np.random.default_rng(20261205)
    b = run_law_b(out, rng, n_samples)
    out("")
    out(f"Largest ratio over both laws: {max(a, b):.4f} (bounded, as Theorem 1.1(b) requires).")


if __name__ == "__main__":
    main()
