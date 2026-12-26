# Noise stability of weighted majority with centred inputs

Yitzchak Shmalo, December 2026.

DOI: [10.5281/zenodo.24857794](https://doi.org/10.5281/zenodo.24857794)

Peres proved that a weighted majority of independent uniform signs changes with probability at most 2√ε when each
sign is flipped with probability ε, and remarked that a more interesting extension would replace symmetry of the
inputs by centring. The paper shows that a single centred law may admit no rate at all: for every condition
E[X²/g(|X|)] < ∞ with g ≥ 1 and g → ∞ there is a centred law satisfying it for which, at arbitrarily small ε, some
simple majority with a threshold changes with probability arbitrarily close to one. Under finite variance the rate
survives: for independent centred inputs the probability of a change is at most C√ε max_i σ_i/E|X_i| with C
absolute, and for two-point laws this factor is sharp up to a constant.

## Files

- `main.tex`, [`main.pdf`](main.pdf): the paper (amsart; `pdflatex main.tex`, run three times).
- `code/check_finite_variance.py`: a numerical check of the finite-variance bound; `code/check_finite_variance.out`
  is its output. `code/README.md` describes it.

## License

CC BY 4.0.
