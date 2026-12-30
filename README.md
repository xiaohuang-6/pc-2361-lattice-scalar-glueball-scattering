# PC-2361: Analytical, Spectral, and RG-Matching Foundations for Full-QCD Lattice Scattering in the Scalar-Isoscalar Glueball Mass Region (1.3–2.0 GeV)

**Status:** `partial result` (self-contained analytical theorems, certified arbitrary-precision numerical benchmarks, independent ISO C++17 cross-check, dynamic primary-source audit, and concrete lattice-to-continuum matching prescription).

This repository **does not** claim a completed dynamical physical-pion-mass lattice QCD computation of the $I=0, J^{PC}=0^{++}$ coupled-channel $(\pi\pi, K\bar{K}, \eta\eta, 4\pi, \dots)$ scattering amplitude in 1.3–2.0 GeV. That full non-perturbative calculation requires multi-volume physical-mass ensembles, complete gluonic + $q\bar{q}$ + 2-hadron + 4-pion operator bases, all-to-all Wick contractions, and a converged all-orders $2\leftrightarrow 4$ finite-volume quantization formalism (Mukherjee & Hansen, arXiv:2603.23609, defer explicit off-diagonal $c_k, \tilde{c}_k$, isospin, and moving-frame terms to forthcoming work).

Instead, this work establishes **five rigorous, independently verified building blocks** that solve the mathematical, methodological, spectral, renormalization-group, and primary-source verification prerequisites for `PC-2361`:

1. **Theorem 1 (`scripts/prove_theorem_1.py`):** Exact equivalence of the coupled-channel Lüscher / Kim–Sachrajda–Sharpe / Hansen–Sharpe quantization determinant with threshold-subtracted Chew–Mandelstam regularization (`80 dps`), exact unitarity ($S^\dagger S = \mathbf{1}$) and time-reversal symmetry ($S^T = S$) across all open channels, analytic continuation over all $2^3 = 8$ (and $2^4 = 16$) Riemann sheets, exact rank-1 adjugate residue factorization $\operatorname{Res}_{s=s_p} t_{ij}(s) = c_i c_j$, exact two-channel Flatté sheet-switching criterion checked against HadSpec (arXiv:1708.06667) $f_0$/$a_0$, exact finite-group character subduction for $O$ and moving-frame little groups ($C_{4v}, C_{2v}, C_{3v}$), and the PDG 2024 vs. $m_\pi = 391\,\mathrm{MeV}$ kinematic threshold atlas.
2. **Theorem 2 (`scripts/prove_theorem_2.py`):** Certified `60 dps` split Poisson-resummed Lüscher generalized zeta function $\mathcal{Z}_{00}^{\mathbf{d}}(1; q^2)$ (parameter $\alpha$-independence, dynamic extraction of $c_1, c_2$ without hardcoded constants, moving-frame validation), exact Schur-complement omitted-channel theorem proving $\operatorname{Im} K_{\mathrm{eff}}^{-1} \preceq 0$ above $4 m_\pi$, a clearly labeled **synthetic** 4-channel ($\pi\pi, K\bar{K}, \eta\eta, 4\pi_{\mathrm{eff}}$) truncation-bias benchmark (with exact null control at $\mathrm{BR}_{4\pi} = 0$), and a Fisher Information / Cramér–Rao conditioning analysis of rest-frame vs. moving-frame volume sets for an 8-parameter 3-channel K-matrix.
3. **Theorem 3 (`scripts/prove_theorem_3.py`):** Exact analysis of the perturbative $2\leftrightarrow 4$ finite-volume quantization condition (Mukherjee & Hansen, arXiv:2603.23609v1): $N$-boson Huang–Yang $\binom{N}{2}$ threshold shift, exact $L^{-6}$ avoided-level-crossing minimum splitting vs. $L^{-3}$ ($2\to 2$) and $L^{-9}$ ($4\to 4$), numerical spectrum solver at $mL \in [4, 7]$ with $mL = 4.5$ eigenstate check, exact $I=0$ Bose-projected rest-frame $A_1^+$ non-interacting orbit counts below 2.0 GeV (explicitly flagging any $n_{\max}$ cutoff as a lower bound), and Parisi–Lepage glueball SNR decay.
4. **Theorem 4 (`scripts/prove_theorem_4.py`):** Exact QCD trace-anomaly renormalization-group matching prescription using the Yang–Mills gradient flow (Makino & Suzuki, arXiv:1403.4772v5; Suzuki, arXiv:1304.0533v6): exact $\mathrm{SU}(N_c)$ RG coefficients and two-loop running mass Eq. (4.78), exact $2\times 2$ triangular RG mixing matrix for $(F^2, m\bar{\psi}\psi)$, exact $1/\epsilon$ UV pole cancellation in $c_1,\dots,c_5$ verified directly from Tables 1–4 and Eqs. (3.25)–(3.27), (4.32)–(4.64), exact trace-anomaly consistency Eqs. (4.67) and (5.7), certified `80 dps` $\overline{\mathrm{MS}}$ matching tables ($N_f=0,2,3$, $\mu = 1/\sqrt{8t} \in [1.5,4.0]\,\mathrm{GeV}$), and an exact off-diagonal GEVP cross-overlap angle bias theorem for Eq. (12) of Gui et al. (arXiv:2607.17294v4).
5. **Theorem 5 (`scripts/audit_literature.py`):** Dynamic primary-source audit of 38 numerical claims (`checked_by_calculation`, zero hardcoded booleans) and 21 segregated `manual_reading_only` findings across open arXiv PDFs (stored outside this repository; zero PDFs or `.tex` sources redistributed).

## Reproducing Everything

```bash
./verify.sh
```

`verify.sh` runs with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`, `SOURCE_DATE_EPOCH=0`, and single-threaded BLAS/OMP:
1. Executes Theorems 1–5 (`data/results_t1.json`..`data/results_t4.json`, `data/audit_report.json`).
2. Compiles `cpp/crosscheck.cpp` with `g++ -std=c++17 -O2 -Wall -Wextra -Werror` and runs `data/cpp_crosscheck.json`.
3. Asserts tight Python ↔ ISO C++17 numerical agreement across Theorems 1–4.
4. Generates 4 deterministic PNG figures in `figures/`.
5. Runs Markdown, math-balance, and leak-hygiene checks (`scripts/check_md_hygiene.py`).
6. Runs 40 adversarial tamper and `python3 -O` / `PYTHONOPTIMIZE=1` refusal (`exit 2`) tests (`scripts/tamper_tests.py`).
7. Verifies sorted SHA-256 checksums, `PYC_COUNT=0`, `BAD_REDIST=0`, and `LEAK_HITS=0` (`scripts/build_manifest.py --verify`).

## Repository Layout

- `proof.md` — Full mathematical derivations, exact symbolic theorems, and the 6-step lattice-to-continuum-to-pole matching prescription.
- `scripts/prove_theorem_{1,2,3,4}.py` — Certified SymPy + `flint.arb`/`mpmath` theorem scripts.
- `scripts/audit_literature.py` — Dynamic primary-source numerical audit (zero hardcoded booleans).
- `cpp/crosscheck.cpp` — Independent zero-dependency ISO C++17 cross-check.
- `scripts/make_figures.py` — Deterministic figure generator (`figures/fig1..fig4*.png`).
- `scripts/tamper_tests.py` — 40 adversarial tamper and `-O` refusal tests.
- `scripts/check_md_hygiene.py` — Markdown math-balance and leak hygiene validator.
- `scripts/build_manifest.py` — Deterministic SHA-256 `manifest.json` builder and verifier.
- `data/` — Machine-readable verified JSON outputs.
- `figures/` — Visually inspected PNG figures.
- `log.md` — Chronological verification and bug-catch log.
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log.
- `manifest.json` — Deterministic SHA-256 inventory.

## License & Redistribution Policy

No arXiv PDFs, `.tex` sources, or third-party data files are redistributed here. All primary-source checks reference public arXiv identifiers and page/equation locations; numerical benchmark sweeps in Theorem 2 are explicitly tagged `SYNTHETIC_METHODOLOGICAL_CONTROL_NOT_LATTICE_DATA`.
