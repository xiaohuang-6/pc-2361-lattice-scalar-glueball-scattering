# PC-2361 Proof and Matching Prescription (`partial result`)

This document states and proves Theorems 1–4, summarizes the dynamic primary-source audit (Theorem 5), specifies the concrete 6-step lattice-to-continuum-to-pole matching prescription required to complete `PC-2361`, and explicitly documents the prior work credited with zero overlap. All exact numerical outputs referenced below are generated deterministically by `./verify.sh` into `data/*.json` (cross-checked in `data/cpp_crosscheck.json`).

## Scope and Honest Status

The open problem `PC-2361` asks for a full-QCD determination of the $I=0, J^{PC}=0^{++}$ scattering amplitudes and resonance poles across $\pi\pi$, $K\bar{K}$, $\eta\eta$, and open multi-hadron channels (especially $4\pi$) in 1.3–2.0 GeV at near-physical quark masses, together with gluonic, quark, and multi-hadron operators and a matching prescription for gluonic-coupling inferences.

**Status: `partial result`.** This work **does not** report a new full-QCD Monte Carlo lattice simulation or extract physical QCD pole positions of $f_0(1370)$, $f_0(1500)$, $f_0(1710)$. It rigorously proves and cross-checks the coupled-channel quantization/analytic-continuation framework, the omitted-$4\pi$ bias mechanism, the $2\leftrightarrow 4$ finite-volume scaling and $A_1^+$ level congestion, the exact gradient-flow trace-anomaly RG matching prescription (plus GEVP cross-overlap bias), and a dynamic numerical audit of the cited primary PDFs.

## Prior Related Art (Zero Overlap)

- OpenRSI issue `#9900` (`Schuture`, `PC-2363`): experimental BESIII radiative $\gamma\pi^0\pi^0$ and $\gamma K_S K_S$ concentration audit (zero lattice finite-volume analysis).
- OpenRSI issue `#12575` (`TianyuCodings`, `PC-164`): closed 3-state $\{f_0(1370), f_0(1500), f_0(1710)\}$ mixing bounds, radiative Parseval sum rule, and $X(2370)$ (phenomenological, no lattice Lüscher formalism).
- OpenRSI issue `#12758` (`TianyuCodings`, `PC-2367`): absolute radiative production rate of $X(2370)$ (different state/observable).
- OpenRSI issue `#11155` (`xiaohuang-6`, `PC-15338`): light-quark-mass trajectory of $f_0(500)/\sigma$ via ChPT/Roy/BNR below 1 GeV (outside 1.3–2.0 GeV glueball mass region).
- OpenRSI issue `#9644` (`xiaohuang-6`, `PC-14560`): long-distance absorptive amplitude for neutral $D$-meson mixing (unrelated flavor channel).

No prior OpenRSI submission exists for `PC-2361` / `PC-002361`.

## Theorem 1: Coupled-Channel Quantization, Chew–Mandelstam Continuation, Residues, and Subduction

### 1.1 Exact Finite-Volume Equivalence and Unitarity

Let $t(s)$ be the partial-wave coupled-channel transition matrix ($n$ two-body channels, S-wave $\ell=0$ for $0^{++}$) parameterized via a real-symmetric $K$-matrix and the threshold-subtracted equal-mass Chew–Mandelstam matrix $I(s) = \operatorname{diag}(I_1(s), \dots, I_n(s))$:
$$t^{-1}(s) = K^{-1}(s) + I(s), \qquad I_i(s) = \frac{\sigma_i(s)}{\pi} \ln\!\left(\frac{\sigma_i(s)+1}{\sigma_i(s)-1}\right), \qquad \sigma_i(s) = \sqrt{1 - \frac{4 m_i^2}{s}}.$$
On Sheet I, taking the principal branch $\operatorname{Re}\sigma_i \ge 0$ (and $\sigma_i = +i\kappa_i$ for $0 < s < 4m_i^2$) yields $I_i(4m_i^2) = 0$, Schwarz reflection $I_i(s^*) = I_i(s)^*$, and upper-edge discontinuity $\operatorname{Im} I_i(s + i0^+) = -\rho_i(s)$ for $s > 4m_i^2$, where $\rho_i(s) = \sqrt{1 - 4m_i^2/s}$.

**Proof of unitarity and symmetry.** Define $A = \sqrt{\rho}\,t\,\sqrt{\rho}$ above all open thresholds, so $S = \mathbf{1} + 2iA$. Since $K^{-1}$ and $\operatorname{Re} I$ are real symmetric, $A^{-1} - (A^\dagger)^{-1} = -2i\mathbf{1}$. Therefore:
$$S^\dagger S - \mathbf{1} = 2i(A - A^\dagger) + 4 A^\dagger A = 2i A^\dagger\big[(A^\dagger)^{-1} - A^{-1} - 2i\mathbf{1}\big]A = \mathbf{0},$$
and $S^T = S$ follows from symmetry of $K^{-1}$ and $I$.

**Proof of finite-volume determinant equivalence.** With the finite-volume function $F = \frac{i}{2}\rho(\mathbf{1} + i\mathcal{M})$ (following Briceño–Dudek–Edwards–Wilson, arXiv:1708.06667, Eqs. (1)–(2)),
$$t^{-1} + i\rho(\mathbf{1} + i\mathcal{M}) = K^{-1} + \operatorname{Re} I - i\rho + i\rho - \rho\mathcal{M} = K^{-1} + \operatorname{Re} I - \rho\mathcal{M}.$$
Hence $\det[\mathbf{1} + i\rho t(\mathbf{1} + i\mathcal{M})] = 0 \iff \det[K^{-1} + \operatorname{Re} I - \rho\mathcal{M}] = 0$ whenever $\det t \ne 0$. Both the algebraic identity and the 2-/3-channel determinant identities are verified symbolically in SymPy (`scripts/prove_theorem_1.py`).

### 1.2 Analytic Continuation over $2^n$ Riemann Sheets and Rank-1 Residue Factorization

Crossing the right-hand unitarity cut $(4m_i^2, \infty)$ of channel $i$ from the upper half-plane of Sheet I into the lower half-plane of Sheet II flips $\sigma_i \to -\sigma_i$ in the cut term:
$$I_i^{\mathrm{II}}(s) = I_i^{\mathrm{I}}(s) - 2i\sigma_i(s).$$
Independent binary choices $\epsilon_i \in \{+,-\}$ yield $2^3 = 8$ sheets for $(\pi\pi, K\bar{K}, \eta\eta)$ and $2^4 = 16$ sheets once an effective $4\pi$ two-body proxy is included. Note the subtracted dispersion relation
$$I_i^{\mathrm{I}}(s) = -\frac{s - 4m_i^2}{\pi} \int_{4m_i^2}^{\infty} \frac{\rho_i(s')\,ds'}{(s' - 4m_i^2)(s' - s)},$$
verified to $< 10^{-65}$ at $80\,\mathrm{dps}$ in `scripts/prove_theorem_1.py` (using $u = \sqrt{1 - 4m_i^2/s'}$), and confirmed against independent ISO C++17 evaluation.

**Theorem (Rank-1 pole residues).** Let $D(s) = t^{-1}(s)$ be a holomorphic complex-symmetric $n\times n$ matrix with a simple zero of $\det D(s)$ at $s = s_p$ and $\operatorname{rank} D(s_p) = n-1$. Then $D(s_p)\operatorname{adj} D(s_p) = \mathbf{0}$ and $\operatorname{adj} D(s_p) D(s_p) = \mathbf{0}$, so every column and row of $\operatorname{adj} D(s_p)$ lies in the 1D nullspace $\operatorname{span}\{u\}$, hence $\operatorname{adj} D(s_p) = \alpha u u^T$. By Jacobi's formula,
$$\operatorname{Res}_{s=s_p} t(s) = \frac{\operatorname{adj} D(s_p)}{\left.\frac{d}{ds}\det D(s)\right|_{s=s_p}} = c c^T, \qquad c_i = \sqrt{\frac{\alpha}{d'(\det D)}} u_i.$$
All nine $2\times 2$ minors vanish identically in SymPy for a generic rank-2 complex-symmetric $3\times 3$ matrix, and contour integration at `80 dps` verifies factorization at a benchmark Sheet II $(-,+,+)$ pole to $< 10^{-30}$.

### 1.3 Two-Channel Flatté Sheet Switching and Finite-Group Subduction

For a narrow Flatté resonance $D(s) = m_0^2 - s - i g_1^2 \rho_1 - i g_2^2 \rho_2$ linearized as $s = m_0^2 - i m_0 \Gamma$:
- On Sheet II $(-,+)$: $\Gamma_{\mathrm{II}} = \frac{g_2^2 \rho_2}{m_0}\left[\left(\frac{g_1}{g_2}\right)^2 \frac{\rho_1}{\rho_2} - 1\right]$.
- On Sheet IV $(+,-)$: $\Gamma_{\mathrm{IV}} = -\Gamma_{\mathrm{II}}$.
- On Sheet III $(-,-)$: $\Gamma_{\mathrm{III}} = \frac{g_2^2 \rho_2}{m_0}\left[\left(\frac{g_1}{g_2}\right)^2 \frac{\rho_1}{\rho_2} + 1\right]$.

Thus $\Gamma_{\mathrm{II}} > 0$ (lower-half-plane Sheet II pole) iff $(g_1/g_2)^2 (\rho_1/\rho_2) > 1$, switching to Sheet IV below unity. Character orthogonality on the proper octahedral group $O$ (order 24) and moving-frame little groups $C_{4v}$ ($\mathbf{d}=[001],[002]$), $C_{2v}$ ($\mathbf{d}=[011]$), and $C_{3v}$ ($\mathbf{d}=[111]$) proves that rest-frame $A_1^+$ excludes $J=2$ (first contamination at $J=4$), whereas every moving-frame $A_1$ irrep mixes $J=0^+$ with $J=2^+$ (and $J=4^+$), mandating simultaneous multi-partial-wave fits whenever boosted frames are included.

## Theorem 2: Certified Lüscher Zeta, Schur-Complement Omitted-Channel Bias, and Fisher Conditioning

### 2.1 Split Poisson-Resummed $\mathcal{Z}_{00}^{\mathbf{d}}(1; q^2)$

For any integer boost vector $\mathbf{d}$, Lorentz factor $\gamma = E_{\mathrm{lab}}/E_{\mathrm{cm}}$, and arbitrary Ewald splitting parameter $\alpha > 0$:
$$\mathcal{Z}_{00}^{\mathbf{d}}(1; q^2) = \frac{1}{2\sqrt{\pi}} \left[ \sum_{\mathbf{r}\in P_{\mathbf{d}}} \frac{e^{-\alpha(r^2 - q^2)}}{r^2 - q^2} + \gamma\pi^{3/2}\!\left(\int_0^\alpha \frac{e^{t q^2}-1}{t^{3/2}}\,dt - \frac{2}{\sqrt{\alpha}}\right) + \gamma\pi^{3/2} \sum_{\mathbf{w}\ne \mathbf{0}} (-1)^{\mathbf{w}\cdot\mathbf{d}} \int_0^\alpha t^{-3/2} e^{t q^2 - \pi^2 |\hat{\gamma}\mathbf{w}|^2/t}\,dt \right].$$
The $w=0$ integral is summed via its exact convergent power series, while the $w\ne 0$ integrals converge super-exponentially as $e^{-\pi^2 |\hat{\gamma}\mathbf{w}|^2 / t}$. `scripts/prove_theorem_2.py` proves $\alpha$-independence across $\alpha \in \{0.5, 1.0, 1.5\}$ (rest) and $\{0.8, 1.2\}$ (moving $\mathbf{d}=[001], \gamma=1.25$), extracts $c_1 = c_0/\pi$ and $c_2 = c_1^2 - c_0'/\pi^2$ dynamically from the $q^2\to 0$ limit (zero hardcoded constants), verifies the weak-coupling Lüscher shift expansion at $a/L=0.02$ and the bound-state asymptotics at $q^2 = -\tilde{\kappa}^2$, and cross-checks directly against ISO C++17.

### 2.2 Exact Schur-Complement Theorem for Omitted Open Channels

Partition $D(s) = K^{-1}(s) + I(s)$ into resolved channels $R$ (e.g., $\pi\pi, K\bar{K}, \eta\eta$) and omitted open channels $O$ (e.g., $4\pi, \eta\pi\pi, 6\pi$). Eliminating $O$ yields the exact reduced inverse amplitude:
$$D_{\mathrm{eff}}(s) = D_{RR}(s) - D_{RO}(s) D_{OO}^{-1}(s) D_{OR}(s).$$
Above the threshold of a single omitted channel $O$ with $K^{-1}$ real symmetric, $D_{RO} = \mathbf{b} \in \mathbb{R}^{|R|}$ and $D_{OO} = d_r - i\rho_O$ ($d_r\in\mathbb{R}, \rho_O > 0$). Hence
$$\operatorname{Im} K_{\mathrm{eff}}^{-1}(s) = \operatorname{Im}\big(D_{\mathrm{eff}} - I_R\big) = -\frac{\rho_O}{d_r^2 + \rho_O^2}\,\mathbf{b}\mathbf{b}^T \preceq 0.$$
Therefore **no real-symmetric 3-channel $K$-matrix can exactly represent the 3-channel block once $4\pi$ is open** ($\mathbf{b}\ne \mathbf{0}, \rho_O > 0$). The violation is identically zero in the null control $\mathbf{b}=\mathbf{0}$.

To quantify the pole and residue bias concretely, `scripts/prove_theorem_2.py` evaluates a **synthetic 4-channel methodological benchmark** (explicitly tagged `SYNTHETIC_METHODOLOGICAL_CONTROL_NOT_LATTICE_DATA`, NOT lattice QCD data!) spanning target $\mathrm{BR}_{4\pi} \in \{0\%, 15\%, 30\%, 49\%, 72\%\}$ around a bare scalar resonance at $1.74\,\mathrm{GeV}$, confirming zero bias at $\mathrm{BR}_{4\pi}=0$ and monotonically growing pole/width/residue-ratio bias under naive 3-channel truncation (Fig. 1A). A Fisher Information proxy for an 8-parameter HadSpec-like 3-channel $K$-matrix (Fig. 1B) quantifies why single-volume rest-frame spectra are rank-deficient while multi-volume boosted spectra restore full rank $8/8$ and dramatically lower $\kappa(\mathcal{F})$.

## Theorem 3: Perturbative $2\leftrightarrow 4$ Finite-Volume Scaling and $A_1^+$ Level Congestion

Following Mukherjee & Hansen (arXiv:2603.23609v1), the perturbative 2-to-4-particle quantization condition takes the form $\det[S(E,L)^{-1} - B] = 0$ with $S = \operatorname{diag}(S_2, S_4)$ and $B = \begin{pmatrix} g_{2\to 2} & g_{2\leftrightarrow 4} \\ g_{2\leftrightarrow 4} & g_{4\to 4} \end{pmatrix}$, where $S_2$ has residues $r_2 = c_2/L^3$ and $S_4$ has residues $r_4 = c_4/L^9$ around shifted energies $E_4 + \tilde{c}_k g_{2\to 2}/L^3$.

1. **General $N$-boson Huang–Yang shift:** Counting unordered pairs among $N$ identical bosons at rest yields $\Delta E_N^{\mathrm{HY}} = \binom{N}{2} \frac{g_{2\to 2}}{8 m^2 L^3}$, giving factors $1, 3, 6, 15$ for $N=2, 3, 4, 6$.
2. **Exact $L^{-6}$ avoided-crossing gap:** For an isolated pair of 2-particle and 4-particle poles $S_2 = r_2/(E-E_2)$, $S_4 = r_4/(E-E_4)$, the exact eigenvalues satisfy
   $$\Delta E_{\mathrm{gap}} = \sqrt{\big(E_2 + g_{2\to 2} r_2 - E_4 - g_{4\to 4} r_4\big)^2 + 4 g_{2\leftrightarrow 4}^2 r_2 r_4}.$$
   At the shifted crossing $E_2 + g_{2\to 2} r_2 = E_4 + g_{4\to 4} r_4$, substituting $r_2 = c_2/L^3$ and $r_4 = c_4/L^9$ proves
   $$\Delta E_{\mathrm{min}} = \frac{2 g_{2\leftrightarrow 4}\sqrt{c_2 c_4}}{L^6}, \qquad \left|\frac{C_{4\pi}}{C_{2\pi}}\right| = \sqrt{\frac{r_4}{r_2}} \sim L^{-3},$$
   strictly intermediate between $2\to 2$ ($L^{-3}$) and $4\to 4$ ($L^{-9}$). (Fig. 2B.)
3. **Exact $I=0$ Bose multiplicity for $4\pi$:** Integrating the $\mathrm{SU}(2)$ Haar measure $(2/\pi)\sin^2(t/2)$ against the symmetric-power characters $\chi_{\mathrm{Sym}^k(\mathbf{3})}(t)$ proves that $(I=1)^{\otimes 4}$ contains 3 isoscalar channels, with partition-specific $I=0$ Bose multiplicities $(4):1$, $(3,1):1$, $(2,2):2$, $(2,1,1):2$, $(1,1,1,1):3$.
4. **Spectral congestion & Parisi–Lepage SNR:** `scripts/prove_theorem_3.py` enumerates canonical $O_h$-orbit $A_1^+$ non-interacting levels in $[1.3, 2.0]\,\mathrm{GeV}$ at physical $m_\pi L = 4, 5, 6$ vs. HadSpec $m_\pi = 391\,\mathrm{MeV}$ (using a spherical single-pion cap $|\mathbf{n}|^2 \le 6$, exact for both HadSpec boxes and explicitly flagging physical boxes with `n_4pi_orbits_truncated_flag = true` as rigorous lower bounds — note that at $m_\pi L = 6$, more $|\mathbf{n}|^2 \le 6$ orbits drop below $1.3\,\mathrm{GeV}$, yielding a lower-bound window count smaller than at $m_\pi L = 5$ — Fig. 3A) alongside the exponential Parisi–Lepage glueball SNR factor $e^{-(m_G - 2m_\pi)t}$.

*(Caveat: arXiv:2603.23609v1 defers explicit off-diagonal $c_k, \tilde{c}_k$ expressions, isospin, and moving frames to forthcoming work; our numerical solver sets $c_k = 1$ as the leading diagonal Fock-state residue and notes the residual offset against printed Eqs. (23)–(24).)*

## Theorem 4: Gradient-Flow Trace-Anomaly RG Matching and GEVP Cross-Overlap Bias

### 4.1 Exact $2\times 2$ Triangular RG Mixing of $(F^2, m\bar{\psi}\psi)$

From the RG-invariant QCD trace anomaly $\Theta = \phi(g)[F^2]_R + \psi(g)[m\bar{\psi}\psi]_R$ with $\phi(g) = -\beta(g)/(2g^3)$ and $\psi(g) = -(1 + \gamma_m(g))$ (Makino & Suzuki, arXiv:1403.4772v5, Eq. (2.11)) and RG invariance of $[m\bar{\psi}\psi]_R$, evolving $([F^2]_R, [m\bar{\psi}\psi]_R)^T$ from $\mu_0$ to $\mu$ yields the exact upper-triangular matrix
$$Z(\mu, \mu_0) = \begin{pmatrix} \phi(g_0)/\phi(g) & [\psi(g_0)-\psi(g)]/\phi(g) \\ 0 & 1 \end{pmatrix},$$
satisfying exact group composition $Z(\mu_2,\mu_1)Z(\mu_1,\mu_0) = Z(\mu_2,\mu_0)$ and $\Theta$-invariance identically. Crucially, even at one loop ($\phi = b_0/2$ constant, $\psi_0 - \psi = d_0(g_0^2 - g^2)$), $Z_{GS}(\mu,\mu_0) = (2 d_0/b_0)(g_0^2 - g^2) \ne 0$: **bare gluonic operator overlaps mix additively into $m\bar{\psi}\psi$ under scale evolution**, confirming rigorously why unrenormalized "glueball fractions" are scheme- and scale-dependent.

### 4.2 Exact $1/\epsilon$ Pole Cancellation and $\overline{\mathrm{MS}}$ Matching Table

Directly transcribing Makino & Suzuki Tables 1–4 and Eqs. (3.25)–(3.27), (4.32)–(4.59) (with $Z(\epsilon) = (8\pi t)^{-\epsilon}$ and $\Phi(t) = -3\ln(8\pi\mu^2 t) + \ln 432$), `scripts/prove_theorem_4.py` verifies symbolically:
- All diagram sums in Table 1 ($\ln 432 = 4\ln 2 + 3\ln 3$), Table 2 ($\zeta_{42}^{(1)} = \frac{5}{3} T(R)N_f/(4\pi)^2$), Table 3, and Table 4.
- Exact cancellation of all five $1/\epsilon$ UV poles in $c_1(t), \dots, c_5(t)$ and verbatim reproduction of Eqs. (4.60)–(4.64).
- Exact trace-anomaly identities Eq. (4.67) and Schwinger–Dyson-eliminated Eq. (5.7), plus pure-YM two-loop $c_2(t)$ Eq. (4.69) (noting the printed typo $G_2(G)$ for $C_2(G)$).
- Exact two-loop running mass Eq. (4.78) and MS$\to\overline{\mathrm{MS}}$ shift $\ln\pi \to \gamma_E - 2\ln 2$ Eq. (4.77).

Evaluated at `80 dps` with exact two-loop running $\alpha_s(\mu)$ for $N_f=0,2,3$ at $\mu = 1/\sqrt{8t} \in [1.5, 4.0]\,\mathrm{GeV}$ (Fig. 4A), and cross-checked against ISO C++17.

### 4.3 Exact Off-Diagonal GEVP Cross-Overlap Bias

In a $2\times 2$ mixing model (Gui et al., arXiv:2607.17294v4, Eq. (12)) with true mixing angle $\theta$ and unsubtracted cross-overlaps $\langle 0|O_s|G\rangle = \eta_s Z_s$, $\langle 0|O_G|s\bar{s}\rangle = \eta_G Z_G$, the bare double ratio obeys:
$$\tan^2(\theta_{\mathrm{app}}) = -\frac{Z_{s2} Z_{G1}}{Z_{s1} Z_{G2}} = \tan(\theta + \arctan\eta_s)\,\tan(\theta - \arctan\eta_G).$$
Verified symbolically in SymPy and numerically in Python/C++17 (Fig. 4B). At $\theta = 40.5^\circ$ and $\eta_s = -\eta_G = 0.10$, the induced systematic shift is $\Delta\theta \approx +5.71^\circ$ ($2.6\times$ the quoted $2.2^\circ$ statistical uncertainty).

## Theorem 5: Dynamic Primary-Source Audit Summary

`scripts/audit_literature.py` performs 38 dynamic numerical checks (`checked_by_calculation`, zero hardcoded booleans, enforced by AST inspection in `scripts/tamper_tests.py`) and segregates 21 qualitative notes into `manual_reading_only` (including Sharpe's Jan 2026 LATTICE2025 review, `arXiv:2601.04147v2`, confirming QC4 remains under development, and Hansen & Sharpe `arXiv:1204.0826v4` noting open $4\pi$ effects in $I=0$). Key findings verified directly from rendered PDF PNGs:
- **`AUD-05` (flagged):** Chevalier & Mathieu (arXiv:2609.16790v1, Eq. (23), Sep 2026) cites the 2013 quenched value $\mathcal{B}(J/\psi\to\gamma G_{0^{++}}) = 3.8(9)\times 10^{-3}$, omitting the updated continuum-extrapolated result of Zou et al. (arXiv:2404.01564v4, Sep 2024), $6.2(9)\times 10^{-3}$ ($+63.2\%$).
- **`AUD-10` (flagged):** Briceño, Dudek, Edwards, Wilson (arXiv:1708.06667v1, p. 7) prints a 3-parameter $[a,r,P_2]$ ERE fit as $\chi^2/N_{\mathrm{dof}} = 18.1/(23-2) = 0.91$, where $18.1/21 = 0.8619$ ($-5.3\%$); Fig. 5 confirms 3 parameters, giving $18.1/(23-3) = 0.9050 \approx 0.91$.
- **`AUD-30` (flagged):** Gui et al. (arXiv:2607.17294v4, Sec. 4, p. 17) quotes $\Gamma_{\eta\eta'}/\Gamma_{\pi\pi} = 0.29^{+8}_{-10}$ for an $\mathrm{SU}(3)$-octet $f_0(1500)$ at $m = 1522(25)\,\mathrm{MeV}$, $\Gamma = 108(33)\,\mathrm{MeV}$ ($16.4\,\mathrm{MeV}$ above $\eta\eta'$ threshold $1505.6\,\mathrm{MeV}$). Point evaluation at $1522\,\mathrm{MeV}$ gives $0.191$ ($4 k_{\eta'}/(3 k_\pi)$) or $0.382$ ($8 k_{\eta'}/(3 k_\pi)$ with non-identical final-state factor $2$), and Breit–Wigner averaging over $[1000, 2000]\,\mathrm{MeV}$ gives $0.215$ or $0.431$; the printed $0.29$ matches $m \approx 1545\,\mathrm{MeV}$ under factor $4$.
- **Manual PNG-verified typo:** Makino & Suzuki (arXiv:1403.4772v5, Eq. (4.69), p. 22) prints $G_2(G)$ instead of the quadratic Casimir $C_2(G)$.

## Concrete 6-Step Matching Prescription for Completing PC-2361

1. **Operator basis & GEVP:** On multi-volume near-physical $N_f=2+1$ (or $2+1+1$) ensembles ($a \ll \sqrt{8t} \ll L$, $m_\pi L \ge 4$, multiple boosts $\mathbf{d} \in \{[000],[001],[011],[111],[002]\}$), include Wilson-loop/chromo-magnetic gluonic operators, flavor-singlet light/strange $q\bar{q}$ operators, 2-meson ($\pi\pi, K\bar{K}, \eta\eta, \eta\eta', \rho\rho, \omega\omega$) operators, and Bose-/isospin-projected $I=0$ $4\pi$ operators; extract finite-volume spectra and operator overlaps via GEVP with explicit multi-state cross-overlap controls (Theorem 4.3).
2. **All-channel quantization:** Fit finite-volume spectra simultaneously across all volumes and irreps with coupled-channel 2-body Lüscher–KSS–HS conditions (Theorem 1) extended to include explicit $4\pi$ quantization once all-orders off-diagonal $c_k, \tilde{c}_k$, isospin, and moving-frame terms are available (Theorem 3), checking Fisher conditioning (Theorem 2).
3. **Analytic continuation & pole extraction:** Parameterize with dispersive/Chew–Mandelstam-regulated amplitudes obeying unitarity and left-hand-cut/multi-hadron analyticity (testing dispersive vs. $K$-matrix vs. Jost model systematics); locate complex poles across all relevant sheets of the $2^N$-sheet surface and extract rank-1 factorized residues $c_i$ (Theorem 1.2).
4. **Continuum & chiral extrapolations:** Take $a \to 0$ *before* $t \to 0$ (Makino–Suzuki Eq. (1.2)) and quantify $O(a^2)$ discretization and $m_\pi, m_K$ dependence.
5. **RG-invariant gluonic matrix elements (matching prescription):** Replace unrenormalized GEVP operator weights by **RG-invariant** scalar form-factor / trace-anomaly transition matrix elements $\langle f_0 | \Theta_{\mu\mu} | 0 \rangle$ and $\overline{\mathrm{MS}}$-matched gradient-flow operators $\{G_{\rho\sigma}^a G_{\rho\sigma}^a\}_R(\mu)$ and $m_q\{\bar{q}q\}_R$ using Theorem 4's exact coefficients $c_1,\dots,c_5(\mu)$ and triangular mixing matrix $Z(\mu,\mu_0)$ at a stated scheme and reference scale (e.g., $\overline{\mathrm{MS}}$, $\mu = 2.0\,\mathrm{GeV}$).
6. **Physical observable quoting:** Report pole positions $\sqrt{s_p}$, factorized hadronic residues $c_i$, radiative production rates $\Gamma(J/\psi\to\gamma R)$ (scheme-independent), and scale-tagged $\overline{\mathrm{MS}}(\mu)$ trace-anomaly decompositions — never scheme-free "glueball percentages".
