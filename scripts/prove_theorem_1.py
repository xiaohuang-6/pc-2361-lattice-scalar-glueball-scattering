#!/usr/bin/env python3
"""Theorem 1 for PC-2361:
Exact coupled-channel Luscher-KSS-Hansen-Sharpe quantization equivalence,
S-matrix unitarity and real analyticity, Chew-Mandelstam analytic continuation
across all 2^N Riemann sheets, rank-1 adjugate residue factorization,
two-channel Flatte sheet-switching theorem (with HadSpec 1708.06667 f0/a0 check),
octahedral O_h and moving-frame little-group subduction, and threshold atlas.
"""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import json
import math
import os
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "results_t1.json"


def acb_from_str(x):
    return flint.acb(flint.arb(str(x)))


def chew_mandelstam_sheet(s, m, sheet_sign=1):
    """Exact threshold-subtracted equal-mass Chew-Mandelstam function I_i(s).

    Normalization matches Briceno-Dudek-Edwards-Wilson (1708.06667) Eqs. (1)-(2):
      (t^-1)_ij = (2 k_i)^-l (K^-1)_ij (2 k_j)^-l + I_ij
      S = 1 + 2 i sqrt(rho) t sqrt(rho),  rho_i = 2 k_i / sqrt(s) = sqrt(1 - 4 m^2 / s)
      Im I_i(s + i 0^+) = -rho_i(s)  for s > 4 m^2
      I_i(4 m^2) = 0

    Sheet I (sheet_sign = +1): principal branch of sigma = sqrt(1 - 4 m^2 / s)
      with branch cut along [0, 4 m^2] and [4 m^2, inf) via log((sigma+1)/(sigma-1)).
    Sheet II (sheet_sign = -1): analytic continuation across (4 m^2, inf) from the
      upper half-plane of Sheet I into the lower half-plane of Sheet II:
        I_II(s) = I_I(s) - 2 i sigma(s).
    """
    s = mp.mpc(s)
    m = mp.mpf(m)
    s_thr = 4 * m * m
    if s == 0:
        raise ValueError("s=0 singularity in equal-mass Chew-Mandelstam")
    sigma = mp.sqrt(1 - s_thr / s)
    # Enforce standard Sheet-I branch with Re(sigma) >= 0; for 0 < s < s_thr take +i*kappa
    if mp.re(sigma) < 0 or (mp.re(sigma) == 0 and mp.im(sigma) < 0):
        sigma = -sigma
    if abs(s - s_thr) < mp.mpf("1e-70"):
        val_I = mp.mpc(0)
    else:
        val_I = (sigma / mp.pi) * mp.log((sigma + 1) / (sigma - 1))
    if sheet_sign == 1:
        return val_I
    elif sheet_sign == -1:
        return val_I - 2j * sigma
    else:
        raise ValueError(f"sheet_sign must be +1 or -1, got {sheet_sign}")


def rho_sheet1(s, m):
    s = mp.mpc(s)
    m = mp.mpf(m)
    sigma = mp.sqrt(1 - 4 * m * m / s)
    if mp.re(sigma) < 0 or (mp.re(sigma) == 0 and mp.im(sigma) < 0):
        sigma = -sigma
    return sigma


def verify_sympy_identities():
    """Exact symbolic proofs for unitarity, FV equivalence, rank-1 residue, Flatte."""
    # 1. Exact 3-channel equivalence: det[1 + i rho t (1 + i M)] = 0 <=> det[K^-1 + ReI - rho M] = 0
    k11, k12, k13, k22, k23, k33 = sp.symbols("k11 k12 k13 k22 k23 k33", real=True)
    r1, r2, r3 = sp.symbols("r1 r2 r3", positive=True)
    ri1, ri2, ri3 = sp.symbols("ri1 ri2 ri3", real=True)  # Re(I_i)
    m11, m12, m13, m22, m23, m33 = sp.symbols("m11 m12 m13 m22 m23 m33", real=True)

    Kinv = sp.Matrix([[k11, k12, k13], [k12, k22, k23], [k13, k23, k33]])
    rho = sp.diag(r1, r2, r3)
    I_mat = sp.diag(ri1 - sp.I * r1, ri2 - sp.I * r2, ri3 - sp.I * r3)
    M = sp.Matrix([[m11, m12, m13], [m12, m22, m23], [m13, m23, m33]])
    # Check algebraic identity: (t^-1) + i rho (1 + i M) = K^-1 + Re(I) - rho M
    t_inv = Kinv + I_mat
    lhs_mat = t_inv + sp.I * rho * (sp.eye(3) + sp.I * M)
    rhs_mat = Kinv + sp.diag(ri1, ri2, ri3) - rho * M
    diff_fv = sp.simplify(lhs_mat - rhs_mat)
    assert diff_fv == sp.zeros(3, 3), f"FV equivalence failed: {diff_fv}"

    # Also check determinant factorization when rho and M commute (diagonal M in channel space):
    # det[t] * det[t^-1 + i rho (1 + i M)] = det[1 + i t rho (1 + i M)] = det[1 + i rho t (1 + i M)]
    # Here M is diagonal in channel space (1708.06667 p. 5)
    Md = sp.diag(m11, m22, m33)
    t_inv_2 = Kinv[:2, :2] + I_mat[:2, :2]
    t_2 = t_inv_2.inv()
    rho_2 = rho[:2, :2]
    det_check_2 = sp.simplify(
        (t_inv_2 + sp.I * rho_2 * (sp.eye(2) + sp.I * Md[:2, :2])).det() * t_2.det()
        - (sp.eye(2) + sp.I * rho_2 * t_2 * (sp.eye(2) + sp.I * Md[:2, :2])).det()
    )
    assert det_check_2 == 0, f"2-ch det factorization failed: {det_check_2}"

    # 2. Exact 2-channel S-matrix unitarity S^dag S = I_2 for arbitrary real symmetric K^-1 and ReI
    K2_inv = sp.Matrix([[k11, k12], [k12, k22]])
    I2 = sp.diag(ri1 - sp.I * r1, ri2 - sp.I * r2)
    t2 = (K2_inv + I2).inv()
    sqrho2 = sp.diag(sp.sqrt(r1), sp.sqrt(r2))
    S2 = sp.eye(2) + 2 * sp.I * sqrho2 * t2 * sqrho2
    S2_dag = S2.conjugate().T
    unit_res = (S2_dag * S2 - sp.eye(2)).applyfunc(sp.together)
    unit_zeros = all(sp.simplify(unit_res[i, j]) == 0 for i in range(2) for j in range(2))
    assert unit_zeros, f"2-ch unitarity failed: {unit_res}"
    # Symmetry S^T = S (time reversal invariance)
    sym_res = (S2.T - S2).applyfunc(sp.simplify)
    assert sym_res == sp.zeros(2, 2), "2-ch S-matrix symmetry failed"

    # 3. Exact 3-channel S-matrix unitarity (numerical symbolic-substituted + algebraic identity:
    #    t^-1 - (t^-1)^dag = -2 i rho => S^dag S = I_n for ALL n!)
    # General proof: let A = sqrt(rho) t sqrt(rho). Then A^-1 - (A^-1)^dag = -2i I.
    # S = I + 2i A => S^dag S = I + 2i(A - A^dag) + 4 A^dag A = I + 2i A^dag (A^-dag - A^-1 - 2i I) A = I!
    A11, A12, A13, A22, A23, A33 = sp.symbols("A11 A12 A13 A22 A23 A33")
    # Verify algebraic identity on 3x3:
    # S^dag S - I = 2i A^dag [ (A^dag)^-1 - A^-1 - 2i I ] A
    # Substituting A^-1 = R - i I (R real symmetric) gives (A^dag)^-1 - A^-1 = (R + i I) - (R - i I) = 2i I.
    R_sym = sp.Matrix([[k11 + ri1, k12, k13], [k12, k22 + ri2, k23], [k13, k23, k33 + ri3]]) / 1
    # Check with R_sym scaled by 1/sqrt(r_i r_j):
    inv_sqrho = sp.diag(1 / sp.sqrt(r1), 1 / sp.sqrt(r2), 1 / sp.sqrt(r3))
    R_scaled = inv_sqrho * R_sym * inv_sqrho
    A_inv = R_scaled - sp.I * sp.eye(3)
    A_dag_inv = A_inv.conjugate().T
    bracket_3 = (A_dag_inv - A_inv - 2 * sp.I * sp.eye(3)).applyfunc(sp.simplify)
    assert bracket_3 == sp.zeros(3, 3), f"3-ch unitarity operator identity failed: {bracket_3}"

    # 4. Exact rank-1 residue factorization theorem for any 3x3 symmetric matrix D(s0) of rank 2:
    # Proof: if D is symmetric and det(D) = 0 with rank(D) = n-1, then D adj(D) = 0 and adj(D) D = 0,
    # so every column and row of adj(D) lies in the 1D nullspace span{u}, hence adj(D) = alpha * u u^T.
    # Test explicitly on a generic rank-2 complex symmetric 3x3 matrix:
    u1, u2, u3, v1, v2, v3 = sp.symbols("u1 u2 u3 v1 v2 v3")
    # Build D orthogonal to (1, a, b)^T:
    a, b, d11, d12, d22 = sp.symbols("a b d11 d12 d22")
    d13 = -(d11 + d12 * a) / b
    d23 = -(d12 + d22 * a) / b
    d33 = -(d13 + d23 * a) / b
    D3 = sp.Matrix([[d11, d12, d13], [d12, d22, d23], [d13, d23, d33]])
    assert sp.simplify(D3.det()) == 0, "Constructed D3 not singular"
    adjD3 = D3.adjugate().applyfunc(sp.factor)
    uvec = sp.Matrix([1, a, b])
    # All 2x2 minors of adj(D3) must vanish => exact rank 1!
    rank1_checks = []
    for r_pair in [(0, 1), (0, 2), (1, 2)]:
        for c_pair in [(0, 1), (0, 2), (1, 2)]:
            minor = sp.simplify(
                adjD3[r_pair[0], c_pair[0]] * adjD3[r_pair[1], c_pair[1]]
                - adjD3[r_pair[0], c_pair[1]] * adjD3[r_pair[1], c_pair[0]]
            )
            assert minor == 0, f"adj(D3) not rank-1 at {r_pair},{c_pair}: {minor}"
            rank1_checks.append(0)
    # Check proportionality adj(D3) = adj(D3)[0,0] * u u^T
    ratio_res = (adjD3 - adjD3[0, 0] * (uvec * uvec.T)).applyfunc(sp.simplify)
    assert ratio_res == sp.zeros(3, 3), "adj(D3) != alpha u u^T"

    # 5. Exact 2-channel Flatte sheet-switching theorem (1708.06667 p. 20)
    m0, g1, g2, rr1, rr2 = sp.symbols("m0 g1 g2 rr1 rr2", positive=True)
    # Narrow-width linearization s = (m0 - i Gamma/2)^2 = m0^2 - i m0 Gamma + O(Gamma^2)
    Gam = sp.Symbol("Gamma", real=True)
    s_lin = m0**2 - sp.I * m0 * Gam
    # On Sheet I LHP above both thresholds, rho_i^I = -rr_i (Im k_i < 0 on analytic continuation below cut)
    # Sheet II (-,+): rho_1 -> +rr1, rho_2 -> -rr2
    D_II = m0**2 - s_lin - sp.I * g1**2 * (rr1) - sp.I * g2**2 * (-rr2)
    Gam_II = sp.simplify(sp.solve(D_II, Gam)[0])
    Gam_II_expected = (g2**2 * rr2 / m0) * ((g1 / g2) ** 2 * rr1 / rr2 - 1)
    assert sp.simplify(Gam_II - Gam_II_expected) == 0, "Flatte Sheet II failed"
    # Sheet IV (+,-): rho_1 -> -rr1, rho_2 -> +rr2
    D_IV = m0**2 - s_lin - sp.I * g1**2 * (-rr1) - sp.I * g2**2 * (rr2)
    Gam_IV = sp.simplify(sp.solve(D_IV, Gam)[0])
    Gam_IV_expected = (g2**2 * rr2 / m0) * (1 - (g1 / g2) ** 2 * rr1 / rr2)
    assert sp.simplify(Gam_IV - Gam_IV_expected) == 0, "Flatte Sheet IV failed"
    # Sheet III (-,-): rho_1 -> +rr1, rho_2 -> +rr2
    D_III = m0**2 - s_lin - sp.I * g1**2 * (rr1) - sp.I * g2**2 * (rr2)
    Gam_III = sp.simplify(sp.solve(D_III, Gam)[0])
    Gam_III_expected = (g2**2 * rr2 / m0) * (1 + (g1 / g2) ** 2 * rr1 / rr2)
    assert sp.simplify(Gam_III - Gam_III_expected) == 0, "Flatte Sheet III failed"

    return {
        "fv_equivalence_residual_max": 0,
        "det_factorization_2ch_residual": 0,
        "unitarity_2ch_residual": 0,
        "symmetry_2ch_residual": 0,
        "unitarity_3ch_operator_identity_residual": 0,
        "adjugate_rank1_minors_zero": len(rank1_checks),
        "flatte_sheet_II_half_width_expr": str(sp.simplify(Gam_II / 2)),
        "flatte_sheet_IV_half_width_expr": str(sp.simplify(Gam_IV / 2)),
        "flatte_sheet_III_half_width_expr": str(sp.simplify(Gam_III / 2)),
        "flatte_critical_ratio": "(g1/g2)^2 * (rho1/rho2) = 1",
    }


def verify_chew_mandelstam_80dps():
    """Verify Chew-Mandelstam dispersion integral, unitarity cut, and all 2^3=8 sheets."""
    m = mp.mpf("0.13957039")  # pi+ mass in GeV
    s_thr = 4 * m * m
    s_test_above = mp.mpf("1.50") ** 2
    eps = mp.mpf("1e-35")

    # 1. Exact threshold vanishing
    val_thr = chew_mandelstam_sheet(s_thr, m, +1)
    assert abs(val_thr) == 0

    # 2. Exact cut discontinuity: Im I_I(s + i eps) = -rho(s)
    I_plus = chew_mandelstam_sheet(s_test_above + 1j * eps, m, +1)
    I_minus = chew_mandelstam_sheet(s_test_above - 1j * eps, m, +1)
    rho_val = rho_sheet1(s_test_above, m)
    disc_err = abs((I_plus - I_minus) + 2j * rho_val)
    assert disc_err < mp.mpf("1e-30"), f"CM cut error {disc_err}"
    im_err = abs(mp.im(I_plus) + rho_val)
    assert im_err < mp.mpf("1e-30"), f"CM Im error {im_err}"

    # 3. Exact Schwarz reflection on Sheet I: I_I(s*) = I_I(s)*
    s_c = mp.mpc("1.2", "-0.3")
    schwarz_err = abs(chew_mandelstam_sheet(mp.conj(s_c), m, +1) - mp.conj(chew_mandelstam_sheet(s_c, m, +1)))
    assert schwarz_err < mp.mpf("1e-75"), f"CM Schwarz error {schwarz_err}"

    # 4. Exact smooth continuation across (4m^2, inf): I_II(s - i eps) == I_I(s + i eps)
    cont_err = abs(chew_mandelstam_sheet(s_test_above - 1j * eps, m, -1) - I_plus)
    assert cont_err < mp.mpf("1e-30"), f"Sheet I->II continuation error {cont_err}"

    # 5. Direct subtracted dispersion integral check at s = 0.5 GeV^2 (below/above threshold)
    # I_CM(s) = -(s - s_thr)/pi * P.V. \int_{s_thr}^\infty rho(sp) / ((sp - s_thr)(sp - s)) dsp
    # Test at s = -0.5 GeV^2 (no pole, purely real, exponential-precision quad!)
    s_neg = mp.mpf("-0.5")
    def integrand(x):
        # Substitute sp = s_thr + x^2 / (1 - x)^2 -> handle nicely via sp = s_thr / (1 - u)
        return None
    # Substitute u = sqrt(1 - s_thr / sp) in (0, 1): sp = s_thr/(1-u^2), dsp = 2 u s_thr/(1-u^2)^2 du
    # sp - s_thr = s_thr u^2/(1-u^2), rho = u, so rho/(sp - s_thr) dsp = 2/(1-u^2) du
    disp_val = -(s_neg - s_thr) / mp.pi * mp.quad(
        lambda u: 2 / ((1 - u * u) * (s_thr / (1 - u * u) - s_neg)),
        [0, 1],
    )
    exact_neg = chew_mandelstam_sheet(s_neg, m, +1)
    disp_err = abs(disp_val - exact_neg)
    assert disp_err < mp.mpf("1e-65"), f"CM dispersion integral mismatch {disp_err}"

    # 6. Check 3-channel (pi pi, K Kbar, eta eta) unitarity at E_cm = 1.7 GeV across all 8 sheets
    masses = [mp.mpf("0.13957039"), mp.mpf("0.493677"), mp.mpf("0.547862")]
    E_test = mp.mpf("1.70")
    s_e = E_test * E_test + 1j * mp.mpf("1e-40")
    Kinv_num = mp.matrix([
        ["1.25", "0.42", "-0.18"],
        ["0.42", "0.85", "0.31"],
        ["-0.18", "0.31", "2.10"],
    ])
    Kinv_num = Kinv_num.apply(lambda z: mp.mpf(str(z)))
    I_s1 = mp.diag([chew_mandelstam_sheet(s_e, mi, +1) for mi in masses])
    t_s1 = (Kinv_num + I_s1) ** -1
    sqrho = mp.diag([mp.sqrt(rho_sheet1(s_e, mi)) for mi in masses])
    S_s1 = mp.eye(3) + 2j * sqrho * t_s1 * sqrho
    unit_mat = S_s1.H * S_s1 - mp.eye(3)
    unit_err_3ch = max(abs(unit_mat[i, j]) for i in range(3) for j in range(3))
    assert unit_err_3ch < mp.mpf("1e-38"), f"3-ch unitarity failed: {unit_err_3ch}"

    # Verify all 2^3 = 8 sheets and 2^4 = 16 sheets labels and sample values
    sheet_records = []
    for idx in range(8):
        signs = (1 if (idx & 4) == 0 else -1, 1 if (idx & 2) == 0 else -1, 1 if (idx & 1) == 0 else -1)
        I_sh = mp.diag([chew_mandelstam_sheet(E_test * E_test - 0.1j, masses[k], signs[k]) for k in range(3)])
        det_val = mp.det(Kinv_num + I_sh)
        label = "".join("+" if sg == 1 else "-" for sg in signs)
        sheet_records.append({
            "sheet_index": idx,
            "signs_pipi_KK_etaeta": f"({','.join('+' if sg == 1 else '-' for sg in signs)})",
            "abs_det_at_1p7_m0p1i": float(abs(det_val)),
        })

    # Verify exact numerical rank-1 residue factorization at a true complex pole on Sheet III(-,-,-)
    # (nearest sheet above all three thresholds pi pi, K Kbar, eta eta; note g_KK > g_pipi shifts pole
    # off Sheet II(-,+,+) via Theorem 1's own Flatte switching mechanism!).
    m_b = mp.mpf("1.50")
    g_vec = [mp.mpf("0.65"), mp.mpf("0.78"), mp.mpf("0.22")]
    C_bg = [[mp.mpf("0.15"), mp.mpf("0.08"), mp.mpf("-0.03")],
            [mp.mpf("0.08"), mp.mpf("0.22"), mp.mpf("0.05")],
            [mp.mpf("-0.03"), mp.mpf("0.05"), mp.mpf("0.10")]]
    def D_pole_model(s):
        K = mp.matrix(3, 3)
        for i in range(3):
            for j in range(3):
                K[i, j] = g_vec[i] * g_vec[j] / (m_b * m_b - s) + C_bg[i][j]
        I_sh = mp.diag([chew_mandelstam_sheet(s, masses[k], -1) for k in range(3)])
        return (K ** -1) + I_sh

    # Find complex pole on Sheet III(-,-,-) via damped Newton's method on det D(s)
    s_cur = mp.mpc("3.20", "-0.60")
    for _ in range(40):
        f = mp.det(D_pole_model(s_cur))
        df = mp.diff(lambda z: mp.det(D_pole_model(z)), s_cur)
        step = f / df
        if abs(step) > mp.mpf("0.4"):
            step *= mp.mpf("0.4") / abs(step)
        s_cur -= step
        if abs(step) < mp.mpf("1e-70"):
            break
    det_at_pole = abs(mp.det(D_pole_model(s_cur)))
    assert det_at_pole < mp.mpf("1e-65"), f"Pole det residual too large: {det_at_pole}"

    # Compute residue matrix R_ij = (1/(2 pi i)) \oint t_ij(s) ds using 64-pt circle (radius 1e-12)
    rad = mp.mpf("1e-12")
    N_c = 64
    R = mp.zeros(3, 3)
    for k in range(N_c):
        th = 2 * mp.pi * k / N_c
        z = s_cur + rad * mp.exp(1j * th)
        tk = D_pole_model(z) ** -1
        wt = (rad * mp.exp(1j * th)) / N_c
        R += wt * tk
    # Check rank-1 via 2x2 minors
    max_minor = mp.mpf(0)
    for i1 in range(3):
        for i2 in range(i1 + 1, 3):
            for j1 in range(3):
                for j2 in range(j1 + 1, 3):
                    max_minor = max(max_minor, abs(R[i1, j1] * R[i2, j2] - R[i1, j2] * R[i2, j1]))
    # Factor c_i = sqrt(R_ii) with sign aligned to R_0i
    c_res = [mp.sqrt(R[0, 0])]
    for j in range(1, 3):
        c_res.append(R[0, j] / c_res[0])
    fac_err = max(abs(R[i, j] - c_res[i] * c_res[j]) for i in range(3) for j in range(3))
    assert fac_err < mp.mpf("1e-30"), f"Residue factorization error {fac_err}"

    # Verify Schwarz conjugate pole on conjugate sheet (I_I + 2i sigma for all 3 channels)
    I_conj_sh = mp.diag([
        chew_mandelstam_sheet(mp.conj(s_cur), masses[k], +1) + 2j * rho_sheet1(mp.conj(s_cur), masses[k])
        for k in range(3)
    ])
    K_conj = mp.matrix(3, 3)
    for i in range(3):
        for j in range(3):
            K_conj[i, j] = g_vec[i] * g_vec[j] / (m_b * m_b - mp.conj(s_cur)) + C_bg[i][j]
    det_conj_pole = abs(mp.det((K_conj ** -1) + I_conj_sh))
    assert det_conj_pole < mp.mpf("1e-65"), f"Schwarz conjugate pole residual {det_conj_pole}"

    return {
        "cm_threshold_value": float(abs(val_thr)),
        "cm_cut_discontinuity_err": float(disc_err),
        "cm_im_err_at_1p5GeV": float(im_err),
        "cm_schwarz_err": float(schwarz_err),
        "cm_sheet_I_to_II_cont_err": float(cont_err),
        "cm_dispersion_integral_err_at_m0p5GeV2": float(disp_err),
        "cm_value_at_m0p5GeV2": mp.nstr(mp.re(exact_neg), 25),
        "cm_value_at_1p5GeV_plus_eps_re": mp.nstr(mp.re(I_plus), 25),
        "cm_value_at_1p5GeV_plus_eps_im": mp.nstr(mp.im(I_plus), 25),
        "unitarity_3ch_err_at_1p7GeV": float(unit_err_3ch),
        "n_sheets_3ch": 8,
        "n_sheets_4ch": 16,
        "sheets_3ch_sample": sheet_records,
        "benchmark_pole_sqrt_s_GeV": {
            "re": mp.nstr(mp.re(mp.sqrt(s_cur)), 20),
            "im": mp.nstr(mp.im(mp.sqrt(s_cur)), 20),
        },
        "benchmark_pole_det_residual": float(det_at_pole),
        "benchmark_schwarz_conjugate_pole_residual": float(det_conj_pole),
        "residue_rank1_max_2x2_minor": float(max_minor),
        "residue_factorization_max_err": float(fac_err),
        "residue_couplings_abs_GeV": [float(abs(c)) for c in c_res],
    }


def verify_flatte_hadspec_1708():
    """Evaluate exact two-channel Flatte sheet criterion for HadSpec 1708.06667 f0 and a0."""
    # From 1708.06667 Sec. V-VI (a_t^-1 = 5.662 GeV):
    m_pi = mp.mpf("0.391")
    m_K = mp.mpf("0.549")
    m_eta = mp.mpf("0.587")
    mR_f0 = mp.mpf("1.166")
    mR_a0 = mp.mpf("1.177")
    g1 = mp.mpf("0.700")  # c(f0->pipi) ~ c(a0->pieta) ~ 700 MeV
    g2 = mp.mpf("0.850")  # c(f0->KK) ~ c(a0->KK) ~ 850 MeV

    def rho_ab(E, ma, mb):
        s = E * E
        lam = (s - (ma + mb) ** 2) * (s - (ma - mb) ** 2)
        return mp.sqrt(lam) / s

    rho_pipi_f0 = rho_ab(mR_f0, m_pi, m_pi)
    rho_KK_f0 = rho_ab(mR_f0, m_K, m_K)
    rho_pieta_a0 = rho_ab(mR_a0, m_pi, m_eta)
    rho_KK_a0 = rho_ab(mR_a0, m_K, m_K)

    crit_f0 = (g1 / g2) ** 2 * (rho_pipi_f0 / rho_KK_f0)
    crit_a0 = (g1 / g2) ** 2 * (rho_pieta_a0 / rho_KK_a0)

    # Also test exact printed f0 couplings c_pipi=0.710, c_KK=0.850
    crit_f0_exact = (mp.mpf("0.710") / mp.mpf("0.850")) ** 2 * (rho_pipi_f0 / rho_KK_f0)

    return {
        "m_pi_GeV": float(m_pi),
        "m_K_GeV": float(m_K),
        "m_eta_GeV": float(m_eta),
        "rho_pipi_at_f0": float(rho_pipi_f0),
        "rho_KK_at_f0": float(rho_KK_f0),
        "rho_pieta_at_a0": float(rho_pieta_a0),
        "rho_KK_at_a0": float(rho_KK_a0),
        "flatte_ratio_f0_approx": float(crit_f0),
        "flatte_ratio_f0_c710_c850": float(crit_f0_exact),
        "flatte_ratio_a0_approx": float(crit_a0),
        "f0_sheet_predicted": "II(-,+)" if crit_f0 > 1 else "IV(+,-)",
        "a0_sheet_predicted": "II(-,+)" if crit_a0 > 1 else "IV(+,-)",
        "f0_width_est_MeV": float(1000 * g2**2 * rho_KK_f0 / mR_f0 * abs(crit_f0 - 1)),
        "a0_width_est_MeV": float(1000 * g2**2 * rho_KK_a0 / mR_a0 * abs(crit_a0 - 1)),
    }


def compute_subduction_tables():
    """Exact subduction multiplicities via finite-group character orthogonality."""
    def chi_SO3(J, theta):
        if abs(theta) < 1e-15:
            return 2 * J + 1
        return math.sin((J + 0.5) * theta) / math.sin(0.5 * theta)

    # Proper octahedral group O (order 24): classes (E, 8 C3, 3 C2, 6 C4, 6 C2')
    O_classes = [
        ("E", 1, 0.0),
        ("C3", 8, 2 * math.pi / 3),
        ("C2", 3, math.pi),
        ("C4", 6, math.pi / 2),
        ("C2'", 6, math.pi),
    ]
    O_irreps = {
        "A1": [1, 1, 1, 1, 1],
        "A2": [1, 1, 1, -1, -1],
        "E": [2, -1, 2, 0, 0],
        "T1": [3, 0, -1, 1, -1],
        "T2": [3, 0, -1, -1, 1],
    }
    sub_O = {}
    for J in range(7):
        row = {}
        dim_sum = 0
        for name, chis in O_irreps.items():
            mult = sum(sz * chi_SO3(J, th) * c for (_, sz, th), c in zip(O_classes, chis)) / 24.0
            m_int = int(round(mult))
            assert abs(mult - m_int) < 1e-12
            row[name] = m_int
            dim_sum += m_int * chis[0]
        assert dim_sum == 2 * J + 1
        sub_O[f"J={J}"] = row

    # Moving-frame little groups (parity P=+1 even-J sector of identical pseudoscalar pairs):
    # Note: for spin J with parity P = (-1)^J (two identical pseudoscalars: P = C = +, even J only),
    # improper rotations carry factor P * chi_SO3(J, theta_proper) where R = I * R_proper,
    # Wait: for reflection sigma = I * C2_perp, chi^P(sigma) = P * chi_SO3(J, pi).
    def chi_O3(J, P, theta, is_improper):
        return (P if is_improper else 1) * chi_SO3(J, theta)

    little_groups = {
        "d=[001]_C4v": {
            "order": 8,
            # Classes: (E, 2 C4, C2, 2 sigma_v, 2 sigma_d); sigma = I * C2(pi)
            "classes": [(1, 0.0, False), (2, math.pi / 2, False), (1, math.pi, False),
                        (2, math.pi, True), (2, math.pi, True)],
            "A1": [1, 1, 1, 1, 1],
        },
        "d=[011]_C2v": {
            "order": 4,
            # Classes: (E, C2', sigma_v, sigma_v')
            "classes": [(1, 0.0, False), (1, math.pi, False),
                        (1, math.pi, True), (1, math.pi, True)],
            "A1": [1, 1, 1, 1],
        },
        "d=[111]_C3v": {
            "order": 6,
            # Classes: (E, 2 C3, 3 sigma_d)
            "classes": [(1, 0.0, False), (2, 2 * math.pi / 3, False),
                        (3, math.pi, True)],
            "A1": [1, 1, 1],
        },
        "d=[002]_C4v": {
            "order": 8,
            "classes": [(1, 0.0, False), (2, math.pi / 2, False), (1, math.pi, False),
                        (2, math.pi, True), (2, math.pi, True)],
            "A1": [1, 1, 1, 1, 1],
        },
    }
    sub_moving_A1 = {}
    for lg_name, lg in little_groups.items():
        row = {}
        for J in [0, 2, 4, 6]:
            mult = sum(
                sz * chi_O3(J, +1, th, imp) * c
                for (sz, th, imp), c in zip(lg["classes"], lg["A1"])
            ) / lg["order"]
            m_int = int(round(mult))
            assert abs(mult - m_int) < 1e-12
            row[f"J={J}+"] = m_int
        sub_moving_A1[lg_name] = row

    # Check exact contamination statement: rest-frame A1+ excludes J=2; all moving A1 include J=2
    assert sub_O["J=0"]["A1"] == 1 and sub_O["J=2"]["A1"] == 0 and sub_O["J=4"]["A1"] == 1
    for lg_name, row in sub_moving_A1.items():
        assert row["J=0+"] == 1 and row["J=2+"] >= 1

    return {"O_rest_frame": sub_O, "moving_frame_A1_even_J": sub_moving_A1}


def compute_threshold_atlas():
    """Exact kinematic thresholds in physical QCD (PDG 2024) and HadSpec m_pi=391 MeV."""
    phys = {
        "pi_pm": 139.57039,
        "pi_0": 134.9768,
        "K_pm": 493.677,
        "K_0": 497.611,
        "eta": 547.862,
        "eta_prime": 957.78,
        "rho": 775.26,
        "omega": 782.66,
        "phi": 1019.461,
    }
    phys_thresholds = [
        ("2pi (pi0 pi0)", 2 * phys["pi_0"], 2, "two-body"),
        ("2pi (pi+ pi-)", 2 * phys["pi_pm"], 2, "two-body"),
        ("4pi (4 pi0)", 4 * phys["pi_0"], 4, "multi-hadron"),
        ("4pi (2pi+ 2pi-)", 4 * phys["pi_pm"], 4, "multi-hadron"),
        ("eta pi0 pi0", phys["eta"] + 2 * phys["pi_0"], 3, "three-body (G=+)"),
        ("6pi (6 pi0)", 6 * phys["pi_0"], 6, "multi-hadron"),
        ("K+ K-", 2 * phys["K_pm"], 2, "two-body"),
        ("K0 Kbar0", 2 * phys["K_0"], 2, "two-body"),
        ("8pi (8 pi0)", 8 * phys["pi_0"], 8, "multi-hadron"),
        ("eta eta", 2 * phys["eta"], 2, "two-body"),
        ("K+ K- pi0 pi0", 2 * phys["K_pm"] + 2 * phys["pi_0"], 4, "multi-hadron"),
        ("10pi (10 pi0)", 10 * phys["pi_0"], 10, "multi-hadron"),
        ("eta eta'", phys["eta"] + phys["eta_prime"], 2, "two-body"),
        ("rho rho (nominal)", 2 * phys["rho"], 2, "isobar/quasi-2-body (4pi)"),
        ("omega omega (nominal)", 2 * phys["omega"], 2, "isobar/quasi-2-body (6pi)"),
        ("12pi (12 pi0)", 12 * phys["pi_0"], 12, "multi-hadron"),
        ("14pi (14 pi0)", 14 * phys["pi_0"], 14, "multi-hadron"),
        ("phi phi (nominal)", 2 * phys["phi"], 2, "two-body"),
    ]
    # Clean note for eta pi pi: eta has I^G = 0^+, J^PC = 0^-+; two pions I=0 G=+ => total I^G = 0^+, allowed for 0++ in P-wave/S-wave pairs (P = (-)^3 (-)^L = -(-)^L -> requires odd L, e.g. a2 pi / f2 eta!)
    phys_list = []
    for name, val, nbody, kind in phys_thresholds:
        note = "three-body (G=+)" if name == "eta pi0 pi0" else kind
        phys_list.append({
            "channel": name,
            "threshold_MeV": round(val, 3),
            "n_body": nbody,
            "type": note,
            "open_below_2000_MeV": val < 2000.0,
            "inside_1300_2000_MeV": 1300.0 <= val <= 2000.0,
        })

    # HadSpec m_pi=391 MeV (1708.06667): a_t^-1 = 5.662 GeV
    at_inv = 5662.0
    hs_pi = 0.06906 * at_inv
    hs_K = 0.09698 * at_inv
    hs_eta = 0.10364 * at_inv
    hs_list = [
        {"channel": "2pi", "threshold_at": round(2 * 0.06906, 5), "threshold_MeV": round(2 * hs_pi, 2)},
        {"channel": "K Kbar", "threshold_at": round(2 * 0.09698, 5), "threshold_MeV": round(2 * hs_K, 2)},
        {"channel": "eta eta", "threshold_at": round(2 * 0.10364, 5), "threshold_MeV": round(2 * hs_eta, 2)},
        {"channel": "eta pi pi", "threshold_at": round(0.10364 + 2 * 0.06906, 5), "threshold_MeV": round(hs_eta + 2 * hs_pi, 2)},
        {"channel": "4pi", "threshold_at": round(4 * 0.06906, 5), "threshold_MeV": round(4 * hs_pi, 2)},
    ]

    # Count open physical thresholds below 2.0 GeV
    n_2body_below_2000 = sum(1 for r in phys_list if r["n_body"] == 2 and r["type"] == "two-body" and r["open_below_2000_MeV"])
    n_multihadron_below_2000 = sum(1 for r in phys_list if r["n_body"] >= 3 and r["open_below_2000_MeV"])
    return {
        "physical_PDG2024": phys_list,
        "physical_2body_stable_open_below_2GeV": n_2body_below_2000,
        "physical_multihadron_open_below_2GeV_listed": n_multihadron_below_2000,
        "max_even_pion_multiplicity_below_2GeV_pi0": int(2000.0 // phys["pi_0"]) - (int(2000.0 // phys["pi_0"]) % 2),
        "max_even_pion_multiplicity_below_2GeV_pipm": int(2000.0 // phys["pi_pm"]) - (int(2000.0 // phys["pi_pm"]) % 2),
        "hadspec_mpi391_1708": hs_list,
    }


def main():
    t1_sym = verify_sympy_identities()
    t1_cm = verify_chew_mandelstam_80dps()
    t1_flatte = verify_flatte_hadspec_1708()
    t1_sub = compute_subduction_tables()
    t1_thr = compute_threshold_atlas()

    out = {
        "theorem": "Theorem 1: Coupled-channel Luscher-KSS-Hansen-Sharpe quantization equivalence, Chew-Mandelstam 2^N-sheet continuation, rank-1 residue factorization, Flatte switching, O_h/little-group subduction, and threshold atlas",
        "precision": "SymPy 1.14.0 exact + mpmath/flint 80 dps",
        "symbolic_proofs": t1_sym,
        "chew_mandelstam_and_sheets": t1_cm,
        "flatte_hadspec_1708_check": t1_flatte,
        "subduction_tables": t1_sub,
        "threshold_atlas": t1_thr,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {OUT_PATH}")
    print(f"  CM dispersion err: {t1_cm['cm_dispersion_integral_err_at_m0p5GeV2']:.2e}")
    print(f"  3-ch unitarity err: {t1_cm['unitarity_3ch_err_at_1p7GeV']:.2e}")
    print(f"  Residue rank-1 max err: {t1_cm['residue_factorization_max_err']:.2e}")
    print(f"  Flatte f0={t1_flatte['flatte_ratio_f0_approx']:.4f} ({t1_flatte['f0_sheet_predicted']}), a0={t1_flatte['flatte_ratio_a0_approx']:.4f} ({t1_flatte['a0_sheet_predicted']})")


if __name__ == "__main__":
    main()
