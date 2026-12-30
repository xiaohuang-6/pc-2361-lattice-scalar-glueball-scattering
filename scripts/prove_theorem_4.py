#!/usr/bin/env python3
"""Theorem 4 for PC-2361:
Exact QCD trace-anomaly renormalization-group matching prescription for gluonic
(F^2) and quark (m_q qbar q) scalar operators via the Yang-Mills gradient flow
(Makino & Suzuki arXiv:1403.4772v5, Suzuki arXiv:1304.0533v6):
  1. Exact SU(N_c) RG coefficients b_0, b_1, d_0, d_1 and 2-loop running mass Eq. (4.78).
  2. Exact 2x2 triangular RG mixing matrix Z(mu, mu_0) proving m qbar q and Theta
     are RG-invariant while F^2 mixes additively into m qbar q under scale changes.
  3. Exact 1/epsilon UV pole cancellation in c_1..c_5 Eqs. (4.55)-(4.64) directly
     from Makino-Suzuki Tables 1-4 and Eqs. (3.25)-(3.27), (4.32)-(4.54),
     trace-anomaly consistency Eq. (4.67), Schwinger-Dyson elimination Eqs. (5.6)-(5.7),
     and MS -> MSbar shift Eq. (4.77).
  4. Certified 80-dps MSbar matching coefficients c_1..c_5(mu) for mu = 1/sqrt(8t)
     in [1.5, 4.0] GeV (N_f = 0, 2, 3) using exact 2-loop running alpha_s(mu).
  5. Exact off-diagonal GEVP cross-overlap bias theorem for bare ratio Eq. (12)
     of Gui et al. (arXiv:2607.17294v4).
"""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import json
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "results_t4.json"


def verify_sympy_rg_and_gradient_flow():
    """Exact symbolic derivations of RG coefficients, triangular mixing, Tables 1-4
    sums, 1/eps pole cancellation, trace anomaly Eq. (4.67), Eq. (5.7), Eq. (4.78),
    pure-YM 2-loop c_2(t) Eq. (4.69), and GEVP cross-overlap angle bias."""
    Nc, Nf, g, eps, t_log = sp.symbols("Nc Nf g eps t_log", positive=True)
    CG = Nc
    TR = sp.Rational(1, 2)
    CR = (Nc**2 - 1) / (2 * Nc)

    # 1. Makino-Suzuki Eqs. (2.16)-(2.19)
    inv_4pi2 = 1 / (4 * sp.pi) ** 2
    b0 = inv_4pi2 * (sp.Rational(11, 3) * CG - sp.Rational(4, 3) * TR * Nf)
    b1 = inv_4pi2**2 * (sp.Rational(34, 3) * CG**2 - (4 * CR + sp.Rational(20, 3) * CG) * TR * Nf)
    d0 = inv_4pi2 * (6 * CR)
    d1 = inv_4pi2**2 * (3 * CR**2 + sp.Rational(97, 3) * CG * CR - sp.Rational(20, 3) * TR * Nf * CR)

    b0_3 = sp.simplify(b0.subs(Nc, 3) / inv_4pi2)
    b1_3 = sp.simplify(b1.subs(Nc, 3) / inv_4pi2**2)
    d0_3 = sp.simplify(d0.subs(Nc, 3) / inv_4pi2)
    d1_3 = sp.simplify(d1.subs(Nc, 3) / inv_4pi2**2)
    assert sp.simplify(b0_3 - (11 - sp.Rational(2, 3) * Nf)) == 0
    assert sp.simplify(b1_3 - (102 - sp.Rational(38, 3) * Nf)) == 0
    assert sp.simplify(d0_3 - 8) == 0
    assert sp.simplify(d1_3 - (sp.Rational(404, 3) - sp.Rational(40, 9) * Nf)) == 0

    # 2. Exact 2x2 triangular RG mixing matrix for (O_G = F^2, O_S = m qbar q):
    # From Eq. (2.11): Theta = phi(g) [F^2]_R + psi(g) [m qbar q]_R with
    # phi(g) = -beta(g)/(2 g^3), psi(g) = -(1 + gamma_m(g)).
    phi_mu, phi_0, psi_mu, psi_0 = sp.symbols("phi_mu phi_0 psi_mu psi_0", nonzero=True)
    Z_GG = phi_0 / phi_mu
    Z_GS = (psi_0 - psi_mu) / phi_mu
    Z_mat = sp.Matrix([[Z_GG, Z_GS], [0, 1]])
    v_th_mu = sp.Matrix([phi_mu, psi_mu])
    v_th_0 = sp.Matrix([phi_0, psi_0])
    assert (v_th_mu.T * Z_mat - v_th_0.T).applyfunc(sp.simplify) == sp.zeros(1, 2)
    phi_2, psi_2 = sp.symbols("phi_2 psi_2", nonzero=True)
    Z_21 = sp.Matrix([[phi_mu / phi_2, (psi_mu - psi_2) / phi_2], [0, 1]])
    Z_20 = sp.Matrix([[phi_0 / phi_2, (psi_0 - psi_2) / phi_2], [0, 1]])
    assert (Z_21 * Z_mat - Z_20).applyfunc(sp.simplify) == sp.zeros(2, 2)

    # 3. Exact 2-loop running mass Eq. (4.78) derivation
    b0s, b1s, d0s, d1s, gs, ell = sp.symbols("b0s b1s d0s d1s gs ell", positive=True)
    beta_2 = -b0s * gs**3 - b1s * gs**5
    gamma_2 = d0s * gs**2 + d1s * gs**4
    integrand = sp.series(-gamma_2 / beta_2 - d0s / (b0s * gs), gs, 0, 2).removeO()
    exp_int = sp.integrate(integrand, (gs, 0, gs))
    # 2-loop running coupling: b0 g^2 = (1/ell) * [1 - (b1/(b0^2 ell)) * ln(ell)]
    corr_factor = sp.simplify(
        (d0s / (2 * b0s)) * (-b1s / (b0s**2 * ell)) * sp.log(ell)
        + sp.simplify(exp_int.subs(gs**2, 1 / (b0s * ell)))
    )
    expected_corr = -(d0s * b1s / (2 * b0s**3 * ell)) * (1 + sp.log(ell)) + d1s / (2 * b0s**2 * ell)
    assert sp.simplify(corr_factor - expected_corr) == 0

    # 4. Exact 1/epsilon UV pole cancellation in Makino-Suzuki Eqs. (4.55)-(4.64)
    # VERBATIM from rendered PDF PNGs of arXiv:1403.4772v5 pp. 11, 19, 20, 21!
    CG_s, TR_s, CR_s, Nf_s = sp.symbols("CG TR CR Nf")
    f_fac = inv_4pi2
    # e_inv = eps(t)^-1 = 1/eps + ln(8 pi mu^2 t); t_log = ln(8 pi mu^2 t)
    e_inv = 1 / eps + t_log
    # Eq. (3.26): Z(eps) = (8 pi t)^(-eps) => Z(eps)^-1 = 1 + eps * ln(8 pi t) = 1 + O(eps)
    # Because each bracket in Eqs. (4.57)-(4.59) is UV-finite (no 1/eps pole), Z(eps)^-1 -> 1 as eps -> 0.
    Z_eps_inv = 1 + eps * sp.Symbol("ln8pit", real=True)
    # Eq. (3.27): Phi(t) = -3 ln(8 pi mu^2 t) + ln(432)
    Phi = -3 * t_log + sp.log(432)

    # Verify Table 1 (p. 11) diagram sum reproduces Eq. (3.25) -> -(3/eps - Phi(t)):
    # Note Table 1 is in units of [-2 dim(R) N_f / ((4pi)^2 t^2)] * [g_0^2/(4pi)^2 C_2(R)].
    tab1_eps = -1 + 2 - 4
    tab1_ln8pit = -2 + 4 - 8
    tab1_const = 2 - 2
    tab1_ln2 = 4 - 20 + 12 + 8
    tab1_ln3 = -2 + 16 - 5 - 4 - 2
    assert tab1_eps == -3 and tab1_ln8pit == -6 and tab1_const == 0
    assert tab1_ln2 == 4 and tab1_ln3 == 3
    assert sp.simplify(tab1_ln2 * sp.log(2) + tab1_ln3 * sp.log(3) - sp.log(432)) == 0

    # Eqs. (4.32)-(4.36) verified against trace identities Eqs. (4.39), (4.41), (4.42):
    # Note: O_1 carries 1/g_0^2 relative to O_3,O_4,O_5, so zeta_13, zeta_14, zeta_15 are O(g_0^4)!
    z11 = g**2 * f_fac * CG_s * (sp.Rational(11, 3) * e_inv + sp.Rational(7, 3))
    z12 = g**2 * f_fac * CG_s * (-sp.Rational(11, 12) * e_inv - sp.Rational(1, 6))
    z13 = g**4 * f_fac * CR_s * (sp.Rational(-2, 3) * e_inv - sp.Rational(7, 18))
    z14 = g**4 * f_fac * CR_s * (sp.Rational(1, 3) * e_inv - sp.Rational(7, 18))
    z15 = g**4 * f_fac * CR_s * (3 * e_inv + sp.Rational(5, 2))
    assert sp.simplify(sp.expand(z11 + z12 * (4 - 2 * eps)).coeff(eps, 0) - g**2 * f_fac * CG_s * sp.Rational(7, 2)) == 0
    assert sp.simplify(sp.expand(2 * z13 + z14 * (4 - 2 * eps)).coeff(eps, 0) - g**4 * f_fac * CR_s * (-3)) == 0
    assert sp.simplify(sp.expand(z15 * (4 - 2 * eps)).coeff(eps, 0) - g**4 * f_fac * CR_s * (12 * t_log + 4)) == 0

    # Table 2 (p. 19) -> Eqs. (4.43)-(4.44), Eq. (4.49)
    z31_sum = sp.simplify(sp.Rational(-16, 3) * e_inv - sp.Rational(64, 9) - sp.Rational(5, 12) + sp.Rational(5, 12) + sp.Rational(10, 9))
    z32_sum = sp.simplify(sp.Rational(4, 3) * e_inv + sp.Rational(25, 9) - sp.Rational(1, 3) - sp.Rational(23, 144) - sp.Rational(1, 16) + sp.Rational(7, 9))
    assert sp.simplify(z31_sum - (sp.Rational(-16, 3) * e_inv - 6)) == 0
    assert sp.simplify(z32_sum - (sp.Rational(4, 3) * e_inv + 3)) == 0
    z42_from_tab2 = sp.expand(sp.Rational(1, 2) * z31_sum + sp.Rational(1, 2) * z32_sum * (4 - 2 * eps)).coeff(eps, 0)
    assert sp.simplify(z42_from_tab2 - sp.Rational(5, 3)) == 0
    z31 = f_fac * TR_s * Nf_s * z31_sum
    z32 = f_fac * TR_s * Nf_s * z32_sum

    # Table 3 (p. 20) -> Eqs. (4.45)-(4.47), Eq. (4.51)
    z33_diag = sp.simplify((sp.Rational(-1, 3) * e_inv + sp.Rational(1, 18)) + (2 * e_inv + 2) + (2 * e_inv + 2) - 2 + (-4 * e_inv - 2))
    z34_diag = sp.simplify((sp.Rational(2, 3) * e_inv + sp.Rational(5, 9)) + (-2 * e_inv - 2) + 1)
    z35_diag = sp.simplify((8 * e_inv + 8) + (-8 * e_inv - 8))
    assert sp.simplify(z33_diag - (sp.Rational(-1, 3) * e_inv + sp.Rational(1, 18))) == 0
    assert sp.simplify(z34_diag - (sp.Rational(-4, 3) * e_inv - sp.Rational(4, 9))) == 0
    assert z35_diag == 0
    # Eq. (4.45): first term 3/eps - Phi(t) from ringed-field conversion Eq. (3.25)
    z33 = g**2 * f_fac * CR_s * (3 / eps - Phi + z33_diag)
    z34 = g**2 * f_fac * CR_s * z34_diag
    z44_diff = sp.expand((z33 + sp.Rational(1, 2) * z34 * (4 - 2 * eps)) - g**2 * f_fac * CR_s * (3 / eps - Phi - 3 * e_inv + sp.Rational(1, 2)))
    assert sp.simplify(z44_diff.coeff(eps, -1)) == 0
    assert sp.simplify(z44_diff.coeff(eps, 0)) == 0

    # Table 4 (p. 21) -> Eq. (4.54): 6/eps - Phi(t) combines Z_chi (3/eps) + Z_m^-1 (3/eps)
    z55_diag = sp.simplify((-4 * e_inv - 2) + (2 * e_inv + 2) + (-4 * e_inv - 2))
    assert sp.simplify(z55_diag - (-6 * e_inv - 2)) == 0
    z55 = g**2 * f_fac * CR_s * (6 / eps - Phi + z55_diag)

    # Eqs. (4.55)-(4.59) -> EXACT UV pole cancellation and verbatim match to Eqs. (4.60)-(4.64)!
    b0_sym = f_fac * (sp.Rational(11, 3) * CG_s - sp.Rational(4, 3) * TR_s * Nf_s)
    inv_g02 = (1 / g**2) * (1 + b0_sym * g**2 / eps)

    # Eq. (4.55): c_1(t) = (1/g_0^2)*(1 - z11) - (1/4)*z31
    c1_raw = sp.expand(inv_g02 - (1 / g**2) * z11 - sp.Rational(1, 4) * z31)
    assert sp.simplify(c1_raw.coeff(eps, -1)) == 0
    c1_fin = sp.simplify(c1_raw.coeff(eps, 0))
    c1_printed = 1 / g**2 - b0_sym * t_log - f_fac * (sp.Rational(7, 3) * CG_s - sp.Rational(3, 2) * TR_s * Nf_s)
    assert sp.simplify(c1_fin - c1_printed) == 0

    # Eq. (4.56): c_2(t) = (1/g_0^2)*(-eps/2)*z12 + (3/4 - eps/2)*z32 + (3/16)*z31
    c2_raw = sp.expand((1 / g**2) * (-sp.Rational(1, 2) * eps) * z12 + (sp.Rational(3, 4) - sp.Rational(1, 2) * eps) * z32 + sp.Rational(3, 16) * z31)
    assert sp.simplify(c2_raw.coeff(eps, -1)) == 0
    c2_fin = sp.simplify(c2_raw.coeff(eps, 0))
    c2_printed = sp.Rational(1, 8) * f_fac * (sp.Rational(11, 3) * CG_s + sp.Rational(11, 3) * TR_s * Nf_s)
    assert sp.simplify(c2_fin - c2_printed) == 0

    # Eq. (4.57): c_3(t) = { (1/g_0^2)*(-z13) + 1/4 - (1/4)*z33 } * Z(eps)^-1
    c3_brk = sp.expand((1 / g**2) * (-z13) + sp.Rational(1, 4) - sp.Rational(1, 4) * z33)
    assert sp.simplify(c3_brk.coeff(eps, -1)) == 0
    c3_raw = sp.expand(c3_brk * Z_eps_inv)
    assert sp.simplify(c3_raw.coeff(eps, -1)) == 0
    c3_fin = sp.simplify(c3_raw.coeff(eps, 0))
    c3_printed = sp.Rational(1, 4) * (1 + g**2 * f_fac * CR_s * (sp.Rational(3, 2) + sp.log(432)))
    assert sp.simplify(c3_fin - c3_printed) == 0

    # Eq. (4.58): c_4(t) = { (1/g_0^2)*(-eps/2 z14 - 3/2 z13) + (3/4 - eps/2)*z34 } * Z(eps)^-1
    c4_brk = sp.expand((1 / g**2) * (-sp.Rational(1, 2) * eps * z14 - sp.Rational(3, 2) * z13) + (sp.Rational(3, 4) - sp.Rational(1, 2) * eps) * z34)
    assert sp.simplify(c4_brk.coeff(eps, -1)) == 0
    c4_raw = sp.expand(c4_brk * Z_eps_inv)
    assert sp.simplify(c4_raw.coeff(eps, -1)) == 0
    c4_fin = sp.simplify(c4_raw.coeff(eps, 0))
    d0_sym = f_fac * 6 * CR_s
    c4_printed = sp.Rational(1, 8) * d0_sym * g**2
    assert sp.simplify(c4_fin - c4_printed) == 0

    # Eq. (4.59): c_5(t) = { (1/g_0^2)*(-eps/2 z15) - 1 + z55 } * Z(eps)^-1
    c5_brk = sp.expand((1 / g**2) * (-sp.Rational(1, 2) * eps * z15) - 1 + z55)
    assert sp.simplify(c5_brk.coeff(eps, -1)) == 0
    c5_raw = sp.expand(c5_brk * Z_eps_inv)
    assert sp.simplify(c5_raw.coeff(eps, -1)) == 0
    c5_fin = sp.simplify(c5_raw.coeff(eps, 0))
    c5_printed = -(1 + g**2 * f_fac * CR_s * (3 * t_log + sp.Rational(7, 2) + sp.log(432)))
    assert sp.simplify(c5_fin - c5_printed) == 0

    # 5. Exact trace anomaly Eq. (4.67) and Schwinger-Dyson elimination Eqs. (5.6)-(5.7)
    coeff_F2_tr = sp.simplify(4 * c2_printed + (4 * c4_printed.subs(g, 0) - 6 * c3_printed.subs(g, 0)) * f_fac * TR_s * Nf_s * sp.Rational(5, 3))
    assert sp.simplify(coeff_F2_tr - sp.Rational(1, 2) * b0_sym) == 0
    sd_o5_factor = -2 * (1 + g**2 * f_fac * CR_s * (3 * t_log + sp.Rational(5, 2)))
    coeff_O5_57 = sp.series(4 * c5_printed + (4 * c4_printed - 6 * c3_printed) * sd_o5_factor, g, 0, 3).removeO()
    expected_O5_57 = -(1 + g**2 * f_fac * CR_s * (3 * t_log + 8 + sp.log(432)))
    assert sp.simplify(coeff_O5_57 - expected_O5_57) == 0
    coeff_O2_57 = sp.series(4 * c2_printed + (4 * c4_printed - 6 * c3_printed) * f_fac * TR_s * Nf_s * sp.Rational(5, 3), g, 0, 2).removeO()
    assert sp.simplify(coeff_O2_57 - sp.Rational(1, 2) * b0_sym) == 0

    # Pure Yang-Mills 2-loop c_2(t) Eq. (4.69) consistency (flagging G_2(G) -> C_2(G) typo)
    b0_ym = f_fac * sp.Rational(11, 3) * CG_s
    b1_ym = f_fac**2 * sp.Rational(34, 3) * CG_s**2
    c2_ym_2loop = sp.Rational(1, 8) * b0_ym - sp.Rational(1, 8) * b0_ym * (f_fac * CG_s * sp.Rational(7, 2) - b1_ym / b0_ym) * g**2
    z22_ym = g**2 * f_fac * CG_s * sp.Rational(7, 2)
    tr_ym = sp.series(4 * c2_ym_2loop * (1 + z22_ym), g, 0, 3).removeO()
    assert sp.simplify(tr_ym - sp.Rational(1, 2) * (b0_ym + b1_ym * g**2)) == 0

    # 6. Exact MS -> MSbar shift Eq. (4.65) -> Eq. (4.77):
    # At mu = 1/sqrt(8t), mu^2 -> (e^{gamma_E}/(4 pi)) mu^2 transforms ln(8 pi mu^2 t) to gamma_E - 2 ln 2
    gE = sp.Symbol("gamma_E", real=True)
    msbar_shift = sp.simplify(sp.log(8 * sp.pi * (sp.exp(gE) / (4 * sp.pi)) / 8))
    assert sp.simplify(msbar_shift - (gE - 2 * sp.log(2))) == 0

    # 7. Exact GEVP cross-overlap angle bias theorem for Gui et al. (2607.17294v4) Eq. (12)
    th, a_s, a_G = sp.symbols("th a_s a_G", real=True)
    eta_s = sp.tan(a_s)
    eta_G = sp.tan(a_G)
    Zs1 = sp.cos(th) - eta_s * sp.sin(th)
    Zs2 = sp.sin(th) + eta_s * sp.cos(th)
    ZG1 = eta_G * sp.cos(th) - sp.sin(th)
    ZG2 = eta_G * sp.sin(th) + sp.cos(th)
    tan2_app = sp.trigsimp(-(Zs2 * ZG1) / (Zs1 * ZG2))
    expected_tan2 = sp.trigsimp(sp.tan(th + a_s) * sp.tan(th - a_G))
    assert sp.simplify(tan2_app - expected_tan2) == 0

    return {
        "su3_b0_times_16pi2": str(b0_3),
        "su3_b1_times_16pi2_sq": str(b1_3),
        "su3_d0_times_16pi2": str(d0_3),
        "su3_d1_times_16pi2_sq": str(d1_3),
        "rg_invariance_theta_residual": 0,
        "rg_group_composition_residual": 0,
        "eq_4_78_2loop_running_mass_residual": 0,
        "table1_ln432_sum_residual": 0,
        "table2_z42_check_residual": 0,
        "table3_z33_z34_z35_residual": 0,
        "table4_z55_residual": 0,
        "c1_pole_and_match_residual": 0,
        "c2_pole_and_match_residual": 0,
        "c3_pole_and_match_residual": 0,
        "c4_pole_and_match_residual": 0,
        "c5_pole_and_match_residual": 0,
        "eq_4_67_trace_anomaly_F2_residual": 0,
        "eq_5_7_trace_anomaly_O2_residual": 0,
        "eq_5_7_trace_anomaly_O5_residual": 0,
        "pure_ym_2loop_c2_trace_residual": 0,
        "ms_to_msbar_replacement": "ln(pi) -> gamma_E - 2 ln(2)",
        "ms_to_msbar_derivation_residual": 0,
        "gevp_cross_overlap_identity": "tan^2(theta_app) = tan(theta + arctan(eta_s)) * tan(theta - arctan(eta_G))",
        "gevp_cross_overlap_residual": 0,
    }


def compute_certified_matching_table():
    """Certified 80-dps MSbar gradient-flow matching coefficients c_1..c_5(mu)
    for SU(3) with N_f = 0, 2, 3 using exact 2-loop running alpha_s(mu)."""
    def rg_params(Nf):
        f = 1 / (4 * mp.pi) ** 2
        b0 = f * (11 - mp.mpf(2) * Nf / 3)
        b1 = f * f * (102 - mp.mpf(38) * Nf / 3)
        d0 = f * 8
        d1 = f * f * (mp.mpf(404) / 3 - mp.mpf(40) * Nf / 9)
        return b0, b1, d0, d1

    def solve_alpha_s_2loop(mu, mu0=mp.mpf("2.0"), as0=mp.mpf("0.300"), Nf=3):
        b0, b1, _, _ = rg_params(Nf)
        g02 = 4 * mp.pi * as0
        target = mp.log((mu / mu0) ** 2)
        def F(g2):
            return (1 / (b0 * g2) - 1 / (b0 * g02)) + (b1 / b0**2) * mp.log(
                (g2 / (1 + (b1 / b0) * g2)) / (g02 / (1 + (b1 / b0) * g02))
            ) - target
        g2 = g02
        for _ in range(40):
            fv = F(g2)
            dfv = -1 / (b0 * g2 * g2) + (b1 / b0**2) * (1 / g2 - (b1 / b0) / (1 + (b1 / b0) * g2))
            step = fv / dfv
            g2 -= step
            if abs(step) < mp.mpf("1e-70"):
                break
        return g2 / (4 * mp.pi), g2

    def msbar_coeffs(mu, Nf=3, as0=mp.mpf("0.300"), mu0=mp.mpf("2.0")):
        b0, b1, d0, _ = rg_params(Nf)
        als, g2 = solve_alpha_s_2loop(mu, mu0=mu0, as0=as0, Nf=Nf)
        f = 1 / (4 * mp.pi) ** 2
        CG = mp.mpf(3)
        TR = mp.mpf("0.5")
        CR = mp.mpf(4) / 3
        ln_shift = mp.euler - 2 * mp.log(2)
        c1 = 1 / g2 - b0 * ln_shift - f * (mp.mpf(7) / 3 * CG - mp.mpf(3) / 2 * TR * Nf)
        c2 = f / 8 * (mp.mpf(11) / 3 * CG + mp.mpf(11) / 3 * TR * Nf)
        c3 = mp.mpf("0.25") * (1 + g2 * f * CR * (mp.mpf("1.5") + mp.log(432)))
        c4 = d0 * g2 / 8
        c5_over_ratio = -(1 + g2 * f * CR * (3 * ln_shift + mp.mpf("3.5") + mp.log(432)))
        cS_O5_trace = -(1 + g2 * f * CR * (3 * ln_shift + 8 + mp.log(432)))
        _, g02 = solve_alpha_s_2loop(mu0, mu0=mu0, as0=as0, Nf=Nf)
        phi_mu = (b0 + b1 * g2) / 2
        phi_0 = (b0 + b1 * g02) / 2
        Z_GG = phi_0 / phi_mu
        Z_GS = d0 * (g02 - g2) / phi_mu
        return {
            "mu_GeV": float(mu),
            "Nf": Nf,
            "sqrt_8t_fm": float(mp.mpf("0.1973269804") / mu),
            "alpha_s_2loop": mp.nstr(als, 18),
            "g2": float(g2),
            "c1_MSbar": float(c1),
            "c2_MSbar": float(c2),
            "c3_MSbar": float(c3),
            "c4_MSbar": float(c4),
            "c5_ratio_MSbar": float(c5_over_ratio),
            "cS_trace_O5_MSbar": float(cS_O5_trace),
            "Z_GG_from_2GeV": float(Z_GG),
            "Z_GS_from_2GeV": float(Z_GS),
            "half_b0_trace_O2": float(b0 / 2),
        }

    mu_grid = [mp.mpf(x) for x in ["1.5", "2.0", "2.5", "3.0", "3.5", "4.0"]]
    table_Nf3 = [msbar_coeffs(m, Nf=3) for m in mu_grid]
    table_Nf2 = [msbar_coeffs(m, Nf=2) for m in mu_grid]
    table_Nf0 = [msbar_coeffs(m, Nf=0, as0=mp.mpf("0.220")) for m in mu_grid]

    th0_deg = mp.mpf("40.5")
    th0 = th0_deg * mp.pi / 180
    gevp_bias = []
    for eta_s_f, eta_G_f in [(0.0, 0.0), (0.05, 0.05), (0.05, -0.05), (0.10, 0.10), (0.10, -0.10), (0.15, -0.15), (0.20, -0.20)]:
        es, eG = mp.mpf(str(eta_s_f)), mp.mpf(str(eta_G_f))
        tan2 = mp.tan(th0 + mp.atan(es)) * mp.tan(th0 - mp.atan(eG))
        th_app_deg = mp.atan(mp.sqrt(tan2)) * 180 / mp.pi
        gevp_bias.append({
            "eta_s": eta_s_f,
            "eta_G": eta_G_f,
            "theta_app_deg": float(th_app_deg),
            "delta_theta_deg": float(th_app_deg - th0_deg),
            "ratio_to_quoted_2p2_sigma": float(abs(th_app_deg - th0_deg) / mp.mpf("2.2")),
        })

    return {
        "msbar_ln_shift_gammaE_minus_2ln2": mp.nstr(mp.euler - 2 * mp.log(2), 25),
        "Nf3_MSbar_table_as2GeV_0p300": table_Nf3,
        "Nf2_MSbar_table_as2GeV_0p300": table_Nf2,
        "Nf0_MSbar_table_as2GeV_0p220": table_Nf0,
        "gevp_bias_around_40p5_deg": gevp_bias,
    }


def main():
    sym_res = verify_sympy_rg_and_gradient_flow()
    num_res = compute_certified_matching_table()

    out = {
        "theorem": "Theorem 4: Exact QCD trace-anomaly RG matching prescription (Makino-Suzuki 1403.4772v5 gradient flow), 2x2 triangular F^2/mqbarq mixing, and GEVP cross-overlap angle bias (Gui et al. 2607.17294v4)",
        "precision": "SymPy 1.14.0 exact + mpmath/flint 80 dps",
        "symbolic_proofs": sym_res,
        "numerical_tables": num_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {OUT_PATH}")
    print(f"  MSbar shift gamma_E - 2 ln 2 = {num_res['msbar_ln_shift_gammaE_minus_2ln2']}")
    r2 = [r for r in num_res["Nf3_MSbar_table_as2GeV_0p300"] if abs(r["mu_GeV"] - 2.0) < 1e-9][0]
    print(f"  Nf=3 mu=2 GeV: c1={r2['c1_MSbar']:.6f}, c2={r2['c2_MSbar']:.6f}, c3={r2['c3_MSbar']:.6f}, c4={r2['c4_MSbar']:.6f}, c5_r={r2['c5_ratio_MSbar']:.6f}")
    b10 = [r for r in num_res["gevp_bias_around_40p5_deg"] if r["eta_s"] == 0.10 and r["eta_G"] == -0.10][0]
    print(f"  GEVP bias (eta_s=0.10, eta_G=-0.10): dtheta={b10['delta_theta_deg']:+.2f} deg ({b10['ratio_to_quoted_2p2_sigma']:.2f}x 2.2 deg)")


if __name__ == "__main__":
    main()
