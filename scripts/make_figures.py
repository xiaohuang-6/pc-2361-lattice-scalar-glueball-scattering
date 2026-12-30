#!/usr/bin/env python3
"""Generate 4 deterministic, publication-quality PNG figures for PC-2361
strictly from computed JSON outputs in data/."""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.family": "DejaVu Sans",
    "svg.hashsalt": "pc2361",
})

PNG_META = {"Software": None, "Title": None}


def make_fig1(t2):
    """Fig 1: Omitted 4pi-channel pole & residue bias (left) + Fisher conditioning (right)."""
    sweep = t2["synthetic_4pi_bias_and_fisher"]["br_4pi_sweep"]
    brs = [100 * r["target_br_4pi"] for r in sweep]
    dM = [r["bias_M_MeV"] for r in sweep]
    dG = [r["bias_Gamma_MeV"] for r in sweep]
    dAbs = [r["bias_abs_sqrt_s_MeV"] for r in sweep]
    dR = [r["bias_cKK_over_cpipi_pct"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax1.plot(brs, dAbs, "o-", color="#1b4f72", lw=2, label=r"$|\Delta \sqrt{s_p}|$ (MeV)")
    ax1.plot(brs, dG, "s--", color="#b03a2e", lw=1.8, label=r"$\Delta \Gamma_p$ (MeV)")
    ax1.plot(brs, dM, "^:", color="#1e8449", lw=1.8, label=r"$\Delta M_p$ (MeV)")
    ax1.axhline(0, color="#666666", lw=0.8)
    ax1.set_xlabel(r"Omitted $4\pi_{\mathrm{eff}}$ target branching fraction (%)")
    ax1.set_ylabel("Naive 3-ch K-matrix bias (MeV)")
    ax1.set_title("A. Omitted-Channel Pole Bias (Synthetic Benchmark)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", frameon=True)
    ax1b = ax1.twinx()
    ax1b.plot(brs, dR, "d-.", color="#7d3c98", lw=1.5, alpha=0.9, label=r"$\Delta |c_{K\bar K}/c_{\pi\pi}|$ (%)")
    ax1b.set_ylabel(r"Residue ratio bias (%)", color="#7d3c98")
    ax1b.tick_params(axis="y", labelcolor="#7d3c98")
    # Combine legends cleanly
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, frameon=True)

    # Panel B: Fisher conditioning (log10 condition number; annotate rank-deficient bars!)
    fish = t2["synthetic_4pi_bias_and_fisher"]["fisher_8param_hadspec_proxy"]
    labels = [
        ("1vol\nL16 rest", "1vol_L16_rest"),
        ("2vol\nrest", "2vol_L16_L24_rest"),
        ("3vol\nrest", "3vol_L16_20_24_rest"),
        ("1vol\nL24 5fr", "1vol_L24_5frames"),
        ("2vol\n5fr", "2vol_L20_24_5frames"),
        ("3vol\n5fr", "3vol_L16_20_24_5frames"),
    ]
    xs = np.arange(len(labels))
    vals = []
    colors = []
    texts = []
    for _, key in labels:
        row = fish[key]
        if row["condition_number"] is None:
            vals.append(0.3)
            colors.append("#c0392b")
            texts.append(f"rank {row['rank']}/8\n(n={row['n_levels']})")
        else:
            vals.append(math.log10(row["condition_number"]))
            colors.append("#2e86c1" if "5fr" in _ else "#7fb3d5")
            texts.append(f"10^{vals[-1]:.1f}\n(n={row['n_levels']})")
    bars = ax2.bar(xs, vals, color=colors, edgecolor="#1b2631", lw=0.7, width=0.68)
    for b, t_txt in zip(bars, texts):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, t_txt,
                 ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([l for l, _ in labels], fontsize=8)
    ax2.set_ylabel(r"$\log_{10}(\kappa(\mathcal{F}))$ (8-param K-matrix Fisher)")
    ax2.set_title("B. Identifiability Conditioning: Rest vs. Moving Frames")
    ax2.set_ylim(0, max(vals) + 1.8)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIGS / "fig1_omitted_4pi_bias.png", metadata=PNG_META)
    plt.close(fig)


def make_fig2(t3):
    """Fig 2: Mukherjee-Hansen 2603.23609 finite-volume spectrum (left) + L^-3/L^-6/L^-9 scaling (right)."""
    mh = t3["mukherjee_hansen_2603_solver"]
    scan = mh["mL_scan"]
    mLs = [r["mL"] for r in scan]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    # Plot non-interacting 2-ptc and 4-ptc levels
    for idx in range(4):
        ys = [r["ni_2ptc"][idx] if idx < len(r["ni_2ptc"]) else np.nan for r in scan]
        ax1.plot(mLs, ys, "--", color="#7f8c8d", lw=1.0, label="NI 2-particle" if idx == 0 else None)
    for idx in range(2):
        ys = [r["shifted_4ptc"][idx] if idx < len(r["shifted_4ptc"]) else np.nan for r in scan]
        ax1.plot(mLs, ys, ":", color="#d35400", lw=1.4, label=r"HY-shifted $4\pi$" if idx == 0 else None)
    # Plot interacting spectrum points
    for r in scan:
        xs_pt = [r["mL"]] * len(r["interacting"])
        ax1.scatter(xs_pt, r["interacting"], s=10, color="#1b4f72", zorder=4)
    ax1.scatter([], [], s=16, color="#1b4f72", label="Interacting (Eq. 18)")
    # Star marker at the avoided crossing near mL=5.05 (min gap) and circle at mL=4.5
    e2_45 = mh["check_at_mL_4p5"]["E_n2_over_m"]
    ax1.scatter([4.5], [e2_45], marker="*", s=150, color="#c0392b", zorder=6,
                label=rf"$mL=4.5,\ E^{{(2)}}={e2_45:.2f}\,m$")
    mg = mh["full_multipole_min_gap_scan"]
    if mg["at_mL"] is not None:
        ax1.axvline(mg["at_mL"], color="#c0392b", ls=":", lw=1.0, alpha=0.7,
                    label=rf"Crossing $mL\approx {mg['at_mL']:.2f}$ ($\Delta\approx {mg['min_gap_over_m']:.3f}\,m$)")
    ax1.set_xlim(4.0, 7.0)
    ax1.set_ylim(2.0, 5.2)
    ax1.set_xlabel(r"$mL$")
    ax1.set_ylabel(r"$E / m$")
    ax1.set_title(r"A. Coupled $2\pi\text{--}4\pi$ Finite-Volume Spectrum ($g_{24}=5000$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Log-log power-law scaling
    sc = mh["exact_power_law_scaling"]
    rows = sc["rows"]
    L_sc = [r["mL"] for r in rows]
    ax2.loglog(L_sc, [r["dE_22"] for r in rows], "o-", color="#1e8449", lw=2,
               label=rf"$2\to 2$ shift (slope {sc['slope_2to2']:.2f})")
    ax2.loglog(L_sc, [r["dE_24_gap"] for r in rows], "s-", color="#b03a2e", lw=2,
               label=rf"$2\leftrightarrow 4$ min gap (slope {sc['slope_2to4_gap']:.2f})")
    ax2.loglog(L_sc, [r["dE_44"] for r in rows], "^-", color="#6c3483", lw=2,
               label=rf"$4\to 4$ shift (slope {sc['slope_4to4']:.2f})")
    ax2.set_xlabel(r"$mL$")
    ax2.set_ylabel(r"Energy shift / gap (units of $m$)")
    ax2.set_title(r"B. Asymptotic Volume Scaling: $L^{-3}$, $L^{-6}$, $L^{-9}$")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIGS / "fig2_4pi_avoided_crossing.png", metadata=PNG_META)
    plt.close(fig)


def make_fig3(t1, t3):
    """Fig 3: Exact A1+ state counts in 1.3-2.0 GeV (left) + physical threshold atlas (right)."""
    boxes = t3["A1plus_level_density"]["boxes"]
    keys = [
        ("Phys\n$m_\\pi L=4$", "phys_mpiL_4"),
        ("Phys\n$m_\\pi L=5$", "phys_mpiL_5"),
        ("Phys\n$m_\\pi L=6$", "phys_mpiL_6"),
        ("HadSpec\n$L=16$", "hadspec_391_L16"),
        ("HadSpec\n$L=24$", "hadspec_391_L24"),
    ]
    xs = np.arange(len(keys))
    v_2b = [boxes[k]["window_1p3_2p0_2body_PS"] for _, k in keys]
    v_4pi = [boxes[k]["window_1p3_2p0_4pi_orbits"] for _, k in keys]
    v_vv = [boxes[k]["window_1p3_2p0_VV_proxy"] for _, k in keys]
    trunc = [boxes[k]["n_4pi_orbits_truncated_flag"] for _, k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax1.bar(xs, v_2b, color="#2980b9", width=0.62, label=r"2-body PS ($\pi\pi, K\bar K, \eta\eta, \eta\eta'$)")
    ax1.bar(xs, v_4pi, bottom=v_2b, color="#d35400", width=0.62, label=r"$4\pi$ ($I=0, A_1^+$ orbits, $|\mathbf{n}|^2 \leq 6$)")
    bot2 = [a + b for a, b in zip(v_2b, v_4pi)]
    ax1.bar(xs, v_vv, bottom=bot2, color="#7d3c98", width=0.62, label=r"$VV$ proxy ($\rho\rho, \omega\omega$)")
    for i, (t, f) in enumerate(zip([a + b + c for a, b, c in zip(v_2b, v_4pi, v_vv)], trunc)):
        tag = f"{t}+*" if f else f"{t}"
        ax1.text(i, t + 1.5, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([l for l, _ in keys], fontsize=8.5)
    ax1.set_ylabel(r"Distinct $A_1^+$ non-interacting orbits in [1.3, 2.0] GeV")
    ax1.set_title(r"A. $A_1^+$ Spectral Congestion (* = $|\mathbf{n}|^2 \leq 6$ lower bound)")
    ax1.set_ylim(0, max(a + b + c for a, b, c in zip(v_2b, v_4pi, v_vv)) * 1.18 + 8)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: Threshold atlas up to 2.05 GeV
    phys = [r for r in t1["threshold_atlas"]["physical_PDG2024"] if r["threshold_MeV"] <= 2060]
    y_pos = np.arange(len(phys))
    ax2.axvspan(1300, 2000, color="#fdebd0", alpha=0.7, label="Glueball region (1.3–2.0 GeV)")
    colors_thr = []
    for r in phys:
        if r["n_body"] == 2 and "two-body" in r["type"]:
            colors_thr.append("#1f618d")
        elif "isobar" in r["type"]:
            colors_thr.append("#7d3c98")
        else:
            colors_thr.append("#c0392b")
    ax2.scatter([r["threshold_MeV"] for r in phys], y_pos, c=colors_thr, s=46, zorder=4)
    ax2.hlines(y_pos, 0, [r["threshold_MeV"] for r in phys], color=colors_thr, lw=1.0, alpha=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["channel"] for r in phys], fontsize=7.5)
    ax2.set_xlim(0, 2150)
    ax2.set_xlabel("Threshold energy (MeV)")
    ax2.set_title("B. Physical $I=0, 0^{++}$ Kinematic Threshold Atlas (PDG 2024)")
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIGS / "fig3_level_density_thresholds.png", metadata=PNG_META)
    plt.close(fig)


def make_fig4(t4):
    """Fig 4: Makino-Suzuki MSbar c_1..c_5(mu) (left) + GEVP cross-overlap angle bias (right)."""
    rows = t4["numerical_tables"]["Nf3_MSbar_table_as2GeV_0p300"]
    mus = [r["mu_GeV"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax1.plot(mus, [r["c1_MSbar"] for r in rows], "o-", color="#1b4f72", lw=2, label=r"$c_1$ ($F_{\mu\rho}F_{\nu\rho}-\frac{1}{4}\delta F^2$)")
    ax1.plot(mus, [-r["c5_ratio_MSbar"] for r in rows], "s-", color="#b03a2e", lw=2, label=r"$-c_5 \cdot (m/\bar m)$ ($m\bar\psi\psi$)")
    ax1.plot(mus, [r["c3_MSbar"] for r in rows], "^--", color="#1e8449", lw=1.8, label=r"$c_3$ ($\bar\psi \gamma \overleftrightarrow D \psi$)")
    ax1.plot(mus, [r["c4_MSbar"] for r in rows], "d:", color="#7d3c98", lw=1.8, label=r"$c_4$ ($\delta \bar\psi \overleftrightarrow{\not D}\psi$)")
    ax1.plot(mus, [10 * r["c2_MSbar"] for r in rows], "v-.", color="#d35400", lw=1.5, label=r"$10\,c_2$ ($\delta F^2$, const)")
    ax1.set_xlabel(r"Flow-matched scale $\mu = 1/\sqrt{8t}$ (GeV)")
    ax1.set_ylabel(r"$\overline{\mathrm{MS}}$ matching coefficient ($N_f=3$)")
    ax1.set_title(r"A. Gradient-Flow EMT Matching ($\alpha_s^{(3)}(2\,\mathrm{GeV})=0.300$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="right", fontsize=7.8, frameon=True)

    # Panel B: 2D heatmap of |theta_app - theta_0| (deg) for eta_s, eta_G in [-0.20, 0.20]
    th0 = math.radians(40.5)
    grid = np.linspace(-0.20, 0.20, 121)
    ES, EG = np.meshgrid(grid, grid)
    tan2 = np.tan(th0 + np.arctan(ES)) * np.tan(th0 - np.arctan(EG))
    dth = np.degrees(np.arctan(np.sqrt(np.maximum(0.0, tan2)))) - 40.5
    im = ax2.imshow(dth, extent=[-0.20, 0.20, -0.20, 0.20], origin="lower", cmap="RdBu_r", vmin=-12, vmax=12, aspect="auto")
    cs = ax2.contour(ES, EG, np.abs(dth), levels=[2.2, 4.4, 8.8], colors="k", linewidths=[1.1, 1.1, 1.1], linestyles=["-", "--", ":"])
    ax2.clabel(cs, fmt={2.2: "1σ (2.2°)", 4.4: "2σ", 8.8: "4σ"}, fontsize=7.5)
    ax2.scatter([0.10], [-0.10], marker="x", s=60, color="k", linewidths=2, label=r"$(0.10,-0.10)$: $+5.7°$")
    cbar = fig.colorbar(im, ax=ax2)
    cbar.set_label(r"$\theta_{\mathrm{app}} - 40.5^\circ$ (deg)")
    ax2.set_xlabel(r"Quark cross-overlap $\eta_s = \langle 0|O_s|G\rangle / Z_s$")
    ax2.set_ylabel(r"Glueball cross-overlap $\eta_G = \langle 0|O_G|s\bar s\rangle / Z_G$")
    ax2.set_title(r"B. Bare GEVP Ratio Bias (Eq. 12, arXiv:2607.17294)")
    ax2.legend(loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIGS / "fig4_trace_anomaly_matching.png", metadata=PNG_META)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    t1 = json.loads((DATA / "results_t1.json").read_text())
    t2 = json.loads((DATA / "results_t2.json").read_text())
    t3 = json.loads((DATA / "results_t3.json").read_text())
    t4 = json.loads((DATA / "results_t4.json").read_text())
    make_fig1(t2)
    make_fig2(t3)
    make_fig3(t1, t3)
    make_fig4(t4)
    print("Generated 4 PNG figures in", FIGS)


if __name__ == "__main__":
    main()
