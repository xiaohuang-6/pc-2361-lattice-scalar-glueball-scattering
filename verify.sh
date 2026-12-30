#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export SOURCE_DATE_EPOCH=0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== [1/7] Run Theorems 1-5 (certified Python) ==="
python3 scripts/prove_theorem_1.py
python3 scripts/prove_theorem_2.py
python3 scripts/prove_theorem_3.py
python3 scripts/prove_theorem_4.py
python3 scripts/audit_literature.py

echo "=== [2/7] Compile & run independent ISO C++17 cross-check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/crosscheck cpp/crosscheck.cpp -lm
./cpp/crosscheck data/cpp_crosscheck.json

echo "=== [3/7] Verify Python <-> ISO C++17 numerical agreement ==="
python3 - <<'PY'
import json, sys
if not __debug__:
    sys.exit(2)
t1 = json.load(open("data/results_t1.json"))
t2 = json.load(open("data/results_t2.json"))
t3 = json.load(open("data/results_t3.json"))
t4 = json.load(open("data/results_t4.json"))
cpp = json.load(open("data/cpp_crosscheck.json"))

pairs = [
    ("t1_cm_at_m0p5_re", float(t1["chew_mandelstam_and_sheets"]["cm_value_at_m0p5GeV2"]), cpp["t1_cm_at_m0p5_re"], 1e-12),
    ("t1_cm_at_1p5_re", float(t1["chew_mandelstam_and_sheets"]["cm_value_at_1p5GeV_plus_eps_re"]), cpp["t1_cm_at_1p5_re"], 1e-10),
    ("t1_cm_at_1p5_im", float(t1["chew_mandelstam_and_sheets"]["cm_value_at_1p5GeV_plus_eps_im"]), cpp["t1_cm_at_1p5_im"], 1e-10),
    ("t2_z00_rest_0p37", float(t2["zeta_and_luscher_constants"]["z00_rest_at_0p37"]), cpp["t2_z00_rest_0p37"], 1e-10),
    ("t2_z00_moving_0p45", float(t2["zeta_and_luscher_constants"]["z00_moving_d001_g1p25_at_0p45"]), cpp["t2_z00_moving_d001_g1p25_0p45"], 1e-10),
    ("t2_c1_luscher", float(t2["zeta_and_luscher_constants"]["c1_luscher_computed"]), cpp["t2_c1_luscher"], 1e-6),
    ("t2_c2_luscher", float(t2["zeta_and_luscher_constants"]["c2_luscher_computed"]), cpp["t2_c2_luscher"], 1e-4),
    ("t2_3ch_pole_re_MeV", t2["synthetic_4pi_bias_and_fisher"]["baseline_3ch_sqrt_s_MeV"]["re"], cpp["t2_3ch_pole_re_MeV"], 1e-7),
    ("t2_br49_bias_abs_MeV", [r for r in t2["synthetic_4pi_bias_and_fisher"]["br_4pi_sweep"] if abs(r["target_br_4pi"]-0.49)<1e-9][0]["bias_abs_sqrt_s_MeV"], cpp["t2_br49_bias_abs_sqrt_s_MeV"], 1e-7),
    ("t3_slope_2to2", t3["mukherjee_hansen_2603_solver"]["exact_power_law_scaling"]["slope_2to2"], cpp["t3_slope_2to2"], 1e-10),
    ("t3_slope_2to4_gap", t3["mukherjee_hansen_2603_solver"]["exact_power_law_scaling"]["slope_2to4_gap"], cpp["t3_slope_2to4_gap"], 1e-10),
    ("t3_slope_4to4", t3["mukherjee_hansen_2603_solver"]["exact_power_law_scaling"]["slope_4to4"], cpp["t3_slope_4to4"], 1e-10),
    ("t3_mL4p5_E_n2_over_m", t3["mukherjee_hansen_2603_solver"]["check_at_mL_4p5"]["E_n2_over_m"], cpp["t3_mL4p5_E_n2_over_m"], 1e-9),
    ("t4_alpha_s_2GeV", float([r for r in t4["numerical_tables"]["Nf3_MSbar_table_as2GeV_0p300"] if abs(r["mu_GeV"]-2.0)<1e-9][0]["alpha_s_2loop"]), cpp["t4_alpha_s_2GeV_Nf3"], 1e-12),
    ("t4_alpha_s_3GeV", float([r for r in t4["numerical_tables"]["Nf3_MSbar_table_as2GeV_0p300"] if abs(r["mu_GeV"]-3.0)<1e-9][0]["alpha_s_2loop"]), cpp["t4_alpha_s_3GeV_Nf3"], 1e-12),
    ("t4_c1_2GeV", [r for r in t4["numerical_tables"]["Nf3_MSbar_table_as2GeV_0p300"] if abs(r["mu_GeV"]-2.0)<1e-9][0]["c1_MSbar"], cpp["t4_c1_MSbar_2GeV"], 1e-12),
    ("t4_c5_3GeV", [r for r in t4["numerical_tables"]["Nf3_MSbar_table_as2GeV_0p300"] if abs(r["mu_GeV"]-3.0)<1e-9][0]["c5_ratio_MSbar"], cpp["t4_c5_ratio_MSbar_3GeV"], 1e-12),
    ("t4_gevp_dtheta", [r for r in t4["numerical_tables"]["gevp_bias_around_40p5_deg"] if r["eta_s"]==0.10 and r["eta_G"]==-0.10][0]["delta_theta_deg"], cpp["t4_gevp_dtheta_0p10_m0p10_deg"], 1e-12),
]
max_rel = 0.0
for name, pv, cv, tol in pairs:
    rel = abs(pv - cv) / max(1e-15, abs(cv))
    max_rel = max(max_rel, rel)
    status = "OK" if rel < tol else "FAIL"
    print(f"  [{status}] {name:24s} py={pv:+.12g} cpp={cv:+.12g} rel={rel:.2e}")
    if rel >= tol:
        sys.exit(1)
print(f"CPP_CROSSCHECK_PASS max_rel={max_rel:.2e}")
PY

echo "=== [4/7] Generate deterministic PNG figures ==="
python3 scripts/make_figures.py

echo "=== [5/7] Run Markdown & leak hygiene check ==="
python3 scripts/check_md_hygiene.py

echo "=== [6/7] Run 40 adversarial tamper & -O refusal tests ==="
python3 scripts/tamper_tests.py

echo "=== [7/7] Verify SHA-256 manifest.json ==="
if [ "${BUILD_MANIFEST:-0}" = "1" ]; then
  python3 scripts/build_manifest.py
else
  python3 scripts/build_manifest.py --verify
fi
echo "ALL_GATES_PASS"
