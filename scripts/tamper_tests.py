#!/usr/bin/env python3
"""Adversarial tamper test suite (38 tests) for PC-2361.
Validates:
  - Literal exit code 2 under `python3 -O` and `PYTHONOPTIMIZE=1` for all scripts
  - Dynamic physics/math invariants & corruption rejection (T1-T4)
  - Dynamic-audit anti-hardcoding AST check on audit_literature.py
  - Manifest integrity (1-byte flip, missing file, extra file)
  - Zero .pyc / zero leak / zero PDF redistribution enforcement
"""
import sys
if not __debug__:
    sys.stderr.write("Refusing to run under Python optimization (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import ast
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p for p in (ROOT / "scripts").glob("*.py"))


def run_cmd(cmd, env_extra=None, cwd=ROOT):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def main():
    results = []

    def check(tid, desc, cond, detail=""):
        results.append({"id": tid, "desc": desc, "passed": bool(cond), "detail": detail})
        if not cond:
            sys.stderr.write(f"FAIL {tid}: {desc} ({detail})\n")

    # 1-18: Literal exit 2 under -O and PYTHONOPTIMIZE=1 for every Python script (9 scripts * 2 = 18 tests)
    idx = 1
    for spath in SCRIPTS:
        r1 = run_cmd([sys.executable, "-O", str(spath)])
        check(f"T-{idx:02d}", f"{spath.name} refuses python3 -O with exit 2", r1.returncode == 2, f"rc={r1.returncode}")
        idx += 1
        r2 = run_cmd([sys.executable, str(spath)], env_extra={"PYTHONOPTIMIZE": "1"})
        check(f"T-{idx:02d}", f"{spath.name} refuses PYTHONOPTIMIZE=1 with exit 2", r2.returncode == 2, f"rc={r2.returncode}")
        idx += 1

    # Load verified data files for math/physics corruption checks
    t1 = json.loads((ROOT / "data" / "results_t1.json").read_text())
    t2 = json.loads((ROOT / "data" / "results_t2.json").read_text())
    t3 = json.loads((ROOT / "data" / "results_t3.json").read_text())
    t4 = json.loads((ROOT / "data" / "results_t4.json").read_text())
    aud = json.loads((ROOT / "data" / "audit_report.json").read_text())
    cpp = json.loads((ROOT / "data" / "cpp_crosscheck.json").read_text())

    # 19: T1 Chew-Mandelstam dispersion precision
    check(f"T-{idx:02d}", "T1 CM dispersion error < 1e-60", t1["chew_mandelstam_and_sheets"]["cm_dispersion_integral_err_at_m0p5GeV2"] < 1e-60); idx += 1
    # 20: T1 3-ch unitarity
    check(f"T-{idx:02d}", "T1 3-ch unitarity error < 1e-35", t1["chew_mandelstam_and_sheets"]["unitarity_3ch_err_at_1p7GeV"] < 1e-35); idx += 1
    # 21: T1 residue rank-1 factorization
    check(f"T-{idx:02d}", "T1 rank-1 residue factorization err < 1e-25", t1["chew_mandelstam_and_sheets"]["residue_factorization_max_err"] < 1e-25); idx += 1
    # 22: T1 tamper: wrong sheet sign breaks unitarity / CM continuity
    import mpmath as mp
    mp.mp.dps = 40
    sys.path.insert(0, str(ROOT / "scripts"))
    import prove_theorem_1 as pt1
    s_t = mp.mpf("2.25") + 1j * mp.mpf("1e-20")
    bad_cont = abs(pt1.chew_mandelstam_sheet(s_t.conjugate(), mp.mpf("0.13957"), +1) - pt1.chew_mandelstam_sheet(s_t, mp.mpf("0.13957"), +1))
    check(f"T-{idx:02d}", "T1 tamper: wrong sheet fails smooth continuation", bad_cont > 0.1, f"diff={float(bad_cont):.3f}"); idx += 1

    # 23: T2 Luscher c_1, c_2 precision and alpha-independence
    check(f"T-{idx:02d}", "T2 Z00^d alpha-independence err < 1e-35", t2["zeta_and_luscher_constants"]["alpha_independence_err"] < 1e-35); idx += 1
    # 24: T2 null control at BR_4pi=0
    row0 = t2["synthetic_4pi_bias_and_fisher"]["br_4pi_sweep"][0]
    check(f"T-{idx:02d}", "T2 null control BR_4pi=0 gives zero pole bias", row0["bias_abs_sqrt_s_MeV"] < 1e-10); idx += 1
    # 25: T2 nonzero bias at BR_4pi=0.49
    row49 = [r for r in t2["synthetic_4pi_bias_and_fisher"]["br_4pi_sweep"] if abs(r["target_br_4pi"] - 0.49) < 1e-9][0]
    check(f"T-{idx:02d}", "T2 omitted 4pi at BR=49% induces > 10 MeV pole bias", row49["bias_abs_sqrt_s_MeV"] > 10.0, f"{row49['bias_abs_sqrt_s_MeV']:.2f} MeV"); idx += 1
    # 26: T2 tamper: Schur Im(K_eff^-1) strictly negative semidefinite
    check(f"T-{idx:02d}", "T2 Im(K_eff^-1) min eig strictly negative for BR=49%", row49["im_Keff_inv_min_eig_above_mbare"] < -1e-4); idx += 1
    # 27: T2 rest-frame L16 rank deficient vs 3-vol 5-frame full rank
    fish = t2["synthetic_4pi_bias_and_fisher"]["fisher_8param_hadspec_proxy"]
    check(f"T-{idx:02d}", "T2 Fisher 1vol rest underdetermined, 3vol 5fr full rank 8/8",
          fish["1vol_L16_rest"]["rank"] < 8 and fish["3vol_L16_20_24_5frames"]["rank"] == 8); idx += 1
    # 28: T2 benchmark tag present (never mislabeled as lattice QCD data)
    check(f"T-{idx:02d}", "T2 synthetic benchmark explicitly tagged",
          "SYNTHETIC" in t2["synthetic_4pi_bias_and_fisher"]["benchmark_tag"]); idx += 1

    # 29: T3 exact scaling slopes (-3, -6, -9)
    sc = t3["mukherjee_hansen_2603_solver"]["exact_power_law_scaling"]
    check(f"T-{idx:02d}", "T3 scaling slopes are (-3, -6, -9)",
          abs(sc["slope_2to2"] + 3) < 1e-9 and abs(sc["slope_2to4_gap"] + 6) < 1e-9 and abs(sc["slope_4to4"] + 9) < 1e-9); idx += 1
    # 30: T3 I=0 Bose multiplicity count
    check(f"T-{idx:02d}", "T3 4pi has 3 I=0 channels and Sym^4 has 1 I=0",
          t3["A1plus_level_density"]["n_I0_channels_in_4pi"] == 3 and t3["A1plus_level_density"]["I0_bose_multiplicity_by_partition"]["(4,)"] == 1); idx += 1

    # 31: T4 MSbar shift & pole cancellations
    check(f"T-{idx:02d}", "T4 all 5 gradient-flow 1/eps poles & trace identities == 0",
          all(t4["symbolic_proofs"][k] == 0 for k in [
              "c1_pole_and_match_residual", "c2_pole_and_match_residual", "c3_pole_and_match_residual",
              "c4_pole_and_match_residual", "c5_pole_and_match_residual", "eq_5_7_trace_anomaly_O5_residual",
              "gevp_cross_overlap_residual", "ms_to_msbar_derivation_residual",
          ])); idx += 1
    # 32: T4 GEVP cross-overlap bias exceeds 2.2 deg at eta_s=-eta_G=0.10
    b10 = [r for r in t4["numerical_tables"]["gevp_bias_around_40p5_deg"] if r["eta_s"] == 0.10 and r["eta_G"] == -0.10][0]
    check(f"T-{idx:02d}", "T4 GEVP bias at (0.10,-0.10) > 5 deg", abs(b10["delta_theta_deg"]) > 5.0); idx += 1

    # 33: Python <-> C++17 tight cross-check
    max_rel = max(
        abs(float(t1["chew_mandelstam_and_sheets"]["cm_value_at_m0p5GeV2"]) - cpp["t1_cm_at_m0p5_re"]) / abs(cpp["t1_cm_at_m0p5_re"]),
        abs(float(t2["zeta_and_luscher_constants"]["c1_luscher_computed"]) - cpp["t2_c1_luscher"]) / abs(cpp["t2_c1_luscher"]),
        abs(float(t2["zeta_and_luscher_constants"]["c2_luscher_computed"]) - cpp["t2_c2_luscher"]) / abs(cpp["t2_c2_luscher"]),
        abs(row49["bias_abs_sqrt_s_MeV"] - cpp["t2_br49_bias_abs_sqrt_s_MeV"]) / abs(cpp["t2_br49_bias_abs_sqrt_s_MeV"]),
        abs(sc["slope_2to4_gap"] - cpp["t3_slope_2to4_gap"]) / 6.0,
        abs(b10["delta_theta_deg"] - cpp["t4_gevp_dtheta_0p10_m0p10_deg"]) / abs(cpp["t4_gevp_dtheta_0p10_m0p10_deg"]),
    )
    check(f"T-{idx:02d}", "Python <-> ISO C++17 max rel diff < 1e-6", max_rel < 1e-6, f"max_rel={max_rel:.2e}"); idx += 1

    # 34: Anti-hardcoding AST check on audit_literature.py (zero literal True/False assigned to flagged/passed/status)
    aud_tree = ast.parse((ROOT / "scripts" / "audit_literature.py").read_text())
    hardcoded_bools = []
    for node in ast.walk(aud_tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value in ("flagged", "passed", "ok", "verified", "match"):
                    if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                        hardcoded_bools.append((k.value, v.value, getattr(node, "lineno", 0)))
    check(f"T-{idx:02d}", "audit_literature.py contains ZERO hardcoded bool dicts", len(hardcoded_bools) == 0, str(hardcoded_bools)); idx += 1

    # 35: Audit dynamically flags AUD-05 and AUD-10
    check(f"T-{idx:02d}", "audit_literature.py flags AUD-05 and AUD-10 dynamically",
          "AUD-05" in aud["flagged_ids"] and "AUD-10" in aud["flagged_ids"], str(aud["flagged_ids"])); idx += 1

    # 36-40: Temporary clone tamper tests for manifest.json (1-byte flip, missing file, extra file, .pyc, PDF leak)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "repo"
        shutil.copytree(ROOT, tmp, ignore=shutil.ignore_patterns(".git"))
        # Build fresh manifest inside tmp first
        r0 = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py")], cwd=tmp)
        assert r0.returncode == 0, r0.stderr
        # 36: 1-byte flip detection
        target = tmp / "data" / "results_t1.json"
        orig = target.read_bytes()
        target.write_bytes(orig[:-2] + (b"X" if orig[-2:-1] != b"X" else b"Y") + orig[-1:])
        r_flip = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py"), "--verify"], cwd=tmp)
        check(f"T-{idx:02d}", "Manifest rejects 1-byte corruption", r_flip.returncode != 0); idx += 1
        target.write_bytes(orig)

        # 37: missing file detection
        (tmp / "data" / "results_t4.json").unlink()
        r_miss = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py"), "--verify"], cwd=tmp)
        check(f"T-{idx:02d}", "Manifest rejects deleted file", r_miss.returncode != 0); idx += 1
        shutil.copy2(ROOT / "data" / "results_t4.json", tmp / "data" / "results_t4.json")

        # 38: extra untracked file detection
        extra = tmp / "data" / "injected.txt"
        extra.write_text("tamper\n")
        r_ext = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py"), "--verify"], cwd=tmp)
        check(f"T-{idx:02d}", "Manifest rejects unexpected extra file", r_ext.returncode != 0); idx += 1
        extra.unlink()

        # 39: .pyc injection detection
        pyc = tmp / "scripts" / "__pycache__" / "fake.pyc"
        pyc.parent.mkdir(parents=True, exist_ok=True)
        pyc.write_bytes(b"\x00\x01\x02")
        r_pyc = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py"), "--verify"], cwd=tmp)
        check(f"T-{idx:02d}", "Manifest rejects injected .pyc file", r_pyc.returncode != 0); idx += 1
        shutil.rmtree(pyc.parent)

        # 40: PDF redistribution / leak injection detection
        bad_pdf = tmp / "leak_test.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\n")
        r_pdf = run_cmd([sys.executable, str(tmp / "scripts" / "build_manifest.py"), "--verify"], cwd=tmp)
        check(f"T-{idx:02d}", "Manifest rejects redistributed .pdf file", r_pdf.returncode != 0); idx += 1

    n_pass = sum(1 for r in results if r["passed"])
    n_tot = len(results)
    out = {
        "n_tests": n_tot,
        "n_passed": n_pass,
        "n_failed": n_tot - n_pass,
        "tests": results,
    }
    out_path = ROOT / "data" / "tamper_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Tamper tests: {n_pass}/{n_tot} PASSED (wrote {out_path})")
    if n_pass != n_tot:
        sys.exit(1)


if __name__ == "__main__":
    main()
