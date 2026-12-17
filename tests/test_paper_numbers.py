# -*- coding: utf-8 -*-
"""Consistency checks between the committed result artifacts and the numbers
quoted in the Optical Engineering manuscript (proof OE-260372).

These tests intentionally use only the committed CSV/NPZ artifacts; they do not
require the raw EnMAP/Hyperion/Pavia scenes.
"""

import csv
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "out")
PIPE = os.path.join(ROOT, "pipeline", "out")


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_exp(name):
    return _read(os.path.join(EXP, name))


# --- Sec. 3 / Table 1 / Table 2 -------------------------------------------

def test_crlb_table_matches_section_3():
    rows = {r["sensor"]: r for r in _read_exp("crlb_table.csv")}
    assert rows["Hyperion-like"]["delta_nm"] == "10.0"
    assert rows["Hyperion-like"]["fwhm_nm"] == "10.0"
    assert rows["Hyperion-like"]["sigma_eff_nm"] == "4.61"
    assert rows["Hyperion-like"]["d_eff"] == "0.234"
    assert rows["Hyperion-like"]["sigma_crlb_nm"] == "0.103"
    assert rows["Hyperion-like"]["phase_lo"] == "0.75"
    assert rows["Hyperion-like"]["phase_hi"] == "2.19"

    assert rows["EnMAP-like"]["delta_nm"] == "6.4"
    assert rows["EnMAP-like"]["fwhm_nm"] == "7.8"
    assert rows["EnMAP-like"]["sigma_eff_nm"] == "3.77"
    assert rows["EnMAP-like"]["d_eff"] == "0.286"
    assert rows["EnMAP-like"]["sigma_crlb_nm"] == "0.061"
    assert rows["EnMAP-like"]["phase_lo"] == "0.85"
    assert rows["EnMAP-like"]["phase_hi"] == "1.27"

    assert rows["PRISMA-like"]["delta_nm"] == "9.0"
    assert rows["PRISMA-like"]["fwhm_nm"] == "11.0"
    assert rows["PRISMA-like"]["sigma_eff_nm"] == "5.01"
    assert rows["PRISMA-like"]["d_eff"] == "0.216"
    assert rows["PRISMA-like"]["sigma_crlb_nm"] == "0.11"
    assert rows["PRISMA-like"]["phase_lo"] == "0.82"
    assert rows["PRISMA-like"]["phase_hi"] == "1.39"


def test_scene_crlb_floor_matches_section_3_4():
    rows = {r["scene"]: r for r in _read_exp("crlb_scene_floor.csv")}
    assert rows["Nevada"]["p2p_floor_lo_nm"] == "0.079"
    assert rows["Nevada"]["p2p_floor_hi_nm"] == "0.091"
    assert rows["Groningen"]["p2p_floor_lo_nm"] == "0.087"
    assert rows["Groningen"]["p2p_floor_hi_nm"] == "0.101"
    assert rows["Tyrol"]["p2p_floor_lo_nm"] == "0.218"
    assert rows["Tyrol"]["p2p_floor_hi_nm"] == "0.251"
    lo = min(float(v["p2p_floor_lo_nm"]) for v in rows.values())
    hi = max(float(v["p2p_floor_hi_nm"]) for v in rows.values())
    assert lo == pytest.approx(0.08, abs=0.005)
    assert hi == pytest.approx(0.25, abs=0.005)


def test_reference_amplitudes_match_table_2():
    rows = {r["scene"]: r for r in _read(os.path.join(PIPE, "enmap_truth_validation.csv"))
            if r["truth_type"] == "enmap_metadata_smileCorrection"}
    assert float(rows["Nevada"]["mean_p2p_nm"]) == pytest.approx(0.356, abs=5e-4)
    assert float(rows["Nevada"]["max_p2p_nm"]) == pytest.approx(0.598, abs=5e-4)
    assert float(rows["Nevada"]["o2a_full_p2p_nm"]) == pytest.approx(0.380, abs=5e-4)
    assert float(rows["Groningen"]["o2a_full_p2p_nm"]) == pytest.approx(0.357, abs=5e-4)
    assert float(rows["Tyrol"]["o2a_full_p2p_nm"]) == pytest.approx(0.355, abs=5e-4)


def test_metadata_reference_curve_has_the_quoted_p2p():
    z = np.load(os.path.join(EXP, "xtrack_curves.npz"))
    ref = z["Nevada_ref"]
    assert float(ref.max() - ref.min()) == pytest.approx(0.3802, abs=2e-4)


# --- Sec. 4 / rank criterion -------------------------------------------------

def test_rank_criterion_null_and_validation_range():
    rows = _read_exp("rank_criterion_validation.csv")
    gain = [float(r["rho"]) for r in rows if r["cls"] == "gain"]
    assert len(gain) == 54
    assert max(gain) < 7e-4
    ramp = {a: [float(r["rho"]) for r in rows
                if r["cls"] == "ramp" and abs(float(r["amp_nm"]) - a) < 1e-9]
            for a in (1.0, 2.0, 5.0)}
    assert np.mean(ramp[1.0]) == pytest.approx(0.028, abs=0.002)
    assert np.mean(ramp[2.0]) == pytest.approx(0.044, abs=0.002)
    assert np.mean(ramp[5.0]) == pytest.approx(0.090, abs=0.002)


def test_noise_null_is_far_below_the_decision_level():
    rows = {r["scene"]: r for r in _read_exp("noise_referenced_rho.csv")}
    ratio = {s: float(r["s2_null"]) / float(r["s1"]) for s, r in rows.items()}
    assert min(ratio.values()) == pytest.approx(0.0013, abs=2e-4)
    assert max(ratio.values()) == pytest.approx(0.0074, abs=2e-4)
    assert all(float(r["rho_obs"]) == pytest.approx(float(r["rho_c"]), abs=2e-3)
               for r in rows.values())


def test_threshold_transferability_range():
    rows = _read_exp("threshold_transferability.csv")
    a = [float(r["A_star_nm"]) for r in rows if r["A_star_nm"]]
    assert min(a) == pytest.approx(0.079, abs=2e-3)
    assert max(a) == pytest.approx(0.374, abs=2e-3)
    o2 = [float(r["A_star_nm"]) for r in rows
          if "O$_2$" in r["line"] and r["A_star_nm"]]
    swir = [float(r["A_star_nm"]) for r in rows
            if "H$_2$O" in r["line"] and r["A_star_nm"]]
    assert min(o2) == pytest.approx(0.079, abs=2e-3)
    assert max(o2) == pytest.approx(0.182, abs=2e-3)
    assert min(swir) == pytest.approx(0.328, abs=2e-3)
    assert max(swir) == pytest.approx(0.374, abs=2e-3)


# --- Sec. 6 / tables 3-6 -----------------------------------------------------

def test_enmap_strip_and_full_scene_numbers():
    xt = {r["scene"]: r for r in _read_exp("xtrack_curves.csv")}
    assert float(xt["Nevada"]["est_p2p_nm"]) == pytest.approx(21.9, abs=0.05)
    assert float(xt["Groningen"]["est_p2p_nm"]) == pytest.approx(3.0, abs=0.05)
    assert float(xt["Tyrol"]["est_p2p_nm"]) == pytest.approx(4.5, abs=0.05)
    assert float(xt["Nevada"]["shape_R_raw"]) == pytest.approx(0.45, abs=0.01)
    assert float(xt["Groningen"]["shape_R_raw"]) == pytest.approx(-0.12, abs=0.01)
    assert float(xt["Tyrol"]["shape_R_raw"]) == pytest.approx(0.91, abs=0.01)

    fs = _read_exp("fullscene_estimates.csv")
    means = {}
    for sc in ("Nevada", "Groningen", "Tyrol"):
        v = [float(r["p2p_nm"]) for r in fs if r["scene"] == sc and int(r["rows"]) == 1024]
        assert len(v) == 3
        means[sc] = float(np.mean(v))
    assert means["Nevada"] == pytest.approx(1.34, abs=0.01)
    assert means["Groningen"] == pytest.approx(0.36, abs=0.01)
    assert means["Tyrol"] == pytest.approx(2.58, abs=0.02)


def test_confound_floor_range_is_0p33_to_7p2_nm():
    rows = _read_exp("injection_reference_zero_probes.csv")
    p = {r["scene"]: float(r["probeC_p2p"]) for r in rows
         if r["kind"] == "amplitude" and float(r["param"]) == 0.0}
    assert min(p.values()) == pytest.approx(0.33, abs=0.01)
    assert max(p.values()) == pytest.approx(7.19, abs=0.02)
    # The paper's 0.33-8.0 nm is inconsistent with the parabola intercepts;
    # the 8.0 value comes from the reduced-noise Tyrol point (8.03 nm).
    assert max(p.values()) < 7.5


def test_noise_sweep_percentages():
    rows = [r for r in _read_exp("injection_reference_zero_probes.csv")
            if r["kind"] == "noise"]
    out = {}
    for sc in ("Nevada", "Groningen", "Tyrol"):
        sub = {float(r["param"]): float(r["probeC_p2p"]) for r in rows if r["scene"] == sc}
        out[sc] = abs(sub[0.03] / sub[1.0] - 1.0)
    assert out["Nevada"] == pytest.approx(0.0018, abs=5e-4)
    assert out["Groningen"] == pytest.approx(0.0016, abs=5e-4)
    assert out["Tyrol"] == pytest.approx(0.0638, abs=2e-3)


def test_blspic_zero_injected_floor():
    zs = {r["scene"]: float(r["p2p_nm"]) for r in
          _read_exp("injection_blspic_refzero_zerostate.csv")
          if float(r["noise"]) == 1.0}
    assert zs["Nevada"] == pytest.approx(1.36, abs=0.01)
    assert zs["Groningen"] == pytest.approx(0.66, abs=0.01)
    assert zs["Tyrol"] == pytest.approx(2.97, abs=0.01)


def test_ablation_table_5():
    rows = _read_exp("ablation24.csv")
    assert len(rows) == 24
    r = {(x["scene"], x["config"]): x for x in rows}
    assert float(r[("Nevada", "default_K2")]["est_p2p_nm"]) == pytest.approx(17.69, abs=0.01)
    assert float(r[("Nevada", "default_K2")]["est_to_ref"]) == pytest.approx(46.5, abs=0.1)
    assert float(r[("Nevada", "full_rank")]["est_p2p_nm"]) == pytest.approx(1.64, abs=0.01)
    assert float(r[("Tyrol", "full_rank")]["est_to_ref"]) == pytest.approx(14.4, abs=0.1)
    low = [float(x["est_to_ref"]) for x in rows if x["config"] != "full_rank"]
    full = [float(x["est_to_ref"]) for x in rows if x["config"] == "full_rank"]
    assert min(low) == pytest.approx(24.9, abs=0.2)
    assert max(low) == pytest.approx(160.6, abs=0.2)
    assert max(full) == pytest.approx(14.4, abs=0.1)


def test_fullrank_sweep_reference_is_strong_xtrack_k2():
    rows = _read_exp("fullrank_sweep.csv")
    ref = [r for r in rows if "ref" in r["config"]][0]
    assert ref["config"] == "K=2 strong x-track (ref)"
    assert float(ref["est_to_ref"]) == pytest.approx(51.9, abs=0.1)
    full = [float(r["est_to_ref"]) for r in rows if r["config"].startswith("full ")]
    assert len(full) == 6
    assert min(full) == pytest.approx(4.3, abs=0.1)
    assert max(full) == pytest.approx(4.4, abs=0.1)


def test_hyperion_table_6():
    rows = _read(os.path.join(PIPE, "hyperion_ramp_gain.csv"))
    assert len(rows) == 10
    rho = [float(r["sv2"]) for r in rows]
    sync = [float(r["phys_sync"]) for r in rows]
    dl = [float(r["dlam_p2p"]) for r in rows]
    assert min(rho) == pytest.approx(0.268, abs=0.002)
    assert max(rho) == pytest.approx(0.818, abs=0.002)
    assert min(sync) == pytest.approx(0.65, abs=0.01)
    assert max(sync) == pytest.approx(0.96, abs=0.01)
    assert min(dl) == pytest.approx(0.54, abs=0.01)
    assert max(dl) == pytest.approx(13.64, abs=0.01)


def test_terrain_subregions():
    rows = _read_exp("terrain_subregions.csv")
    for ds, n_exp, n_hi in (("Nevada", 30, 29), ("PaviaU", 18, 16)):
        sub = [r for r in rows if r["dataset"] == ds]
        rho = np.array([float(r["rho"]) for r in sub])
        het = np.array([float(r["heterogeneity"]) for r in sub])
        assert len(sub) == n_exp
        assert int((rho >= 0.02).sum()) == n_exp
        assert int((rho > 0.1).sum()) == n_hi
        assert abs(np.corrcoef(het, rho)[0, 1]) == pytest.approx(
            0.28 if ds == "Nevada" else 0.37, abs=0.02)


# --- Sec. 7 / ruler ----------------------------------------------------------

def test_ruler_immunity_range():
    rows = _read(os.path.join(ROOT, "owr", "out", "immunity.csv"))
    rmse = [float(r["ruler_rmse_nm"]) for r in rows]
    base = [float(r["baseline_rmse_nm"]) for r in rows]
    assert min(rmse) == pytest.approx(0.046, abs=0.002)
    assert max(rmse) == pytest.approx(0.172, abs=0.002)
    assert min(base) == pytest.approx(10.39, abs=0.05)
    assert max(base) == pytest.approx(10.63, abs=0.05)
