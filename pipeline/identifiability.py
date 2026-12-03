# -*- coding: utf-8 -*-

import numpy as np


def _finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def _p2p(a):
    v = _finite(a)
    return float(v.max() - v.min()) if v.size else float("nan")


def _median_sampling_nm(wl):
    wl = _finite(wl)
    if wl.size < 2:
        return float("nan")
    return float(np.nanmedian(np.diff(np.sort(wl))))


def _noise_est_module():
    try:
        from . import noise_est
    except ImportError:
        import noise_est
    return noise_est


def _ramp_gain_module():
    try:
        from . import ramp_gain
    except ImportError:
        import ramp_gain
    return ramp_gain


def _crlb_module():
    try:
        from . import crlb_theory
    except ImportError:
        import crlb_theory
    return crlb_theory


def estimate_snr_details(cm, cube=None, cube_axis_order="rows_cols_bands"):
    """Estimate SNR under explicitly separated definitions.

    ``systematic_snr`` is the conservative pixel/scene-level SNR used by the
    legacy detectability heuristic. ``column_mean_independent_snr`` is the
    ideal independent-noise SNR after averaging rows and is the appropriate
    input to the CRLB floor under that idealized model. They are not
    interchangeable and should not be reported as one unnamed SNR.
    """

    systematic_snr = float("nan")
    systematic_method = "unavailable"
    cm_independent_snr = float("nan")

    if cube is not None:
        try:
            noise_est = _noise_est_module()
            cube_brc = noise_est.as_bands_rows_cols(cube, axis_order=cube_axis_order)
            snr, method = noise_est.snr_combined(cm=cm, cube=cube_brc)
            if np.isfinite(snr) and snr > 0:
                systematic_snr = float(snr)
                systematic_method = method
            if cube_axis_order == "rows_cols_bands":
                cm_independent_snr = noise_est.snr_row_averaged_column_mean(cube)
        except Exception:
            pass

    if not np.isfinite(systematic_snr) and cm is not None:
        cm_arr = np.asarray(cm, float)
        if cm_arr.ndim == 2 and min(cm_arr.shape) >= 5:
            mean_spec = np.nanmedian(cm_arr, axis=0)
            signal = max(float(np.nanmedian(np.abs(mean_spec))), 1e-9)
            dev = cm_arr - mean_spec[None, :]
            noise = max(float(np.nanmedian(np.abs(dev)) / 0.6745), 1e-6)
            systematic_snr = signal / noise
            systematic_method = "col_mad"

    return {
        "systematic_snr": float(systematic_snr),
        "systematic_method": systematic_method,
        "column_mean_independent_snr": float(cm_independent_snr),
    }


def estimate_snr(cm, cube=None, window=5, cube_axis_order="rows_cols_bands"):
    """Backward-compatible scalar SNR estimate.

    This returns the conservative systematic/pixel-level SNR, not the ideal
    row-averaged column-mean SNR used for CRLB calculations. New code should
    use :func:`estimate_snr_details` and choose the definition explicitly.
    """

    return estimate_snr_details(cm, cube=cube, cube_axis_order=cube_axis_order)["systematic_snr"]


_O2A_LINE_FWHM_NM = 2.3548 * 1.8


def sampling_floor_nm(sampling_nm):
    """Legacy heuristic hard floor caused by coarse spectral sampling."""

    if not np.isfinite(sampling_nm) or sampling_nm <= 0:
        return float("nan")
    return float(sampling_nm / 3.5) if sampling_nm >= 2.0 else 0.0


def systematic_noise_floor_nm(sampling_nm, snr, fwhm_nm=None):
    """Legacy empirical systematic-noise floor, proportional to 1/sqrt(SNR).

    This is not a Cramer-Rao lower bound. It is a conservative heuristic meant
    to absorb scene/systematic effects. Keep it distinct from
    :func:`crlb_p2p_floor_nm`, which scales as 1/SNR under independent noise.
    """

    if not np.isfinite(sampling_nm) or sampling_nm <= 0:
        return float("nan")
    snr_eff = np.clip(snr if np.isfinite(snr) else 100.0, 30.0, 1000.0)
    if fwhm_nm is not None and np.isfinite(fwhm_nm) and fwhm_nm > 0:
        eff_fwhm = float(np.sqrt(_O2A_LINE_FWHM_NM ** 2 + fwhm_nm ** 2))
        ratio = sampling_nm / max(eff_fwhm, 0.1)
        c = 1.2 + 2.8 * min(ratio, 1.0)
        return float(c * eff_fwhm / np.sqrt(snr_eff))
    return float(15.0 / np.sqrt(snr_eff))


def systematic_floor_nm(sampling_nm, snr, fwhm_nm=None):
    """Legacy conservative floor: max(systematic noise, sampling heuristic)."""

    return float(np.nanmax([
        systematic_noise_floor_nm(sampling_nm, snr, fwhm_nm=fwhm_nm),
        sampling_floor_nm(sampling_nm),
    ]))


def expected_min_p2p_nm(sampling_nm, snr, fwhm_nm=None):
    """Backward-compatible alias for the legacy systematic floor."""

    return systematic_floor_nm(sampling_nm, snr, fwhm_nm=fwhm_nm)


def crlb_p2p_floor_nm(sampling_nm, snr, fwhm_nm, p2p_factor=3.5):
    """Ideal independent-noise CRLB floor, proportional to 1/SNR.

    ``p2p_factor=3.5`` is the midpoint of the 3.3--3.8 conversion interval
    used by the existing CRLB tables. This is a precision bound for the narrow
    single-line model, not a guarantee under scene or instrument confounds.
    """

    if not all(np.isfinite(v) and v > 0 for v in (sampling_nm, snr, fwhm_nm)):
        return float("nan")
    crlb_theory = _crlb_module()
    info = crlb_theory.phase_averaged_fisher_info(fwhm_nm, sampling_nm)
    return float(p2p_factor * info["sigma_crlb_times_snr"] / snr)


def audit_identifiability(cm, wl, fwhm, estimated_dlam=None, baseline_dlam=None,
                          max_physical_p2p_nm=8.0, truth_dlam=None, cube=None,
                          cube_axis_order="rows_cols_bands"):

    wl = np.asarray(wl, float)
    fwhm = np.asarray(fwhm, float)
    if wl.ndim != 1 or wl.size < 2:
        raise ValueError("wl must be a 1-D array with at least two bands")
    if fwhm.shape != wl.shape:
        raise ValueError("fwhm must have the same shape as wl")
    cm = np.asarray(cm, float)
    if cm.ndim != 2 or cm.shape[1] != wl.size:
        raise ValueError("cm must have shape (n_across_track, len(wl))")

    sampling_nm = _median_sampling_nm(wl)
    snr_details = estimate_snr_details(cm, cube=cube, cube_axis_order=cube_axis_order)
    snr = snr_details["systematic_snr"]
    snr_cm_independent = snr_details["column_mean_independent_snr"]
    sensor_fwhm_nm = float(np.nanmedian(fwhm)) if fwhm.size else None

    systematic_floor = systematic_floor_nm(sampling_nm, snr, fwhm_nm=sensor_fwhm_nm)
    crlb_snr = snr_cm_independent if np.isfinite(snr_cm_independent) else snr
    crlb_floor = crlb_p2p_floor_nm(sampling_nm, crlb_snr, sensor_fwhm_nm or 10.0)
    dlam_p2p = _p2p(estimated_dlam) if estimated_dlam is not None else float("nan")
    baseline_p2p = _p2p(baseline_dlam) if baseline_dlam is not None else float("nan")

    ramp_gain_info = {}
    ramp_class = "unknown"
    ramp_bound = systematic_floor
    try:
        ramp_gain = _ramp_gain_module()
        rg = ramp_gain.decompose_ramp_gain(cm, wl, fwhm)
        gs = ramp_gain.gain_striping_score(rg)
        rs = ramp_gain.ramp_score(rg)
        ramp_class, _, _ = ramp_gain.classify_confound(rg)
        ramp_bound = ramp_gain.ramp_identifiability_bound(rg, sensor_fwhm_nm or 10.0, snr)
        ramp_gain_info = {
            "ramp_gain_class": ramp_class,
            "gain_striping_score": float(gs),
            "ramp_score": float(rs),
            "sv_ratio_2": float(rg["sv_ratio_2"]),
            "rank1_fraction": float(rg["rank1_fraction"]),
            "ramp_identifiability_bound_nm": float(ramp_bound),
        }
    except Exception:
        pass

    effective_floor = max(systematic_floor, ramp_bound) if np.isfinite(ramp_bound) else systematic_floor

    o2a_sigma_nm = 1.8
    o2a_fwhm_nm = 2.3548 * o2a_sigma_nm
    o2a_samples_per_line_fwhm = o2a_fwhm_nm / sampling_nm if sampling_nm > 0 else float("nan")
    near_o2 = np.abs(wl - 760.0) <= max(15.0, 2.0 * sampling_nm)
    sensor_fwhm_near_o2 = float(np.nanmedian(fwhm[near_o2])) if np.any(near_o2) else float(np.nanmedian(fwhm))
    o2a_sensor_fwhm_over_line = sensor_fwhm_near_o2 / o2a_fwhm_nm if np.isfinite(sensor_fwhm_near_o2) else float("nan")

    reasons = []
    warnings = []
    if np.isfinite(snr) and snr < 50.0:
        reasons.append("low_systematic_snr")
    if np.isfinite(o2a_samples_per_line_fwhm) and o2a_samples_per_line_fwhm < 0.75:
        warnings.append("o2a_line_under_sampled")
    if np.isfinite(o2a_sensor_fwhm_over_line) and o2a_sensor_fwhm_over_line > 1.5:
        warnings.append("o2a_line_smeared_by_srf")

    status = "not_evaluated"
    if np.isfinite(dlam_p2p) and np.isfinite(effective_floor):
        if dlam_p2p < 0.95 * effective_floor:
            if ramp_class == "ramp_dominant":
                status = "unidentifiable_ramp"
                reasons.append("spectral_ramp_dominant_unidentifiable")
            else:
                status = "unidentifiable_snr"
                reasons.append("estimated_amplitude_below_systematic_detectability_floor")
        elif np.isfinite(max_physical_p2p_nm) and dlam_p2p > max_physical_p2p_nm:
            status = "artifact_dominated"
            reasons.append("estimated_amplitude_above_physical_prior")
            if ramp_class == "ramp_dominant":
                reasons.append("artifact_likely_spectral_ramp")
        elif warnings:
            status = "borderline"
        else:
            status = "recoverable"
    elif reasons:
        status = "unidentifiable_snr" if ramp_class != "ramp_dominant" else "unidentifiable_ramp"

    if np.isfinite(baseline_p2p) and np.isfinite(dlam_p2p) and baseline_p2p > max(dlam_p2p, 1e-9) * 2.0:
        warnings.append("baseline_relative_shift_much_larger_than_blspic")

    truth_metrics = {}
    if truth_dlam is not None and estimated_dlam is not None:
        t = np.asarray(truth_dlam, float); e = np.asarray(estimated_dlam, float)
        L = min(len(t), len(e)); t, e = t[:L], e[:L]
        tc, ec = t - t.mean(), e - e.mean()
        truth_p2p = float(t.max() - t.min())
        if truth_p2p > 1e-9:
            truth_metrics = {
                "truth_p2p_nm": truth_p2p,
                "est_to_truth_amplitude_ratio": float((e.max() - e.min()) / truth_p2p),
                "truth_shape_R": float(np.corrcoef(tc, ec)[0, 1])
                                 if np.std(tc) > 0 and np.std(ec) > 0 else 0.0,
                "truth_rmse_nm": float(np.sqrt(np.mean((tc - ec) ** 2))),
            }
            if truth_metrics["est_to_truth_amplitude_ratio"] > 5.0:
                reasons.append("estimate_confirmed_artifact_by_truth")
                status = "artifact_dominated"

    out = {
        "identifiability_status": status,
        "identifiability_reasons": reasons,
        "identifiability_warnings": warnings,
        "identifiability_sampling_nm": sampling_nm,
        "identifiability_snr_est": float(snr) if np.isfinite(snr) else float("nan"),
        "identifiability_snr_systematic_est": float(snr) if np.isfinite(snr) else float("nan"),
        "identifiability_snr_systematic_method": snr_details["systematic_method"],
        "identifiability_snr_column_mean_independent": float(snr_cm_independent) if np.isfinite(snr_cm_independent) else float("nan"),
        "identifiability_min_detectable_p2p_nm": effective_floor,
        "identifiability_effective_floor_nm": effective_floor,
        "identifiability_systematic_floor_nm": systematic_floor,
        "identifiability_systematic_noise_floor_nm": systematic_noise_floor_nm(sampling_nm, snr, fwhm_nm=sensor_fwhm_nm),
        "identifiability_sampling_floor_nm": sampling_floor_nm(sampling_nm),
        "identifiability_crlb_floor_nm": crlb_floor,
        "identifiability_crlb_snr": float(crlb_snr) if np.isfinite(crlb_snr) else float("nan"),
        "identifiability_snr_floor_nm": systematic_floor,
        "identifiability_ramp_floor_nm": float(ramp_bound) if np.isfinite(ramp_bound) else float("nan"),
        "identifiability_estimated_p2p_nm": dlam_p2p,
        "identifiability_baseline_p2p_nm": baseline_p2p,
        "identifiability_max_physical_p2p_nm": float(max_physical_p2p_nm),
        "identifiability_o2a_samples_per_line_fwhm": float(o2a_samples_per_line_fwhm),
        "identifiability_o2a_sensor_fwhm_over_line": float(o2a_sensor_fwhm_over_line),
    }
    out.update(ramp_gain_info)
    out.update(truth_metrics)
    return out
