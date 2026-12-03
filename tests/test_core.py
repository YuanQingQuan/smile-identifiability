import numpy as np
import pytest

from pipeline.identifiability import (
    audit_identifiability,
    crlb_p2p_floor_nm,
    expected_min_p2p_nm,
    sampling_floor_nm,
    systematic_floor_nm,
    systematic_noise_floor_nm,
)
from pipeline.model import BLSPIC, _interp_matrix
from pipeline.noise_est import as_bands_rows_cols, snr_row_averaged_column_mean


def test_package_import_surface():
    import pipeline
    import pipeline.model

    assert pipeline.BLSPIC is pipeline.model.BLSPIC


def test_interp_matrix_is_partition_of_unity():
    p = _interp_matrix(np.linspace(400, 900, 6), np.linspace(410, 890, 37))
    assert p.shape == (37, 6)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0.0)


def test_blspic_rejects_inconsistent_geometry():
    wl = np.linspace(450, 800, 20)
    with pytest.raises(ValueError, match="fwhm"):
        BLSPIC(wl, np.full(19, 6.5), device="cpu")
    with pytest.raises(ValueError, match="good_mask"):
        BLSPIC(wl, np.full(20, 6.5), good_mask=np.zeros(20, dtype=bool), device="cpu")


def test_blspic_fit_rejects_bad_input_before_optimization():
    wl = np.linspace(450, 800, 20)
    model = BLSPIC(wl, np.full(20, 6.5), device="cpu")
    with pytest.raises(ValueError, match="colmean"):
        model.fit(np.ones((10, 19)), iters=1)
    with pytest.raises(ValueError, match="iters"):
        model.fit(np.ones((10, 20)), iters=0)


def test_floor_definitions_have_distinct_scaling():
    args = (6.5, 300.0, 6.5)
    crlb = crlb_p2p_floor_nm(*args)
    systematic = systematic_floor_nm(*args)
    assert crlb > 0
    assert systematic > crlb
    assert crlb_p2p_floor_nm(6.5, 600.0, 6.5) == pytest.approx(crlb / 2.0)
    # The legacy heuristic clips SNR to [30, 1000]; test scaling inside that range.
    assert systematic_noise_floor_nm(6.5, 800.0, 6.5) == pytest.approx(
        systematic_noise_floor_nm(6.5, 200.0, 6.5) / 2.0
    )
    assert systematic_noise_floor_nm(6.5, 1200.0, 6.5) == pytest.approx(
        systematic_noise_floor_nm(6.5, 1000.0, 6.5)
    )
    assert expected_min_p2p_nm(*args) == pytest.approx(systematic)
    assert sampling_floor_nm(6.5) == pytest.approx(6.5 / 3.5)


def test_audit_reports_separate_floor_definitions():
    rng = np.random.default_rng(0)
    wl = np.linspace(420, 1000, 90)
    fwhm = np.full_like(wl, 6.5)
    cm = 1.0 + 0.01 * rng.standard_normal((40, len(wl)))
    d = np.linspace(-0.2, 0.2, 40)
    out = audit_identifiability(cm, wl, fwhm, estimated_dlam=d)

    for key in (
        "identifiability_systematic_floor_nm",
        "identifiability_sampling_floor_nm",
        "identifiability_crlb_floor_nm",
        "identifiability_effective_floor_nm",
        "identifiability_snr_systematic_method",
    ):
        assert key in out
    assert out["identifiability_effective_floor_nm"] >= out["identifiability_systematic_floor_nm"]


def test_noise_axis_conversion_and_row_averaged_snr():
    rng = np.random.default_rng(1)
    rows, cols, bands = 64, 8, 6
    cube_rcb = 100.0 + rng.normal(scale=1.0, size=(rows, cols, bands))
    cube_brc = as_bands_rows_cols(cube_rcb, axis_order="rows_cols_bands")
    assert cube_brc.shape == (bands, rows, cols)
    assert np.array_equal(as_bands_rows_cols(cube_brc, axis_order="bands_rows_cols"), cube_brc)

    snr_cm = snr_row_averaged_column_mean(cube_rcb)
    assert snr_cm == pytest.approx(100.0 * np.sqrt(rows), rel=0.35)

    with pytest.raises(ValueError, match="axis_order"):
        as_bands_rows_cols(cube_rcb, axis_order="unknown")
