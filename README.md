# smile-identifiability

Qingquan Yuan, Fuhan Cao, Zhenyang Cao

Identifiability analysis and spectral-smile estimation for pushbroom imaging spectrometers. The repository separates three questions that are easy to conflate:

1. **Can a shift be measured under ideal independent noise?** — answered by Fisher information and the Cramer-Rao lower bound (CRLB).
2. **Is a measured signal distinguishable from scene/systematic confounds?** — answered by conservative empirical floors and ramp/gain decomposition.
3. **Can an optical wavelength ruler improve the ideal measurement floor?** — answered by the `owr` theory scripts.

## Install

```bash
python -m pip install -e .[test]
```

Python 3.10+ is required. The package imports as `pipeline`; legacy scripts that add `pipeline/` to `sys.path` are still supported during the migration.

## Fast verification

```bash
python -m pytest -q
python experiments/make_figures.py
python experiments/make_figures_extra.py
python owr/theory/design_space.py
```

The figure scripts use the committed CSV artifacts in `pipeline/out/` and `experiments/out/`; they do not require the raw hyperspectral scenes. They are smoke tests for reproducibility of the published analysis outputs, not a full raw-data reanalysis.

## Statistical definitions

The analysis deliberately reports several non-interchangeable floors:

- `identifiability_crlb_floor_nm`: ideal independent-noise CRLB precision floor. It scales approximately as `1/SNR` and uses the ideal row-averaged column-mean SNR when available.
- `identifiability_systematic_floor_nm`: legacy conservative empirical floor. It scales approximately as `1/sqrt(SNR)` and is intended to absorb scene/systematic effects, not to represent the CRLB.
- `identifiability_sampling_floor_nm`: legacy spectral-sampling lower limit (`sampling_nm / 3.5` for coarse sampling).
- `identifiability_ramp_floor_nm`: additional ramp/gain confound floor when available.
- `identifiability_effective_floor_nm`: the conservative floor currently used for status classification.

`identifiability_snr_systematic_est` is a conservative pixel/scene-level SNR estimate. `identifiability_snr_column_mean_independent` is the ideal independent-noise SNR after row averaging. Treating these as one unnamed SNR changes numerical conclusions by large factors.

## Data availability and reproduction boundary

Raw EnMAP and Pavia inputs are **not** committed because they are large and externally distributed. The `.gitignore` intentionally excludes paths such as:

- `Nevada_USA_L1B/`
- `Groningen_Netherlands_L1B/`
- `Tyrol_Austria_L1B/`
- `PaviaU.mat` and related Pavia files

The committed CSV outputs allow figure regeneration and logic validation, but they do not establish bit-for-bit reproduction from raw data. A complete raw-data reproduction additionally requires exact source versions, preprocessing choices, file placement, and checksums; those are not yet fully captured by this snapshot.

## Repository layout

- `pipeline/model.py` — PyTorch BL-SPIC forward/inverse model.
- `pipeline/crlb_theory.py` — numerical, closed-form, and phase-averaged Fisher/CRLB calculations.
- `pipeline/identifiability.py` — explicit floor definitions and audit classification.
- `pipeline/noise_est.py` — pixel/scene-level and ideal row-averaged SNR estimators.
- `pipeline/ramp_gain.py` — ramp/gain confound decomposition.
- `experiments/` — figure-generation and validation scripts plus committed outputs.
- `owr/theory/` — optical wavelength-ruler design-space calculations.

## Citation and license

[Citation](CITATION.cff) · [MIT License](LICENSE)
