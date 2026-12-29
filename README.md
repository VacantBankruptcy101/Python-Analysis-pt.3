# Python Analysis Pt. 3 — PhysioNet ECG Digitization (Kaggle)

Portfolio showcase by **Daniel Fowler**, part three of the Python analysis series.

This repository showcases Daniel's Kaggle notebook for the PhysioNet ECG image digitization challenge ([physionet-challenge-2025-v4-1](https://www.kaggle.com/code/vacantdaniel/physionet-challenge-2025-v4-1), Kaggle user `vacantdaniel`): a single-cell, 778-line Python pipeline that aims to recover 12-lead, 10-second, 500 Hz ECG signals from a printed ECG page image, targeting a signal-to-noise ratio (SNR) above 25 dB.

## Key findings

| Aspect | Finding |
| --- | --- |
| Pipeline design | Eight stages: dimension reduction (512×2048), deskew (Hough), grid removal (morphology), level-of-binarization (LOB) features, U-Net segmentation, Otsu thresholding, column-wise center-of-mass vectorization, physiological scaling/filtering |
| Model | Classic U-Net, 64→1024 channels, batch norm, sigmoid output; Adam (lr 1e-4), BCE loss, batch 8, up to 100 epochs, ReduceLROnPlateau |
| Signal extraction | Image split into a 4×3 lead grid; each column's trace position is its intensity-weighted center of mass, cubic-interpolated across gaps |
| Post-processing | Resampled to 5,000 samples (10 s at 500 Hz); 0.5 Hz high-pass, 40 Hz low-pass, 50/60 Hz notch, Gaussian smoothing |
| What the saved run shows | One execution on a synthetic random-noise image (512×2048) produced 12 leads × 5,000 samples in ~20 s on a Tesla T4 — a shape check, not an accuracy result |
| Evidence gap | The U-Net is never trained or loaded with weights in the notebook, no competition data is read, and no SNR is ever measured; ">25 dB" is a target, not a result |
| Dead code | The 100-level LOB stack is computed on every prediction and then discarded; the model input is the single preprocessed channel |
| Blocking bugs | Best-checkpoint saving writes into `/kaggle/input/...` (read-only, another user's dataset path); submission format is guessed (two incompatible variants, neither verified); each 2.5 s lead segment is stretched to 10 s; voltage scaling assumes the full image height spans ±1.5 mV and inverts polarity |
| Calibration gap | Grid constants (10 mm/mV, 25 mm/s) are declared but never used to calibrate pixels to millivolts/seconds from the actual page |

The central finding: the notebook is a complete architectural scaffold for the challenge — every stage of a credible digitization pipeline is present and wired together — but it stops exactly where empirical work would begin. Nothing in the saved run distinguishes its output from an untrained network's response to noise, so the honest status is "prototype ready to train," not "winning solution."

## Contents

- `research-paper.md` — APA 7th edition research paper documenting the key findings
- `research-paper.docx` — the same paper as a formatted Word document
- `notebook/danielfowler-v4.ipynb` — the Kaggle notebook as provided by Daniel
- `docs/analysis.md` — analysis notes: stage-by-stage walkthrough, bugs, what to fix first
- `data/pipeline-stages.csv` — the pipeline stages, methods, and status

## Source

- Kaggle notebook: https://www.kaggle.com/code/vacantdaniel/physionet-challenge-2025-v4-1 (private at time of writing; notebook file included here)
- Competition: PhysioNet Digitization of ECG Images (Kaggle), SNR-scored 12-lead digitization
- Stack: Python, PyTorch, OpenCV, SciPy, scikit-learn, pandas

## Fixed version (v5)

`code/ecg_digitization.py` and `notebook/physionet-challenge-2025-v5-fixed.ipynb` contain the repaired pipeline: classical mask path until U-Net weights are trained/loaded (never random-weight predictions), writable checkpoint directory, correct 3×4 lead layout/order with 2.5 s cells and a 10 s lead-II rhythm strip, grid-spacing voltage calibration with correct polarity, dynamic-programming trace vectorization, the official `submission.parquet` schema (`{base_id}_{row_id}_{lead}`, validated against `test.csv`), and an implemented modified-SNR metric. On a synthetic rendered ECG page the classical path measures **14.09 dB** modified SNR (`python3 code/ecg_digitization.py`); 4 regression tests in `tests/` pass. That synthetic score is a sanity check, not a competition result — real performance still requires training/evaluating on the competition data.
