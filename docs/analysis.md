# Analysis Notes — PhysioNet ECG Digitization Notebook (v4)

Source: `notebook/danielfowler-v4.ipynb` as provided by Daniel (identical copies uploaded twice). One code cell, 778 lines, no markdown. Kaggle metadata: Tesla T4 accelerator, internet disabled, competition + 3 dataset + 3 model data sources attached. Saved papermill run: 2026-01-19, 19.9 s, output reports `Using device: cuda`.

## What the code does

1. **Config** — 512×2048 working image, 500 Hz, 10 s, 12 leads, 5,000 samples; grid constants 10 mm/mV and 25 mm/s (declared, never used for calibration); batch 8, 100 epochs, lr 1e-4, 100 LOB thresholds.
2. **Preprocessing** — grayscale + resize + normalize; deskew via Canny/Hough (median angle of top-10 lines, rotate if > 0.5°); grid removal via Gaussian adaptive thresholding, morphological opening with 40×1 / 1×40 kernels to detect grid lines, subtraction.
3. **LOB extraction** — 100-level binarization stack plus mean/std/median/entropy maps. Computed in `predict()` and discarded; U-Net takes 1 input channel.
4. **U-Net** — standard encoder–decoder, 64/128/256/512/1024 channels, double-conv blocks with batch norm, transposed-conv upsampling, skip connections, sigmoid output. No pretrained weights loaded; `train()` defined but never called.
5. **Vectorization** — mask split into equal 4×3 cells; per column, intensity-weighted center of mass; NaN gaps cubic-interpolated.
6. **Scaling/filtering** — pixel row mapped linearly onto ±1.5 mV across the full image height; cubic resample to 5,000 samples; Butterworth 0.5 Hz high-pass + 40 Hz low-pass; 50/60 Hz notch; Gaussian smoothing (σ=1).
7. **Submission** — two functions with two different guessed CSV schemas (long format with comma-joined signal strings; wide format lead_0…lead_11). Neither is run; the call in `main()` is commented out, and unreachable code after `return pipeline` references undefined names.
8. **Evaluation** — plain SNR function defined, never called; no ground-truth signal is ever loaded. The competition's modified SNR (alignment shift + offset removal, averaged across leads/records) is not implemented.

## Saved run

`main()` generates a synthetic image (`np.random.rand(512, 2048) * 0.2 + 0.8` — uniform noise, no ECG trace), runs the untrained pipeline, and prints "Extracted 12 leads / Signal length: 5000 samples (10.0 seconds) / Expected SNR: > 25 dB." This verifies tensor shapes end to end and nothing about digitization quality.

## Bugs and gaps, in fix-first order

1. **No training, no weights, no data loading.** The competition/dataset sources attached in Kaggle metadata are never read. Until the U-Net is trained on paired image/mask data (or pretrained weights loaded), output is a random-weight network's response.
2. **Checkpoint path is read-only and someone else's:** `torch.save(..., '/kaggle/input/hengck23-submit-physionet/.../stage0-last.checkpoint.pth')` — `/kaggle/input` is read-only, so the first improved epoch would crash training. Should be `/kaggle/working/...`.
3. **Lead timing is wrong:** in a 3×4 layout each lead cell holds 2.5 s (lead II rhythm strip holds 10 s); the code stretches every cell to 5,000 samples = 10 s, a 4× time dilation, and ignores the rhythm strip and lead ordering (I/II/III, aVR/aVL/aVF, V1–V3, V4–V6 by column).
4. **Voltage calibration is assumed, not measured, and sign-inverted:** full image height is mapped to ±1.5 mV although each lead occupies one third of the height and the trace baseline is unknown; pixel rows increase downward, so upward deflections map to negative millivolts. The declared 10 mm/mV grid constant is never applied; no grid-spacing detection converts pixels to mm.
5. **LOB features are dead code** — either feed the stack (or its entropy map) to the network as input channels, as the cited workflow intends, or drop the computation (100×512×2048 float32 ≈ 419 MB per image).
6. **Submission schema is guessed.** Verify against the competition's sample submission before writing either variant; signal-as-comma-string in a CSV cell is unlikely to match a long-format id/value schema.
7. **Smaller items:** `train_test_split`, `transforms`, and `align_signals` unused; deskew angle from Hough theta is approximate for near-vertical lines; adaptive-threshold grid removal can erase faint trace segments; center-of-mass vectorization fails where traces cross grid remnants or neighboring leads; filters applied after resampling at assumed 500 Hz regardless of source rate.

## What would make it competitive

Train the U-Net on the competition training images with rendered trace masks; calibrate pixels→mm from detected grid spacing and locate each lead's baseline; respect the 3×4 + rhythm-strip layout and per-lead durations; implement the official modified-SNR metric on a held-out split and report it; then generate the submission in the verified schema. Published pipelines for this challenge family report roughly 12–20 dB, so a >25 dB claim needs measured evidence, not a target statement.

Full write-up: `../research-paper.md` / `../research-paper.docx` (APA 7th edition).
