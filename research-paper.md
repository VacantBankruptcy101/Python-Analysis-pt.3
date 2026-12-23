# A Complete Scaffold, an Unmeasured Claim: Key Findings From a PhysioNet ECG Digitization Pipeline

Daniel Fowler

December 22, 2026

## Abstract

Digitizing printed 12-lead electrocardiograms (ECGs) back into millivolt–time signals is the task of the PhysioNet ECG image digitization challenge on Kaggle, scored by signal-to-noise ratio (SNR) against the original waveforms. This paper documents key findings from a review of the author's version 4 Kaggle notebook for that challenge: a single-cell, 778-line Python pipeline implementing dimension reduction, Hough-transform deskewing, morphological grid removal, level-of-binarization (LOB) feature extraction, U-Net segmentation, Otsu thresholding, center-of-mass vectorization, and physiological scaling and filtering. The architecture is complete and internally coherent, and its saved run verifies end-to-end tensor shapes, producing 12 leads of 5,000 samples from a 512 × 2048 image. However, the saved run processes synthetic random noise through an untrained network: no competition data are loaded, no weights are trained or restored, and no SNR is measured, so the notebook's stated target of SNR above 25 dB is an aspiration rather than a result. Further findings include dead LOB computation, a read-only checkpoint path that would crash training, incorrect per-lead timing, assumed and sign-inverted voltage calibration, and a guessed submission schema. The notebook is best characterized as a prototype ready to train, and the paper closes with the specific steps required to convert it into a measured, competitive submission.

*Keywords:* ECG digitization, PhysioNet Challenge, U-Net, signal-to-noise ratio, Kaggle, medical image processing

## Introduction

Paper remains the dominant archival medium for electrocardiograms, yet retrospective research and machine learning require digital waveforms. The George B. Moody PhysioNet Challenge 2024 and the subsequent PhysioNet digitization challenge on Kaggle therefore ask participants to recover 12-lead, 10-second ECG signals from images of printed pages, scoring reconstructions by a modified SNR that tolerates small horizontal and vertical shifts (PhysioNet, 2024). Winning approaches in this challenge family combine image rectification, deep segmentation of the trace, and careful geometric calibration from the printed grid, with reported scores on hidden test sets typically in the range of roughly 12 to 20 dB. Against that background, a claim of SNR above 25 dB demands measured evidence.

The artifact examined here is the author's Kaggle notebook, physionet-challenge-2025-v4-1 (Kaggle user vacantdaniel), provided as a Jupyter notebook file. It consists of a single code cell of 778 lines with no markdown, attaching the competition, three datasets, and three model sources in its Kaggle metadata, and a saved execution of approximately 20 seconds on a Tesla T4 GPU. This paper asks three questions. First, what pipeline does the notebook implement, and is the design sound? Second, what does its saved run actually demonstrate? Third, what stands between this prototype and a verifiable competition score?

## Method

The notebook was read in full, cell output and metadata included, and each stage was traced from input image to submission file. Configuration constants, model architecture, training code, and post-processing were recorded exactly as written. The saved output was treated as the notebook's only empirical evidence and checked against the code path that produced it. Where the notebook makes quantitative claims, they were classified as measured, derived, or asserted. No code was executed for this review; findings rest on static analysis of the provided file and on the challenge's published evaluation design.

## Results

### Pipeline Architecture

The pipeline follows an eight-stage workflow. Images are reduced to a standard 512 × 2048 grayscale frame and normalized. Deskewing estimates page rotation from Canny edges and Hough lines, rotating when the median angle exceeds 0.5 degrees. Grid removal applies Gaussian adaptive thresholding, detects horizontal and vertical grid lines by morphological opening with 40-pixel kernels, and subtracts them. A level-of-binarization extractor builds a 100-level threshold stack with per-pixel entropy statistics. A U-Net with channel widths from 64 to 1,024, batch normalization, skip connections, and a sigmoid output segments the trace. Otsu's method binarizes the predicted mask. The mask is divided into a 4 × 3 grid of lead cells, and each column's trace position is estimated as its intensity-weighted center of mass, with cubic interpolation across empty columns. Finally, signals are resampled to 5,000 samples, band-pass filtered between 0.5 and 40 Hz, notch filtered at 50 and 60 Hz, and Gaussian smoothed. Table 1 summarizes the stages and their status.

**Table 1**

*Pipeline Stages, Methods, and Implementation Status*

| Stage | Method | Status |
|---|---|---|
| Dimension reduction | Resize to 512 × 2048, normalize | Implemented |
| Deskew | Canny edges, Hough lines | Implemented |
| Grid removal | Adaptive threshold, morphology | Implemented |
| LOB features | 100 binarization levels, entropy | Computed, unused |
| Segmentation | U-Net, 64–1,024 channels | Defined, untrained |
| Vectorization | 4 × 3 split, center of mass | Implemented, layout assumed |
| Scaling and filtering | Resample, band-pass, notch | Implemented, calibration assumed |
| Training | Adam, binary cross-entropy, 100 epochs | Defined, never called |
| Submission | Two guessed CSV schemas | Defined, never verified |
| Evaluation | Plain SNR function | Defined, never called |

*Note.* Status reflects the notebook as provided, including its saved run.

### What the Saved Run Demonstrates

The notebook's main function generates a synthetic image of uniform random noise, passes it through the pipeline, and reports 12 extracted leads of 5,000 samples, followed by the statement "Expected SNR: > 25 dB." The U-Net at that point holds randomly initialized weights: the training method is never invoked, no checkpoint is loaded, and none of the attached competition or dataset sources is read. The run therefore demonstrates that shapes propagate correctly through preprocessing, segmentation, vectorization, and resampling. It demonstrates nothing about digitization accuracy, because the input contains no ECG trace and the output is never compared with ground truth. The SNR function defined in the notebook is likewise never called, and it implements a plain power ratio rather than the challenge's shift- and offset-tolerant modified SNR.

### Defects That Block a Real Submission

Several defects would surface as soon as real data were introduced. The training loop saves its best checkpoint to a path under /kaggle/input belonging to another user's dataset; that directory is read-only on Kaggle, so the first epoch that improves validation loss would raise an error and halt training. The 100-level LOB stack, approximately 419 MB of float32 data per image, is computed on every prediction and discarded, because the network accepts a single input channel. Lead timing is incorrect for the standard 3 × 4 print layout, in which each lead cell contains 2.5 seconds of signal and a rhythm strip contains the full 10 seconds: the notebook stretches every cell to 5,000 samples, dilating time by a factor of four and ignoring lead ordering and the rhythm strip. Voltage calibration maps the full image height onto plus or minus 1.5 mV, although each lead occupies one third of the height and its baseline position is unknown; because pixel rows increase downward, the mapping also inverts waveform polarity. The declared grid constants of 10 mm per millivolt and 25 mm per second are never used to convert pixels to physical units. Finally, the submission writer exists in two incompatible guessed schemas, neither checked against the competition's required format, and unreachable code after the main function's return statement references undefined names.

## Discussion

The notebook's strength is architectural completeness. Every stage that published solutions for this challenge family employ is present, named, and wired into a single pipeline class with sensible hyperparameters: a standard U-Net, Adam optimization at a learning rate of 0.0001, binary cross-entropy loss, plateau-based learning-rate reduction, and physiologically motivated filtering. As a scaffold, it correctly identifies the problem's structure, and its preprocessing choices, particularly morphological grid removal and center-of-mass vectorization, are reasonable classical baselines.

Its weakness is that the empirical core is missing. Digitization quality in this challenge is decided by segmentation accuracy on real printed pages and by geometric calibration from the grid, neither of which a synthetic-noise shape check can measure. The gap between the stated 25 dB target and published hidden-test results in the 12 to 20 dB range underscores that the target should be read as a design goal. The defects catalogued above are individually small, but they cluster at exactly the points where a prototype becomes a submission: training, calibration, layout semantics, and output format.

Converting this scaffold into a measured entry requires five steps, in order. First, load the competition training images with rendered trace masks and train the U-Net, saving checkpoints to a writable directory. Second, either feed the LOB stack to the network as input channels, as the workflow the notebook cites intends, or remove its computation. Third, detect grid spacing to calibrate pixels to millimetres, locate each lead's baseline, and correct polarity. Fourth, respect the 3 × 4 layout with its 2.5-second cells and 10-second rhythm strip, assembling leads in the correct order and duration. Fifth, implement the official modified-SNR metric on a held-out split, report the measured score, and generate the submission in the verified schema. Only the fifth step can substantiate any SNR claim.

## Conclusion

Version 4 of this PhysioNet digitization notebook is a complete, coherent pipeline scaffold whose saved run verifies shapes but not accuracy. Its key finding is a cautionary one for competition work: an end-to-end demo on synthetic data through an untrained model can look like a finished solution while containing no evidence about the metric that matters. With training data, grid calibration, correct lead semantics, and an implemented evaluation metric, the same architecture could produce a genuine, measurable score; until then, "SNR above 25 dB" remains a target printed by the code rather than a finding supported by it.

## References

PhysioNet. (2024). *Digitization and classification of ECG images: The George B. Moody PhysioNet Challenge 2024*. https://moody-challenge.physionet.org/2024/

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In *Medical Image Computing and Computer-Assisted Intervention—MICCAI 2015* (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28
