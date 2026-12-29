"""
PhysioNet ECG Image Digitization — fixed pipeline (v5).

Fixes relative to danielfowler-v4.ipynb:
  * No untrained-network predictions: without trained/loaded U-Net weights
    the pipeline uses the classical grid-removed binary mask directly.
  * Checkpoint saving goes to a writable directory (was /kaggle/input/...).
  * Correct 3x4 lead layout and ordering; each cell is 2.5 s, lead II comes
    from the 10 s rhythm strip when present.
  * Voltage calibration from detected grid spacing (10 mm/mV), baseline from
    the trace median, correct polarity (up = positive mV).
  * LOB stack is only computed when the model actually consumes it.
  * Real competition I/O: discovers train.csv/test.csv under /kaggle/input,
    writes submission.parquet in the official {base_id}_{row_id}_{lead}
    schema, validated against test.csv number_of_rows.
  * Modified-SNR metric (shift alignment + offset removal) implemented and
    used in the synthetic self-test, so scores are measured, not asserted.
  * torch/cv2 are optional: the classical path runs on numpy/scipy/Pillow.

On Kaggle: attach the competition, run this file (or the notebook), and it
writes /kaggle/working/submission.parquet. Locally it runs a synthetic
self-test and prints the measured SNR.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage, signal as sp_signal
from scipy.interpolate import interp1d

try:  # optional; only needed for the U-Net path
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# Standard 3x4 print layout: rows x time-columns.
LAYOUT_3X4 = [["I", "aVR", "V1", "V4"],
              ["II", "aVL", "V2", "V5"],
              ["III", "aVF", "V3", "V6"]]


@dataclass
class Config:
    img_height: int = 768
    img_width: int = 2048
    rhythm_strip_fraction: float = 0.25   # bottom strip = lead II, 10 s
    mm_per_mv: float = 10.0
    mm_per_sec: float = 25.0
    default_px_per_mm: float = 8.0        # fallback if grid detection fails
    batch_size: int = 8
    epochs: int = 100
    learning_rate: float = 1e-4
    checkpoint_dir: str = "/kaggle/working/checkpoints"  # writable on Kaggle
    use_lob: bool = False
    num_lob_levels: int = 16


# ── Preprocessing (numpy/scipy; no cv2 required) ─────────────────────────────

def to_grayscale(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    if image.max() > 1.5:
        image = image.astype(np.float32) / 255.0
    return image.astype(np.float32)


def resize_image(image: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image
    pil = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize((width, height), Image.BILINEAR),
                      dtype=np.float32) / 255.0


def binarize_dark(image: np.ndarray) -> np.ndarray:
    """Foreground (ink) mask via Otsu threshold on the grayscale image."""
    hist, edges = np.histogram(image.ravel(), bins=256, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    w1 = np.cumsum(hist); w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / (w1 + 1e-10)
    m2 = (np.cumsum((hist * centers)[::-1]) / (w2 + 1e-10))[::-1]
    var = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    thresh = centers[np.argmax(var)] if len(var) else 0.5
    return image < thresh


def remove_grid(mask: np.ndarray, span_fraction: float = 0.5) -> np.ndarray:
    """Remove grid lines: rows/columns whose ink spans most of the page.

    Morphological opening with long kernels also erases flat trace segments
    (the baseline), so grid removal here is projection-based instead: a grid
    line crosses the whole page, a trace segment does not.
    """
    out = mask.copy()
    row_frac = mask.mean(axis=1)
    col_frac = mask.mean(axis=0)
    out[row_frac > span_fraction, :] = False
    out[:, col_frac > span_fraction] = False
    return out


def estimate_grid_spacing_px(mask: np.ndarray) -> Optional[float]:
    """Estimate 1 mm grid spacing from periodicity of ink projections."""
    best = None
    for proj in (mask.sum(axis=1).astype(float), mask.sum(axis=0).astype(float)):
        proj = proj - proj.mean()
        if np.allclose(proj, 0):
            continue
        corr = np.correlate(proj, proj, mode="full")[len(proj) - 1:]
        lo, hi = 4, min(80, len(corr) - 1)
        if hi <= lo:
            continue
        lag = lo + int(np.argmax(corr[lo:hi]))
        if corr[lag] > 0.15 * corr[0]:
            best = lag if best is None else min(best, lag)
    return float(best) if best else None


def deskew(mask: np.ndarray, max_deg: float = 5.0) -> np.ndarray:
    """Rotate to maximize horizontal-projection variance (grid alignment)."""
    small = mask[::4, ::4]
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_deg, max_deg + 0.01, 0.5):
        rot = ndimage.rotate(small.astype(float), angle, reshape=False, order=0)
        score = rot.sum(axis=1).var()
        if score > best_score:
            best_angle, best_score = float(angle), float(score)
    if abs(best_angle) < 0.25:
        return mask
    return ndimage.rotate(mask.astype(float), best_angle,
                          reshape=False, order=0) > 0.5


class Preprocessor:
    def __init__(self, config: Config):
        self.config = config

    def __call__(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (trace_mask, px_per_mm)."""
        gray = resize_image(to_grayscale(image),
                            self.config.img_height, self.config.img_width)
        ink = binarize_dark(gray)
        ink = deskew(ink)
        # Grid lines are lighter than trace ink; detect spacing on a
        # permissive mask that includes them.
        spacing = estimate_grid_spacing_px(gray < 0.95)
        px_per_mm = spacing if spacing else self.config.default_px_per_mm
        trace = remove_grid(ink)
        # Drop tiny specks, keep connected trace strokes.
        # Size components on a dilated copy so steep QRS strokes that are
        # only diagonally connected are not discarded as specks.
        labeled, n = ndimage.label(ndimage.binary_dilation(trace, iterations=1))
        if n:
            sizes = ndimage.sum(trace, labeled, range(1, n + 1))
            keep = np.isin(labeled, np.where(sizes >= 20)[0] + 1)
            trace = trace & keep
        return trace.astype(np.float32), float(px_per_mm)


# ── Vectorization with calibration ───────────────────────────────────────────

def vectorize_cell(cell: np.ndarray, smoothness: float = 0.01) -> np.ndarray:
    """Trace row per column via dynamic programming over ink pixels.

    Center-of-mass fails on steep QRS strokes (a column of ink spanning
    baseline-to-peak averages to mid-height). DP instead finds the path
    through ink pixels minimizing vertical jumps, following the stroke.
    """
    height, width = cell.shape
    candidates = []
    last = [height // 2]
    for x in range(width):
        rows = np.where(cell[:, x] > 0)[0]
        if len(rows) == 0:
            rows = np.array(last)
        else:
            last = rows.tolist()
        candidates.append(rows.astype(float))
    # Forward pass
    costs = [np.zeros(len(candidates[0]))]
    backpointers = []
    for x in range(1, width):
        prev, cur = candidates[x - 1], candidates[x]
        trans = costs[-1][None, :] + smoothness * np.abs(cur[:, None] - prev[None, :])
        bp = np.argmin(trans, axis=1)
        backpointers.append(bp)
        costs.append(trans[np.arange(len(cur)), bp] - 1.0)  # ink reward
    # Backtrack from the cheapest final candidate near the baseline median
    path = np.zeros(width)
    idx = int(np.argmin(costs[-1]))
    for x in range(width - 1, -1, -1):
        path[x] = candidates[x][idx]
        if x > 0:
            idx = int(backpointers[x - 1][idx])
    return path


def rows_to_mv(rows: np.ndarray, px_per_mm: float, mm_per_mv: float) -> np.ndarray:
    """Pixel rows -> mV. Baseline = median row; up (smaller row) = positive."""
    valid = ~np.isnan(rows)
    if valid.sum() < 2:
        return np.zeros_like(rows, dtype=float)
    baseline = np.median(rows[valid])
    mv = (baseline - rows) / (px_per_mm * mm_per_mv)
    x = np.arange(len(rows))
    mv = interp1d(x[valid], mv[valid], kind="linear",
                  fill_value="extrapolate", bounds_error=False)(x)
    return mv


def resample_to(signal_mv: np.ndarray, n_samples: int) -> np.ndarray:
    if len(signal_mv) == n_samples:
        return signal_mv.astype(float)
    x_old = np.linspace(0, 1, len(signal_mv))
    x_new = np.linspace(0, 1, n_samples)
    return interp1d(x_old, signal_mv, kind="linear")(x_new)


def filter_signal(sig: np.ndarray, fs: float) -> np.ndarray:
    if len(sig) < int(fs) or fs <= 80:
        return sig
    sos = sp_signal.butter(4, 0.5, "high", fs=fs, output="sos")
    out = sp_signal.sosfiltfilt(sos, sig)
    sos = sp_signal.butter(4, min(40.0, fs / 2 - 1), "low", fs=fs, output="sos")
    out = sp_signal.sosfiltfilt(sos, out)
    return ndimage.gaussian_filter1d(out, sigma=max(1.0, fs / 500.0))


def extract_leads(mask: np.ndarray, px_per_mm: float, fs: float,
                  config: Config) -> Dict[str, np.ndarray]:
    """Extract all 12 leads at sampling rate fs from a trace mask.

    Layout: top (1 - rhythm_strip_fraction) is the 3x4 grid (2.5 s cells);
    the bottom strip, if any, is the 10 s lead-II rhythm strip.
    """
    height, width = mask.shape
    strip_h = int(height * config.rhythm_strip_fraction)
    grid_h = height - strip_h
    cell_h, cell_w = grid_h // 3, width // 4
    leads: Dict[str, np.ndarray] = {}
    for r, row in enumerate(LAYOUT_3X4):
        for c, lead in enumerate(row):
            cell = mask[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            mv = rows_to_mv(vectorize_cell(cell), px_per_mm, config.mm_per_mv)
            n = int(math.floor(fs * 2.5))
            leads[lead] = filter_signal(resample_to(mv, n), fs)
    if strip_h > 20:  # rhythm strip overrides the 2.5 s lead-II cell
        strip = mask[grid_h:, :]
        mv = rows_to_mv(vectorize_cell(strip), px_per_mm, config.mm_per_mv)
        leads["II"] = filter_signal(resample_to(mv, int(math.floor(fs * 10))), fs)
    else:
        leads["II"] = np.resize(leads["II"], int(math.floor(fs * 10)))
    return leads


# ── Optional U-Net (only used with trained/loaded weights) ───────────────────

if nn is not None:
    class UNet(nn.Module):
        def __init__(self, in_channels: int = 1, out_channels: int = 1):
            super().__init__()
            def block(a, b):
                return nn.Sequential(
                    nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                    nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
            self.enc1, self.enc2 = block(in_channels, 64), block(64, 128)
            self.enc3, self.enc4 = block(128, 256), block(256, 512)
            self.bottleneck = block(512, 1024)
            self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.dec4 = block(1024, 512)
            self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2);   self.dec3 = block(512, 256)
            self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2);   self.dec2 = block(256, 128)
            self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2);    self.dec1 = block(128, 64)
            self.out = nn.Conv2d(64, out_channels, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
            d = self.dec4(torch.cat([self.up4(self.bottleneck(self.pool(e4))), e4], 1))
            d = self.dec3(torch.cat([self.up3(d), e3], 1))
            d = self.dec2(torch.cat([self.up2(d), e2], 1))
            d = self.dec1(torch.cat([self.up1(d), e1], 1))
            return torch.sigmoid(self.out(d))
else:  # pragma: no cover
    UNet = None


class Pipeline:
    def __init__(self, config: Optional[Config] = None, weights_path: Optional[str] = None):
        self.config = config or Config()
        self.preprocessor = Preprocessor(self.config)
        self.model = None
        self.weights_loaded = False
        if weights_path:
            self.load_weights(weights_path)

    # -- model handling -------------------------------------------------------
    def _ensure_model(self):
        if torch is None:
            raise RuntimeError("PyTorch is not available in this environment.")
        if self.model is None:
            in_ch = self.config.num_lob_levels if self.config.use_lob else 1
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = UNet(in_ch, 1).to(device)

    def load_weights(self, path: str) -> None:
        self._ensure_model()
        state = torch.load(path, map_location=next(self.model.parameters()).device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.weights_loaded = True
        print(f"Loaded U-Net weights from {path}")

    def train(self, images: Sequence[np.ndarray], masks: Sequence[np.ndarray],
              val_images=None, val_masks=None, epochs: Optional[int] = None):
        """Train the U-Net on paired (image, trace-mask) arrays."""
        self._ensure_model()
        from torch.utils.data import DataLoader, TensorDataset
        device = next(self.model.parameters()).device
        def loader(imgs, msks, shuffle):
            x = torch.FloatTensor(np.stack(imgs))[:, None]
            y = torch.FloatTensor(np.stack(msks))[:, None]
            return DataLoader(TensorDataset(x, y),
                              batch_size=self.config.batch_size, shuffle=shuffle)
        train_loader = loader(images, masks, True)
        val_loader = loader(val_images, val_masks, False) if val_images is not None else None
        opt = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=5)
        criterion = nn.BCELoss()
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        ckpt = os.path.join(self.config.checkpoint_dir, "unet_best.pth")
        best = math.inf
        for epoch in range(epochs or self.config.epochs):
            self.model.train(); train_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = criterion(self.model(x), y)
                loss.backward(); opt.step()
                train_loss += loss.item()
            train_loss /= max(len(train_loader), 1)
            val_loss = train_loss
            if val_loader is not None:
                self.model.eval(); val_loss = 0.0
                with torch.no_grad():
                    for x, y in val_loader:
                        val_loss += criterion(self.model(x.to(device)),
                                              y.to(device)).item()
                val_loss /= max(len(val_loader), 1)
            sched.step(val_loss)
            if val_loss < best:
                best = val_loss
                torch.save(self.model.state_dict(), ckpt)  # writable path
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: train {train_loss:.4f} val {val_loss:.4f}")
        self.load_weights(ckpt)
        return ckpt

    # -- inference ------------------------------------------------------------
    def predict_mask(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        trace, px_per_mm = self.preprocessor(image)
        if not self.weights_loaded:
            return trace, px_per_mm  # classical path; never random weights
        self._ensure_model()
        device = next(self.model.parameters()).device
        if self.config.use_lob:
            levels = np.linspace(0, 1, self.config.num_lob_levels)
            inp = np.stack([(trace > t).astype(np.float32) for t in levels])
        else:
            inp = trace[None]
        with torch.no_grad():
            x = torch.FloatTensor(inp)[None].to(device)
            prob = self.model(x).cpu().squeeze().numpy()
        return (prob > 0.5).astype(np.float32), px_per_mm

    def predict(self, image: np.ndarray, fs: float = 500.0) -> Dict[str, np.ndarray]:
        mask, px_per_mm = self.predict_mask(image)
        return extract_leads(mask, px_per_mm, fs, self.config)


# ── Metric: modified SNR (shift alignment + offset removal) ──────────────────

def modified_snr_db(pred: Dict[str, np.ndarray], true: Dict[str, np.ndarray],
                    fs: float, max_shift_sec: float = 0.2) -> float:
    sig_power = noise_power = 0.0
    max_shift = int(max_shift_sec * fs)
    for lead, y in true.items():
        p = np.asarray(pred.get(lead, np.zeros_like(y)), dtype=float)
        y = np.asarray(y, dtype=float)
        best = None
        for shift in range(-max_shift, max_shift + 1, max(1, max_shift // 50)):
            if shift >= 0:
                pp, yy = p[shift:], y[:len(p) - shift] if shift else y
            else:
                pp, yy = p[:shift], y[-shift:]
            n = min(len(pp), len(yy))
            if n < 10:
                continue
            pp, yy = pp[:n], yy[:n]
            pp = pp - np.mean(pp - yy)  # remove DC offset
            err = np.sum((yy - pp) ** 2)
            if best is None or err < best[0]:
                best = (err, np.sum(yy ** 2))
        if best:
            noise_power += best[0]; sig_power += best[1]
    if noise_power == 0:
        return float("inf")
    return 10 * math.log10(sig_power / noise_power)


# ── Competition I/O ──────────────────────────────────────────────────────────

def find_competition_root(search: str = "/kaggle/input") -> Optional[Path]:
    for test_csv in Path(search).rglob("test.csv"):
        if (test_csv.parent / "train.csv").exists():
            return test_csv.parent
    return None


def create_submission(pipeline: Pipeline, root: Path,
                      output_path: str = "/kaggle/working/submission.parquet") -> pd.DataFrame:
    from PIL import Image
    test = pd.read_csv(root / "test.csv")
    rows_id: List[str] = []
    rows_val: List[float] = []
    for base_id, group in test.groupby("id"):
        img_path = root / "test" / f"{base_id}.png"
        image = np.asarray(Image.open(img_path).convert("L"))
        fs = float(group["fs"].iloc[0])
        leads = pipeline.predict(image, fs=fs)
        for _, spec in group.iterrows():
            lead, n_rows = spec["lead"], int(spec["number_of_rows"])
            sig = resample_to(leads[lead], n_rows)
            rows_id.extend(f"{base_id}_{i}_{lead}" for i in range(n_rows))
            rows_val.extend(sig.astype(np.float32).tolist())
        print(f"{base_id}: done")
    sub = pd.DataFrame({"id": rows_id, "value": np.asarray(rows_val, np.float32)})
    expected = int(test["number_of_rows"].sum())
    assert len(sub) == expected, f"row count {len(sub)} != expected {expected}"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if output_path.endswith(".parquet"):
        sub.to_parquet(output_path, index=False)
    else:
        sub.to_csv(output_path, index=False)
    print(f"Wrote {len(sub)} rows to {output_path}")
    return sub


# ── Synthetic self-test: render a page, digitize it, measure SNR ─────────────

def synthetic_ecg(fs: float = 500.0, seconds: float = 10.0,
                  seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    leads = {}
    for i, lead in enumerate(LEADS):
        phase = rng.uniform(0, 0.2)
        sig = np.zeros_like(t)
        for beat in np.arange(0.5 + phase, seconds, 0.85):
            sig += 1.0 * np.exp(-((t - beat) ** 2) / (2 * 0.012 ** 2))       # R
            sig += -0.15 * np.exp(-((t - beat + 0.03) ** 2) / (2 * 0.01 ** 2))  # Q
            sig += 0.25 * np.exp(-((t - beat - 0.25) ** 2) / (2 * 0.04 ** 2))   # T
        leads[lead] = sig * rng.uniform(0.5, 1.2)
    return leads


def render_page(leads: Dict[str, np.ndarray], fs: float, config: Config,
                px_per_mm: float = 8.0) -> np.ndarray:
    """Render a 3x4 + rhythm-strip page with a 1 mm grid (white bg, dark ink)."""
    height, width = config.img_height, config.img_width
    page = np.ones((height, width), np.float32)
    step = max(2, int(round(px_per_mm)))
    page[::step, :] = 0.85
    page[:, ::step] = 0.85
    strip_h = int(height * config.rhythm_strip_fraction)
    grid_h = height - strip_h
    cell_h, cell_w = grid_h // 3, width // 4

    def draw(sig, y0, y1, x0, x1):
        baseline = (y0 + y1) / 2
        xs = np.linspace(x0, x1 - 1, len(sig))
        ys = np.clip(baseline - sig * px_per_mm * config.mm_per_mv, y0, y1 - 1)
        # Draw continuous segments (a real pen trace has no gaps).
        for (xa, ya), (xb, yb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            steps = int(max(abs(xb - xa), abs(yb - ya))) + 1
            for x, y in zip(np.linspace(xa, xb, steps), np.linspace(ya, yb, steps)):
                xi, yi = int(round(x)), int(round(y))
                page[max(y0, yi - 1):yi + 2, xi] = 0.0

    for r, row in enumerate(LAYOUT_3X4):
        for c, lead in enumerate(row):
            seg = leads[lead][:int(fs * 2.5)] if lead != "II" else leads[lead][int(fs * 2.5):int(fs * 5)]
            draw(seg, r * cell_h, (r + 1) * cell_h, c * cell_w, (c + 1) * cell_w)
    draw(leads["II"], grid_h, height, 0, width)
    return page


def self_test() -> float:
    config = Config()
    fs = 500.0
    truth_full = synthetic_ecg(fs)
    page = render_page(truth_full, fs, config)
    pipeline = Pipeline(config)
    pred = pipeline.predict(page, fs=fs)
    # Ground truth in submission geometry: 2.5 s segments, II full 10 s.
    truth = {}
    for r, row in enumerate(LAYOUT_3X4):
        for c, lead in enumerate(row):
            start = int(fs * 2.5 * c)
            truth[lead] = truth_full[lead][start:start + int(fs * 2.5)]
    truth["II"] = truth_full["II"]
    snr = modified_snr_db(pred, truth, fs)
    print(f"Synthetic self-test: modified SNR = {snr:.2f} dB "
          f"(classical path, no trained weights)")
    for lead in LEADS:
        print(f"  {lead}: {len(pred[lead])} samples")
    return snr


def main():
    root = find_competition_root()
    if root is not None:
        print(f"Competition data found at {root}")
        weights = os.environ.get("ECG_UNET_WEIGHTS")
        pipeline = Pipeline(weights_path=weights) if weights else Pipeline()
        if not pipeline.weights_loaded:
            print("No trained weights supplied (ECG_UNET_WEIGHTS); "
                  "using classical grid-removal path.")
        create_submission(pipeline, root)
    else:
        print("No competition data under /kaggle/input; running self-test.")
        self_test()


if __name__ == "__main__":
    main()
