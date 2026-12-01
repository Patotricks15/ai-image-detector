# AI-generated image detector (HoraLab v2, NumPy)

A forensic, **explainable** detector for AI-generated images, written in pure **NumPy/SciPy**.
It implements the HoraLab v2 methodology (Instituto da Hora), which looks for physical and
statistical traces that diffusion models, VAEs, cameras and JPEG leave in an image. It also
includes a reproducible experiment on real photos vs AI images from Wikimedia Commons.

Companion projects, same design: [ai-speech-detector](https://github.com/Patotricks15/ai-speech-detector) · [ai-music-detector](https://github.com/Patotricks15/ai-music-detector) · [ai-text-detector](https://github.com/Patotricks15/ai-text-detector) · [cross-modal report](https://github.com/Patotricks15/ai-detection-report) · related: [llm-contamination-audit](https://github.com/Patotricks15/llm-contamination-audit)

Each of the 14 signals is an independent, pure function. All of them run in parallel on a shared
precomputed context, and their scores are combined into a final verdict: **Real / Inconclusive / AI**.

> **TL;DR of the experiment:** the signals carry information (cross-validated AUC ≈ 0.75 for pixel
> signals). However, the methodology's fixed thresholds do not transfer to this dataset, and most of the
> separation disappears once images are resized + recompressed + stripped of metadata, as on social
> networks. Metadata (EXIF / C2PA / PNG parameters) is the strongest but most fragile signal.
> See [Results](#results) and [Limitations](#limitations).

![Per-signal scores and timing](docs/signal_scores.png)

## Signals

| Key | Signal | Measurement | Real | AI |
|---|---|---|---|---|
| `D1` | Heteroscedasticity | R² of the noise level function vs intensity (Poisson shot noise) | > 0.15 | ≈ 0 |
| `D2` | Noise autocorrelation | excess \|ACF\| at lags 1–3 over the residual filter baseline | < 0.08 | > 0.15 |
| `D3` | Spectral hierarchy ([Dieleman 2024](https://sander.ai/2024/09/02/spectral-autoregression.html)) | log-log slope ratio, mid / high radial bands | ≈ 1.0 | < 0.7 |
| `D4` | Fractal self-similarity | correlation between detrended spectral octaves | < 0.25 | > 0.40 |
| `D5` | VAE periodicity | power peaks at multiples of N/8 (8-px latent grid); disabled for JPEG | ≈ 1.0 | > 1.08 |
| `D6` | Noise distribution | per-channel noise \|skew\| + cross-channel noise-level uniformity | > 0.15 | ≈ 0 |
| `RGB` | RGB correlation | mean Pearson correlation between channels | < 0.85 | > 0.93 |
| `NOISE_RGB` | Inter-channel noise | correlation of the R, G, B noise residuals | < 0.70 | > 0.92 |
| `DCT` | 8×8 DCT energy | log10(E_high / E_low) | > −2 | < −3 |
| `BENFORD` | Benford's law | KL divergence of first digits of AC DCT coefficients | < 0.05 | > 0.10 |
| `PRNU` | PRNU-lite | CoV of per-block noise level in flat areas | > 0.30 | < 0.15 |
| `CA` | Chromatic aberration | sub-pixel radial R/B vs G edge shift at the frame corners | > 8 | < 3 |
| `EXIF` | Metadata | camera Make/Model ⇒ real; generator / C2PA / IPTC `trainedAlgorithmicMedia` ⇒ AI | | |
| `DQT` | JPEG quantization table | CoV of the luma quantization table | > 0.30 | < 0.15 |

For smartphone photos the weights are recalibrated: D1, D2 and D6 are down-weighted because
computational photography mimics AI noise, and the spectral and metadata signals are up-weighted.
Each signal returns its raw `value`, a `score ∈ [0, 1]` (1 = AI, `None` = not applicable) and diagnostic `detail`.

## Performance techniques

- **Single precomputation per image** (`Context`), shared by all signals:
  - central 1024² crop in `float32` (cropped, never resampled, so noise and periodicities survive);
  - gray image and noise residual;
  - one windowed FFT and radial profile;
  - all 8×8 DCT blocks;
  - 4 corner tiles of the original frame, used for chromatic aberration.
- **O(N) radial profile** with `np.bincount`. Radius indices are cached per shape (`lru_cache`).
- **Zero-copy block views** (`reshape`/`swapaxes`) for per-patch statistics, with no Python loops over pixels.
- **All 8×8 DCTs in one `einsum`**, using a cached DCT matrix.
- **Separable box filter and Sobel written with array slices**, about 10× faster than `scipy.ndimage` on float32.
- **Batched phase correlation** (FFT over all tiles at once) for sub-pixel CA estimation.
- **Parallelism:**
  - signals of one image run in a `ThreadPoolExecutor` (NumPy releases the GIL);
  - batches of images run in a `ProcessPoolExecutor`, with scipy.fft limited to 1 thread per worker to avoid oversubscription;
  - a failing signal degrades to "not applicable" instead of breaking the verdict.
- **Pure-NumPy logistic calibrator** (Newton/IRLS). It learns each signal's weight and direction from labelled data and can be saved to and loaded from JSON.

Measured on a 14-core machine (100 images, up to 40 MP each):

| | |
|---|---|
| sequential | ~500 ms / image |
| process batch | ~110–210 ms / image (~3–5× speedup, depending on machine load) |
| peak memory | ~100 MiB / image (the full 40 MP image as float64 RGB would be ~1 GiB) |

The bottleneck is JPEG decoding. Each signal takes 1–60 ms, so threading inside one image gains little (~1.0×).

## Quick start

```bash
git clone https://github.com/Patotricks15/ai-image-detector.git
cd ai-image-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# analyse any image (HoraLab v2 rule-based verdict)
python detector.py path/to/image.jpg
```

```python
import detector as D

res = D.analyze("photo.jpg")                       # signals run in parallel
print(res.verdict, res.score)                      # e.g. "Real" 0.34
print(D.explain(res))                              # per-signal breakdown

cal = D.Calibrator.load("calibrator.json")         # data-calibrated verdict
res = D.analyze("photo.jpg", calibrator=cal)

results = D.analyze_batch(list_of_paths)           # multi-process batch
```

## Reproducing the experiment

```bash
python download_dataset.py --per-class 50          # ~355 MB from Wikimedia Commons into data/
jupyter lab ai_image_detector_experiment.ipynb     # or run it headless:
jupyter nbconvert --to notebook --execute --inplace ai_image_detector_experiment.ipynb
```

`download_dataset.py` uses the Wikimedia API and downloads the **original files**, so EXIF and JPEG
tables are preserved. It samples round-robin across categories:
- **AI:** Stable Diffusion, DALL·E 2/3, Midjourney, Bing Image Creator, Copilot.
- **Real:** Commons *Quality Images* of people, landscapes, plants, objects, vehicles and more.

Downloads are sequential and rate-limited, so they respect Wikimedia's policy. The exact list of files
used is in [`data/manifest.csv`](data/manifest.csv). Google Images was not used: it serves recompressed
thumbnails and forbids scraping.

The notebook (already executed, with all outputs) contains:
1. a step-by-step analysis of one real and one AI image, with a plot for every equation;
2. timing and memory benchmarks (sequential vs threads vs processes);
3. per-signal AUC and raw value distributions against the methodology thresholds;
4. the confusion matrix and ROC curve of the rule-based verdict;
5. a cross-validated logistic calibration (5×5 stratified CV);
6. a robustness test with a social-network simulation (resize to 1024 px, JPEG q=85, no metadata);
7. a `test_image(path_or_url)` helper.

## Results

50 real vs 50 AI images:

| Setting | AUC |
|---|---|
| Methodology rules — all signals | 0.59 |
| Methodology rules — pixel signals only | 0.34 |
| Calibrated (CV) — D1–D6 only | 0.68 |
| Calibrated (CV) — all pixel signals | 0.75 |
| Calibrated (CV) — pixel + metadata | 0.97 |
| Social-network simulation, calibrated (CV), pixel | 0.60 |
| Trained on originals → tested on social simulation (CV: no image in both train and test) | 0.34 |

![Raw value distributions per class](docs/raw_distributions.png)

![Cross-validated ROC and learned weights](docs/calibrated_roc.png)

Key findings:
1. **The fixed thresholds do not transfer.** Several signals point the opposite way on this data (D3, D6, PRNU, DCT, DQT).
   - Commons *Quality Images* are edited photos: Lightroom corrects CA, denoises and sharpens.
   - The AI images were often recompressed before upload.
2. **Calibrated, the signals are informative but not robust.** Applying the same resize + JPEG + metadata stripping to both classes pushes performance close to chance.
   - Much of the original separation came from **format and resolution** (40 MP camera JPEG vs ~1 MP PNG), not from generative artefacts.
3. **Metadata is decisive but fragile.** A real photo without EXIF tends to drift towards "AI", which is why the verdict has an **Inconclusive** band.

Each implementation was sanity-checked against synthetic data with known physics:
- **D1:** Poisson + gamma noise gives R² ≈ 0.97; homogeneous noise gives ≈ 0.09.
- **D2:** excess ACF ≈ 0.001 on white noise vs ≈ 0.26 after a 3×3 convolution.
- **CA:** known radial channel scaling is recovered monotonically.

| D1 — noise level function | D3/D4 — radial spectrum |
|---|---|
| ![D1](docs/d1_nlf.png) | ![D3/D4](docs/radial_spectrum.png) |

## Limitations

- Small dataset (n = 100). Some generators have only a handful of images.
- Real and AI images differ in resolution and format. Proper evaluation needs datasets matched on
  both, such as RAISE, GenImage or Synthbuster.
- These hand-crafted signals are best used as an **explainable layer** next to a learned classifier
  (e.g. CLIP features), not as a standalone verdict.
- Image-only: the video signals of the methodology are out of scope.

## Project layout

```
detector.py                          signals, parallel runner, verdict, NumPy calibrator, CLI
download_dataset.py                  Wikimedia Commons dataset builder (writes data/manifest.csv)
ai_image_detector_experiment.ipynb   full experiment with plots and results
calibrator.json                      calibrator fitted on the experiment dataset
data/manifest.csv                    exact file list (titles, URLs, categories)
docs/                                figures used in this README
```

## License

Code: [MIT](LICENSE). The images in the dataset are **not** included in this repository. They belong
to their authors under their respective Wikimedia Commons licenses; see the URLs in `data/manifest.csv`.
The notebook shows small thumbnails of some of them for research and illustration purposes.
