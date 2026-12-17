# IsharaAI ML pipeline

Real-data Pakistan Sign Language (PSL) models for the IsharaAI FYP.
**No model or reported metric in this folder is trained/computed on
synthetic data.** A tiny synthetic sequence generator
(`isharaai_ml/synthetic.py`) exists only for unit-test shapes.

## Models / artifacts (`artifacts/`)

| Artifact | Task | Input | Output |
|---|---|---|---|
| `isharaai_alphabet.onnx` | Static PSL Urdu-alphabet classification (37 classes) | float32 `[batch,3,96,96]` RGB, resized 96×96, scaled [0,1], ImageNet mean/std normalisation (see `alphabet_model.json`) | `[batch,37]` logits, Urdu alphabetical order |
| `isharaai_dynamic.onnx` | Dynamic word-level PSL classification (70 word classes) | float32 `[batch,30,126]` landmark frames (see below) | `[batch,70]` logits (`isharaai_dynamic_labels.json`) |
| `labels.json` | 50 dynamic-sign contract labels for backend/frontend/mobile | — | ordered slug list |
| `metrics.json` / `confusion_matrix.csv` | Alphabet held-out test results | — | — |
| `isharaai_dynamic_metrics.json` / `isharaai_dynamic_confusion_matrix.csv` | Dynamic held-out test results | — | — |
| `*.pt` | PyTorch checkpoints (local only, gitignored) | — | — |

Landmark frame contract: **126 floats = 2 hands × 21 landmarks × xyz**
(normalised; slot 0 = left, slot 1 = right; missing hand = 63 zeros).
Sequence = 30 frames uniformly sampled across the sign; x/y of present
hands recentred by −0.5 (`features.normalize_sequence`, the single
transform used in training and prediction).

## Datasets (real, downloaded — never committed; `data/` is gitignored)

### 1. Static alphabet — Mendeley Data (Imran et al.)
- Source: https://data.mendeley.com/datasets/y9svrbh27n/1
  DOI `10.17632/y9svrbh27n.1`, **CC BY 4.0**
- Paper: Imran et al., *Data in Brief* 36 (2021) 107021
- 37 Urdu-letter classes, 1,509 webcam images (640×480) in the archive;
  20 exact-duplicate Aliph files removed before splitting → **1,489
  unique images** (~40/class; Aliph 19 unique, Tay/Tey/Thay 50 each).
- Download: `python -m isharaai_ml.download_dataset`
  (public zip endpoint, ~1.13 GB, sha256-verified; extracts class
  folders to `data/mendeley_psl_alphabet/extracted/`).
  Note: direct per-file `public-files/...` links are behind a
  Cloudflare challenge from this VM; the public-api zip endpoint works.
- Split: stratified 70/15/15 (seed 42). **No signer metadata exists in
  this dataset, so the split is not signer-independent** — test
  accuracy is an upper bound for unseen signers/cameras/backgrounds.

### 2. Dynamic words — Hugging Face mirror (SignSpeak FYP)
- Source: https://huggingface.co/datasets/mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset
  file `PakistanSignLanguageDatasetV2.zip`, **Apache-2.0**
  (COMSATS University Islamabad, Abbottabad). The same dataset is on
  Kaggle, but Kaggle downloads require an account/API token (none
  available here), so the public HF mirror was used.
- MediaPipe hand-landmark sequences: 60 frames × 126 floats, recorded
  on laptop/mobile/webcam. Junk classes (`s`, `bird`, `test2`,
  `test_word`, `left_hand`) dropped → **70 word classes**.
- Download: place the zip at
  `data/dynamic_psl_hf/PakistanSignLanguageDatasetV2.zip`.
- Split: stratified 70/15/15 (seed 42), **not signer-independent**
  (no signer metadata published).

Kaggle PSL datasets were checked first; downloading from Kaggle
requires an account/API token, which was not available and was not
requested — the two public sources above were used instead.

## Results (held-out test, real data)

See `artifacts/metrics.json` (alphabet) and
`artifacts/isharaai_dynamic_metrics.json` (dynamic) for full per-class
precision/recall/F1, split details and honest limits.

- **Alphabet: test accuracy 99.56%, macro F1 99.55%** (225 held-out
  images; best val 99.11% at epoch 57/70). Only 1 test error
  (hey → chay). This very high number reflects the small, controlled
  dataset and non-signer-independent split — expect substantially
  lower accuracy on unseen signers/cameras/backgrounds.
- **Dynamic: test accuracy 98.93%, macro F1 98.99%** (1,030 held-out
  sequences, 70 classes; best val 99.13%). Again not
  signer-independent: the same signers/sessions likely appear in
  train and test, so unseen-signer accuracy will be lower.

Honest limits: small alphabet dataset (~40/class); neither split is
signer-independent; alphabet model is trained from scratch (no
ImageNet pretraining — see below); dynamic vocabulary is the dataset's
70 words, which only partially overlaps the 50-sign contract list.

## Training / evaluation

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m isharaai_ml.download_dataset
venv/bin/python -m isharaai_ml.train_alphabet \
    --data-root data/mendeley_psl_alphabet/extracted --epochs 70
venv/bin/python -m isharaai_ml.evaluate_alphabet \
    --data-root data/mendeley_psl_alphabet/extracted
venv/bin/python -m isharaai_ml.train_dynamic \
    --zip data/dynamic_psl_hf/PakistanSignLanguageDatasetV2.zip --epochs 50
venv/bin/python -m pytest tests/ -q
```

- Alphabet: compact depthwise-separable CNN (231k params) trained
  **from scratch** with affine/photometric augmentation, random
  erasing, mixup, label smoothing, OneCycle LR; best-val checkpoint.
  (A downloaded ImageNet-pretrained MobileNetV2 weight file was
  flagged by this environment's execution-risk check and was not
  used; with approval, transfer learning would likely improve
  generalisation.)
- Dynamic: LSTM (input 126, hidden 128, 2 layers, dropout 0.3) +
  linear head; landmark jitter + frame-dropout augmentation.
- ONNX: opset 17, dynamic batch, verified against PyTorch with
  ONNX Runtime (argmax match on a real test sample).
- TFLite: not produced — no TFLite tooling in this VM; ONNX is the
  portable artifact (convert with onnx2tf / TF Lite converter later).

## MediaPipe extraction

`features.extract_landmarks(frame_bgr) -> 126-vector` is implemented
against `mp.solutions.hands` and **verified working in `ml/venv`
with `mediapipe==0.10.21`**: on a sample of 111 real alphabet images
(3/class) a hand was detected in 80 (72%; both hands in 14) — many
PSL alphabet signs are two-handed/occluded, which is why the alphabet
model is image-based rather than landmark-based. Blank frames return
all zeros. Note the current `mediapipe 1.4.0` line is a Tasks-only
build with no `mp.solutions`; with that build (or no mediapipe)
`extract_landmarks` raises `MediaPipeNotAvailable` honestly instead
of faking landmarks. Pin `mediapipe==0.10.21` for extraction.

## Code layout (`isharaai_ml/`)

- `features.py` — landmark contract, normalisation, pad/truncate,
  MediaPipe extraction interface
- `alphabet.py` / `alphabet_model.py` — alphabet classes, dataset
  discovery/dedup/split, preprocessing, CNN
- `train_alphabet.py` / `evaluate_alphabet.py` — alphabet train/eval/export
- `dynamic_data.py` / `train_dynamic.py` — dynamic dataset loader/trainer
- `model.py` / `train_sequence.py` / `dataset.py` — LSTM + generic
  real-sequence training pipeline (class folders of `(T,126)` .npy)
- `download_dataset.py` — Mendeley download (sha256-verified)
- `export_onnx.py`, `metrics.py`, `predict.py` — ONNX export/verify,
  metrics, CLI prediction (`--image` / `--sequence`)
- `synthetic.py` — **unit-test fixtures only, never training data**
