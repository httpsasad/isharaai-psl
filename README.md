# 🤟 IsharaAI — Pakistan Sign Language (PSL) Recognition & Learning Platform

**Final Year Project — BS Software Engineering, The Islamia University of Bahawalpur (IUB)**

| | |
|---|---|
| Students | M Asad Akram, Hunain Rafique |
| Supervisor | Mam Ishrat Hayyat |

IsharaAI helps deaf users and learners communicate in **Pakistan Sign Language**:
recognize PSL alphabet signs from a photo, recognize dynamic word signs from
hand-landmark sequences, learn signs with quizzes, build phrases, and access
emergency phrases with Urdu/English text and speech output.

![System Architecture](screenshots/architecture.png)

## Models — trained on REAL PSL data (no synthetic training data)

### 1. Static alphabet classifier (37 Urdu letters)
- **Dataset:** Imran et al., *Dataset of Pakistan Sign Language and Automatic
  Recognition of Hand Configuration of Urdu Alphabet* — Mendeley Data,
  [doi:10.17632/y9svrbh27n.1](https://data.mendeley.com/datasets/y9svrbh27n/1),
  **CC BY 4.0**. 1,509 webcam images; 20 exact duplicates removed → **1,489
  unique images, 37 classes** (~40/class).
- **Model:** depthwise-separable CNN trained from scratch with augmentation.
- **Held-out test (stratified 70/15/15, n=225): accuracy 99.56%, macro F1 99.55%.**

### 2. Dynamic word classifier (70 words, landmark sequences)
- **Dataset:** Dynamic Word Level PSL Dataset (SignSpeak FYP, COMSATS
  Abbottabad), Hugging Face mirror
  [mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset](https://huggingface.co/datasets/mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset),
  **Apache-2.0**. Real MediaPipe hand-landmark sequences (60 frames × 126),
  **6,919 sequences, 70 word classes** after dropping junk classes.
  (Also on Kaggle; Kaggle downloads need an account/API token, so the public
  HF mirror of the same dataset was used.)
- **Model:** LSTM (input 126, hidden 128, 2 layers) over 30 resampled frames.
- **Held-out test (stratified 70/15/15, n=1,030): accuracy 98.93%, macro F1 98.99%.**

> ⚠️ **Honest limits:** neither dataset has signer metadata, so neither split
> is signer-independent — the same signers/sessions/backgrounds likely appear
> in train and test. These numbers are **upper bounds**; accuracy on unseen
> signers, lighting and backgrounds will be lower. The alphabet dataset is
> small (~40 images/class). Sign descriptions in the catalog are demo
> placeholders to be verified with a PSL instructor. Datasets are **not**
> included in this repo — see `ml/README.md` for download instructions.

![Alphabet confusion matrix](screenshots/alphabet-confusion-matrix.png)
![Dynamic confusion matrix](screenshots/dynamic-confusion-matrix.png)

## Screenshots

![Recognize a PSL alphabet sign from a photo](screenshots/01-recognize.png)
![Learn PSL signs by category, with lessons and quizzes](screenshots/02-learn-signs.png)
![Phrase builder](screenshots/03-phrase-builder.png)
![Emergency phrases with one-tap speech](screenshots/04-emergency-phrases.png)
![Dynamic word signs — labelled demo sequences (pipeline test)](screenshots/05-recognize-dynamic-demo.png)

## Features

- **Recognize (photo):** upload a photo or take a webcam snapshot → predicted
  Urdu letter, confidence, top-3, speak (Urdu/English TTS).
- **Recognize (dynamic):** landmark-sequence endpoint (126-float frames) →
  predicted word from the 70-class model, top-3.
- **Learn:** 88-sign catalog (38 Urdu alphabet + 50 everyday signs) by
  category, lessons, quizzes (sign→meaning / meaning→sign), progress + streaks.
- **Phrase builder:** combine signs into saved phrases with Urdu/English text + speech.
- **Emergency:** large-text, high-contrast phrases with one-tap speech.
- **Contribute:** submit landmark-sequence samples (consent required) for admin
  review — growing a real local dataset.
- **Admin:** stats, contribution review, sign CRUD.
- **Mobile:** Flutter app codebase in `mobile/` (code-only in this repo —
  not compiled here; see `mobile/SETUP.md`).

## Tech stack

FastAPI + SQLAlchemy + SQLite (JWT auth) · React + Vite · PyTorch training ·
ONNX Runtime inference · MediaPipe landmarks · Flutter (mobile) · Docker

## Run locally

```bash
# Backend (serves API + built frontend)
cd backend
python -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python -m uvicorn app.main:app --port 8000

# Frontend (dev)
cd frontend
npm install && npm run dev        # http://localhost:5175

# Or single Docker service (Render-ready)
docker build -t isharaai . && docker run -p 8000:8000 isharaai
```

Demo accounts (seeded): `demo@isharaai.pk / Demo123!` ·
`admin@isharaai.pk / Admin123!`

> ⚠️ **Local/demo only:** these seeded demo/admin accounts are for local/demo use only — change or disable them before deploying.

## API (selected)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service + model status |
| POST | `/api/auth/login` · `/api/auth/register` | JWT auth |
| GET | `/api/signs?category=&q=` | 88-sign catalog |
| POST | `/api/recognize/image` | Photo → Urdu letter (real model) |
| POST | `/api/recognize` | Landmark frames → dynamic word (real model) |
| GET | `/api/model/status` | Model provenance + status |
| POST/GET/DELETE | `/api/phrases` | Phrase builder |
| POST | `/api/learn/quiz/start` · `/{id}/answer` · `/{id}/finish` | Quiz flow |
| GET | `/api/emergency` | Emergency phrases |
| POST | `/api/contribute` | Dataset contribution (consent required) |
| GET/POST | `/api/admin/*` | Admin stats, review, sign CRUD |

## Tests

- Backend: **30 passed** (`backend/tests/`)
- ML: **20 passed** (`ml/tests/` — synthetic data used only as shape fixtures)
- Frontend: production build succeeds, same-origin API in prod

## Repository layout

```
backend/    FastAPI API, catalog seed, ONNX inference, tests
frontend/   React + Vite web app
ml/         Dataset download, training, evaluation, ONNX artifacts + metrics
mobile/     Flutter app codebase (see mobile/SETUP.md)
screenshots/ Architecture + confusion matrices
Dockerfile  Single-service image (frontend build + backend + models)
```

## Future work

Signer-independent data collection with deaf-community partners, on-device
TFLite conversion, live camera landmark capture in the web app, sentence-level
translation, and deployment.
