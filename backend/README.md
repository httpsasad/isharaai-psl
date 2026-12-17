# IsharaAI Backend

FastAPI + SQLAlchemy + SQLite API for the IsharaAI FYP (Pakistan Sign
Language learning platform). JWT auth (PyJWT + PBKDF2 hashing), open CORS,
seeded on startup (ephemeral-DB friendly: a wiped SQLite file repopulates).

## Run

```bash
cd backend
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/python -m uvicorn app.main:app --reload --port 8000
# API docs: http://localhost:8000/docs   Health: http://localhost:8000/health
```

Config via environment (see `.env.example`): `SECRET_KEY`, `DATABASE_URL`
(default SQLite file in `backend/`), `ALPHABET_MODEL_PATH` (default
`../ml/artifacts/isharaai_alphabet.onnx`, with `alphabet_model.json` beside
it), `DYNAMIC_MODEL_PATH` (default `../ml/artifacts/isharaai_lstm.onnx`).

## Demo accounts (seeded, demo only)

| Role  | Email              | Password   |
|-------|--------------------|------------|
| User  | demo@isharaai.pk   | `Demo123!` |
| Admin | admin@isharaai.pk  | `Admin123!`|

## Honesty / model disclaimer

Two recognition paths, labelled honestly:

- **Static PSL alphabet (real model)** — `POST /api/recognize/image` loads
  `ml/artifacts/isharaai_alphabet.onnx` + `alphabet_model.json` (labels +
  preprocessing) via onnxruntime + Pillow, preprocessing exactly as
  documented in that JSON (`model_status: "real-alphabet-model"`). It is
  trained by the ML agent on a real PSL alphabet image dataset; dataset
  provenance/metrics are whatever that JSON documents (surfaced at
  `GET /api/model/status`) — the backend claims no accuracy beyond it. If
  the artifact is absent/unloadable the endpoint returns **503** with
  `model_status: "fallback-demo"` rather than faking a prediction.
- **Dynamic signs (pipeline-ready only)** — `POST /api/recognize`
  (landmark sequences) has no real dynamic PSL dataset/model yet, so it
  returns a deterministic demo prediction flagged
  `model_status: "pipeline-ready-no-dynamic-model"` and
  `is_demo_prediction: true` (or `"onnx-demo-model"` if a synthetic ONNX
  artifact is present). Its confidence is **not** PSL accuracy.

Sign descriptions are placeholders labelled "Demo description — verify with
PSL instructor", not authoritative PSL instruction.

Catalog: 88 signs = 50 dynamic signs + 38 Urdu alphabet entries. (The brief
listed 39 alphabet characters including noon ghunna ں while specifying 38
letters / 88 total; noon ghunna is not counted as a separate letter in the
standard 38-letter Urdu alphabet, so it is omitted.)

## Key endpoints

- `GET /health`, `GET /api/model/status`
- `POST /api/auth/register|login` → `{token, user}`; `GET /api/auth/me` (Bearer)
- `GET /api/signs?category=&q=`, `GET /api/signs/{slug}`, `GET /api/categories`
  (list of `{category, count}`)
- `POST /api/recognize/image` (auth, multipart `file`) →
  `{predicted_letter, letter_name, slug, confidence, top3[{letter, slug,
  letter_name, confidence}], model_status}`; 400 on invalid image bytes,
  honest 503 (`fallback-demo`) when no alphabet artifact is present.
- `POST /api/recognize` (auth) `{frames: [[126 floats], ...]}` →
  `{predicted_sign, english, urdu, confidence, top3[3], model_status,
  is_demo_prediction}`. A frame is 2 hands × 21 landmarks × xyz; missing
  hand = zeros. Pipeline-ready demo only (see disclaimer above).
- Phrases (auth): `POST/GET /api/phrases`, `DELETE /api/phrases/{id}` —
  `english_text`/`urdu_text` are joined from the sign names.
- Learning (auth): `GET /api/learn/lessons`,
  `POST /api/learn/quiz/start {category, mode, count}` (`mode`:
  `sign-to-meaning` | `meaning-to-sign`; questions carry `options` as 4 slugs
  plus `option_details`; the correct answer is stored server-side only),
  `POST /api/learn/quiz/{session_id}/answer {question_index, chosen_slug}`,
  `POST /api/learn/quiz/{session_id}/finish`, `GET /api/learn/progress`
  (accuracy is 0–1).
- `GET /api/emergency` — seeded emergency phrases.
- Contributions (auth): `POST /api/contribute {sign_slug, frames, consent}`
  (`consent` must be `true`, else 400; stored as `pending`),
  `GET /api/contribute/mine`.
- Admin (`is_admin` only, else 403): `GET /api/admin/stats`,
  `GET /api/admin/contributions?status=`,
  `POST /api/admin/contributions/{id}/review {decision}`,
  `POST /api/admin/signs`, `PUT|DELETE /api/admin/signs/{slug}`.

If `../frontend/dist/index.html` exists it is served at `/` with SPA
fallback; unknown `/api/*` routes return JSON 404.

## Tests

```bash
cd backend
./venv/bin/python -m pytest tests/ -q
```

Tests use a temporary SQLite DB, force both model paths at nonexistent
files (testing the honest 503 + pipeline-ready paths), and use a fake
injected session to test the image endpoint's success shape and
preprocessing without needing the real artifact.
