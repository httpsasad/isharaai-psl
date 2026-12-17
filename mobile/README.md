# IsharaAI — Flutter mobile client

Pakistan Sign Language recognition & learning (FYP). Deep teal + amber
theme matching the web frontend.

## Honest status

- **Not compiled.** Authored in a VM with **no Flutter/Dart SDK**
  (`flutter --version` → command not found, rechecked at build time).
  No APK exists. Code received a manual consistency pass (imports,
  symbols, shared contracts) instead of `flutter analyze`.
- **No `android/`/`ios/` folders** — generate them per [SETUP.md](SETUP.md)
  (preserves `lib/` + `pubspec.yaml`).
- **Trained model = static PSL alphabet image classifier**, served by the
  backend `POST /api/recognize/image` (photo snapshot = primary path).
  No accuracy figure is quoted here — use the ML evaluation, not this
  README, for measured performance.
- **No on-device model bundled yet.** `assets/models/` holds
  `alphabet_labels.json` (38 classes) and a README placeholder slot for
  `isharaai_alphabet.tflite`; on-device TFLite alphabet inference is an
  integration point in `tflite_service.dart`, not a shipped capability.
- **Dynamic landmark-sequence signs are pipeline-ready only** — no
  trained dynamic model. The recognition screen's demo-sequence button
  checks that pipeline end-to-end and labels results with the backend
  `model_status`. MediaPipe hand tracking is not integrated.
- Dependency version pins in `pubspec.yaml` are recent-stable guesses to
  verify with `flutter pub get` against your SDK.

## Architecture

```
lib/
  main.dart                  entry, theme, providers, bottom-nav shell, routes
  models/
    sign.dart                Sign + kSignSlugs (50, model class order)
    phrase.dart  user.dart
  services/
    api_client.dart          REST client + JWT in shared_preferences
    landmark_service.dart    LandmarkSource interface, DemoLandmarkSource,
                             MediaPipe stub + TODOs, padSequence()
    tflite_service.dart      on-device alphabet inference (integration
                             point), backend image/sequence routing
    tts_service.dart         flutter_tts wrapper (ur-PK / en-US)
    sign_catalog.dart        backend signs, bundled signs.json fallback
  screens/                   login, recognition, learn, quiz,
                             phrase_builder, emergency, progress, contribute
  widgets/                   sign_card, confidence_bar
assets/
  signs.json                 50 signs (slug, english, roman_urdu, category)
  models/                    alphabet_labels.json (38) + README slot
                             for isharaai_alphabet.tflite
```

State management: `provider` for service injection (ApiClient,
TfliteService, TtsService); screens use local `setState`.

## Shared contracts

- Alphabet (trained, primary): photo → `POST /api/recognize/image`
  (multipart field `image`, assumed contract — verify against backend)
  → `{predicted_sign (letter-* slug), english, urdu, confidence, top3,
  model_status}`. 38 classes, order in `assets/models/alphabet_labels.json`.
- Dynamic signs (pipeline-ready only): frame = 126 floats
  (2 hands × 21 landmarks × xyz); sequence = 30 frames, zero-padded;
  `POST /api/recognize {frames}` → same response shape, 50 `kSignSlugs`.
- API also: `POST /api/auth/login`, `GET /api/signs`, phrases CRUD
  (`/api/phrases`),
  `GET /api/learn/quiz`, `POST /api/learn/quiz/submit`,
  `GET /api/emergency`, `POST /api/contribute`.
- Demo login prefilled: `demo@isharaai.pk` / `Demo123!`
  ("Continue offline" explores the UI without a backend; Learn/Phrases
  use bundled data, Emergency uses its built-in list.)

## Run

```bash
# one-time: generate android/ios — see SETUP.md
flutter pub get
flutter run                     # Android emulator: API defaults to
                                # http://10.0.2.2:8000 (host backend)
flutter run --dart-define=API_BASE_URL=http://<PC-LAN-IP>:8000   # real phone
flutter run --dart-define=API_BASE_URL=https://<service>.onrender.com
```

Start the FastAPI backend first (see `../backend/`), or use
"Continue offline" for UI-only exploration.

## Model integration steps (on-device alphabet)

1. Export the trained alphabet classifier to TFLite; confirm input shape
   and preprocessing (size, colour order, normalisation) from training.
2. Copy it to `assets/models/isharaai_alphabet.tflite` (folder already
   declared in pubspec assets; labels already in `alphabet_labels.json`).
3. Set `TfliteService.kAlphabetInputSize` and implement
   `preprocessImage()` to match training; add an image-decoding
   dependency if needed.
4. Android: `noCompress 'tflite'` tweak — see SETUP.md.
5. Measure on-device accuracy/latency before claiming either; until
   then the backend image endpoint remains the primary path.

## Remaining TODOs (in code)

- Verify `POST /api/recognize/image` contract against the backend
  (multipart field name + response shape assumed in `api_client.dart`).
- MediaPipe hand-landmarker plugin + camera streaming for the dynamic
  pipeline (`MediaPipeLandmarkSource`, contribute capture) — steps in
  `landmark_service.dart`. Alphabet photo capture already works via
  image_picker.
- Real progress endpoint (Progress screen shows labelled demo numbers).
- Verify all plugin versions/APIs on first `flutter pub get` + build.

## Update (real-data model)
The trained model is a static PSL alphabet image classifier
(`isharaai_alphabet.onnx`, real Mendeley PSL dataset) plus a dynamic
word-level LSTM (`isharaai_dynamic.onnx`, real HF landmark dataset).
Primary mobile path: camera snapshot -> POST /api/recognize/image.
On-device TFLite conversion is a future step (ONNX artifacts exist;
no TFLite file is bundled yet). No synthetic accuracy claims.
