# On-device model goes here

The real trained model is the **static PSL alphabet (fingerspelling)
image classifier**. Primary path today: photo → backend
`POST /api/recognize/image`. On-device inference is the integration
point in `lib/services/tflite_service.dart`.

Place the exported TensorFlow Lite alphabet model at:

```
assets/models/isharaai_alphabet.tflite
```

This is currently a **placeholder slot only** — no .tflite file is
bundled, and no on-device accuracy is claimed until the exported model
is measured on device. Do not commit a placeholder/random .tflite; an
absent model is honest, a fake one is not.

- `alphabet_labels.json` (in this folder): the 38 alphabet classes in
  model order (`letter-alif` … `letter-bari-yay`, matching the backend
  catalog), with English name, Urdu character, and Roman Urdu.
- Input shape/preprocessing: confirm against the exported model and set
  `TfliteService.kAlphabetInputSize` + implement `preprocessImage()`
  to match training exactly.
- Until the file exists the app runs fine: `TfliteService.tryLoad()`
  fails gracefully and alphabet recognition uses the backend endpoint.

The **dynamic landmark-sequence model** (30×126 → 50 signs) is
pipeline-ready only — no trained dynamic model exists yet, so there is
no sequence .tflite to place here. When one is trained, document its
contract in this file before bundling it.
