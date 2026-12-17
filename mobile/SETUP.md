# Native folders (android/ ios/) — regeneration steps

This skeleton ships **without** `android/` and `ios/` on purpose: it was
authored in a VM with no Flutter SDK, and hand-writing native project
folders blind produces broken builds. Generate them with the SDK instead —
this preserves `lib/`, `pubspec.yaml`, and `assets/` exactly as they are.

## Steps (on a machine with Flutter installed)

```bash
cd isharaai/mobile

# 1. Generate native scaffolding in a temp project with the same name/org
flutter create --org pk.isharaai --project-name isharaai /tmp/isharaai_scaffold

# 2. Copy ONLY the native folders (+ .gitignore) into this project.
#    Do NOT copy the scaffold's lib/ or pubspec.yaml over ours.
cp -r /tmp/isharaai_scaffold/android /tmp/isharaai_scaffold/ios .
cp /tmp/isharaai_scaffold/.gitignore .   # optional but recommended

# 3. Resolve dependencies (adjust version pins if pub reports conflicts —
#    especially tflite_flutter / camera vs your Flutter version)
flutter pub get

# 4. Run (backend on your PC, Android emulator default API URL works as-is)
flutter run
# Physical device / deployed backend:
flutter run --dart-define=API_BASE_URL=http://192.168.1.10:8000
flutter run --dart-define=API_BASE_URL=https://your-service.onrender.com
```

Alternative if your Flutter version supports it: running
`flutter create .` inside this folder also regenerates missing platform
folders, but verify afterwards that `lib/main.dart` and `pubspec.yaml`
were not overwritten (`git diff`), and restore them if they were.

## Native tweaks needed after generation

1. **Camera permission** (for the future MediaPipe pipeline):
   - Android: add to `android/app/src/main/AndroidManifest.xml`:
     `<uses-permission android:name="android.permission.CAMERA"/>`
     (also `INTERNET` — present by default in release manifests generated
     by recent Flutter; verify, debug manifests include it, release may not
     in older templates).
   - iOS: add `NSCameraUsageDescription` to `ios/Runner/Info.plist`.
2. **TFLite asset compression** (Android): in `android/app/build.gradle`
   (or `.kts`), ensure the model is not compressed, e.g. Groovy:
   ```groovy
   android { aaptOptions { noCompress 'tflite' } }
   ```
   Newer templates/AGP may spell this differently — follow the
   tflite_flutter README for your version.
3. **Cleartext HTTP** (only for local dev backend over http://):
   Android blocks cleartext by default on API 28+. For emulator/LAN dev,
   add `android:usesCleartextTraffic="true"` to the `<application>` tag,
   and remove it (use HTTPS) for any release build.
4. **minSdk**: camera/tflite plugins may require raising `minSdk` in
   `android/app/build.gradle` — `flutter pub get`/build errors will say so.
