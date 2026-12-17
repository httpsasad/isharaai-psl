import 'dart:math' as math;

/// Landmark frame contract (shared with backend/ML):
/// one frame = 126 floats = 2 hands × 21 landmarks × (x, y, z),
/// MediaPipe Hands ordering, missing hand = 63 zeros.
/// A model sequence = 30 frames (zero-padded if shorter).
const int kFrameFloats = 126;
const int kSequenceFrames = 30;

/// Source of landmark frames. The recognition screen depends only on this
/// interface, so the demo source and the real camera/MediaPipe source are
/// interchangeable.
abstract class LandmarkSource {
  /// Stream of individual 126-float frames.
  Stream<List<double>> frames();

  /// Capture one sequence of [frameCount] frames (default: model length).
  Future<List<List<double>>> captureSequence(
      {int frameCount = kSequenceFrames});

  void dispose();
}

/// Synthetic landmark source for testing the dynamic pipeline (UI → backend sequence endpoint;
/// pipeline-ready only, no trained dynamic model yet)
/// without a camera or MediaPipe. Generates a smooth, deterministic
/// pseudo-hand motion — it does NOT represent a real sign, and results from
/// it must be labelled demo in the UI.
class DemoLandmarkSource implements LandmarkSource {
  DemoLandmarkSource({this.seed = 1});
  final int seed;

  List<double> _frame(int t) {
    return List<double>.generate(kFrameFloats, (i) {
      final hand = i ~/ 63;
      final j = i % 63;
      return 0.5 +
          0.2 * math.sin((t + seed * 7) * 0.3 + j * 0.15 + hand * 1.7);
    });
  }

  @override
  Stream<List<double>> frames() async* {
    var t = 0;
    while (true) {
      yield _frame(t++);
      await Future<void>.delayed(const Duration(milliseconds: 66)); // ~15 fps
    }
  }

  @override
  Future<List<List<double>>> captureSequence(
      {int frameCount = kSequenceFrames}) async {
    // No artificial delay: a demo capture should feel instant in tests/UI.
    return List.generate(frameCount, _frame);
  }

  @override
  void dispose() {}
}

/// Real camera + MediaPipe Hands source.
///
/// TODO(integration): not implemented in this skeleton. Steps:
/// 1. Add a MediaPipe hand-landmarker plugin (evaluate current options on
///    pub.dev, e.g. a mediapipe/hand_landmarker wrapper) and bundle the
///    hand_landmarker.task model asset it requires.
/// 2. Start a CameraController (camera package), stream frames
///    (CameraImage, YUV420 on Android / BGRA8888 on iOS).
/// 3. Run the landmarker per frame; map up to 2 hands into the 126-float
///    layout (left hand first 63, right hand next 63; absent hand = zeros).
///    Match the exact handedness/normalisation used in ML training.
/// 4. Buffer the latest 30 frames for captureSequence().
/// 5. Add camera permission to AndroidManifest.xml / Info.plist (see SETUP.md).
class MediaPipeLandmarkSource implements LandmarkSource {
  @override
  Stream<List<double>> frames() =>
      throw UnimplementedError('MediaPipe integration pending — see TODO.');

  @override
  Future<List<List<double>>> captureSequence(
          {int frameCount = kSequenceFrames}) =>
      throw UnimplementedError('MediaPipe integration pending — see TODO.');

  @override
  void dispose() {}
}

/// Zero-pad (or truncate) a sequence to exactly [kSequenceFrames] frames,
/// each exactly [kFrameFloats] floats — the model input contract.
List<List<double>> padSequence(List<List<double>> frames) {
  final out = <List<double>>[];
  for (var i = 0; i < kSequenceFrames; i++) {
    if (i < frames.length) {
      final f = frames[i];
      out.add(f.length == kFrameFloats
          ? f
          : List<double>.generate(
              kFrameFloats, (j) => j < f.length ? f[j] : 0.0));
    } else {
      out.add(List<double>.filled(kFrameFloats, 0.0));
    }
  }
  return out;
}
