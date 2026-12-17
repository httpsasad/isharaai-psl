import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import '../models/phrase.dart';
import '../models/sign.dart';
import '../models/user.dart';

class ApiException implements Exception {
  final int statusCode;
  final String message;
  const ApiException(this.statusCode, this.message);
  @override
  String toString() => 'ApiException($statusCode): $message';
}

class TopPrediction {
  final String slug;
  final double confidence;
  const TopPrediction(this.slug, this.confidence);
  factory TopPrediction.fromJson(Map<String, dynamic> json) => TopPrediction(
        (json['slug'] ?? json['sign'] ?? json['predicted_sign'] ?? '')
            as String,
        ((json['confidence'] ?? 0) as num).toDouble(),
      );
}

class RecognitionResult {
  final String predictedSign;
  final String english;
  final String urdu;
  final double confidence;
  final List<TopPrediction> top3;

  /// e.g. "trained" / "demo" / "on-device" — surfaced in the UI so demo
  /// predictions are never presented as a trained model.
  final String modelStatus;

  const RecognitionResult({
    required this.predictedSign,
    required this.english,
    required this.urdu,
    required this.confidence,
    required this.top3,
    required this.modelStatus,
  });

  factory RecognitionResult.fromJson(Map<String, dynamic> json) {
    final rawTop = (json['top3'] as List?) ?? const [];
    return RecognitionResult(
      predictedSign: (json['predicted_sign'] ?? '') as String,
      english: (json['english'] ?? '') as String,
      urdu: (json['urdu'] ?? json['roman_urdu'] ?? '') as String,
      confidence: ((json['confidence'] ?? 0) as num).toDouble(),
      top3: rawTop
          .map((e) => TopPrediction.fromJson(e as Map<String, dynamic>))
          .toList(),
      modelStatus: (json['model_status'] ?? 'unknown') as String,
    );
  }
}

class QuizQuestion {
  final int? id;
  final String prompt;
  final List<String> options;
  final String answerSlug;
  const QuizQuestion({
    this.id,
    required this.prompt,
    required this.options,
    required this.answerSlug,
  });
  factory QuizQuestion.fromJson(Map<String, dynamic> json) => QuizQuestion(
        id: json['id'] as int?,
        prompt: (json['prompt'] ?? json['question'] ?? '') as String,
        options: ((json['options'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(),
        answerSlug:
            (json['answer_slug'] ?? json['correct_slug'] ?? '') as String,
      );
}

class EmergencyPhrase {
  final String slug;
  final String english;
  final String romanUrdu;
  const EmergencyPhrase(this.slug, this.english, this.romanUrdu);
  factory EmergencyPhrase.fromJson(Map<String, dynamic> json) =>
      EmergencyPhrase(
        (json['slug'] ?? '') as String,
        (json['english'] ?? '') as String,
        (json['roman_urdu'] ?? json['urdu'] ?? '') as String,
      );
}

/// HTTP client for the IsharaAI FastAPI backend.
///
/// Base URL: default is the Android-emulator alias for the host machine.
/// - Android emulator + local backend: http://10.0.2.2:8000 (default)
/// - Physical device on same Wi-Fi:    http://<your-PC-LAN-IP>:8000
/// - Deployed backend (e.g. Render):   https://<your-service>.onrender.com
/// Override at build time:
///   flutter run --dart-define=API_BASE_URL=https://...onrender.com
class ApiClient {
  ApiClient({String? baseUrl})
      : baseUrl = baseUrl ??
            const String.fromEnvironment(
              'API_BASE_URL',
              defaultValue: 'http://10.0.2.2:8000',
            );

  final String baseUrl;
  String? _token;
  AppUser? currentUser;

  static const _tokenKey = 'isharaai_jwt';

  Future<void> loadToken() async {
    final prefs = await SharedPreferences.getInstance();
    _token = prefs.getString(_tokenKey);
  }

  bool get isLoggedIn => _token != null;

  Map<String, String> get _headers => {
        'Content-Type': 'application/json',
        if (_token != null) 'Authorization': 'Bearer $_token',
      };

  Uri _uri(String path) => Uri.parse('$baseUrl$path');

  dynamic _decode(http.Response res) {
    if (res.statusCode >= 200 && res.statusCode < 300) {
      return res.body.isEmpty ? null : jsonDecode(res.body);
    }
    throw ApiException(res.statusCode, res.body);
  }

  // ---- Auth -------------------------------------------------------------
  /// POST /api/auth/login  (demo: demo@isharaai.pk / Demo123!)
  Future<AppUser> login(String email, String password) async {
    final res = await http.post(
      _uri('/api/auth/login'),
      headers: _headers,
      body: jsonEncode({'email': email, 'password': password}),
    );
    final data = _decode(res) as Map<String, dynamic>;
    _token = (data['access_token'] ?? data['token']) as String?;
    if (_token != null) {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_tokenKey, _token!);
    }
    final userJson = (data['user'] as Map<String, dynamic>?) ??
        {'email': email, 'name': email.split('@').first};
    currentUser = AppUser.fromJson(userJson);
    return currentUser!;
  }

  Future<void> logout() async {
    _token = null;
    currentUser = null;
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(_tokenKey);
  }

  // ---- Signs ------------------------------------------------------------
  /// GET /api/signs
  Future<List<Sign>> getSigns() async {
    final data = _decode(await http.get(_uri('/api/signs'), headers: _headers));
    final list = data is List ? data : (data['signs'] as List? ?? const []);
    return list
        .map((e) => Sign.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  // ---- Recognition --------------------------------------------------------
  /// POST /api/recognize {frames: [[126 floats], ...]}
  /// Dynamic-sign landmark sequence path: PIPELINE-READY ONLY — no trained
  /// dynamic model yet; backend returns its demo/pipeline status in
  /// model_status, which the UI must surface.
  Future<RecognitionResult> recognize(List<List<double>> frames) async {
    final res = await http.post(
      _uri('/api/recognize'),
      headers: _headers,
      body: jsonEncode({'frames': frames}),
    );
    return RecognitionResult.fromJson(
        _decode(res) as Map<String, dynamic>);
  }

  /// POST /api/recognize/image — PRIMARY recognition path.
  ///
  /// Static PSL alphabet (fingerspelling) image classification: this is the
  /// real trained model. Sends the photo as multipart/form-data, field
  /// name `image`; expects the same response shape as /api/recognize
  /// ({predicted_sign, english, urdu, confidence, top3, model_status},
  /// predicted_sign = a letter-* slug). NOTE: endpoint was not yet in the
  /// backend when this client was written — verify field name/response
  /// against the backend implementation and adjust here if it differs.
  Future<RecognitionResult> recognizeImage(Uint8List imageBytes,
      {String filename = 'sign.jpg'}) async {
    final request = http.MultipartRequest('POST', _uri('/api/recognize/image'))
      ..headers.addAll({
        if (_token != null) 'Authorization': 'Bearer $_token',
      })
      ..files.add(http.MultipartFile.fromBytes('image', imageBytes,
          filename: filename));
    final streamed = await request.send();
    final res = await http.Response.fromStream(streamed);
    return RecognitionResult.fromJson(
        _decode(res) as Map<String, dynamic>);
  }

  // ---- Phrases (CRUD) -----------------------------------------------------
  Future<List<Phrase>> getPhrases() async {
    final data =
        _decode(await http.get(_uri('/api/phrases'), headers: _headers));
    final list = data is List ? data : (data['phrases'] as List? ?? const []);
    return list
        .map((e) => Phrase.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<Phrase> createPhrase(Phrase phrase) async {
    final res = await http.post(
      _uri('/api/phrases'),
      headers: _headers,
      body: jsonEncode(phrase.toJson()),
    );
    return Phrase.fromJson(_decode(res) as Map<String, dynamic>);
  }

  Future<void> deletePhrase(int id) async {
    _decode(await http.delete(_uri('/api/phrases/$id'), headers: _headers));
  }

  // ---- Learn / quiz ---------------------------------------------------------
  /// GET /api/learn/quiz
  Future<List<QuizQuestion>> getQuiz() async {
    final data =
        _decode(await http.get(_uri('/api/learn/quiz'), headers: _headers));
    final list =
        data is List ? data : (data['questions'] as List? ?? const []);
    return list
        .map((e) => QuizQuestion.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  /// POST /api/learn/quiz/submit {answers: [{question_id, slug}]}
  Future<Map<String, dynamic>> submitQuiz(
      List<Map<String, dynamic>> answers) async {
    final res = await http.post(
      _uri('/api/learn/quiz/submit'),
      headers: _headers,
      body: jsonEncode({'answers': answers}),
    );
    return _decode(res) as Map<String, dynamic>;
  }

  // ---- Emergency ------------------------------------------------------------
  /// GET /api/emergency
  Future<List<EmergencyPhrase>> getEmergency() async {
    final data =
        _decode(await http.get(_uri('/api/emergency'), headers: _headers));
    final list = data is List ? data : (data['phrases'] as List? ?? const []);
    return list
        .map((e) => EmergencyPhrase.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  // ---- Contribute -------------------------------------------------------------
  /// POST /api/contribute {slug, frames, consent}
  Future<void> contribute({
    required String slug,
    required List<List<double>> frames,
    required bool consent,
  }) async {
    final res = await http.post(
      _uri('/api/contribute'),
      headers: _headers,
      body: jsonEncode({'slug': slug, 'frames': frames, 'consent': consent}),
    );
    _decode(res);
  }
}
