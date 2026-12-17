import 'dart:convert';

import 'package:flutter/services.dart' show rootBundle;

import '../models/sign.dart';
import 'api_client.dart';

/// Load the sign catalog: backend first, bundled assets/signs.json as an
/// offline fallback so Learn/Phrases work without a running backend.
Future<List<Sign>> loadSignCatalog(ApiClient api) async {
  try {
    final signs = await api.getSigns();
    if (signs.isNotEmpty) return signs;
  } catch (_) {
    // Backend unreachable — fall through to the bundled catalog.
  }
  final raw = await rootBundle.loadString('assets/signs.json');
  final list = jsonDecode(raw) as List;
  return list
      .map((e) => Sign.fromJson(e as Map<String, dynamic>))
      .toList();
}
