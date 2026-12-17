class Phrase {
  final int? id;
  final String text;
  final List<String> signSlugs;

  const Phrase({this.id, required this.text, required this.signSlugs});

  factory Phrase.fromJson(Map<String, dynamic> json) {
    final raw = json['sign_slugs'] ?? json['signs'] ?? const [];
    return Phrase(
      id: json['id'] as int?,
      text: (json['text'] ?? '') as String,
      signSlugs: (raw as List).map((e) => e.toString()).toList(),
    );
  }

  Map<String, dynamic> toJson() => {
        if (id != null) 'id': id,
        'text': text,
        'sign_slugs': signSlugs,
      };
}
