/// The 50 sign slugs in model class order. This order is a shared contract
/// with the backend and ML export — do not reorder without retraining.
const List<String> kSignSlugs = [
  'hello', 'thank-you', 'please', 'sorry', 'yes', 'no', 'goodbye', 'welcome',
  'mother', 'father', 'brother', 'sister', 'friend', 'baby',
  'water', 'food', 'tea', 'hungry', 'thirsty',
  'home', 'school', 'work', 'money', 'phone', 'book', 'time', 'today',
  'tomorrow',
  'happy', 'sad', 'pain', 'sick', 'tired', 'good', 'bad',
  'help', 'hospital', 'doctor', 'police', 'danger', 'stop', 'emergency',
  'one', 'two', 'three',
  'come', 'go', 'sit', 'stand', 'wait',
];

class Sign {
  final int? id;
  final String slug;
  final String english;
  final String romanUrdu;
  final String category;

  const Sign({
    this.id,
    required this.slug,
    required this.english,
    required this.romanUrdu,
    required this.category,
  });

  /// Tolerant to both the backend payload and the bundled assets/signs.json
  /// (which uses roman_urdu; backend may send urdu and/or roman_urdu).
  factory Sign.fromJson(Map<String, dynamic> json) {
    return Sign(
      id: json['id'] as int?,
      slug: (json['slug'] ?? '') as String,
      english: (json['english'] ?? json['slug'] ?? '') as String,
      romanUrdu:
          (json['roman_urdu'] ?? json['urdu'] ?? '') as String,
      category: (json['category'] ?? 'general') as String,
    );
  }

  Map<String, dynamic> toJson() => {
        if (id != null) 'id': id,
        'slug': slug,
        'english': english,
        'roman_urdu': romanUrdu,
        'category': category,
      };
}
