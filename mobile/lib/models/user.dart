class AppUser {
  final int? id;
  final String email;
  final String name;
  final String role;

  const AppUser({
    this.id,
    required this.email,
    required this.name,
    this.role = 'learner',
  });

  factory AppUser.fromJson(Map<String, dynamic> json) {
    return AppUser(
      id: json['id'] as int?,
      email: (json['email'] ?? '') as String,
      name: (json['name'] ?? json['full_name'] ?? '') as String,
      role: (json['role'] ?? 'learner') as String,
    );
  }

  Map<String, dynamic> toJson() => {
        if (id != null) 'id': id,
        'email': email,
        'name': name,
        'role': role,
      };
}
