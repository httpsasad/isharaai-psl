import 'package:flutter/material.dart';

import '../models/sign.dart';

class SignCard extends StatelessWidget {
  final Sign sign;
  final VoidCallback? onTap;
  final VoidCallback? onSpeak;

  const SignCard({super.key, required this.sign, this.onTap, this.onSpeak});

  @override
  Widget build(BuildContext context) {
    return Card(
      child: ListTile(
        leading: CircleAvatar(
          backgroundColor: Colors.teal.shade700,
          foregroundColor: Colors.white,
          child: Text(sign.english.isEmpty ? '?' : sign.english[0]),
        ),
        title: Text(sign.english),
        subtitle: Text('${sign.romanUrdu} · ${sign.category}'),
        trailing: onSpeak == null
            ? null
            : IconButton(
                icon: const Icon(Icons.volume_up),
                tooltip: 'Speak',
                onPressed: onSpeak,
              ),
        onTap: onTap,
      ),
    );
  }
}
