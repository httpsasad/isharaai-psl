import 'package:flutter/material.dart';

/// Horizontal bar showing a 0..1 confidence with a percentage label.
class ConfidenceBar extends StatelessWidget {
  final double confidence;
  const ConfidenceBar({super.key, required this.confidence});

  @override
  Widget build(BuildContext context) {
    final value = confidence.clamp(0.0, 1.0);
    return Row(
      children: [
        Expanded(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(6),
            child: LinearProgressIndicator(
              value: value,
              minHeight: 10,
              backgroundColor: Colors.teal.shade50,
              valueColor: AlwaysStoppedAnimation<Color>(
                value >= 0.6 ? Colors.teal.shade700 : Colors.amber.shade700,
              ),
            ),
          ),
        ),
        const SizedBox(width: 8),
        Text('${(value * 100).toStringAsFixed(0)}%'),
      ],
    );
  }
}
