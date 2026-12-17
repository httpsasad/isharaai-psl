import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/api_client.dart';

/// Multiple-choice quiz from GET /api/learn/quiz. If the backend is
/// unreachable, a small built-in demo set is used and labelled as such.
class QuizScreen extends StatefulWidget {
  const QuizScreen({super.key});

  @override
  State<QuizScreen> createState() => _QuizScreenState();
}

class _QuizScreenState extends State<QuizScreen> {
  static const _demoQuestions = [
    QuizQuestion(
      prompt: 'Which sign means "Shukriya"?',
      options: ['hello', 'thank-you', 'please', 'sorry'],
      answerSlug: 'thank-you',
    ),
    QuizQuestion(
      prompt: 'Which sign means "Pani"?',
      options: ['food', 'tea', 'water', 'hungry'],
      answerSlug: 'water',
    ),
    QuizQuestion(
      prompt: 'Which sign means "Madad"?',
      options: ['help', 'stop', 'danger', 'wait'],
      answerSlug: 'help',
    ),
  ];

  List<QuizQuestion> _questions = const [];
  bool _isDemo = false;
  bool _loading = true;
  int _index = 0;
  int _score = 0;
  String? _picked;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final questions = await context.read<ApiClient>().getQuiz();
      if (!mounted) return;
      setState(() {
        _questions = questions.isEmpty ? _demoQuestions : questions;
        _isDemo = questions.isEmpty;
        _loading = false;
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _questions = _demoQuestions;
        _isDemo = true;
        _loading = false;
      });
    }
  }

  void _pick(String slug) {
    if (_picked != null) return;
    setState(() {
      _picked = slug;
      if (slug == _questions[_index].answerSlug) _score++;
    });
  }

  void _next() {
    setState(() {
      _index++;
      _picked = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    if (_loading) {
      return const Scaffold(
          body: Center(child: CircularProgressIndicator()));
    }
    final done = _index >= _questions.length;
    return Scaffold(
      appBar: AppBar(title: const Text('Quiz')),
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: done
            ? Column(
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text('Score: $_score / ${_questions.length}',
                      textAlign: TextAlign.center,
                      style: Theme.of(context).textTheme.headlineMedium),
                  if (_isDemo)
                    const Padding(
                      padding: EdgeInsets.only(top: 8),
                      child: Text(
                        'Demo questions (backend quiz unavailable). '
                        'Score not saved.',
                        textAlign: TextAlign.center,
                      ),
                    ),
                  const SizedBox(height: 20),
                  FilledButton(
                    onPressed: () => Navigator.of(context).pop(),
                    child: const Text('Back to Learn'),
                  ),
                ],
              )
            : Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text('Question ${_index + 1} of ${_questions.length}'
                      '${_isDemo ? ' · demo set' : ''}'),
                  const SizedBox(height: 12),
                  Text(_questions[_index].prompt,
                      style: Theme.of(context).textTheme.headlineSmall),
                  const SizedBox(height: 20),
                  ..._questions[_index].options.map((option) {
                    final isAnswer =
                        option == _questions[_index].answerSlug;
                    final picked = _picked == option;
                    return Padding(
                      padding: const EdgeInsets.only(bottom: 10),
                      child: OutlinedButton(
                        style: _picked == null
                            ? null
                            : OutlinedButton.styleFrom(
                                backgroundColor: isAnswer
                                    ? Colors.teal.shade100
                                    : picked
                                        ? Colors.red.shade100
                                        : null,
                              ),
                        onPressed: () => _pick(option),
                        child: Text(option),
                      ),
                    );
                  }),
                  if (_picked != null)
                    FilledButton(
                        onPressed: _next, child: const Text('Next')),
                ],
              ),
      ),
    );
  }
}
