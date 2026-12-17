import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../services/api_client.dart';

class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});

  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  // Demo account prefilled for FYP demo convenience.
  final _email = TextEditingController(text: 'demo@isharaai.pk');
  final _password = TextEditingController(text: 'Demo123!');
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    _email.dispose();
    _password.dispose();
    super.dispose();
  }

  Future<void> _login() async {
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await context
          .read<ApiClient>()
          .login(_email.text.trim(), _password.text);
      if (!mounted) return;
      Navigator.of(context).pushReplacementNamed('/home');
    } catch (e) {
      if (!mounted) return;
      setState(() => _error =
          'Login failed. Is the backend running at '
          '${context.read<ApiClient>().baseUrl}? ($e)');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  /// Skip login for UI exploration when no backend is running. Recognition
  /// via API will fail until a backend is up; bundled Learn data still works.
  void _continueOffline() {
    Navigator.of(context).pushReplacementNamed('/home');
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Icon(Icons.sign_language, size: 72, color: Colors.teal),
              const SizedBox(height: 12),
              Text('IsharaAI',
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.headlineMedium),
              const Text('Pakistan Sign Language recognition & learning',
                  textAlign: TextAlign.center),
              const SizedBox(height: 32),
              TextField(
                controller: _email,
                keyboardType: TextInputType.emailAddress,
                decoration: const InputDecoration(
                    labelText: 'Email', border: OutlineInputBorder()),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: _password,
                obscureText: true,
                decoration: const InputDecoration(
                    labelText: 'Password', border: OutlineInputBorder()),
              ),
              if (_error != null) ...[
                const SizedBox(height: 12),
                Text(_error!, style: const TextStyle(color: Colors.red)),
              ],
              const SizedBox(height: 20),
              FilledButton(
                onPressed: _busy ? null : _login,
                child: Text(_busy ? 'Logging in…' : 'Login'),
              ),
              TextButton(
                onPressed: _busy ? null : _continueOffline,
                child: const Text('Continue offline (demo UI)'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
