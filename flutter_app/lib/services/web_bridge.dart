import 'dart:convert';
import 'dart:js_interop';

@JS('ariaGetVoices')
external String _ariaGetVoices();

@JS('ariaSubscribeVoices')
external void _ariaSubscribeVoices(JSFunction onChange);

@JS('ariaSpeak')
external void _ariaSpeak(
  String text,
  String voiceName,
  double rate,
  JSFunction onStart,
  JSFunction onViseme,
  JSFunction onEnd,
);

@JS('ariaStopSpeak')
external void _ariaStopSpeak();

@JS('ariaMicSupported')
external bool _ariaMicSupported();

@JS('ariaStartMic')
external bool _ariaStartMic(JSFunction onResult, JSFunction onEnd);

@JS('ariaStopMic')
external void _ariaStopMic();

@JS('ariaOpenUrl')
external void _ariaOpenUrl(String url);

@JS('ariaGetStorage')
external String _ariaGetStorage(String key);

@JS('ariaSetStorage')
external void _ariaSetStorage(String key, String val);

class VoiceOption {
  final String name;
  final String lang;

  const VoiceOption({required this.name, required this.lang});

  String get displayLabel {
    final cleaned = name
        .replaceAll('Microsoft ', '')
        .replaceAll('Google ', '');
    return '$cleaned ($lang)';
  }
}

class WebBridge {
  static List<VoiceOption> getVoices() {
    try {
      final raw = _ariaGetVoices();
      final decoded = jsonDecode(raw) as List<dynamic>;
      return decoded
          .map(
            (e) => VoiceOption(
              name: (e['name'] ?? '').toString(),
              lang: (e['lang'] ?? '').toString(),
            ),
          )
          .where((v) => v.name.isNotEmpty)
          .toList();
    } catch (_) {
      return const [];
    }
  }

  static void subscribeVoices(void Function() onChange) {
    _ariaSubscribeVoices((() => onChange()).toJS);
  }

  static void speak({
    required String text,
    required String voiceName,
    required double rate,
    required void Function() onStart,
    required void Function(int viseme) onViseme,
    required void Function() onEnd,
  }) {
    _ariaSpeak(
      text,
      voiceName,
      rate,
      (() => onStart()).toJS,
      ((int v) => onViseme(v)).toJS,
      (() => onEnd()).toJS,
    );
  }

  static void stopSpeak() => _ariaStopSpeak();

  static bool get micSupported {
    try {
      return _ariaMicSupported();
    } catch (_) {
      return false;
    }
  }

  static bool startMic({
    required void Function(String transcript) onResult,
    required void Function() onEnd,
  }) {
    return _ariaStartMic(
      ((String t) => onResult(t)).toJS,
      (() => onEnd()).toJS,
    );
  }

  static void stopMic() => _ariaStopMic();

  static void openUrl(String url) => _ariaOpenUrl(url);

  static String getStorage(String key) => _ariaGetStorage(key);

  static void setStorage(String key, String value) => _ariaSetStorage(key, value);
}
