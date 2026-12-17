/// Optional Rust engine via dart:ffi — an enhancement, never a
/// single point of failure.
///
/// If the native library (`libmm_ai_train_engine.so` / `.dylib` /
/// `mm_ai_train_engine.dll`) is missing or fails to load for any
/// reason, [RustEngine.tryLoad] returns null and the app keeps using
/// its pure-Dart engine exactly as before. Every FFI call is wrapped:
/// a native error or malformed reply also falls back to Dart.
///
/// The C ABI (see src/ffi.rs in the Rust crate):
///   const char* mmte_version();
///   char* mmte_predict_json(const char* model_json,
///                           const char* features_json); // caller frees
///   void mmte_free_string(char* ptr);
///   unsigned char* mmte_export_gguf(const char* model_json,
///                                   size_t* out_len); // caller frees
///   void mmte_free_bytes(unsigned char* ptr, size_t len);
///   char* mmte_chat_json(const unsigned char* model_bytes,
///                        size_t model_len,
///                        const char* question); // caller frees
///   char* mmte_model_info_json(const unsigned char* model_bytes,
///                              size_t model_len); // caller frees
///   char* mmte_train_text_json(const char* input_json); // caller frees
///
/// The GGUF export pair, the chat pair and the text-training entry
/// point are looked up optionally: an older native library without
/// them still predicts, GGUF export reports unavailable (null) so
/// the UI can point at JSON save, and text Q&A / text training
/// report unavailable so the UI can explain instead of failing
/// silently. Text chat and text training have no pure-Dart
/// fallback — the tiny GPT only runs in Rust — so the Bot page
/// keeps its MLP flow and the Train page keeps its CSV flow, each
/// showing a clear message when the Rust build is absent.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show Platform;
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

typedef _VersionNative = Pointer<Utf8> Function();
typedef _PredictNative =
    Pointer<Utf8> Function(Pointer<Utf8> modelJson, Pointer<Utf8> featuresJson);
typedef _FreeNative = Void Function(Pointer<Utf8> ptr);
typedef _FreeDart = void Function(Pointer<Utf8> ptr);
typedef _ExportGgufNative =
    Pointer<Uint8> Function(Pointer<Utf8> modelJson, Pointer<Size> outLen);
typedef _FreeBytesNative = Void Function(Pointer<Uint8> ptr, Size len);
typedef _FreeBytesDart = void Function(Pointer<Uint8> ptr, int len);
typedef _ChatNative =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      Size modelLen,
      Pointer<Utf8> question,
    );
typedef _ChatDart =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      int modelLen,
      Pointer<Utf8> question,
    );
typedef _ModelInfoNative =
    Pointer<Utf8> Function(Pointer<Uint8> modelBytes, Size modelLen);
typedef _ModelInfoDart =
    Pointer<Utf8> Function(Pointer<Uint8> modelBytes, int modelLen);
typedef _TrainTextNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);

/// Exports [modelJson] as GGUF bytes, or returns null when GGUF
/// export is unavailable (no native library / older library without
/// the symbol) or the export fails. Injectable so widget tests can
/// fake the engine without a native library.
typedef GgufExporter = Uint8List? Function(String modelJson);

/// Default [GgufExporter]: the Rust engine when its library loaded.
Uint8List? exportGgufWithRustEngine(String modelJson) =>
    RustEngine.tryLoad()?.exportGguf(modelJson);

/// True when [bytes] start with the GGUF magic. Pure function so the
/// sanity check on native output is unit-testable.
bool isGgufBytes(Uint8List bytes) =>
    bytes.length >= 4 &&
    bytes[0] == 0x47 && // G
    bytes[1] == 0x47 && // G
    bytes[2] == 0x55 && // U
    bytes[3] == 0x46; // F

/// Result of a native prediction: probabilities for classification,
/// display outputs for regression.
class RustPrediction {
  RustPrediction({this.probabilities, this.outputs});
  final List<double>? probabilities;
  final List<double>? outputs;
}

/// Parse the JSON reply from `mmte_predict_json`. Returns null on an
/// `{"error": ...}` reply or malformed JSON (caller falls back).
/// Pure function so marshalling is unit-testable without the library.
RustPrediction? parseRustPrediction(String jsonText) {
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return null;
  }
  if (decoded is! Map<String, dynamic> || decoded.containsKey('error')) {
    return null;
  }
  List<double>? doubles(Object? value) {
    if (value is! List) return null;
    final out = <double>[];
    for (final v in value) {
      if (v is! num || !v.isFinite) return null;
      out.add(v.toDouble());
    }
    return out;
  }

  if (decoded['task'] == 'classification') {
    final probs = doubles(decoded['probabilities']);
    return probs == null ? null : RustPrediction(probabilities: probs);
  }
  if (decoded['task'] == 'regression') {
    final outputs = doubles(decoded['outputs']);
    return outputs == null ? null : RustPrediction(outputs: outputs);
  }
  return null;
}

/// Encode feature values for `mmte_predict_json`.
String encodeFeatures(List<double> features) => jsonEncode(features);

/// What a picked GGUF file is, from `mmte_model_info_json`: enough
/// for the Bot page to accept text models for chat and explain
/// MLP/image/foreign files instead of entering chat mode with them.
class RustModelInfo {
  const RustModelInfo({
    required this.kind,
    required this.name,
    required this.architecture,
    required this.isText,
  });

  /// "text" | "mlp" | "image".
  final String kind;

  /// Model name from the file (e.g. "tiny GPT text model").
  final String name;

  /// GGUF `general.architecture` (e.g. "mmte-gpt").
  final String architecture;

  /// True only for text (tiny GPT) models that can chat.
  final bool isText;
}

/// Parse the JSON reply from `mmte_model_info_json`. Returns null on
/// an `{"error": ...}` reply or malformed JSON. Pure function so
/// marshalling is unit-testable without the library.
RustModelInfo? parseRustModelInfo(String jsonText) {
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return null;
  }
  if (decoded is! Map<String, dynamic> || decoded.containsKey('error')) {
    return null;
  }
  final kind = decoded['kind'];
  final name = decoded['name'];
  final architecture = decoded['architecture'];
  final isText = decoded['is_text'];
  if (kind is! String ||
      name is! String ||
      architecture is! String ||
      isText is! bool) {
    return null;
  }
  return RustModelInfo(
    kind: kind,
    name: name,
    architecture: architecture,
    isText: isText,
  );
}

/// Error message from an `{"error": "..."}` FFI reply, or null when
/// the reply is not an error object. Pure, unit-testable.
String? parseRustError(String jsonText) {
  try {
    final decoded = jsonDecode(jsonText);
    if (decoded is Map<String, dynamic> && decoded['error'] is String) {
      return decoded['error'] as String;
    }
  } on FormatException {
    // Not JSON at all: caller treats it as a malformed reply.
  }
  return null;
}

/// Result of one text Q&A call: exactly one of [answer] / [error]
/// is non-null. [answer] may be empty (the model generated nothing);
/// the UI shows its own "no reply" message then.
class RustChatResult {
  const RustChatResult({this.answer, this.error});
  const RustChatResult.failure(String message) : answer = null, error = message;

  final String? answer;
  final String? error;

  bool get ok => error == null;
}

/// Parse the JSON reply from `mmte_chat_json`
/// (`{"answer": "..."}` or `{"error": "..."}`). Malformed replies
/// become an error result, never a crash. Pure, unit-testable.
RustChatResult parseRustChatReply(String jsonText) {
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return const RustChatResult.failure('malformed reply from Rust engine');
  }
  if (decoded is! Map<String, dynamic>) {
    return const RustChatResult.failure('malformed reply from Rust engine');
  }
  final error = decoded['error'];
  if (error is String) return RustChatResult.failure(error);
  final answer = decoded['answer'];
  if (answer is String) return RustChatResult(answer: answer);
  return const RustChatResult.failure('malformed reply from Rust engine');
}

/// Result of one on-device text training run
/// (`mmte_train_text_json`): on success the loss went
/// [lossFirst] -> [lossLast] over [epochs] epochs on [pairs] Q&A
/// pairs ([documents] documents incl. plain-text ones) and
/// [ggufBytes] is the trained text GGUF, ready for Save GGUF /
/// Use in Bot. On failure [error] says why (bad data, over the
/// on-device limits, or no Rust engine build in this install).
class RustTextTrainResult {
  const RustTextTrainResult({
    required this.lossFirst,
    required this.lossLast,
    required this.epochs,
    required this.pairs,
    required this.documents,
    required this.ggufBytes,
  }) : error = null;

  const RustTextTrainResult.failure(String message)
    : lossFirst = 0,
      lossLast = 0,
      epochs = 0,
      pairs = 0,
      documents = 0,
      ggufBytes = null,
      error = message;

  final double lossFirst;
  final double lossLast;

  /// Epochs actually run (the native side clamps to its limits).
  final int epochs;

  /// Q&A records trained on (0 for plain text).
  final int pairs;

  /// Documents trained on (Q&A records + plain-text records).
  final int documents;

  /// Trained text GGUF bytes (`mmte-gpt`), or null on failure.
  final Uint8List? ggufBytes;

  final String? error;

  bool get ok => error == null && ggufBytes != null;
}

/// Encode one `mmte_train_text_json` request. [format] is `'qa'`
/// (JSONL `{"question","answer"}` lines) or `'text'` (one
/// plain-text document). Hyper-parameters left null use the
/// native small on-device defaults (epochs 60, d_model 64,
/// 2 layers, context 64, merges 256, lr 0.005, seed 42); the
/// native side clamps everything to its documented limits.
/// Pure function so the request shape is unit-testable.
String encodeTextTrainRequest({
  required String data,
  required String format,
  int? epochs,
  double? lr,
  int? dModel,
  int? nLayer,
  int? nHead,
  int? context,
  int? merges,
  int? seed,
}) {
  return jsonEncode({
    'data': data,
    'format': format,
    'epochs': ?epochs,
    'lr': ?lr,
    'd_model': ?dModel,
    'n_layer': ?nLayer,
    'n_head': ?nHead,
    'context': ?context,
    'merges': ?merges,
    'seed': ?seed,
  });
}

/// Parse the JSON reply from `mmte_train_text_json`
/// (`{"ok":true,"loss_first":...,"gguf_base64":"..."}` or
/// `{"ok":false,"error":"..."}`). Malformed replies, non-finite
/// losses and a payload that is not really GGUF become an error
/// result, never a crash. Pure, unit-testable.
RustTextTrainResult parseRustTextTrainReply(String jsonText) {
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return const RustTextTrainResult.failure(
      'malformed reply from Rust engine',
    );
  }
  if (decoded is! Map<String, dynamic>) {
    return const RustTextTrainResult.failure(
      'malformed reply from Rust engine',
    );
  }
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustTextTrainResult.failure(
      error is String ? error : 'text training failed in Rust engine',
    );
  }
  final lossFirst = decoded['loss_first'];
  final lossLast = decoded['loss_last'];
  final epochs = decoded['epochs'];
  final pairs = decoded['pairs'];
  final documents = decoded['documents'];
  final ggufBase64 = decoded['gguf_base64'];
  if (lossFirst is! num ||
      !lossFirst.isFinite ||
      lossLast is! num ||
      !lossLast.isFinite ||
      epochs is! num ||
      pairs is! num ||
      ggufBase64 is! String) {
    return const RustTextTrainResult.failure(
      'malformed reply from Rust engine',
    );
  }
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufBase64);
  } on FormatException {
    return const RustTextTrainResult.failure(
      'malformed reply from Rust engine',
    );
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustTextTrainResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  return RustTextTrainResult(
    lossFirst: lossFirst.toDouble(),
    lossLast: lossLast.toDouble(),
    epochs: epochs.toInt(),
    pairs: pairs.toInt(),
    documents: documents is num ? documents.toInt() : pairs.toInt(),
    ggufBytes: ggufBytes,
  );
}

/// Runs one text training request and returns its result.
/// Injectable so widget tests can fake training without a native
/// library; the default ([trainTextInIsolate]) runs the real Rust
/// training in a background isolate so the UI never freezes.
typedef TextTrainRunner =
    Future<RustTextTrainResult> Function(String inputJson);

/// Default [TextTrainRunner]: load the Rust engine *inside* a
/// background isolate (statics are per-isolate, so the native
/// library is opened there) and train there. The synchronous
/// native training can take seconds to minutes on a phone; the
/// UI isolate stays free to paint progress. No native library /
/// older build without `mmte_train_text_json` = a failure result
/// the UI explains — there is no fake Dart GPT fallback.
Future<RustTextTrainResult> trainTextInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTrainText) {
      return const RustTextTrainResult.failure(
        'text training is unavailable in this Rust engine build',
      );
    }
    return engine.trainText(inputJson);
  });
}

/// Text training engine for the Train page. [RustEngine] is the
/// real implementation (native library); widget tests inject a
/// [TextTrainRunner] fake instead, so this interface exists for
/// callers that hold an engine rather than a runner.
abstract interface class TextTrainEngine {
  /// Chip label naming the engine that will train.
  String get label;

  /// True when this engine build can train text models (the
  /// native library carries `mmte_train_text_json`).
  bool get canTrainText;

  /// Train on the request JSON from [encodeTextTrainRequest].
  /// Synchronous native call — run it in a background isolate
  /// (see [trainTextInIsolate]), not on the UI isolate.
  RustTextTrainResult trainText(String inputJson);
}

/// Text Q&A engine for the Bot page. [RustEngine] is the real
/// implementation (native library); widget tests inject a fake so
/// chat mode is testable without the library.
abstract interface class ChatEngine {
  /// Chip label naming the engine that will answer, e.g.
  /// "Rust engine 0.7.0". Kept accurate: a fake labels itself.
  String get label;

  /// True when this engine build can actually chat (the native
  /// library carries the `mmte_chat_json` symbols).
  bool get canChat;

  /// Validate/describe GGUF [modelBytes], or null when the file is
  /// not a loadable Mm AI Train Engine model (or info is
  /// unavailable in this build). See [modelInfoError] for detail.
  RustModelInfo? modelInfo(Uint8List modelBytes);

  /// Why [modelInfo] rejected [modelBytes], for display, or null
  /// when there is no detail (valid model / info unavailable).
  String? modelInfoError(Uint8List modelBytes);

  /// Answer [question] with the text GGUF in [modelBytes]. The
  /// bytes are passed on every call (the FFI surface is stateless),
  /// so the caller keeps owning the picked file's bytes.
  RustChatResult chat(Uint8List modelBytes, String question);
}

class RustEngine implements ChatEngine, TextTrainEngine {
  RustEngine._(
    this._predict,
    this._free,
    this.version, [
    this._exportGguf,
    this._freeBytes,
    this._chat,
    this._modelInfo,
    this._trainText,
  ]);

  final _PredictNative _predict;
  final _FreeDart _free;

  /// GGUF export pair; both null when the loaded library predates
  /// `mmte_export_gguf` (prediction still works then).
  final _ExportGgufNative? _exportGguf;
  final _FreeBytesDart? _freeBytes;

  /// Text chat pair; both null when the loaded library predates
  /// `mmte_chat_json` (prediction/GGUF export still work then, and
  /// the Bot page explains that text Q&A needs a newer build).
  final _ChatDart? _chat;
  final _ModelInfoDart? _modelInfo;

  /// Text training entry point; null when the loaded library
  /// predates `mmte_train_text_json` (prediction/chat still work
  /// then, and the Train page explains text training needs a
  /// newer build).
  final _TrainTextNative? _trainText;

  /// Native engine version string (e.g. "0.6.0").
  final String version;

  static RustEngine? _cached;
  static bool _triedLoad = false;

  /// Candidate library file names per platform, in try order.
  static List<String> libraryCandidates() {
    if (Platform.isAndroid || Platform.isLinux) {
      return const ['libmm_ai_train_engine.so'];
    }
    if (Platform.isMacOS || Platform.isIOS) {
      return const ['libmm_ai_train_engine.dylib'];
    }
    if (Platform.isWindows) {
      return const ['mm_ai_train_engine.dll'];
    }
    return const [];
  }

  /// Try to load the native library once. Returns null (Dart fallback)
  /// if it is absent or anything throws — never propagates.
  static RustEngine? tryLoad() {
    if (_triedLoad) return _cached;
    _triedLoad = true;
    try {
      for (final name in libraryCandidates()) {
        try {
          final lib = DynamicLibrary.open(name);
          final versionFn = lib.lookupFunction<_VersionNative, _VersionNative>(
            'mmte_version',
          );
          final predictFn = lib.lookupFunction<_PredictNative, _PredictNative>(
            'mmte_predict_json',
          );
          final freeFn = lib.lookupFunction<_FreeNative, _FreeDart>(
            'mmte_free_string',
          );
          final version = versionFn().toDartString();
          if (version.isEmpty) continue;
          // Optional pair: an older library without GGUF export
          // still loads for prediction; export reports unavailable.
          _ExportGgufNative? exportGgufFn;
          _FreeBytesDart? freeBytesFn;
          try {
            exportGgufFn = lib
                .lookupFunction<_ExportGgufNative, _ExportGgufNative>(
                  'mmte_export_gguf',
                );
            freeBytesFn = lib.lookupFunction<_FreeBytesNative, _FreeBytesDart>(
              'mmte_free_bytes',
            );
          } catch (_) {
            exportGgufFn = null;
            freeBytesFn = null;
          }
          // Optional pair: an older library without text chat still
          // loads for prediction; chat reports unavailable.
          _ChatDart? chatFn;
          _ModelInfoDart? modelInfoFn;
          try {
            chatFn = lib.lookupFunction<_ChatNative, _ChatDart>(
              'mmte_chat_json',
            );
            modelInfoFn = lib.lookupFunction<_ModelInfoNative, _ModelInfoDart>(
              'mmte_model_info_json',
            );
          } catch (_) {
            chatFn = null;
            modelInfoFn = null;
          }
          // Optional: an older library without text training
          // still loads for prediction/chat; training reports
          // unavailable.
          _TrainTextNative? trainTextFn;
          try {
            trainTextFn = lib
                .lookupFunction<_TrainTextNative, _TrainTextNative>(
                  'mmte_train_text_json',
                );
          } catch (_) {
            trainTextFn = null;
          }
          _cached = RustEngine._(
            predictFn,
            freeFn,
            version,
            exportGgufFn,
            freeBytesFn,
            chatFn,
            modelInfoFn,
            trainTextFn,
          );
          return _cached;
        } catch (_) {
          // Missing library / missing symbol: try next candidate,
          // then fall back to the Dart engine.
          continue;
        }
      }
    } catch (_) {
      // Platform check itself failed: Dart fallback.
    }
    return null;
  }

  /// Test hook: forget the cached load attempt.
  static void resetForTest() {
    _cached = null;
    _triedLoad = false;
  }

  /// Predict via Rust. Returns null on any failure (caller falls back
  /// to the Dart engine for this prediction).
  RustPrediction? predict(String modelJson, List<double> features) {
    Pointer<Utf8>? modelPtr;
    Pointer<Utf8>? featuresPtr;
    Pointer<Utf8>? resultPtr;
    try {
      modelPtr = modelJson.toNativeUtf8();
      featuresPtr = encodeFeatures(features).toNativeUtf8();
      resultPtr = _predict(modelPtr, featuresPtr);
      if (resultPtr == nullptr) return null;
      return parseRustPrediction(resultPtr.toDartString());
    } catch (_) {
      return null;
    } finally {
      if (resultPtr != null && resultPtr != nullptr) _free(resultPtr);
      if (modelPtr != null) calloc.free(modelPtr);
      if (featuresPtr != null) calloc.free(featuresPtr);
    }
  }

  /// True when this library build can export GGUF.
  bool get canExportGguf => _exportGguf != null && _freeBytes != null;

  /// Export [modelJson] as GGUF v3 bytes via Rust. Returns null when
  /// the library has no GGUF symbol (older build), the model is
  /// rejected, or anything fails — the caller then points the user
  /// at JSON save, which always works.
  Uint8List? exportGguf(String modelJson) {
    final exportFn = _exportGguf;
    final freeBytes = _freeBytes;
    if (exportFn == null || freeBytes == null) return null;
    Pointer<Utf8>? modelPtr;
    Pointer<Size>? lenPtr;
    Pointer<Uint8>? resultPtr;
    var resultLen = 0;
    try {
      modelPtr = modelJson.toNativeUtf8();
      lenPtr = calloc<Size>();
      resultPtr = exportFn(modelPtr, lenPtr);
      if (resultPtr == nullptr) return null;
      resultLen = lenPtr.value;
      if (resultLen <= 0) return null;
      // Copy out before freeing the native buffer.
      final bytes = Uint8List.fromList(resultPtr.asTypedList(resultLen));
      return isGgufBytes(bytes) ? bytes : null;
    } catch (_) {
      return null;
    } finally {
      if (resultPtr != null && resultPtr != nullptr) {
        freeBytes(resultPtr, resultLen);
      }
      if (modelPtr != null) calloc.free(modelPtr);
      if (lenPtr != null) calloc.free(lenPtr);
    }
  }

  @override
  String get label => 'Rust engine $version';

  /// True when this library build can chat with text GGUF models.
  @override
  bool get canChat => _chat != null && _modelInfo != null;

  /// Copy [modelBytes] into native memory, run [call] with the
  /// pointer + length, and return the reply JSON text (freeing the
  /// native reply string and the byte copy). Null on any failure.
  String? _callWithModelBytes(
    Uint8List modelBytes,
    Pointer<Utf8> Function(Pointer<Uint8> bytes, int len) call,
  ) {
    if (modelBytes.isEmpty) return null;
    Pointer<Uint8>? bytesPtr;
    Pointer<Utf8>? resultPtr;
    try {
      bytesPtr = calloc<Uint8>(modelBytes.length);
      bytesPtr.asTypedList(modelBytes.length).setAll(0, modelBytes);
      resultPtr = call(bytesPtr, modelBytes.length);
      if (resultPtr == nullptr) return null;
      return resultPtr.toDartString();
    } catch (_) {
      return null;
    } finally {
      if (resultPtr != null && resultPtr != nullptr) _free(resultPtr);
      if (bytesPtr != null) calloc.free(bytesPtr);
    }
  }

  /// Validate/describe a picked GGUF file via Rust. Null when this
  /// build has no chat symbols, the file is not a loadable Mm AI
  /// Train Engine model, or anything fails — the caller explains
  /// and stays in MLP mode. (The native error detail is available
  /// via [modelInfoError] when the UI wants to show it.)
  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    final infoFn = _modelInfo;
    if (infoFn == null) return null;
    final reply = _callWithModelBytes(modelBytes, infoFn);
    return reply == null ? null : parseRustModelInfo(reply);
  }

  /// Native error detail for a GGUF file [modelInfo] rejected, or
  /// null when there is none (valid model / no chat symbols).
  /// Re-runs the native info call; only used on the rejection path.
  @override
  String? modelInfoError(Uint8List modelBytes) {
    final infoFn = _modelInfo;
    if (infoFn == null) return null;
    final reply = _callWithModelBytes(modelBytes, infoFn);
    return reply == null ? null : parseRustError(reply);
  }

  /// Answer [question] with the text GGUF in [modelBytes] via Rust.
  /// Synchronous native call: the model is re-parsed from bytes and
  /// up to 80 tokens are generated on the calling isolate, so the
  /// UI shows a "thinking" state before calling. Any failure is an
  /// error result with a message the UI can show — never a throw.
  @override
  RustChatResult chat(Uint8List modelBytes, String question) {
    final chatFn = _chat;
    if (chatFn == null) {
      return const RustChatResult.failure(
        'text chat is unavailable in this Rust engine build',
      );
    }
    if (modelBytes.isEmpty) {
      return const RustChatResult.failure('text model file is empty');
    }
    Pointer<Utf8>? questionPtr;
    try {
      questionPtr = question.toNativeUtf8();
      final reply = _callWithModelBytes(
        modelBytes,
        (bytes, len) => chatFn(bytes, len, questionPtr!),
      );
      if (reply == null) {
        return const RustChatResult.failure('Rust engine chat call failed');
      }
      return parseRustChatReply(reply);
    } catch (_) {
      return const RustChatResult.failure('Rust engine chat call failed');
    } finally {
      if (questionPtr != null) calloc.free(questionPtr);
    }
  }

  /// True when this library build can train text models.
  @override
  bool get canTrainText => _trainText != null;

  /// Train a tiny GPT on Q&A / plain text via Rust
  /// (`mmte_train_text_json`). Synchronous native call that can
  /// take seconds to minutes — call it from a background isolate
  /// ([trainTextInIsolate]), never on the UI isolate. Any failure
  /// is an error result with a message the UI can show.
  @override
  RustTextTrainResult trainText(String inputJson) {
    final trainFn = _trainText;
    if (trainFn == null) {
      return const RustTextTrainResult.failure(
        'text training is unavailable in this Rust engine build',
      );
    }
    Pointer<Utf8>? inputPtr;
    Pointer<Utf8>? resultPtr;
    try {
      inputPtr = inputJson.toNativeUtf8();
      resultPtr = trainFn(inputPtr);
      if (resultPtr == nullptr) {
        return const RustTextTrainResult.failure(
          'Rust engine text training call failed',
        );
      }
      return parseRustTextTrainReply(resultPtr.toDartString());
    } catch (_) {
      return const RustTextTrainResult.failure(
        'Rust engine text training call failed',
      );
    } finally {
      if (resultPtr != null && resultPtr != nullptr) _free(resultPtr);
      if (inputPtr != null) calloc.free(inputPtr);
    }
  }
}
