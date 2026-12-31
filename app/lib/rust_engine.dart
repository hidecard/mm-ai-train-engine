/// Optional Rust engine via dart:ffi — an enhancement, never a
/// single point of failure.
///
/// If the native library (`libmm_ai_train_engine.so` / `.dylib` /
/// `mm_ai_train_engine.dll`; on iOS the statically linked
/// `libmm_ai_train_engine.a`, looked up in the process image) is
/// missing or fails to load for any reason, [RustEngine.tryLoad]
/// returns null and the app keeps using its pure-Dart engine
/// exactly as before. Every FFI call is wrapped:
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
///   char* mmte_chat_with_sampling_json(
///                        const unsigned char* model_bytes,
///                        size_t model_len,
///                        const char* question,
///                        const char* options_json); // caller frees
///     // options_json: {"temperature":0.7,"top_k":40,
///     // "top_p":1.0,"repetition_penalty":1.0,"tokens":80,
///     // "seed":42}, every field optional; same
///     // {"answer":...}/{"error":...} reply as mmte_chat_json
///   char* mmte_model_info_json(const unsigned char* model_bytes,
///                              size_t model_len); // caller frees
///   char* mmte_train_text_json(const char* input_json); // caller frees
///   char* mmte_train_image_json(const char* input_json); // caller frees
///   char* mmte_predict_image_json(const unsigned char* model_bytes,
///                                 size_t model_len,
///                                 const char* image_base64); // caller frees
///   char* mmte_train_audio_json(const char* input_json); // caller frees
///   char* mmte_predict_audio_json(const char* input_json); // caller frees
///   char* mmte_train_forecast_json(const char* input_json); // caller frees
///   char* mmte_predict_forecast_json(const char* input_json); // caller frees
///   char* mmte_tune_json(const char* input_json); // caller frees
///   char* mmte_cv_json(const char* input_json); // caller frees
///   char* mmte_train_ensemble_json(const char* input_json);
///     // caller frees
///   char* mmte_predict_ensemble_json(const unsigned char* bytes,
///                                    size_t len,
///                                    const char* features_json);
///     // caller frees
///   char* mmte_predict_ensemble_base64_json(const char* input_json);
///     // caller frees
///   char* mmte_explain_json(const char* input_json); // caller frees
///   char* mmte_explain_ensemble_json(const char* input_json);
///     // caller frees; same request/reply as mmte_explain_json,
///     // its presence marks ensemble-explain support
///   char* mmte_evaluate_json(const char* input_json); // caller frees
///     // explain-shaped request (model_json or model_gguf_base64
///     // ensemble bundle + csv + label, optional reference_csv
///     // for feature drift), metrics reply; its presence marks
///     // evaluate support for both model kinds
///
/// The GGUF export pair, the chat pair, the text-training entry
/// point, the image train/predict pair, the audio train/predict
/// pair, the forecast train/predict pair, the CSV tune entry
/// point and the CSV cross-validation / ensemble entry points
/// are looked up
/// optionally: an older native library without them still
/// predicts, GGUF export reports unavailable (null) so the UI
/// can point at JSON save, and text Q&A / text training / image
/// training / image prediction / audio training / audio
/// prediction / forecast training / forecast prediction / tune /
/// cross-validation / ensemble training / ensemble prediction /
/// explain / ensemble explain / evaluate
/// report
/// unavailable so the UI can explain instead of failing
/// silently. Text chat, text training, the image CNN, audio
/// classification, forecast training/prediction, tune,
/// cross-validation, ensemble training/prediction, explain and
/// evaluate
/// have no pure-Dart fallback — they only run in Rust —
/// so the Bot page keeps its MLP flow and the Train page keeps
/// its CSV flow, each showing a clear message when the Rust
/// build is absent.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show File, Platform;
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
typedef _ChatWithSamplingNative =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      Size modelLen,
      Pointer<Utf8> question,
      Pointer<Utf8> optionsJson,
    );
typedef _ChatWithSamplingDart =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      int modelLen,
      Pointer<Utf8> question,
      Pointer<Utf8> optionsJson,
    );
typedef _ModelInfoNative =
    Pointer<Utf8> Function(Pointer<Uint8> modelBytes, Size modelLen);
typedef _ModelInfoDart =
    Pointer<Utf8> Function(Pointer<Uint8> modelBytes, int modelLen);
typedef _TrainTextNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _TrainImageNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _PredictImageNative =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      Size modelLen,
      Pointer<Utf8> imageBase64,
    );
typedef _PredictImageDart =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      int modelLen,
      Pointer<Utf8> imageBase64,
    );
typedef _TrainAudioNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _PredictAudioNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _TrainForecastNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _PredictForecastNative =
    Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _TuneNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _CvNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _TrainEnsembleNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _PredictEnsembleNative =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      Size modelLen,
      Pointer<Utf8> featuresJson,
    );
typedef _PredictEnsembleDart =
    Pointer<Utf8> Function(
      Pointer<Uint8> modelBytes,
      int modelLen,
      Pointer<Utf8> featuresJson,
    );
typedef _PredictEnsembleBase64Native =
    Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _ExplainNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);
typedef _EvaluateNative = Pointer<Utf8> Function(Pointer<Utf8> inputJson);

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
    this.classes = const [],
    this.inputSize,
    this.window,
    this.horizon,
    this.columns = const [],
    this.target,
    this.features = const [],
    this.outputs = const [],
    this.members,
    this.task,
  });

  /// "text" | "mlp" | "image" | "audio" | "forecast" |
  /// "ensemble".
  final String kind;

  /// Model name from the file (e.g. "tiny GPT text model").
  final String name;

  /// GGUF `general.architecture` (e.g. "mmte-gpt").
  final String architecture;

  /// True only for text (tiny GPT) models that can chat.
  final bool isText;

  /// Class names for classification models (image CNN / audio /
  /// MLP), in output order; empty when the reply carries none.
  final List<String> classes;

  /// Square grayscale input size for image (CNN) models, else
  /// null.
  final int? inputSize;

  /// Past values a forecast model looks at / next values it
  /// forecasts, for forecast models; else null.
  final int? window;
  final int? horizon;

  /// Column names a forecast model was trained on, in row
  /// order (target first for models trained in this app), from
  /// the model-info reply's `columns`. Empty for univariate
  /// models from older engine builds (no column metadata) and
  /// for non-forecast models.
  final List<String> columns;

  /// Forecast target column name (`target` in the reply), or
  /// null when the reply carries none.
  final String? target;

  /// Feature names in input order (ensemble / MLP info), empty
  /// when the reply carries none.
  final List<String> features;

  /// Regression output names (ensemble / MLP info), empty for
  /// classification or when the reply carries none.
  final List<String> outputs;

  /// Member count for ensemble bundles, else null.
  final int? members;

  /// "classification" | "regression" when the reply carries it.
  final String? task;

  /// True only for image (tiny CNN) models that can predict
  /// images.
  bool get isImage => kind == 'image';

  /// True only for audio classification models that can predict
  /// .wav files.
  bool get isAudio => kind == 'audio';

  /// True only for forecast (time-series) models, which can
  /// predict the next [horizon] values from the last [window]
  /// values on the Bot page.
  bool get isForecast => kind == 'forecast';

  /// True for forecast models trained on more than one column:
  /// the Bot page then asks for one multi-column row per line
  /// instead of a flat list of recent values.
  bool get isMultivariateForecast => isForecast && columns.length > 1;

  /// True only for ensemble GGUF bundles, which predict from
  /// feature values on the Bot page.
  bool get isEnsemble => kind == 'ensemble';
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
  final classesRaw = decoded['classes'];
  final inputSizeRaw = decoded['input_size'];
  final windowRaw = decoded['window'];
  final horizonRaw = decoded['horizon'];
  // Forecast column metadata: absent on older builds (univariate,
  // columns stays empty). Present but malformed = reject the info
  // rather than guess a row layout for prediction.
  final columnsRaw = decoded['columns'];
  if (columnsRaw != null &&
      (columnsRaw is! List ||
          columnsRaw.any((c) => c is! String || c.trim().isEmpty))) {
    return null;
  }
  final targetRaw = decoded['target'];
  if (targetRaw != null && (targetRaw is! String || targetRaw.trim().isEmpty)) {
    return null;
  }
  // Ensemble (and MLP) feature/output/member metadata: absent on
  // older builds; present but malformed = reject rather than
  // build a wrong feature form.
  List<String>? stringList(Object? value) {
    if (value == null) return const [];
    if (value is! List || value.any((c) => c is! String || c.trim().isEmpty)) {
      return null;
    }
    return [for (final c in value) (c as String).trim()];
  }

  final features = stringList(decoded['features']);
  final outputs = stringList(decoded['outputs']);
  final membersRaw = decoded['members'];
  final taskRaw = decoded['task'];
  if (features == null ||
      outputs == null ||
      (membersRaw != null &&
          (membersRaw is! num || membersRaw < 1 || membersRaw % 1 != 0)) ||
      // Other kinds carry their own task names (e.g.
      // "image-classification"); only the shape is checked.
      (taskRaw != null && (taskRaw is! String || taskRaw.trim().isEmpty))) {
    return null;
  }
  return RustModelInfo(
    kind: kind,
    name: name,
    architecture: architecture,
    isText: isText,
    classes: classesRaw is List
        ? [
            for (final c in classesRaw)
              if (c is String) c,
          ]
        : const [],
    inputSize: inputSizeRaw is num ? inputSizeRaw.toInt() : null,
    window: windowRaw is num && windowRaw > 0 ? windowRaw.toInt() : null,
    horizon: horizonRaw is num && horizonRaw > 0 ? horizonRaw.toInt() : null,
    columns: columnsRaw is List
        ? [for (final c in columnsRaw) (c as String).trim()]
        : const [],
    target: targetRaw is String ? targetRaw.trim() : null,
    features: features,
    outputs: outputs,
    members: membersRaw is num ? membersRaw.toInt() : null,
    task: taskRaw is String ? taskRaw : null,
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
  const RustChatResult({this.answer, this.error, this.samplingApplied});
  const RustChatResult.failure(String message)
    : answer = null,
      error = message,
      samplingApplied = null;

  final String? answer;
  final String? error;

  /// Whether the reply controls were actually applied: true
  /// when `mmte_chat_with_sampling_json` ran, false when an
  /// older engine without that symbol answered with its fixed
  /// defaults instead, null when unknown (plain chat / parse).
  /// The UI must never claim controls applied when this is
  /// false.
  final bool? samplingApplied;

  bool get ok => error == null;
}

/// Reply controls for text Q&A (`mmte_chat_with_sampling_json`
/// options). The defaults are exactly the fixed
/// `mmte_chat_json` behaviour — temperature 0.7, top-k 40,
/// top-p 1.0 (off), repetition penalty 1.0 (off) — so an
/// untouched control panel answers exactly as before.
class ChatSamplingOptions {
  const ChatSamplingOptions({
    this.temperature = 0.7,
    this.topK = 40,
    this.topP = 1.0,
    this.repetitionPenalty = 1.0,
    this.tokens,
    this.seed,
  });

  /// The untouched defaults (see class doc).
  static const defaults = ChatSamplingOptions();

  /// 0 = most predictable, higher = more varied.
  final double temperature;

  /// Keep only the k likeliest next tokens; 0 = off.
  final int topK;

  /// Nucleus cutoff 0..1; 1.0 = off.
  final double topP;

  /// Penalize repeating tokens; 1.0 = off.
  final double repetitionPenalty;

  /// Optional reply length cap / seed (not exposed in the UI;
  /// null = engine default).
  final int? tokens;
  final int? seed;

  bool get isDefault => this == defaults;

  ChatSamplingOptions copyWith({
    double? temperature,
    int? topK,
    double? topP,
    double? repetitionPenalty,
    int? tokens,
    int? seed,
  }) => ChatSamplingOptions(
    temperature: temperature ?? this.temperature,
    topK: topK ?? this.topK,
    topP: topP ?? this.topP,
    repetitionPenalty: repetitionPenalty ?? this.repetitionPenalty,
    tokens: tokens ?? this.tokens,
    seed: seed ?? this.seed,
  );

  @override
  bool operator ==(Object other) =>
      other is ChatSamplingOptions &&
      other.temperature == temperature &&
      other.topK == topK &&
      other.topP == topP &&
      other.repetitionPenalty == repetitionPenalty &&
      other.tokens == tokens &&
      other.seed == seed;

  @override
  int get hashCode =>
      Object.hash(temperature, topK, topP, repetitionPenalty, tokens, seed);
}

/// Encode [options] as the `options_json` argument of
/// `mmte_chat_with_sampling_json`:
/// `{"temperature":0.7,"top_k":40,"top_p":1.0,
/// "repetition_penalty":1.0}` plus `tokens`/`seed` only when
/// set. Pure, unit-testable.
String encodeChatSamplingOptions(ChatSamplingOptions options) => jsonEncode({
  'temperature': options.temperature,
  'top_k': options.topK,
  'top_p': options.topP,
  'repetition_penalty': options.repetitionPenalty,
  if (options.tokens != null) 'tokens': options.tokens,
  if (options.seed != null) 'seed': options.seed,
});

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
    this.arch = 'mmte',
  }) : error = null;

  const RustTextTrainResult.failure(String message)
    : lossFirst = 0,
      lossLast = 0,
      epochs = 0,
      pairs = 0,
      documents = 0,
      ggufBytes = null,
      arch = 'mmte',
      error = message;

  final double lossFirst;
  final double lossLast;

  /// Epochs actually run (the native side clamps to its limits).
  final int epochs;

  /// Q&A records trained on (0 for plain text).
  final int pairs;

  /// Documents trained on (Q&A records + plain-text records).
  final int documents;

  /// Trained text GGUF bytes (`mmte-gpt` or `llama` architecture,
  /// see [arch]), or null on failure.
  final Uint8List? ggufBytes;

  /// Architecture actually trained, echoed by the native reply:
  /// `'mmte'` (default tiny GPT) or `'llama'` (llama-architecture
  /// GGUF). Replies from older native builds carry no `arch` field
  /// and parse as `'mmte'`, which is what those builds train — the
  /// Train page compares this with the requested arch so a llama
  /// request on an old engine is an honest error, never a silently
  /// mislabelled mmte model.
  final String arch;

  final String? error;

  bool get ok => error == null && ggufBytes != null;
}

/// Encode one `mmte_train_text_json` request. [format] is `'qa'`
/// (JSONL `{"question","answer"}` lines) or `'text'` (one
/// plain-text document). [arch] is `'mmte'` (default tiny GPT) or
/// `'llama'` (llama-architecture GGUF); left null it is not sent
/// and the native side defaults to `'mmte'`.
/// Hyper-parameters left null use the
/// native small on-device defaults (epochs 60, d_model 64,
/// 2 layers, context 64, merges 256, lr 0.005, seed 42); the
/// native side clamps everything to its documented limits.
/// Pure function so the request shape is unit-testable.
String encodeTextTrainRequest({
  required String data,
  required String format,
  String? arch,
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
    'arch': ?arch,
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
  final arch = decoded['arch'];
  return RustTextTrainResult(
    lossFirst: lossFirst.toDouble(),
    lossLast: lossLast.toDouble(),
    epochs: epochs.toInt(),
    pairs: pairs.toInt(),
    documents: documents is num ? documents.toInt() : pairs.toInt(),
    ggufBytes: ggufBytes,
    // Absent (older native build) = mmte, what those builds train.
    arch: arch is String ? arch : 'mmte',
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

/// One labelled class of training images for
/// `mmte_train_image_json`: a user-chosen [name] and the raw
/// file bytes of its images (PNG/JPEG/PGM/PPM — the Rust side
/// sniffs the format from the bytes).
class ImageClassData {
  const ImageClassData({required this.name, required this.images});

  final String name;
  final List<Uint8List> images;
}

/// One epoch of an image training run, from the reply history.
class RustImageEpoch {
  const RustImageEpoch({
    required this.epoch,
    required this.loss,
    required this.accuracy,
  });

  final int epoch;
  final double loss;

  /// Train accuracy of that epoch (0..1).
  final double accuracy;
}

/// Result of one on-device image training run
/// (`mmte_train_image_json`): on success the loss went
/// [lossFirst] -> [lossLast] and train accuracy
/// [accuracyFirst] -> [accuracyLast] over [epochs] epochs on
/// [images] images in [classes] ([classCounts] per class), and
/// [ggufBytes] is the trained image GGUF, ready for Save GGUF /
/// Use in Bot. [validationAccuracy] is held-out accuracy, or
/// null when no class had the 5+ images a validation split
/// needs. On failure [error] says why (bad images, over the
/// on-device limits, or no Rust engine build in this install).
class RustImageTrainResult {
  const RustImageTrainResult({
    required this.lossFirst,
    required this.lossLast,
    required this.accuracyFirst,
    required this.accuracyLast,
    required this.validationAccuracy,
    required this.epochs,
    required this.images,
    required this.classes,
    required this.classCounts,
    required this.inputSize,
    required this.history,
    required this.ggufBytes,
  }) : error = null;

  const RustImageTrainResult.failure(String message)
    : lossFirst = 0,
      lossLast = 0,
      accuracyFirst = 0,
      accuracyLast = 0,
      validationAccuracy = null,
      epochs = 0,
      images = 0,
      classes = const [],
      classCounts = const [],
      inputSize = 0,
      history = const [],
      ggufBytes = null,
      error = message;

  final double lossFirst;
  final double lossLast;

  /// Train accuracy (0..1) of the first / final epoch.
  final double accuracyFirst;
  final double accuracyLast;

  /// Held-out validation accuracy (0..1), or null when no
  /// validation split was possible.
  final double? validationAccuracy;

  /// Epochs actually run (the native side clamps to its limits).
  final int epochs;

  /// Total images trained on (train + validation).
  final int images;

  /// Class names in model output order.
  final List<String> classes;

  /// Image count per class, same order as [classes].
  final List<int> classCounts;

  /// Square grayscale input size the CNN was trained at.
  final int inputSize;

  /// Per-epoch loss/accuracy history.
  final List<RustImageEpoch> history;

  /// Trained image GGUF bytes (`mmte-cnn`), or null on failure.
  final Uint8List? ggufBytes;

  final String? error;

  bool get ok => error == null && ggufBytes != null;
}

/// Encode one `mmte_train_image_json` request. Images cross as
/// raw base64 file bytes. Hyper-parameters left null use the
/// native small on-device defaults (epochs 30, image_size 16,
/// channels 8/16, batch_size 32, lr 0.005, val_split 0.2,
/// seed 42); the native side clamps everything to its
/// documented limits and rejects over-limit data with a clear
/// error. Pure function so the request shape is unit-testable.
String encodeImageTrainRequest({
  required List<ImageClassData> classes,
  int? epochs,
  int? imageSize,
  int? channels1,
  int? channels2,
  int? batchSize,
  double? lr,
  double? valSplit,
  int? seed,
}) {
  return jsonEncode({
    'classes': [
      for (final c in classes)
        {
          'name': c.name,
          'images': [for (final image in c.images) base64Encode(image)],
        },
    ],
    'epochs': ?epochs,
    'image_size': ?imageSize,
    'channels1': ?channels1,
    'channels2': ?channels2,
    'batch_size': ?batchSize,
    'lr': ?lr,
    'val_split': ?valSplit,
    'seed': ?seed,
  });
}

/// Parse the JSON reply from `mmte_train_image_json`
/// (`{"ok":true,"loss_first":...,"classes":[...],
/// "gguf_base64":"..."}` or `{"ok":false,"error":"..."}`).
/// Malformed replies, non-finite numbers and a payload that is
/// not really GGUF become an error result, never a crash.
/// Pure, unit-testable.
RustImageTrainResult parseRustImageTrainReply(String jsonText) {
  const malformed = RustImageTrainResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustImageTrainResult.failure(
      error is String ? error : 'image training failed in Rust engine',
    );
  }
  double? finiteNum(Object? value) =>
      (value is num && value.isFinite) ? value.toDouble() : null;
  final lossFirst = finiteNum(decoded['loss_first']);
  final lossLast = finiteNum(decoded['loss_last']);
  final accuracyFirst = finiteNum(decoded['accuracy_first']);
  final accuracyLast = finiteNum(decoded['accuracy_last']);
  final validationRaw = decoded['validation_accuracy'];
  final validationAccuracy = validationRaw == null
      ? null
      : finiteNum(validationRaw);
  final epochs = decoded['epochs'];
  final images = decoded['images'];
  final inputSize = decoded['input_size'];
  final classesRaw = decoded['classes'];
  final countsRaw = decoded['class_counts'];
  final historyRaw = decoded['history'];
  final ggufBase64 = decoded['gguf_base64'];
  if (lossFirst == null ||
      lossLast == null ||
      accuracyFirst == null ||
      accuracyLast == null ||
      (validationRaw != null && validationAccuracy == null) ||
      epochs is! num ||
      images is! num ||
      inputSize is! num ||
      classesRaw is! List ||
      classesRaw.length < 2 ||
      classesRaw.any((c) => c is! String) ||
      countsRaw is! List ||
      countsRaw.length != classesRaw.length ||
      countsRaw.any((n) => n is! num) ||
      historyRaw is! List ||
      ggufBase64 is! String) {
    return malformed;
  }
  final history = <RustImageEpoch>[];
  for (final entry in historyRaw) {
    if (entry is! Map<String, dynamic>) return malformed;
    final epoch = entry['epoch'];
    final loss = finiteNum(entry['loss']);
    final accuracy = finiteNum(entry['accuracy']);
    if (epoch is! num || loss == null || accuracy == null) {
      return malformed;
    }
    history.add(
      RustImageEpoch(epoch: epoch.toInt(), loss: loss, accuracy: accuracy),
    );
  }
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufBase64);
  } on FormatException {
    return malformed;
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustImageTrainResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  return RustImageTrainResult(
    lossFirst: lossFirst,
    lossLast: lossLast,
    accuracyFirst: accuracyFirst,
    accuracyLast: accuracyLast,
    validationAccuracy: validationAccuracy,
    epochs: epochs.toInt(),
    images: images.toInt(),
    classes: [for (final c in classesRaw) c as String],
    classCounts: [for (final n in countsRaw) (n as num).toInt()],
    inputSize: inputSize.toInt(),
    history: history,
    ggufBytes: ggufBytes,
  );
}

/// Runs one image training request and returns its result.
/// Injectable so widget tests can fake training without a native
/// library; the default ([trainImageInIsolate]) runs the real
/// Rust training in a background isolate so the UI never freezes.
typedef ImageTrainRunner =
    Future<RustImageTrainResult> Function(String inputJson);

/// Default [ImageTrainRunner]: load the Rust engine *inside* a
/// background isolate (statics are per-isolate, so the native
/// library is opened there) and train there. The synchronous
/// native training can take seconds to minutes on a phone; the
/// UI isolate stays free to paint progress. No native library /
/// older build without `mmte_train_image_json` = a failure
/// result the UI explains — there is no fake Dart CNN fallback.
Future<RustImageTrainResult> trainImageInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTrainImage) {
      return const RustImageTrainResult.failure(
        'image training is unavailable in this Rust engine build',
      );
    }
    return engine.trainImage(inputJson);
  });
}

/// Result of one image prediction (`mmte_predict_image_json`):
/// on success [predicted] is the winning class and
/// [probabilities] holds every class's probability in [classes]
/// order (summing to ~1). On failure [error] says why.
class RustImagePredictResult {
  const RustImagePredictResult({
    required this.classes,
    required this.probabilities,
    required this.predicted,
    required this.predictedIndex,
  }) : error = null;

  const RustImagePredictResult.failure(String message)
    : classes = const [],
      probabilities = const [],
      predicted = '',
      predictedIndex = -1,
      error = message;

  final List<String> classes;
  final List<double> probabilities;
  final String predicted;
  final int predictedIndex;
  final String? error;

  bool get ok => error == null;
}

/// Parse the JSON reply from `mmte_predict_image_json`
/// (`{"ok":true,"classes":[...],"probabilities":[...],
/// "predicted":"..."}` or `{"ok":false,"error":"..."}`).
/// Malformed replies become an error result, never a crash.
/// Pure, unit-testable.
RustImagePredictResult parseRustImagePredictReply(String jsonText) {
  const malformed = RustImagePredictResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustImagePredictResult.failure(
      error is String ? error : 'image prediction failed in Rust engine',
    );
  }
  final classesRaw = decoded['classes'];
  final probsRaw = decoded['probabilities'];
  final predicted = decoded['predicted'];
  final predictedIndex = decoded['predicted_index'];
  if (classesRaw is! List ||
      classesRaw.isEmpty ||
      classesRaw.any((c) => c is! String) ||
      probsRaw is! List ||
      probsRaw.length != classesRaw.length ||
      probsRaw.any((p) => p is! num || !p.isFinite) ||
      predicted is! String ||
      predictedIndex is! num) {
    return malformed;
  }
  return RustImagePredictResult(
    classes: [for (final c in classesRaw) c as String],
    probabilities: [for (final p in probsRaw) (p as num).toDouble()],
    predicted: predicted,
    predictedIndex: predictedIndex.toInt(),
  );
}

/// Image prediction engine for the Bot page. [RustEngine] is
/// the real implementation (native library); widget tests
/// inject a fake so image mode is testable without the library.
abstract interface class ImageEngine {
  /// Chip label naming the engine that will predict.
  String get label;

  /// True when this engine build can actually predict images
  /// (the native library carries `mmte_predict_image_json`).
  bool get canPredictImage;

  /// Validate/describe GGUF [modelBytes], or null when the file
  /// is not a loadable Mm AI Train Engine model (or info is
  /// unavailable in this build). See [modelInfoError] for detail.
  RustModelInfo? modelInfo(Uint8List modelBytes);

  /// Why [modelInfo] rejected [modelBytes], for display, or null
  /// when there is no detail (valid model / info unavailable).
  String? modelInfoError(Uint8List modelBytes);

  /// Predict the class of [imageBytes] (raw PNG/JPEG/PGM/PPM
  /// file bytes) with the image GGUF in [modelBytes]. The model
  /// bytes are passed on every call (the FFI surface is
  /// stateless), so the caller keeps owning the file's bytes.
  RustImagePredictResult predictImage(
    Uint8List modelBytes,
    Uint8List imageBytes,
  );
}

/// One labelled class of training audio for
/// `mmte_train_audio_json`: a user-chosen [name] and the raw
/// .wav file bytes of its clips.
class AudioClassData {
  const AudioClassData({required this.name, required this.files});

  final String name;
  final List<Uint8List> files;
}

/// Result of one on-device audio training run
/// (`mmte_train_audio_json`): on success [loss] / [accuracy]
/// are the final training metrics over [classes] and
/// [ggufBytes] is the trained audio GGUF, ready for Save GGUF /
/// Use in Bot. On failure [error] says why (bad .wav data, over
/// the on-device limits, or no Rust engine build in this
/// install).
class RustAudioTrainResult {
  const RustAudioTrainResult({
    required this.loss,
    required this.accuracy,
    required this.classes,
    required this.ggufBytes,
  }) : error = null;

  const RustAudioTrainResult.failure(String message)
    : loss = 0,
      accuracy = 0,
      classes = const [],
      ggufBytes = null,
      error = message;

  final double loss;

  /// Final train accuracy (0..1).
  final double accuracy;

  /// Class names in model output order.
  final List<String> classes;

  /// Trained audio GGUF bytes, or null on failure.
  final Uint8List? ggufBytes;

  final String? error;

  bool get ok => error == null && ggufBytes != null;
}

/// Encode one `mmte_train_audio_json` request:
/// `{"classes":[{"name":"cat","files_b64":["<wav b64>",...]}],
/// "epochs":60,"hidden":[32]}`. .wav files cross as raw base64
/// file bytes. Pure function so the request shape is
/// unit-testable.
String encodeAudioTrainRequest({
  required List<AudioClassData> classes,
  int epochs = 60,
  List<int> hidden = const [32],
}) {
  return jsonEncode({
    'classes': [
      for (final c in classes)
        {
          'name': c.name,
          'files_b64': [for (final file in c.files) base64Encode(file)],
        },
    ],
    'epochs': epochs,
    'hidden': hidden,
  });
}

/// GGUF payload of a train reply: the audio/forecast contract
/// names it `gguf_b64`; `gguf_base64` (the text/image spelling)
/// is also accepted so an engine build using either spelling
/// still parses. Null when absent/not a string.
String? _ggufB64Of(Map<String, dynamic> decoded) {
  final value = decoded['gguf_b64'] ?? decoded['gguf_base64'];
  return value is String ? value : null;
}

/// Parse the JSON reply from `mmte_train_audio_json`
/// (`{"ok":true,"loss":...,"accuracy":...,"classes":[...],
/// "gguf_b64":"..."}` or `{"ok":false,"error":"..."}`).
/// Malformed replies, non-finite numbers and a payload that is
/// not really GGUF become an error result, never a crash.
/// Pure, unit-testable.
RustAudioTrainResult parseRustAudioTrainReply(String jsonText) {
  const malformed = RustAudioTrainResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustAudioTrainResult.failure(
      error is String ? error : 'audio training failed in Rust engine',
    );
  }
  final loss = decoded['loss'];
  final accuracy = decoded['accuracy'];
  final classesRaw = decoded['classes'];
  final ggufB64 = _ggufB64Of(decoded);
  if (loss is! num ||
      !loss.isFinite ||
      accuracy is! num ||
      !accuracy.isFinite ||
      classesRaw is! List ||
      classesRaw.length < 2 ||
      classesRaw.any((c) => c is! String) ||
      ggufB64 == null) {
    return malformed;
  }
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufB64);
  } on FormatException {
    return malformed;
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustAudioTrainResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  return RustAudioTrainResult(
    loss: loss.toDouble(),
    accuracy: accuracy.toDouble(),
    classes: [for (final c in classesRaw) c as String],
    ggufBytes: ggufBytes,
  );
}

/// Runs one audio training request and returns its result.
/// Injectable so widget tests can fake training without a native
/// library; the default ([trainAudioInIsolate]) runs the real
/// Rust training in a background isolate so the UI never freezes.
typedef AudioTrainRunner =
    Future<RustAudioTrainResult> Function(String inputJson);

/// Default [AudioTrainRunner]: load the Rust engine *inside* a
/// background isolate (statics are per-isolate, so the native
/// library is opened there) and train there. No native library /
/// older build without `mmte_train_audio_json` = a failure
/// result the UI explains — there is no fake Dart audio fallback.
Future<RustAudioTrainResult> trainAudioInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTrainAudio) {
      return const RustAudioTrainResult.failure(
        'audio training is unavailable in this Rust engine build',
      );
    }
    return engine.trainAudio(inputJson);
  });
}

/// Result of one audio prediction (`mmte_predict_audio_json`):
/// on success [label] is the winning class and [probabilities]
/// holds every class's probability in [classes] order (summing
/// to ~1). On failure [error] says why.
class RustAudioPredictResult {
  const RustAudioPredictResult({
    required this.label,
    required this.classes,
    required this.probabilities,
  }) : error = null;

  const RustAudioPredictResult.failure(String message)
    : label = '',
      classes = const [],
      probabilities = const [],
      error = message;

  final String label;
  final List<String> classes;
  final List<double> probabilities;
  final String? error;

  bool get ok => error == null;

  /// Index of [label] in [classes], or -1 when absent.
  int get labelIndex => classes.indexOf(label);
}

/// Encode one `mmte_predict_audio_json` request:
/// `{"gguf_b64":"...","wav_b64":"..."}` — the model and the
/// .wav clip both cross as base64 inside the single JSON
/// argument. Pure function so the shape is unit-testable.
String encodeAudioPredictRequest({
  required Uint8List ggufBytes,
  required Uint8List wavBytes,
}) {
  return jsonEncode({
    'gguf_b64': base64Encode(ggufBytes),
    'wav_b64': base64Encode(wavBytes),
  });
}

/// Parse the JSON reply from `mmte_predict_audio_json`
/// (`{"ok":true,"label":"cat","classes":[...],
/// "probabilities":[...]}` or `{"ok":false,"error":"..."}`).
/// Malformed replies become an error result, never a crash.
/// Pure, unit-testable.
RustAudioPredictResult parseRustAudioPredictReply(String jsonText) {
  const malformed = RustAudioPredictResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustAudioPredictResult.failure(
      error is String ? error : 'audio prediction failed in Rust engine',
    );
  }
  final classesRaw = decoded['classes'];
  final probsRaw = decoded['probabilities'];
  // Contract field is `label`; `predicted` (image spelling) is
  // also accepted.
  final label = decoded['label'] ?? decoded['predicted'];
  if (classesRaw is! List ||
      classesRaw.isEmpty ||
      classesRaw.any((c) => c is! String) ||
      probsRaw is! List ||
      probsRaw.length != classesRaw.length ||
      probsRaw.any((p) => p is! num || !p.isFinite) ||
      label is! String) {
    return malformed;
  }
  return RustAudioPredictResult(
    label: label,
    classes: [for (final c in classesRaw) c as String],
    probabilities: [for (final p in probsRaw) (p as num).toDouble()],
  );
}

/// Audio prediction engine for the Bot page. [RustEngine] is
/// the real implementation (native library); widget tests
/// inject a fake so audio mode is testable without the library.
abstract interface class AudioEngine {
  /// Chip label naming the engine that will predict.
  String get label;

  /// True when this engine build can actually predict audio
  /// (the native library carries `mmte_predict_audio_json`).
  bool get canPredictAudio;

  /// Validate/describe GGUF [modelBytes], or null when the file
  /// is not a loadable Mm AI Train Engine model (or info is
  /// unavailable in this build). See [modelInfoError] for detail.
  RustModelInfo? modelInfo(Uint8List modelBytes);

  /// Why [modelInfo] rejected [modelBytes], for display, or null
  /// when there is no detail (valid model / info unavailable).
  String? modelInfoError(Uint8List modelBytes);

  /// Predict the class of [wavBytes] (raw .wav file bytes) with
  /// the audio GGUF in [modelBytes]. The model bytes are passed
  /// on every call (the FFI surface is stateless), so the caller
  /// keeps owning the file's bytes.
  RustAudioPredictResult predictAudio(Uint8List modelBytes, Uint8List wavBytes);
}

/// Result of one on-device forecast training run
/// (`mmte_train_forecast_json`): on success [forecast] is the
/// next values after the series, [valMae] the held-out mean
/// absolute error and [naiveValMae] the naive (repeat-last)
/// baseline on the same split, and [ggufBytes] is the trained
/// forecast GGUF, ready for Save GGUF. On failure [error] says
/// why.
class RustForecastTrainResult {
  const RustForecastTrainResult({
    required this.valMae,
    required this.naiveValMae,
    required this.forecast,
    required this.ggufBytes,
    this.columns = const [],
    this.target,
  }) : error = null;

  const RustForecastTrainResult.failure(String message)
    : valMae = 0,
      naiveValMae = 0,
      forecast = const [],
      ggufBytes = null,
      columns = const [],
      target = null,
      error = message;

  /// Held-out validation MAE of the trained model.
  final double valMae;

  /// Held-out validation MAE of the naive baseline.
  final double naiveValMae;

  /// Forecast values after the end of the series.
  final List<double> forecast;

  /// Trained forecast GGUF bytes, or null on failure.
  final Uint8List? ggufBytes;

  /// Columns the engine says it trained on (echo of the
  /// request's `columns`), in row order. Empty when the reply
  /// carries no echo — an older engine build that ignored the
  /// multivariate fields. The Train page compares this with
  /// the requested columns so an old engine's univariate model
  /// is never presented as a multivariate one.
  final List<String> columns;

  /// Target column the engine echoes, or null with no echo.
  final String? target;

  final String? error;

  bool get ok => error == null && ggufBytes != null;
}

/// Column names from a comma-separated field ("temp, rain"):
/// trimmed, empties dropped, order kept. Pure, unit-testable.
List<String> parseColumnNameList(String text) => [
  for (final part in text.split(','))
    if (part.trim().isNotEmpty) part.trim(),
];

/// The forecast column list for the Train page fields: the
/// [target] column first, then the [extraColumns] names in the
/// order typed. Both fields empty = univariate training and an
/// empty list (the legacy request shape). Extra columns without
/// a target, duplicate names, and purely numeric names (they
/// would be confused with data rows) throw [FormatException]
/// with a message the UI shows after its MY+EN prefix.
List<String> buildForecastColumns({
  required String target,
  required String extraColumns,
}) {
  final targetName = target.trim();
  final extras = parseColumnNameList(extraColumns);
  if (targetName.isEmpty && extras.isEmpty) return const [];
  if (targetName.isEmpty) {
    throw const FormatException(
      'extra columns need a target column name first',
    );
  }
  final columns = [targetName, ...extras];
  final seen = <String>{};
  for (final name in columns) {
    if (double.tryParse(name) != null) {
      throw FormatException(
        'column name "$name" is a number — use a name like "sales"',
      );
    }
    if (!seen.add(name.toLowerCase())) {
      throw FormatException('column name "$name" is repeated');
    }
  }
  return columns;
}

/// Parse multi-column forecast rows: one row per line, values
/// separated by commas/spaces/tabs, exactly [columnCount]
/// finite numbers per row, oldest row first. An optional first
/// header line naming [columns] (in any order) is recognised
/// and its order is undone, so a pasted CSV with a header row
/// works. Anything else throws [FormatException] naming the
/// offending line/token. Pure, unit-testable.
List<List<double>> parseForecastRows(
  String text, {
  required int columnCount,
  List<String> columns = const [],
}) {
  final rows = <List<double>>[];
  // order[i] = index in the pasted row of columns[i]; identity
  // unless a header line reorders the pasted columns.
  var order = [for (var i = 0; i < columnCount; i++) i];
  var firstLine = true;
  final lines = text.split('\n');
  for (var lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    final line = lines[lineIndex].trim();
    if (line.isEmpty) continue;
    final tokens = line
        .split(RegExp(r'[,\s;]+'))
        .where((t) => t.isNotEmpty)
        .toList();
    final values = [for (final t in tokens) double.tryParse(t)];
    if (values.any((v) => v == null || !v.isFinite)) {
      // A non-numeric first line can only be a header naming the
      // columns; anything else is a data error, said plainly.
      if (firstLine && columns.length == columnCount && columnCount > 0) {
        final lower = [for (final c in columns) c.toLowerCase()];
        final header = [for (final t in tokens) t.toLowerCase()];
        if (header.length == columnCount &&
            header.toSet().containsAll(lower) &&
            lower.toSet().containsAll(header)) {
          order = [for (final name in lower) header.indexOf(name)];
          firstLine = false;
          continue;
        }
      }
      final bad = tokens[values.indexWhere((v) => v == null || !v.isFinite)];
      throw FormatException(
        'line ${lineIndex + 1}: "$bad" is not a number — one row '
        'per line, $columnCount comma-separated values per row',
      );
    }
    firstLine = false;
    if (tokens.length != columnCount) {
      throw FormatException(
        'line ${lineIndex + 1} has ${tokens.length} value(s), '
        'expected $columnCount (one per column)',
      );
    }
    final row = [for (final v in values) v!];
    rows.add([for (final i in order) row[i]]);
  }
  return rows;
}

/// Encode one `mmte_train_forecast_json` request.
///
/// Univariate (legacy shape, unchanged):
/// `{"series":[1.0,...],"window":24,"horizon":6,"epochs":100,
/// "model":"mlp"}` — optionally with `"columns":["sales"],
/// "target":"sales"` naming the single column.
///
/// Multivariate ([rows] non-empty, one row per time step,
/// values in [columns] order, target first):
/// `{"rows":[[12.0,30.0],...],"columns":["sales","temp"],
/// "target":"sales","window":24,"horizon":6,"epochs":100,
/// "model":"mlp"}` — no `series` key, so an older engine
/// build that does not know `rows`/`columns` fails with an
/// error instead of silently training a univariate model.
/// The reply must echo `columns`/`target` (see
/// [RustForecastTrainResult.columns]).
/// Pure function so the request shape is unit-testable.
String encodeForecastTrainRequest({
  List<double> series = const [],
  List<List<double>> rows = const [],
  List<String> columns = const [],
  String? target,
  int window = 24,
  int horizon = 6,
  int epochs = 100,
  String model = 'mlp',
}) {
  return jsonEncode({
    if (rows.isNotEmpty) 'rows': rows else 'series': series,
    if (columns.isNotEmpty) 'columns': columns,
    if (target != null && target.trim().isNotEmpty) 'target': target.trim(),
    'window': window,
    'horizon': horizon,
    'epochs': epochs,
    'model': model,
  });
}

/// Parse the JSON reply from `mmte_train_forecast_json`
/// (`{"ok":true,"val_mae":...,"naive_val_mae":...,
/// "forecast":[...],"gguf_b64":"..."}` or
/// `{"ok":false,"error":"..."}`). Multivariate replies also
/// echo `"columns":[...],"target":"..."`; the echo is parsed
/// into the result (absent echo = empty columns, which the
/// Train page treats as an older engine). Malformed replies,
/// non-finite numbers and a payload that is not really GGUF
/// become an error result, never a crash. Pure, unit-testable.
RustForecastTrainResult parseRustForecastTrainReply(String jsonText) {
  const malformed = RustForecastTrainResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustForecastTrainResult.failure(
      error is String ? error : 'forecast training failed in Rust engine',
    );
  }
  final valMae = decoded['val_mae'];
  final naiveValMae = decoded['naive_val_mae'];
  final forecastRaw = decoded['forecast'];
  final ggufB64 = _ggufB64Of(decoded);
  final columnsRaw = decoded['columns'];
  final targetRaw = decoded['target'];
  if (valMae is! num ||
      !valMae.isFinite ||
      naiveValMae is! num ||
      !naiveValMae.isFinite ||
      forecastRaw is! List ||
      forecastRaw.isEmpty ||
      forecastRaw.any((v) => v is! num || !v.isFinite) ||
      ggufB64 == null ||
      (columnsRaw != null &&
          (columnsRaw is! List ||
              columnsRaw.any((c) => c is! String || c.trim().isEmpty))) ||
      (targetRaw != null &&
          (targetRaw is! String || targetRaw.trim().isEmpty))) {
    return malformed;
  }
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufB64);
  } on FormatException {
    return malformed;
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustForecastTrainResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  return RustForecastTrainResult(
    valMae: valMae.toDouble(),
    naiveValMae: naiveValMae.toDouble(),
    forecast: [for (final v in forecastRaw) (v as num).toDouble()],
    ggufBytes: ggufBytes,
    columns: columnsRaw is List
        ? [for (final c in columnsRaw) (c as String).trim()]
        : const [],
    target: targetRaw is String ? targetRaw.trim() : null,
  );
}

/// Runs one forecast training request and returns its result.
/// Injectable so widget tests can fake training without a native
/// library; the default ([trainForecastInIsolate]) runs the real
/// Rust training in a background isolate so the UI never freezes.
typedef ForecastTrainRunner =
    Future<RustForecastTrainResult> Function(String inputJson);

/// Default [ForecastTrainRunner]: load the Rust engine *inside*
/// a background isolate and train there. No native library /
/// older build without `mmte_train_forecast_json` = a failure
/// result the UI explains — there is no fake Dart fallback.
Future<RustForecastTrainResult> trainForecastInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTrainForecast) {
      return const RustForecastTrainResult.failure(
        'forecast training is unavailable in this Rust engine build',
      );
    }
    return engine.trainForecast(inputJson);
  });
}

/// Result of one forecast prediction
/// (`mmte_predict_forecast_json`): on success [forecast] holds
/// exactly [horizon] next values (original units) predicted
/// from the last [window] recent values. On failure [error]
/// says why.
class RustForecastPredictResult {
  const RustForecastPredictResult({
    required this.forecast,
    required this.window,
    required this.horizon,
    this.columns = const [],
    this.target,
  }) : error = null;

  const RustForecastPredictResult.failure(String message)
    : forecast = const [],
      window = 0,
      horizon = 0,
      columns = const [],
      target = null,
      error = message;

  /// Forecast values after the recent values, in order.
  final List<double> forecast;

  /// Past values the model looked at.
  final int window;

  /// How many next values were forecast ([forecast] length).
  final int horizon;

  /// Columns/target echoed by a multivariate reply, when the
  /// engine sends them; empty/null otherwise.
  final List<String> columns;
  final String? target;

  final String? error;

  bool get ok => error == null;
}

/// Encode one `mmte_predict_forecast_json` request.
///
/// Univariate (legacy shape, unchanged):
/// `{"gguf_b64":"...","values":[...]}` — the model crosses
/// base64-encoded in the single JSON argument (the audio
/// predict convention) and [values] are the recent values,
/// oldest first.
///
/// Multivariate ([rows] non-empty): `{"gguf_b64":"...",
/// "rows":[[12.0,30.0],...]}` — one row per time step,
/// values in the model's `columns` order, oldest row first,
/// and no `values` key, so an older engine build errors
/// instead of silently predicting from one column.
/// Pure function so the shape is unit-testable.
String encodeForecastPredictRequest({
  required Uint8List ggufBytes,
  List<double> values = const [],
  List<List<double>> rows = const [],
}) {
  return jsonEncode({
    'gguf_b64': base64Encode(ggufBytes),
    if (rows.isNotEmpty) 'rows': rows else 'values': values,
  });
}

/// Parse the JSON reply from `mmte_predict_forecast_json`
/// (`{"ok":true,"forecast":[...],"window":W,"horizon":H}` or
/// `{"ok":false,"error":"..."}`). Malformed replies, a forecast
/// whose length is not the horizon, and non-finite numbers
/// become an error result, never a crash. Pure, unit-testable.
RustForecastPredictResult parseRustForecastPredictReply(String jsonText) {
  const malformed = RustForecastPredictResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustForecastPredictResult.failure(
      error is String ? error : 'forecast prediction failed in Rust engine',
    );
  }
  final forecastRaw = decoded['forecast'];
  final window = decoded['window'];
  final horizon = decoded['horizon'];
  final columnsRaw = decoded['columns'];
  final targetRaw = decoded['target'];
  if (forecastRaw is! List ||
      forecastRaw.isEmpty ||
      forecastRaw.any((v) => v is! num || !v.isFinite) ||
      window is! num ||
      window <= 0 ||
      window % 1 != 0 ||
      horizon is! num ||
      horizon <= 0 ||
      horizon % 1 != 0 ||
      forecastRaw.length != horizon.toInt() ||
      (columnsRaw != null &&
          (columnsRaw is! List ||
              columnsRaw.any((c) => c is! String || c.trim().isEmpty))) ||
      (targetRaw != null &&
          (targetRaw is! String || targetRaw.trim().isEmpty))) {
    return malformed;
  }
  return RustForecastPredictResult(
    forecast: [for (final v in forecastRaw) (v as num).toDouble()],
    window: window.toInt(),
    horizon: horizon.toInt(),
    columns: columnsRaw is List
        ? [for (final c in columnsRaw) (c as String).trim()]
        : const [],
    target: targetRaw is String ? targetRaw.trim() : null,
  );
}

/// Forecast prediction engine for the Bot page. [RustEngine] is
/// the real implementation (native library); widget tests
/// inject a fake so forecast mode is testable without the
/// library.
abstract interface class ForecastEngine {
  /// Chip label naming the engine that will predict.
  String get label;

  /// True when this engine build can actually predict forecasts
  /// (the native library carries `mmte_predict_forecast_json`).
  bool get canPredictForecast;

  /// Validate/describe GGUF [modelBytes], or null when the file
  /// is not a loadable Mm AI Train Engine model (or info is
  /// unavailable in this build). See [modelInfoError] for detail.
  RustModelInfo? modelInfo(Uint8List modelBytes);

  /// Why [modelInfo] rejected [modelBytes], for display, or null
  /// when there is no detail (valid model / info unavailable).
  String? modelInfoError(Uint8List modelBytes);

  /// Predict the next values from [values] (recent values,
  /// oldest first; at least the model's window of them) with
  /// the forecast GGUF in [modelBytes]. The model bytes are
  /// passed on every call (the FFI surface is stateless), so
  /// the caller keeps owning the file's bytes.
  RustForecastPredictResult predictForecast(
    Uint8List modelBytes,
    List<double> values,
  );
}

/// Forecast engine that also predicts from multi-column rows
/// (models whose [RustModelInfo.columns] has more than one
/// entry). A separate interface so existing [ForecastEngine]
/// implementations keep working unchanged: the Bot page checks
/// for this interface and explains honestly when a
/// multi-column model meets an engine without row support —
/// it never falls back to predicting from one column.
abstract interface class MultivariateForecastEngine implements ForecastEngine {
  /// Predict the next target values from [rows] (one row per
  /// time step, values in the model's `columns` order, oldest
  /// first; at least the model's window of rows) with the
  /// forecast GGUF in [modelBytes].
  RustForecastPredictResult predictForecastRows(
    Uint8List modelBytes,
    List<List<double>> rows,
  );
}

/// One tried hyper-parameter set from `mmte_tune_json`.
class RustTuneTrial {
  const RustTuneTrial({
    required this.lr,
    required this.hidden,
    required this.epochs,
    required this.valMetric,
  });

  final double lr;

  /// Hidden layer sizes (one entry for the usual single
  /// hidden layer the search tries).
  final List<int> hidden;
  final int epochs;

  /// Validation metric for this trial (accuracy for
  /// classification, RMSE/loss for regression — the engine
  /// decides; the UI labels it generically).
  final double valMetric;
}

/// Result of one CSV hyper-parameter search (`mmte_tune_json`):
/// on success [best] is the winning trial, [valMetric] its
/// validation metric, [trials] every trial tried, and
/// [ggufBytes] the best model as GGUF. [modelJson] is the same
/// model in the app/CLI JSON format when the engine sends it —
/// that is what "Use in Bot" and the library companion run;
/// without it the GGUF can still be saved, and the UI says so.
/// On failure [error] says why (including no Rust engine /
/// older build without `mmte_tune_json`).
class RustTuneResult {
  const RustTuneResult({
    required this.best,
    required this.valMetric,
    required this.trials,
    required this.ggufBytes,
    this.modelJson,
  }) : error = null;

  const RustTuneResult.failure(String message)
    : best = null,
      valMetric = 0,
      trials = const [],
      ggufBytes = null,
      modelJson = null,
      error = message;

  /// Winning hyper-parameters, or null on failure.
  final RustTuneTrial? best;

  /// Validation metric of [best].
  final double valMetric;

  /// Every trial the search ran, in the order tried.
  final List<RustTuneTrial> trials;

  /// Best model as GGUF bytes, or null on failure.
  final Uint8List? ggufBytes;

  /// Best model JSON (app/CLI format), when sent.
  final String? modelJson;

  final String? error;

  bool get ok => error == null && ggufBytes != null && best != null;
}

/// Encode one `mmte_tune_json` request:
/// `{"csv":"x1,x2,label\n...","label":"label",
/// "search":"random","trials":12,"seed":42}` — the pasted CSV
/// crosses verbatim and [label] names its label/target column.
/// Pure function so the request shape is unit-testable.
String encodeTuneRequest({
  required String csv,
  required String label,
  String search = 'random',
  int trials = 12,
  int seed = 42,
}) {
  return jsonEncode({
    'csv': csv,
    'label': label,
    'search': search,
    'trials': trials,
    'seed': seed,
  });
}

/// Parse the JSON reply from `mmte_tune_json`
/// (`{"ok":true,"best":{"lr":...,"hidden":16,"epochs":...},
/// "val_metric":...,"trials":[{"lr":...,"hidden":16,
/// "epochs":...,"val_metric":...},...],
/// "model_gguf_base64":"...","model_json":"..."}` or
/// `{"ok":false,"error":"..."}`). `hidden` may be one integer
/// or a list of layer sizes; the GGUF payload may also use
/// the `gguf_b64`/`gguf_base64` spellings. Malformed replies,
/// non-finite numbers and a payload that is not really GGUF
/// become an error result, never a crash. Pure, unit-testable.
RustTuneResult parseRustTuneReply(String jsonText) {
  const malformed = RustTuneResult.failure('malformed reply from Rust engine');
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustTuneResult.failure(
      error is String ? error : 'tune search failed in Rust engine',
    );
  }
  List<int>? hiddenOf(Object? value) {
    if (value is num && value.isFinite && value % 1 == 0 && value > 0) {
      return [value.toInt()];
    }
    if (value is List &&
        value.isNotEmpty &&
        value.every((v) => v is num && v.isFinite && v % 1 == 0 && v > 0)) {
      return [for (final v in value) (v as num).toInt()];
    }
    return null;
  }

  RustTuneTrial? trialOf(Object? value, {double? valMetricFallback}) {
    if (value is! Map<String, dynamic>) return null;
    final lr = value['lr'];
    final hidden = hiddenOf(value['hidden']);
    final epochs = value['epochs'];
    final valMetric =
        value['val_metric'] ?? value['validation_metric'] ?? valMetricFallback;
    if (lr is! num ||
        !lr.isFinite ||
        lr <= 0 ||
        hidden == null ||
        epochs is! num ||
        epochs % 1 != 0 ||
        epochs <= 0 ||
        valMetric is! num ||
        !valMetric.isFinite) {
      return null;
    }
    return RustTuneTrial(
      lr: lr.toDouble(),
      hidden: hidden,
      epochs: epochs.toInt(),
      valMetric: valMetric.toDouble(),
    );
  }

  final valMetricRaw = decoded['val_metric'] ?? decoded['validation_metric'];
  if (valMetricRaw is! num || !valMetricRaw.isFinite) return malformed;
  final valMetric = valMetricRaw.toDouble();
  // The best entry may omit its own val_metric (it is the
  // top-level one); trials must each carry theirs.
  final best = trialOf(decoded['best'], valMetricFallback: valMetric);
  final trialsRaw = decoded['trials'];
  if (best == null || trialsRaw is! List || trialsRaw.isEmpty) {
    return malformed;
  }
  final trials = <RustTuneTrial>[];
  for (final entry in trialsRaw) {
    final trial = trialOf(entry);
    if (trial == null) return malformed;
    trials.add(trial);
  }
  final ggufRaw =
      decoded['model_gguf_base64'] ??
      decoded['gguf_b64'] ??
      decoded['gguf_base64'];
  if (ggufRaw is! String) return malformed;
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufRaw);
  } on FormatException {
    return malformed;
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustTuneResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  final modelJson = decoded['model_json'];
  if (modelJson != null && modelJson is! String) return malformed;
  return RustTuneResult(
    best: best,
    valMetric: valMetric,
    trials: trials,
    ggufBytes: ggufBytes,
    modelJson: modelJson is String && modelJson.trim().isNotEmpty
        ? modelJson
        : null,
  );
}

/// Runs one tune search request and returns its result.
/// Injectable so widget tests can fake the search without a
/// native library; the default ([tuneInIsolate]) runs the
/// real Rust search in a background isolate.
typedef TuneRunner = Future<RustTuneResult> Function(String inputJson);

/// Default [TuneRunner]: load the Rust engine *inside* a
/// background isolate and search there. No native library /
/// older build without `mmte_tune_json` = a failure result
/// the UI explains — there is no fake Dart tune search.
Future<RustTuneResult> tuneInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTune) {
      return const RustTuneResult.failure(
        'tune search is unavailable in this Rust engine build',
      );
    }
    return engine.tune(inputJson);
  });
}

/// Result of one CSV cross-validation run (`mmte_cv_json`):
/// on success [foldMetrics] holds one validation metric per
/// fold (in fold order), [meanMetric]/[stdMetric] their mean
/// and standard deviation as computed by the engine, and
/// [metric] names the metric (`accuracy` for classification,
/// `rmse` for regression — the engine decides; the UI labels
/// it generically when absent). CV trains throwaway fold
/// models only — it returns no model. On failure [error]
/// says why (including no Rust engine / older build without
/// `mmte_cv_json`).
class RustCvResult {
  const RustCvResult({
    required this.folds,
    required this.metric,
    required this.foldMetrics,
    required this.meanMetric,
    required this.stdMetric,
  }) : error = null;

  const RustCvResult.failure(String message)
    : folds = 0,
      metric = 'metric',
      foldMetrics = const [],
      meanMetric = 0,
      stdMetric = 0,
      error = message;

  /// Number of folds the engine ran (= [foldMetrics] length).
  final int folds;

  /// Metric name from the engine, e.g. `accuracy` / `rmse`.
  final String metric;

  /// Validation metric of each fold, in fold order.
  final List<double> foldMetrics;

  /// Mean of [foldMetrics] as computed by the engine.
  final double meanMetric;

  /// Standard deviation of [foldMetrics] (engine-computed).
  final double stdMetric;

  final String? error;

  bool get ok => error == null && folds > 0 && foldMetrics.length == folds;
}

/// Encode one `mmte_cv_json` request:
/// `{"csv":"x1,x2,label\n...","label":"label","folds":5,
/// "seed":42,"task":"classification","hidden":[16],
/// "epochs":60,"lr":0.01}` — the pasted CSV crosses verbatim
/// (same convention as `mmte_tune_json`), [label] names its
/// label/target column, [task] is `classification` or
/// `regression`, and `hidden`/`epochs`/`lr` are the Train
/// page's current hyper-parameters, used for every fold model.
/// The engine splits the rows into [folds] folds (seeded by
/// `seed`), trains on folds-1 and validates on the held-out
/// fold, once per fold. Pure function so the request shape is
/// unit-testable.
String encodeCvRequest({
  required String csv,
  required String label,
  int folds = 5,
  int seed = 42,
  String task = 'classification',
  List<int> hidden = const [16],
  int epochs = 60,
  double lr = 0.01,
}) {
  return jsonEncode({
    'csv': csv,
    'label': label,
    'folds': folds,
    'seed': seed,
    'task': task,
    'hidden': hidden,
    'epochs': epochs,
    'lr': lr,
  });
}

/// Parse the JSON reply from `mmte_cv_json`
/// (`{"ok":true,"folds":5,"metric":"accuracy",
/// "fold_metrics":[0.9,0.92,...],"mean_metric":0.91,
/// "std_metric":0.02}` or `{"ok":false,"error":"..."}`).
/// `fold_metrics` must carry exactly `folds` finite numbers;
/// `mean_metric`/`std_metric` must be finite (std >= 0);
/// `metric` may be absent (labelled generically as `metric`).
/// Malformed replies become an error result, never a crash,
/// and no metric is ever computed in Dart to fill a gap.
/// Pure, unit-testable.
RustCvResult parseRustCvReply(String jsonText) {
  const malformed = RustCvResult.failure('malformed reply from Rust engine');
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustCvResult.failure(
      error is String ? error : 'cross-validation failed in Rust engine',
    );
  }
  final folds = decoded['folds'];
  final foldMetricsRaw = decoded['fold_metrics'];
  final meanMetric = decoded['mean_metric'];
  final stdMetric = decoded['std_metric'];
  final metricRaw = decoded['metric'];
  if (folds is! num ||
      folds % 1 != 0 ||
      folds <= 0 ||
      foldMetricsRaw is! List ||
      foldMetricsRaw.length != folds ||
      foldMetricsRaw.any((v) => v is! num || !v.isFinite) ||
      meanMetric is! num ||
      !meanMetric.isFinite ||
      stdMetric is! num ||
      !stdMetric.isFinite ||
      stdMetric < 0 ||
      (metricRaw != null &&
          (metricRaw is! String || metricRaw.trim().isEmpty))) {
    return malformed;
  }
  return RustCvResult(
    folds: folds.toInt(),
    metric: metricRaw is String ? metricRaw.trim() : 'metric',
    foldMetrics: [for (final v in foldMetricsRaw) (v as num).toDouble()],
    meanMetric: meanMetric.toDouble(),
    stdMetric: stdMetric.toDouble(),
  );
}

/// Runs one cross-validation request and returns its result.
/// Injectable so widget tests can fake CV without a native
/// library; the default ([cvInIsolate]) runs the real Rust
/// CV in a background isolate.
typedef CvRunner = Future<RustCvResult> Function(String inputJson);

/// Default [CvRunner]: load the Rust engine *inside* a
/// background isolate and run CV there. No native library /
/// older build without `mmte_cv_json` = a failure result the
/// UI explains — there is no fake Dart cross-validation.
Future<RustCvResult> cvInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canCv) {
      return const RustCvResult.failure(
        'cross-validation is unavailable in this Rust engine build',
      );
    }
    return engine.cv(inputJson);
  });
}

/// Result of one CSV ensemble training run
/// (`mmte_train_ensemble_json`): on success [members] is the
/// number of member models the engine trained and combined,
/// [ggufBytes] the combined ensemble as GGUF, [metric] /
/// [valMetric] its validation metric when the engine sends
/// one, and [modelJson] the same ensemble in the app/CLI JSON
/// format when sent — that is what "Use in Bot" and the
/// library companion run, exactly like a normal trained
/// model; without it the GGUF can still be saved, and the UI
/// says so. On failure [error] says why (including no Rust
/// engine / older build without `mmte_train_ensemble_json`).
class RustEnsembleResult {
  const RustEnsembleResult({
    required this.members,
    required this.ggufBytes,
    this.metric = 'metric',
    this.valMetric,
    this.modelJson,
  }) : error = null;

  const RustEnsembleResult.failure(String message)
    : members = 0,
      ggufBytes = null,
      metric = 'metric',
      valMetric = null,
      modelJson = null,
      error = message;

  /// Member models in the ensemble, as echoed by the engine.
  final int members;

  /// Combined ensemble as GGUF bytes, or null on failure.
  final Uint8List? ggufBytes;

  /// Validation metric name, e.g. `accuracy` / `rmse`.
  final String metric;

  /// Validation metric of the ensemble, when sent.
  final double? valMetric;

  /// Ensemble model JSON (app/CLI format), when sent.
  final String? modelJson;

  final String? error;

  bool get ok => error == null && members > 0 && ggufBytes != null;
}

/// Encode one `mmte_train_ensemble_json` request:
/// `{"csv":"x1,x2,label\n...","label":"label","members":5,
/// "seed":42,"task":"classification","hidden":[16],
/// "epochs":60,"lr":0.01}` — same CSV/label/task/hyper-
/// parameter conventions as `mmte_cv_json`; the engine trains
/// [members] member models (seeded by `seed`, e.g. bagging /
/// different inits — the engine decides) and combines them
/// into one ensemble model. Pure function so the request
/// shape is unit-testable.
String encodeEnsembleRequest({
  required String csv,
  required String label,
  int members = 5,
  int seed = 42,
  String task = 'classification',
  List<int> hidden = const [16],
  int epochs = 60,
  double lr = 0.01,
}) {
  return jsonEncode({
    'csv': csv,
    'label': label,
    'members': members,
    'seed': seed,
    'task': task,
    'hidden': hidden,
    'epochs': epochs,
    'lr': lr,
  });
}

/// Parse the JSON reply from `mmte_train_ensemble_json`
/// (`{"ok":true,"members":5,"metric":"accuracy",
/// "val_metric":0.95,"model_gguf_base64":"...",
/// "model_json":"..."}` or `{"ok":false,"error":"..."}`).
/// `members` must echo a positive count and the GGUF payload
/// must really be GGUF (the `gguf_b64`/`gguf_base64`
/// spellings are also accepted, like tune); `metric`,
/// `val_metric` and `model_json` are optional. Malformed
/// replies become an error result, never a crash.
/// Pure, unit-testable.
RustEnsembleResult parseRustEnsembleReply(String jsonText) {
  const malformed = RustEnsembleResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (decoded['ok'] != true) {
    return RustEnsembleResult.failure(
      error is String ? error : 'ensemble training failed in Rust engine',
    );
  }
  final members = decoded['members'];
  final metricRaw = decoded['metric'];
  final valMetricRaw = decoded['val_metric'] ?? decoded['validation_metric'];
  final modelJson = decoded['model_json'];
  if (members is! num ||
      members % 1 != 0 ||
      members <= 0 ||
      (metricRaw != null &&
          (metricRaw is! String || metricRaw.trim().isEmpty)) ||
      (valMetricRaw != null &&
          (valMetricRaw is! num || !valMetricRaw.isFinite)) ||
      (modelJson != null && modelJson is! String)) {
    return malformed;
  }
  final ggufRaw =
      decoded['model_gguf_base64'] ??
      decoded['gguf_b64'] ??
      decoded['gguf_base64'];
  if (ggufRaw is! String) return malformed;
  final Uint8List ggufBytes;
  try {
    ggufBytes = base64Decode(ggufRaw);
  } on FormatException {
    return malformed;
  }
  if (!isGgufBytes(ggufBytes)) {
    return const RustEnsembleResult.failure(
      'Rust engine returned a model that is not GGUF',
    );
  }
  return RustEnsembleResult(
    members: members.toInt(),
    ggufBytes: ggufBytes,
    metric: metricRaw is String ? metricRaw.trim() : 'metric',
    valMetric: valMetricRaw is num ? valMetricRaw.toDouble() : null,
    modelJson: modelJson is String && modelJson.trim().isNotEmpty
        ? modelJson
        : null,
  );
}

/// Runs one ensemble training request and returns its
/// result. Injectable so widget tests can fake training
/// without a native library; the default
/// ([trainEnsembleInIsolate]) runs the real Rust training in
/// a background isolate.
typedef EnsembleRunner = Future<RustEnsembleResult> Function(String inputJson);

/// Default [EnsembleRunner]: load the Rust engine *inside* a
/// background isolate and train there. No native library /
/// older build without `mmte_train_ensemble_json` = a failure
/// result the UI explains — there is no fake Dart ensemble.
Future<RustEnsembleResult> trainEnsembleInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canTrainEnsemble) {
      return const RustEnsembleResult.failure(
        'ensemble training is unavailable in this Rust engine build',
      );
    }
    return engine.trainEnsemble(inputJson);
  });
}

/// Result of one ensemble prediction
/// (`mmte_predict_ensemble_json` /
/// `mmte_predict_ensemble_base64_json`): the averaged reply of
/// every member. Classification carries [classes] /
/// [probabilities] / [predicted]; regression carries
/// [outputNames] / [outputs]. On failure [error] says why.
class RustEnsemblePredictResult {
  const RustEnsemblePredictResult({
    required this.members,
    required this.task,
    this.classes = const [],
    this.probabilities = const [],
    this.predicted = '',
    this.predictedIndex = -1,
    this.outputNames = const [],
    this.outputs = const [],
  }) : error = null;

  const RustEnsemblePredictResult.failure(String message)
    : members = 0,
      task = '',
      classes = const [],
      probabilities = const [],
      predicted = '',
      predictedIndex = -1,
      outputNames = const [],
      outputs = const [],
      error = message;

  /// Members averaged for this prediction.
  final int members;

  /// "classification" | "regression".
  final String task;
  final List<String> classes;
  final List<double> probabilities;
  final String predicted;
  final int predictedIndex;
  final List<String> outputNames;
  final List<double> outputs;
  final String? error;

  bool get ok => error == null;
  bool get isClassification => task == 'classification';
}

/// Encode one `mmte_predict_ensemble_base64_json` request:
/// `{"model_gguf_base64":"...","features":[...]}` — the field
/// name matches `mmte_train_ensemble_json`'s reply payload.
/// Pure function so the shape is unit-testable.
String encodeEnsemblePredictBase64Request({
  required Uint8List ggufBytes,
  required List<double> features,
}) {
  return jsonEncode({
    'model_gguf_base64': base64Encode(ggufBytes),
    'features': features,
  });
}

/// Parse the JSON reply from the ensemble predict entry
/// points. Success is `{"ok":true,"kind":"ensemble",
/// "members":n,"task":"classification","classes":[...],
/// "probabilities":[...],"predicted":"...",
/// "predicted_index":i}` or the regression twin with
/// `output_names`/`outputs`. Errors arrive as
/// `{"ok":false,"error":"..."}` (base64 entry) or plain
/// `{"error":"..."}` (raw-bytes entry). Malformed replies
/// become an error result, never a crash. Pure, unit-testable.
RustEnsemblePredictResult parseRustEnsemblePredictReply(String jsonText) {
  const malformed = RustEnsemblePredictResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (error is String) return RustEnsemblePredictResult.failure(error);
  if (decoded['ok'] != true) return malformed;
  final kind = decoded['kind'];
  final members = decoded['members'];
  final task = decoded['task'];
  if ((kind != null && kind != 'ensemble') ||
      members is! num ||
      members < 1 ||
      members % 1 != 0 ||
      (task != 'classification' && task != 'regression')) {
    return malformed;
  }
  List<String>? names(Object? value) {
    if (value is! List ||
        value.isEmpty ||
        value.any((c) => c is! String || c.trim().isEmpty)) {
      return null;
    }
    return [for (final c in value) c as String];
  }

  List<double>? numbers(Object? value, int length) {
    if (value is! List ||
        value.length != length ||
        value.any((v) => v is! num || !v.isFinite)) {
      return null;
    }
    return [for (final v in value) (v as num).toDouble()];
  }

  if (task == 'classification') {
    final classes = names(decoded['classes']);
    if (classes == null) return malformed;
    final probabilities = numbers(decoded['probabilities'], classes.length);
    final predicted = decoded['predicted'];
    final predictedIndex = decoded['predicted_index'];
    if (probabilities == null ||
        predicted is! String ||
        predictedIndex is! num ||
        predictedIndex % 1 != 0 ||
        predictedIndex < 0 ||
        predictedIndex >= classes.length ||
        classes[predictedIndex.toInt()] != predicted) {
      return malformed;
    }
    return RustEnsemblePredictResult(
      members: members.toInt(),
      task: task as String,
      classes: classes,
      probabilities: probabilities,
      predicted: predicted,
      predictedIndex: predictedIndex.toInt(),
    );
  }
  final outputNames = names(decoded['output_names']);
  if (outputNames == null) return malformed;
  final outputs = numbers(decoded['outputs'], outputNames.length);
  if (outputs == null) return malformed;
  return RustEnsemblePredictResult(
    members: members.toInt(),
    task: task as String,
    outputNames: outputNames,
    outputs: outputs,
  );
}

/// Ensemble prediction engine for the Bot page. [RustEngine]
/// is the real implementation (native library); widget tests
/// inject a fake so ensemble mode is testable without the
/// library. There is no Dart ensemble fallback: averaging one
/// member in Dart would not be the bundle's prediction.
abstract interface class EnsembleEngine {
  /// Chip label naming the engine that will predict.
  String get label;

  /// True when this engine build can actually predict with an
  /// ensemble bundle (the native library carries
  /// `mmte_predict_ensemble_json` or its base64 twin, plus
  /// `mmte_model_info_json` to describe the bundle).
  bool get canPredictEnsemble;

  /// Validate/describe GGUF [modelBytes], or null when the
  /// file is not a loadable model (or info is unavailable).
  RustModelInfo? modelInfo(Uint8List modelBytes);

  /// Why [modelInfo] rejected [modelBytes], for display.
  String? modelInfoError(Uint8List modelBytes);

  /// Predict one feature row (raw values in the bundle's
  /// feature order) with the ensemble GGUF in [modelBytes].
  /// The bytes are passed on every call (stateless FFI).
  RustEnsemblePredictResult predictEnsemble(
    Uint8List modelBytes,
    List<double> features,
  );
}

/// One feature's permutation importance from
/// `mmte_explain_json`, already ranked by the engine.
class RustExplainFeature {
  const RustExplainFeature({
    required this.name,
    required this.importance,
    required this.std,
    required this.share,
    this.index,
  });

  final String name;

  /// Mean score drop when this column is shuffled (accuracy
  /// drop for classification, RMSE rise for regression).
  /// Small negatives are shuffle noise, not "harmful".
  final double importance;

  /// Population std of the drop across repeats.
  final double std;

  /// Positive importance as a fraction of total positive
  /// importance (0..1; shares sum to 1 when any feature
  /// matters, all 0 when none does).
  final double share;

  /// Original column index when the reply carries it.
  final int? index;
}

/// Result of one explain run (`mmte_explain_json`):
/// permutation feature importance of a trained tabular model
/// on a labelled CSV. On failure [error] says why (including
/// no Rust engine / older build without the symbol).
class RustExplainResult {
  const RustExplainResult({
    required this.metric,
    required this.baseline,
    required this.rows,
    required this.features,
    this.higherIsBetter,
    this.repeats,
    this.kind,
    this.members,
  }) : error = null;

  const RustExplainResult.failure(String message)
    : metric = '',
      baseline = 0,
      rows = 0,
      features = const [],
      higherIsBetter = null,
      repeats = null,
      kind = null,
      members = null,
      error = message;

  /// Metric name, e.g. `accuracy` / `rmse`.
  final String metric;

  /// Score on the unshuffled data.
  final double baseline;

  /// Dataset rows scored.
  final int rows;

  /// Features ranked by importance, most important first.
  final List<RustExplainFeature> features;

  final bool? higherIsBetter;
  final int? repeats;

  /// Model kind the engine explained: `mlp` (single model) or
  /// `ensemble` (averaged bundle); null on older replies.
  final String? kind;

  /// Member count when [kind] is `ensemble`, else null.
  final int? members;
  final String? error;

  bool get isEnsemble => kind == 'ensemble';

  bool get ok => error == null;
}

/// Encode one `mmte_explain_json` request:
/// `{"model_json":"...","csv":"x1,x2,label\n...",
/// "label":"label","repeats":10,"seed":42}`. [modelJson] is
/// the trained model's JSON text (the same format the app
/// exports / `mmte_predict_json` takes). Pure, unit-testable.
String encodeExplainRequest({
  required String modelJson,
  required String csv,
  required String label,
  int repeats = 10,
  int seed = 42,
}) {
  return jsonEncode({
    'model_json': modelJson,
    'csv': csv,
    'label': label,
    'repeats': repeats,
    'seed': seed,
  });
}

/// Encode one ensemble explain request for
/// `mmte_explain_ensemble_json` (also accepted by
/// `mmte_explain_json`): `{"model_gguf_base64":"...","csv":"...",
/// "label":"label","repeats":10,"seed":42}`. The bundle is scored
/// on its averaged predictions — mean class probabilities /
/// mean outputs, exactly what Bot ensemble predict runs. Pure
/// function so the request shape is unit-testable.
String encodeEnsembleExplainRequest({
  required Uint8List ggufBytes,
  required String csv,
  required String label,
  int repeats = 10,
  int seed = 42,
}) {
  return jsonEncode({
    'model_gguf_base64': base64Encode(ggufBytes),
    'csv': csv,
    'label': label,
    'repeats': repeats,
    'seed': seed,
  });
}

/// Parse the JSON reply from `mmte_explain_json`: the explain
/// `to_json` body `{"metric":"accuracy","baseline":0.9,
/// "rows":120,"features":[{"name":"x1","importance":0.3,
/// "std":0.02,"share":0.75}, ...]}` (extra fields such as
/// `higher_is_better`/`repeats`/`index` are read when
/// present), or `{"ok":false,"error":"..."}` /
/// `{"error":"..."}`. Malformed replies become an error
/// result, never a crash. Pure, unit-testable.
RustExplainResult parseRustExplainReply(String jsonText) {
  const malformed = RustExplainResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (error is String) return RustExplainResult.failure(error);
  if (decoded['ok'] == false) return malformed;
  final metric = decoded['metric'];
  final baseline = decoded['baseline'];
  final rows = decoded['rows'];
  final featuresRaw = decoded['features'];
  if (metric is! String ||
      metric.trim().isEmpty ||
      baseline is! num ||
      !baseline.isFinite ||
      rows is! num ||
      rows < 1 ||
      rows % 1 != 0 ||
      featuresRaw is! List ||
      featuresRaw.isEmpty) {
    return malformed;
  }
  final features = <RustExplainFeature>[];
  for (final entry in featuresRaw) {
    if (entry is! Map<String, dynamic>) return malformed;
    final name = entry['name'];
    final importance = entry['importance'];
    final std = entry['std'];
    final share = entry['share'];
    final index = entry['index'];
    if (name is! String ||
        name.trim().isEmpty ||
        importance is! num ||
        !importance.isFinite ||
        std is! num ||
        !std.isFinite ||
        std < 0 ||
        share is! num ||
        !share.isFinite ||
        share < 0 ||
        share > 1 ||
        (index != null && (index is! num || index < 0 || index % 1 != 0))) {
      return malformed;
    }
    features.add(
      RustExplainFeature(
        name: name,
        importance: importance.toDouble(),
        std: std.toDouble(),
        share: share.toDouble(),
        index: index is num ? index.toInt() : null,
      ),
    );
  }
  final higherIsBetter = decoded['higher_is_better'];
  final repeats = decoded['repeats'];
  final kind = decoded['kind'];
  final members = decoded['members'];
  if ((kind != null && kind != 'mlp' && kind != 'ensemble') ||
      (members != null &&
          (members is! num || members < 1 || members % 1 != 0)) ||
      (kind == 'ensemble' && members == null)) {
    return malformed;
  }
  return RustExplainResult(
    metric: metric,
    baseline: baseline.toDouble(),
    rows: rows.toInt(),
    features: features,
    higherIsBetter: higherIsBetter is bool ? higherIsBetter : null,
    repeats: repeats is num && repeats > 0 ? repeats.toInt() : null,
    kind: kind is String ? kind : null,
    members: members is num ? members.toInt() : null,
  );
}

/// Runs one explain request and returns its result.
/// Injectable so widget tests can fake explain without a
/// native library; the default ([explainInIsolate]) runs the
/// real Rust explain in a background isolate.
typedef ExplainRunner = Future<RustExplainResult> Function(String inputJson);

/// Default [ExplainRunner]: load the Rust engine *inside* a
/// background isolate and explain there (one baseline pass
/// plus features × repeats permuted passes can take a while
/// on a phone). No native library / older build without
/// `mmte_explain_json` = a failure result the UI explains —
/// there is no fake Dart importance fallback.
Future<RustExplainResult> explainInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    // An ensemble request (model_gguf_base64, see
    // [encodeEnsembleExplainRequest]) needs the ensemble-explain
    // symbol; a single-model request needs the original one. An
    // older library with only mmte_explain_json reports ensemble
    // explain unavailable instead of failing inside the engine.
    var ensemble = false;
    try {
      final decoded = jsonDecode(inputJson);
      ensemble =
          decoded is Map<String, dynamic> &&
          decoded['model_gguf_base64'] is String;
    } catch (_) {
      ensemble = false; // malformed: the engine reports it
    }
    if (ensemble) {
      if (engine == null || !engine.canExplainEnsemble) {
        return const RustExplainResult.failure(
          'ensemble explain is unavailable in this Rust engine build',
        );
      }
      return engine.explainEnsemble(inputJson);
    }
    if (engine == null || !engine.canExplain) {
      return const RustExplainResult.failure(
        'explain is unavailable in this Rust engine build',
      );
    }
    return engine.explain(inputJson);
  });
}

/// Per-class precision / recall / F1 from `mmte_evaluate_json`
/// (`zero_division = 0`: a class never predicted has precision
/// 0, a class with no support has recall 0).
class RustEvaluateClassMetrics {
  const RustEvaluateClassMetrics({
    required this.name,
    required this.precision,
    required this.recall,
    required this.f1,
    required this.support,
    required this.predicted,
  });

  final String name;
  final double precision;
  final double recall;
  final double f1;

  /// True examples of this class in the evaluated data.
  final int support;

  /// Examples predicted as this class.
  final int predicted;
}

/// One equal-width calibration bin from `mmte_evaluate_json`
/// (top-label: predicted-class probability vs correctness).
/// [meanPredicted] / [observedFrequency] are null for an empty
/// bin — the engine reports JSON `null`, never NaN.
class RustEvaluateCalibrationBin {
  const RustEvaluateCalibrationBin({
    required this.lower,
    required this.upper,
    required this.count,
    this.meanPredicted,
    this.observedFrequency,
  });

  final double lower;
  final double upper;
  final int count;
  final double? meanPredicted;
  final double? observedFrequency;
}

/// Per-output MAE / RMSE / R² from `mmte_evaluate_json`.
/// [r2] is null when the actual values are constant (R²
/// undefined there — the engine reports `null`, never NaN).
class RustEvaluateOutputMetrics {
  const RustEvaluateOutputMetrics({
    required this.name,
    required this.mae,
    required this.rmse,
    this.r2,
  });

  final String name;
  final double mae;
  final double rmse;
  final double? r2;
}

/// Drift of one feature column, reference (training) CSV vs
/// evaluated CSV, from `mmte_evaluate_json`'s `drift` object.
/// [psi] is the population stability index over
/// reference-quantile bins (0 = identical distribution);
/// [meanShiftStd] is the mean shift in reference-std units,
/// null when the reference column is constant but the eval
/// mean moved (unbounded in std units — the engine reports
/// JSON `null`, never NaN).
class RustEvaluateDriftFeature {
  const RustEvaluateDriftFeature({
    required this.name,
    required this.referenceMean,
    required this.referenceStd,
    required this.evalMean,
    required this.evalStd,
    required this.meanShift,
    required this.psi,
    this.index,
    this.meanShiftStd,
    this.level,
  });

  /// Zero-based column index in model feature order, when the
  /// engine sent it.
  final int? index;
  final String name;
  final double referenceMean;
  final double referenceStd;
  final double evalMean;
  final double evalStd;

  /// `evalMean - referenceMean`, raw feature units.
  final double meanShift;

  /// Mean shift in reference-std units; null = unbounded
  /// (constant reference, moved eval mean).
  final double? meanShiftStd;

  /// Population stability index; >= 0, growing with shift.
  final double psi;

  /// Engine band name (`stable`/`moderate`/`significant`),
  /// when sent. A heuristic rule of thumb, not a test.
  final String? level;
}

/// Feature drift of the evaluated CSV against a reference CSV
/// (usually held-out data vs the training data). [features]
/// is sorted by PSI descending, as the engine sends it.
class RustEvaluateDrift {
  const RustEvaluateDrift({
    required this.referenceRows,
    required this.evalRows,
    required this.features,
    this.bins,
    this.maxPsi,
    this.psiThresholds,
  });

  final int referenceRows;
  final int evalRows;

  /// PSI quantile bins requested, when sent.
  final int? bins;

  /// Largest per-feature PSI, when sent.
  final double? maxPsi;

  /// The engine's heuristic-band wording, when sent.
  final String? psiThresholds;

  /// Per-feature drift, PSI descending.
  final List<RustEvaluateDriftFeature> features;
}

/// Result of one evaluate run (`mmte_evaluate_json`): metrics
/// for a trained tabular model on a labelled CSV. The metrics
/// describe exactly the CSV that was passed in — whether that
/// data is held out or the training data itself is the
/// caller's to label honestly (the Train page passes its
/// training CSV and says in-sample). On failure [error] says
/// why (including no Rust engine / older build without the
/// symbol). Undefined metrics are null, never NaN.
class RustEvaluateResult {
  const RustEvaluateResult({
    required this.task,
    required this.rows,
    this.labelColumn,
    this.kind,
    this.members,
    this.eceReliable,
    this.notes = const [],
    this.classNames = const [],
    this.accuracy,
    this.logLoss,
    this.brierScore,
    this.brierScoreBinary,
    this.rocAucMacro,
    this.prAucMacro,
    this.calibrationEce,
    this.calibrationMaxError,
    this.calibrationBins = const [],
    this.perClass = const [],
    this.confusion = const [],
    this.outputs = const [],
    this.mae,
    this.rmse,
    this.r2,
    this.drift,
  }) : error = null;

  const RustEvaluateResult.failure(String message)
    : task = '',
      rows = 0,
      labelColumn = null,
      kind = null,
      members = null,
      eceReliable = null,
      notes = const [],
      classNames = const [],
      accuracy = null,
      logLoss = null,
      brierScore = null,
      brierScoreBinary = null,
      rocAucMacro = null,
      prAucMacro = null,
      calibrationEce = null,
      calibrationMaxError = null,
      calibrationBins = const [],
      perClass = const [],
      confusion = const [],
      outputs = const [],
      mae = null,
      rmse = null,
      r2 = null,
      drift = null,
      error = message;

  /// `classification` or `regression`.
  final String task;

  /// Rows scored.
  final int rows;

  /// Label/target column the engine evaluated against.
  final String? labelColumn;

  /// Model kind evaluated: `mlp` (single model) or `ensemble`
  /// (averaged bundle); null on older replies.
  final String? kind;

  /// Member count when [kind] is `ensemble`, else null.
  final int? members;

  /// Small-n calibration flag from the engine: false when the
  /// classification rows are too few for ECE to mean much
  /// (< 100), null for regression (no calibration).
  final bool? eceReliable;

  /// Honest caveats from the engine (absent classes, undefined
  /// AUC/R², small-sample ECE, …), shown next to the numbers.
  final List<String> notes;

  // Classification (null/empty for regression).
  final List<String> classNames;
  final double? accuracy;
  final double? logLoss;

  /// Multiclass Brier score, range 0..2 (0 is perfect).
  final double? brierScore;

  /// Binary Brier score, range 0..1; two-class models only.
  final double? brierScoreBinary;

  /// Macro one-vs-rest ROC AUC; null when no class has both a
  /// positive and a negative example (e.g. single-class data).
  final double? rocAucMacro;

  /// Macro one-vs-rest PR AUC (average precision); null when
  /// no class has a positive example.
  final double? prAucMacro;

  /// Top-label expected calibration error and largest bin gap.
  final double? calibrationEce;
  final double? calibrationMaxError;
  final List<RustEvaluateCalibrationBin> calibrationBins;
  final List<RustEvaluateClassMetrics> perClass;

  /// `confusion[true][predicted]` counts, in [classNames]
  /// order.
  final List<List<int>> confusion;

  // Regression (null/empty for classification). Pooled over
  // every target value; [r2] null when actuals are constant.
  final List<RustEvaluateOutputMetrics> outputs;
  final double? mae;
  final double? rmse;
  final double? r2;

  /// Feature drift vs the reference CSV, present only when a
  /// `reference_csv` was passed (held-out evaluate passes the
  /// training CSV). Null on in-sample runs and older replies.
  final RustEvaluateDrift? drift;

  final String? error;

  bool get isEnsemble => kind == 'ensemble';
  bool get isClassification => task == 'classification';
  bool get ok => error == null;
}

/// Encode one `mmte_evaluate_json` request:
/// `{"model_json":"...","csv":"x1,x2,label\n...",
/// "label":"label"}` — explain's request shape minus
/// repeats/seed, so payload building is shared. A non-empty
/// [referenceCsv] adds `"reference_csv"` (drift reference,
/// e.g. the training CSV when [csv] is held out). Pure,
/// unit-testable.
String encodeEvaluateRequest({
  required String modelJson,
  required String csv,
  required String label,
  String? referenceCsv,
}) {
  return jsonEncode({
    'model_json': modelJson,
    'csv': csv,
    'label': label,
    if (referenceCsv != null && referenceCsv.trim().isNotEmpty)
      'reference_csv': referenceCsv,
  });
}

/// Encode one ensemble evaluate request for
/// `mmte_evaluate_json` (the same symbol scores both kinds):
/// `{"model_gguf_base64":"...","csv":"...","label":"label"}`.
/// The bundle is scored on its averaged predictions — mean
/// class probabilities / mean outputs. Pure function so the
/// request shape is unit-testable.
String encodeEnsembleEvaluateRequest({
  required Uint8List ggufBytes,
  required String csv,
  required String label,
  String? referenceCsv,
}) {
  return jsonEncode({
    'model_gguf_base64': base64Encode(ggufBytes),
    'csv': csv,
    'label': label,
    if (referenceCsv != null && referenceCsv.trim().isNotEmpty)
      'reference_csv': referenceCsv,
  });
}

double? _evaluateOptNumber(Object? value) =>
    value is num && value.isFinite ? value.toDouble() : null;

bool _evaluateIsOptNumber(Object? value) =>
    value == null || (value is num && value.isFinite);

/// Parse the optional `drift` object of an evaluate reply.
/// Absent/null is fine (in-sample run, older engine) and
/// returns `(null, true)`; present-but-wrong-shape returns
/// `(null, false)` so the caller reports a malformed reply
/// instead of showing half-parsed drift. Features come back
/// sorted by PSI descending (the engine already sorts; this
/// keeps the UI order honest for any reply).
(RustEvaluateDrift?, bool) _parseEvaluateDrift(Object? raw) {
  if (raw == null) return (null, true);
  if (raw is! Map<String, dynamic>) return (null, false);
  bool isCount(Object? v, int min) =>
      v is num && v.isFinite && v >= min && v % 1 == 0;
  final referenceRows = raw['reference_rows'];
  final evalRows = raw['eval_rows'];
  final bins = raw['bins'];
  final thresholds = raw['psi_thresholds'];
  if (!isCount(referenceRows, 1) ||
      !isCount(evalRows, 1) ||
      (bins != null && !isCount(bins, 1)) ||
      !_evaluateIsOptNumber(raw['max_psi']) ||
      (thresholds != null && thresholds is! String)) {
    return (null, false);
  }
  final featuresRaw = raw['features'];
  if (featuresRaw is! List) return (null, false);
  bool isNumber(Object? v) => v is num && v.isFinite;
  final features = <RustEvaluateDriftFeature>[];
  for (final entry in featuresRaw) {
    if (entry is! Map<String, dynamic>) return (null, false);
    final name = entry['name'];
    final index = entry['index'];
    final level = entry['level'];
    // Engine field is mean_shift_std_units; accept the shorter
    // alias too, validating whichever is present.
    final shiftStd = entry.containsKey('mean_shift_std_units')
        ? entry['mean_shift_std_units']
        : entry['mean_shift_std'];
    if (name is! String ||
        name.isEmpty ||
        (index != null && !isCount(index, 0)) ||
        (level != null && level is! String) ||
        !isNumber(entry['reference_mean']) ||
        !isNumber(entry['reference_std']) ||
        (entry['reference_std'] as num) < 0 ||
        !isNumber(entry['eval_mean']) ||
        !isNumber(entry['eval_std']) ||
        (entry['eval_std'] as num) < 0 ||
        !isNumber(entry['mean_shift']) ||
        !_evaluateIsOptNumber(shiftStd) ||
        !isNumber(entry['psi']) ||
        (entry['psi'] as num) < 0) {
      return (null, false);
    }
    features.add(
      RustEvaluateDriftFeature(
        index: index is num ? index.toInt() : null,
        name: name,
        referenceMean: (entry['reference_mean'] as num).toDouble(),
        referenceStd: (entry['reference_std'] as num).toDouble(),
        evalMean: (entry['eval_mean'] as num).toDouble(),
        evalStd: (entry['eval_std'] as num).toDouble(),
        meanShift: (entry['mean_shift'] as num).toDouble(),
        meanShiftStd: _evaluateOptNumber(shiftStd),
        psi: (entry['psi'] as num).toDouble(),
        level: level is String ? level : null,
      ),
    );
  }
  features.sort((a, b) {
    final byPsi = b.psi.compareTo(a.psi);
    if (byPsi != 0) return byPsi;
    return (a.index ?? 0).compareTo(b.index ?? 0);
  });
  return (
    RustEvaluateDrift(
      referenceRows: (referenceRows as num).toInt(),
      evalRows: (evalRows as num).toInt(),
      bins: bins is num ? bins.toInt() : null,
      maxPsi: _evaluateOptNumber(raw['max_psi']),
      psiThresholds: thresholds is String ? thresholds : null,
      features: features,
    ),
    true,
  );
}

/// Parse the JSON reply from `mmte_evaluate_json`:
/// `{"ok":true,"kind":"mlp"|"ensemble","members":n,
/// "ece_reliable":bool|null,"task":"classification",
/// "rows":120,"label_column":"label","classification":
/// {"accuracy":0.9,"log_loss":…,"brier_score":…,
/// "roc_auc_macro_ovr":…|null,"calibration":{"ece":…,
/// "bins":[…]},"per_class":[…],"confusion_matrix":[[…]]},
/// "regression":null,"notes":[…]}` (regression swaps the two
/// metric objects), or `{"ok":false,"error":"..."}` /
/// `{"error":"..."}`. Undefined metrics arrive as `null` and
/// stay null. Malformed replies become an error result, never
/// a crash. Pure, unit-testable.
RustEvaluateResult parseRustEvaluateReply(String jsonText) {
  const malformed = RustEvaluateResult.failure(
    'malformed reply from Rust engine',
  );
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonText);
  } on FormatException {
    return malformed;
  }
  if (decoded is! Map<String, dynamic>) return malformed;
  final error = decoded['error'];
  if (error is String) return RustEvaluateResult.failure(error);
  if (decoded['ok'] == false) return malformed;
  final task = decoded['task'];
  final rows = decoded['rows'];
  if ((task != 'classification' && task != 'regression') ||
      rows is! num ||
      rows < 1 ||
      rows % 1 != 0) {
    return malformed;
  }
  final kind = decoded['kind'];
  final members = decoded['members'];
  if ((kind != null && kind != 'mlp' && kind != 'ensemble') ||
      (members != null &&
          (members is! num || members < 1 || members % 1 != 0)) ||
      (kind == 'ensemble' && members == null)) {
    return malformed;
  }
  final eceReliable = decoded['ece_reliable'];
  if (eceReliable != null && eceReliable is! bool) return malformed;
  final notesRaw = decoded['notes'];
  final notes = <String>[];
  if (notesRaw != null) {
    if (notesRaw is! List) return malformed;
    for (final note in notesRaw) {
      if (note is! String) return malformed;
      notes.add(note);
    }
  }
  final labelColumn = decoded['label_column'];
  final (drift, driftOk) = _parseEvaluateDrift(decoded['drift']);
  if (!driftOk) return malformed;

  if (task == 'classification') {
    final metrics = decoded['classification'];
    if (metrics is! Map<String, dynamic>) return malformed;
    final classNamesRaw = metrics['class_names'];
    final accuracy = metrics['accuracy'];
    if (classNamesRaw is! List ||
        classNamesRaw.isEmpty ||
        accuracy is! num ||
        !accuracy.isFinite ||
        !_evaluateIsOptNumber(metrics['log_loss']) ||
        !_evaluateIsOptNumber(metrics['brier_score']) ||
        !_evaluateIsOptNumber(metrics['brier_score_binary']) ||
        !_evaluateIsOptNumber(metrics['roc_auc_macro_ovr']) ||
        !_evaluateIsOptNumber(metrics['pr_auc_macro_ovr'])) {
      return malformed;
    }
    final classNames = <String>[];
    for (final name in classNamesRaw) {
      if (name is! String || name.isEmpty) return malformed;
      classNames.add(name);
    }
    final perClassRaw = metrics['per_class'];
    if (perClassRaw is! List || perClassRaw.length != classNames.length) {
      return malformed;
    }
    final perClass = <RustEvaluateClassMetrics>[];
    for (final entry in perClassRaw) {
      if (entry is! Map<String, dynamic>) return malformed;
      final name = entry['name'];
      final precision = entry['precision'];
      final recall = entry['recall'];
      final f1 = entry['f1'];
      final support = entry['support'];
      final predicted = entry['predicted'];
      if (name is! String ||
          precision is! num ||
          !precision.isFinite ||
          recall is! num ||
          !recall.isFinite ||
          f1 is! num ||
          !f1.isFinite ||
          support is! num ||
          support < 0 ||
          support % 1 != 0 ||
          predicted is! num ||
          predicted < 0 ||
          predicted % 1 != 0) {
        return malformed;
      }
      perClass.add(
        RustEvaluateClassMetrics(
          name: name,
          precision: precision.toDouble(),
          recall: recall.toDouble(),
          f1: f1.toDouble(),
          support: support.toInt(),
          predicted: predicted.toInt(),
        ),
      );
    }
    final confusionRaw = metrics['confusion_matrix'];
    if (confusionRaw is! List || confusionRaw.length != classNames.length) {
      return malformed;
    }
    final confusion = <List<int>>[];
    for (final rowRaw in confusionRaw) {
      if (rowRaw is! List || rowRaw.length != classNames.length) {
        return malformed;
      }
      final row = <int>[];
      for (final count in rowRaw) {
        if (count is! num || count < 0 || count % 1 != 0) {
          return malformed;
        }
        row.add(count.toInt());
      }
      confusion.add(row);
    }
    // Calibration is present whenever probabilities are (model
    // evaluation always has them); tolerate its absence.
    double? calibrationEce;
    double? calibrationMaxError;
    final calibrationBins = <RustEvaluateCalibrationBin>[];
    final calibration = metrics['calibration'];
    if (calibration != null) {
      if (calibration is! Map<String, dynamic> ||
          !_evaluateIsOptNumber(calibration['ece']) ||
          !_evaluateIsOptNumber(calibration['maximum_calibration_error'])) {
        return malformed;
      }
      calibrationEce = _evaluateOptNumber(calibration['ece']);
      calibrationMaxError = _evaluateOptNumber(
        calibration['maximum_calibration_error'],
      );
      final binsRaw = calibration['bins'];
      if (binsRaw != null) {
        if (binsRaw is! List) return malformed;
        for (final binRaw in binsRaw) {
          if (binRaw is! Map<String, dynamic>) return malformed;
          final lower = binRaw['lower'];
          final upper = binRaw['upper'];
          final count = binRaw['count'];
          if (lower is! num ||
              !lower.isFinite ||
              upper is! num ||
              !upper.isFinite ||
              count is! num ||
              count < 0 ||
              count % 1 != 0 ||
              !_evaluateIsOptNumber(binRaw['mean_predicted']) ||
              !_evaluateIsOptNumber(binRaw['observed_frequency'])) {
            return malformed;
          }
          calibrationBins.add(
            RustEvaluateCalibrationBin(
              lower: lower.toDouble(),
              upper: upper.toDouble(),
              count: count.toInt(),
              meanPredicted: _evaluateOptNumber(binRaw['mean_predicted']),
              observedFrequency: _evaluateOptNumber(
                binRaw['observed_frequency'],
              ),
            ),
          );
        }
      }
    }
    return RustEvaluateResult(
      task: task as String,
      rows: rows.toInt(),
      labelColumn: labelColumn is String ? labelColumn : null,
      kind: kind is String ? kind : null,
      members: members is num ? members.toInt() : null,
      eceReliable: eceReliable is bool ? eceReliable : null,
      notes: notes,
      classNames: classNames,
      accuracy: accuracy.toDouble(),
      logLoss: _evaluateOptNumber(metrics['log_loss']),
      brierScore: _evaluateOptNumber(metrics['brier_score']),
      brierScoreBinary: _evaluateOptNumber(metrics['brier_score_binary']),
      rocAucMacro: _evaluateOptNumber(metrics['roc_auc_macro_ovr']),
      prAucMacro: _evaluateOptNumber(metrics['pr_auc_macro_ovr']),
      calibrationEce: calibrationEce,
      calibrationMaxError: calibrationMaxError,
      calibrationBins: calibrationBins,
      perClass: perClass,
      confusion: confusion,
      drift: drift,
    );
  }

  final metrics = decoded['regression'];
  if (metrics is! Map<String, dynamic>) return malformed;
  final mae = metrics['mae'];
  final rmse = metrics['rmse'];
  if (mae is! num ||
      !mae.isFinite ||
      rmse is! num ||
      !rmse.isFinite ||
      !_evaluateIsOptNumber(metrics['r2'])) {
    return malformed;
  }
  final outputsRaw = metrics['outputs'];
  if (outputsRaw is! List || outputsRaw.isEmpty) return malformed;
  final outputs = <RustEvaluateOutputMetrics>[];
  for (final entry in outputsRaw) {
    if (entry is! Map<String, dynamic>) return malformed;
    final name = entry['name'];
    final outMae = entry['mae'];
    final outRmse = entry['rmse'];
    if (name is! String ||
        outMae is! num ||
        !outMae.isFinite ||
        outRmse is! num ||
        !outRmse.isFinite ||
        !_evaluateIsOptNumber(entry['r2'])) {
      return malformed;
    }
    outputs.add(
      RustEvaluateOutputMetrics(
        name: name,
        mae: outMae.toDouble(),
        rmse: outRmse.toDouble(),
        r2: _evaluateOptNumber(entry['r2']),
      ),
    );
  }
  return RustEvaluateResult(
    task: task as String,
    rows: rows.toInt(),
    labelColumn: labelColumn is String ? labelColumn : null,
    kind: kind is String ? kind : null,
    members: members is num ? members.toInt() : null,
    eceReliable: eceReliable is bool ? eceReliable : null,
    notes: notes,
    outputs: outputs,
    mae: mae.toDouble(),
    rmse: rmse.toDouble(),
    r2: _evaluateOptNumber(metrics['r2']),
    drift: drift,
  );
}

/// Runs one evaluate request and returns its result.
/// Injectable so widget tests can fake evaluate without a
/// native library; the default ([evaluateInIsolate]) runs the
/// real Rust evaluate in a background isolate.
typedef EvaluateRunner = Future<RustEvaluateResult> Function(String inputJson);

/// Default [EvaluateRunner]: load the Rust engine *inside* a
/// background isolate and evaluate there (scoring every row
/// through the model can take a moment on a phone). One
/// symbol scores both single models and ensemble bundles, so
/// no separate ensemble check is needed. No native library /
/// older build without `mmte_evaluate_json` = a failure
/// result the UI explains — there is no fake Dart metrics
/// fallback.
Future<RustEvaluateResult> evaluateInIsolate(String inputJson) {
  return Isolate.run(() {
    final engine = RustEngine.tryLoad();
    if (engine == null || !engine.canEvaluate) {
      return const RustEvaluateResult.failure(
        'evaluate is unavailable in this Rust engine build',
      );
    }
    return engine.evaluate(inputJson);
  });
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

/// A [ChatEngine] that can also apply reply controls
/// ([ChatSamplingOptions]) through
/// `mmte_chat_with_sampling_json`. Separate from [ChatEngine]
/// so existing engines/fakes keep working unchanged: the Bot
/// page checks for this interface, and an engine without it
/// (or with [canChatWithSampling] false — an older native
/// build without the symbol) answers with fixed defaults and
/// the UI says the controls need a newer engine, never
/// pretending they applied.
abstract interface class SamplingChatEngine implements ChatEngine {
  /// True when this build carries
  /// `mmte_chat_with_sampling_json`.
  bool get canChatWithSampling;

  /// Answer [question] applying [options]. When the symbol is
  /// missing this falls back to [chat] and the result's
  /// `samplingApplied` is false.
  RustChatResult chatWithSampling(
    Uint8List modelBytes,
    String question,
    ChatSamplingOptions options,
  );
}

class RustEngine
    implements
        SamplingChatEngine,
        TextTrainEngine,
        ImageEngine,
        AudioEngine,
        ForecastEngine,
        MultivariateForecastEngine,
        EnsembleEngine {
  RustEngine._(
    this._predict,
    this._free,
    this.version, [
    this._exportGguf,
    this._freeBytes,
    this._chat,
    this._modelInfo,
    this._trainText,
    this._trainImage,
    this._predictImage,
    this._trainAudio,
    this._predictAudio,
    this._trainForecast,
    this._predictForecast,
    this._tune,
    this._cv,
    this._trainEnsemble,
    this._predictEnsemble,
    this._predictEnsembleBase64,
    this._explain,
    this._explainEnsemble,
    this._evaluate,
    this._chatWithSampling,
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

  /// Image training entry point; null when the loaded library
  /// predates `mmte_train_image_json` (prediction/chat/text
  /// training still work then, and the Train page explains
  /// image training needs a newer build).
  final _TrainImageNative? _trainImage;

  /// Image prediction entry point; null when the loaded library
  /// predates `mmte_predict_image_json` (the Bot page then
  /// explains image prediction needs a newer build).
  final _PredictImageDart? _predictImage;

  /// Audio training entry point; null when the loaded library
  /// predates `mmte_train_audio_json` (the Train page then
  /// explains audio training needs a newer build).
  final _TrainAudioNative? _trainAudio;

  /// Audio prediction entry point; null when the loaded library
  /// predates `mmte_predict_audio_json` (the Bot page then
  /// explains audio prediction needs a newer build).
  final _PredictAudioNative? _predictAudio;

  /// Forecast training entry point; null when the loaded library
  /// predates `mmte_train_forecast_json` (the Train page then
  /// explains forecast training needs a newer build).
  final _TrainForecastNative? _trainForecast;

  /// Forecast prediction entry point; null when the loaded
  /// library predates `mmte_predict_forecast_json` (the Bot
  /// page then explains forecast prediction needs a newer
  /// build).
  final _PredictForecastNative? _predictForecast;

  /// CSV tune entry point; null when the loaded library
  /// predates `mmte_tune_json` (the Train page then explains
  /// tune needs a newer build; normal CSV training still
  /// works in Dart).
  final _TuneNative? _tune;

  /// CSV cross-validation entry point; null when the loaded
  /// library predates `mmte_cv_json` (the Train page then
  /// explains CV needs a newer build; normal CSV training
  /// still works in Dart).
  final _CvNative? _cv;

  /// CSV ensemble training entry point; null when the loaded
  /// library predates `mmte_train_ensemble_json` (the Train
  /// page then explains ensemble training needs a newer
  /// build; normal CSV training still works in Dart).
  final _TrainEnsembleNative? _trainEnsemble;

  /// Ensemble prediction entry points; either may be null
  /// when the loaded library predates it (the Bot page then
  /// explains ensemble prediction needs a newer build). The
  /// raw-bytes entry is preferred; the base64 twin is the
  /// fallback for builds carrying only that one.
  final _PredictEnsembleDart? _predictEnsemble;
  final _PredictEnsembleBase64Native? _predictEnsembleBase64;

  /// Explain entry point; null when the loaded library
  /// predates `mmte_explain_json` (the Train page then
  /// explains explain needs a newer build).
  final _ExplainNative? _explain;

  /// Ensemble explain entry point; null when the loaded library
  /// predates `mmte_explain_ensemble_json` (single-model explain
  /// may still work then; the Train page says ensemble explain
  /// needs a newer build).
  final _ExplainNative? _explainEnsemble;

  /// Evaluate entry point; null when the loaded library
  /// predates `mmte_evaluate_json` (the Train page then
  /// explains evaluate needs a newer build). One symbol
  /// scores single models and ensemble bundles alike.
  final _EvaluateNative? _evaluate;

  /// Sampling chat entry point; null when the loaded library
  /// predates `mmte_chat_with_sampling_json` (plain chat still
  /// works then, with fixed defaults; the Bot page says reply
  /// controls need a newer build).
  final _ChatWithSamplingDart? _chatWithSampling;

  /// Native engine version string (e.g. "0.6.0").
  final String version;

  static RustEngine? _cached;
  static bool _triedLoad = false;

  /// Whether [platform] links the Rust engine statically into the
  /// app binary, so symbols are looked up in the process image
  /// (`DynamicLibrary.process()`) instead of dlopen-ing a file.
  /// iOS only: App Store rules + the staticlib build
  /// (scripts/build-ios-ffi.sh) mean there is no `.dylib` file to
  /// open — the previous iOS candidate name could never load.
  /// Pure function of the platform name so tests can cover it.
  static bool usesProcessLibraryFor(String platform) => platform == 'ios';

  /// Current platform name for [usesProcessLibraryFor] /
  /// [libraryCandidatesFor].
  static String get _platformName {
    if (Platform.isAndroid) return 'android';
    if (Platform.isIOS) return 'ios';
    if (Platform.isMacOS) return 'macos';
    if (Platform.isLinux) return 'linux';
    if (Platform.isWindows) return 'windows';
    return 'other';
  }

  /// Candidate library file names per platform, in try order.
  /// Desktop bundles place the cdylib next to / near the
  /// executable (Windows: exe dir; Linux: bundle `lib/`; macOS:
  /// `Contents/Frameworks`), and a bare dlopen name does not
  /// search those on macOS/Linux, so resolve relative to the
  /// executable first, then fall back to the bare name (Android
  /// jniLibs / system paths). iOS returns no file candidates: it
  /// uses the process image (see [usesProcessLibraryFor]).
  /// Pure function so tests can cover every platform.
  static List<String> libraryCandidatesFor(String platform, String? exeDir) {
    switch (platform) {
      case 'android':
        return const ['libmm_ai_train_engine.so'];
      case 'linux':
        return [
          if (exeDir != null) '$exeDir/lib/libmm_ai_train_engine.so',
          if (exeDir != null) '$exeDir/libmm_ai_train_engine.so',
          'libmm_ai_train_engine.so',
        ];
      case 'macos':
        return [
          if (exeDir != null)
            '$exeDir/../Frameworks/libmm_ai_train_engine.dylib',
          if (exeDir != null) '$exeDir/libmm_ai_train_engine.dylib',
          'libmm_ai_train_engine.dylib',
        ];
      case 'windows':
        return [
          if (exeDir != null) '$exeDir\\mm_ai_train_engine.dll',
          'mm_ai_train_engine.dll',
        ];
      default: // ios (process image) and anything else
        return const [];
    }
  }

  /// Candidate paths for this platform; see [libraryCandidatesFor].
  static List<String> libraryCandidates() {
    String? exeDir;
    try {
      exeDir = File(Platform.resolvedExecutable).parent.path;
    } catch (_) {
      exeDir = null;
    }
    return libraryCandidatesFor(_platformName, exeDir);
  }

  /// Try to load the native library once. Returns null (Dart fallback)
  /// if it is absent or anything throws — never propagates.
  static RustEngine? tryLoad() {
    if (_triedLoad) return _cached;
    _triedLoad = true;
    try {
      // iOS: statically linked, symbols live in the process image.
      // If the static library was not staged/linked, the symbol
      // lookup below throws and we fall back to Dart, as before.
      final loaders = <DynamicLibrary Function()>[
        if (usesProcessLibraryFor(_platformName)) DynamicLibrary.process,
        for (final name in libraryCandidates())
          () => DynamicLibrary.open(name),
      ];
      for (final load in loaders) {
        try {
          final lib = load();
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
          // Optional pair: an older library without image
          // train/predict still loads for prediction/chat/text
          // training; image features report unavailable.
          _TrainImageNative? trainImageFn;
          _PredictImageDart? predictImageFn;
          try {
            trainImageFn = lib
                .lookupFunction<_TrainImageNative, _TrainImageNative>(
                  'mmte_train_image_json',
                );
          } catch (_) {
            trainImageFn = null;
          }
          try {
            predictImageFn = lib
                .lookupFunction<_PredictImageNative, _PredictImageDart>(
                  'mmte_predict_image_json',
                );
          } catch (_) {
            predictImageFn = null;
          }
          // Optional: an older library without audio train/predict
          // or forecast train/predict still loads for the rest;
          // those features report unavailable.
          _TrainAudioNative? trainAudioFn;
          try {
            trainAudioFn = lib
                .lookupFunction<_TrainAudioNative, _TrainAudioNative>(
                  'mmte_train_audio_json',
                );
          } catch (_) {
            trainAudioFn = null;
          }
          _PredictAudioNative? predictAudioFn;
          try {
            predictAudioFn = lib
                .lookupFunction<_PredictAudioNative, _PredictAudioNative>(
                  'mmte_predict_audio_json',
                );
          } catch (_) {
            predictAudioFn = null;
          }
          _TrainForecastNative? trainForecastFn;
          try {
            trainForecastFn = lib
                .lookupFunction<_TrainForecastNative, _TrainForecastNative>(
                  'mmte_train_forecast_json',
                );
          } catch (_) {
            trainForecastFn = null;
          }
          _PredictForecastNative? predictForecastFn;
          try {
            predictForecastFn = lib
                .lookupFunction<_PredictForecastNative, _PredictForecastNative>(
                  'mmte_predict_forecast_json',
                );
          } catch (_) {
            predictForecastFn = null;
          }
          _TuneNative? tuneFn;
          try {
            tuneFn = lib.lookupFunction<_TuneNative, _TuneNative>(
              'mmte_tune_json',
            );
          } catch (_) {
            tuneFn = null;
          }
          _CvNative? cvFn;
          try {
            cvFn = lib.lookupFunction<_CvNative, _CvNative>('mmte_cv_json');
          } catch (_) {
            cvFn = null;
          }
          _TrainEnsembleNative? trainEnsembleFn;
          try {
            trainEnsembleFn = lib
                .lookupFunction<_TrainEnsembleNative, _TrainEnsembleNative>(
                  'mmte_train_ensemble_json',
                );
          } catch (_) {
            trainEnsembleFn = null;
          }
          _PredictEnsembleDart? predictEnsembleFn;
          try {
            predictEnsembleFn = lib
                .lookupFunction<_PredictEnsembleNative, _PredictEnsembleDart>(
                  'mmte_predict_ensemble_json',
                );
          } catch (_) {
            predictEnsembleFn = null;
          }
          _PredictEnsembleBase64Native? predictEnsembleBase64Fn;
          try {
            predictEnsembleBase64Fn = lib
                .lookupFunction<
                  _PredictEnsembleBase64Native,
                  _PredictEnsembleBase64Native
                >('mmte_predict_ensemble_base64_json');
          } catch (_) {
            predictEnsembleBase64Fn = null;
          }
          _ExplainNative? explainFn;
          try {
            explainFn = lib.lookupFunction<_ExplainNative, _ExplainNative>(
              'mmte_explain_json',
            );
          } catch (_) {
            explainFn = null;
          }
          _ExplainNative? explainEnsembleFn;
          try {
            explainEnsembleFn = lib
                .lookupFunction<_ExplainNative, _ExplainNative>(
                  'mmte_explain_ensemble_json',
                );
          } catch (_) {
            explainEnsembleFn = null;
          }
          _EvaluateNative? evaluateFn;
          try {
            evaluateFn = lib.lookupFunction<_EvaluateNative, _EvaluateNative>(
              'mmte_evaluate_json',
            );
          } catch (_) {
            evaluateFn = null;
          }
          // Optional: reply controls. Looked up on its own so an
          // older library without it still chats with defaults.
          _ChatWithSamplingDart? chatWithSamplingFn;
          try {
            chatWithSamplingFn = lib
                .lookupFunction<_ChatWithSamplingNative, _ChatWithSamplingDart>(
                  'mmte_chat_with_sampling_json',
                );
          } catch (_) {
            chatWithSamplingFn = null;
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
            trainImageFn,
            predictImageFn,
            trainAudioFn,
            predictAudioFn,
            trainForecastFn,
            predictForecastFn,
            tuneFn,
            cvFn,
            trainEnsembleFn,
            predictEnsembleFn,
            predictEnsembleBase64Fn,
            explainFn,
            explainEnsembleFn,
            evaluateFn,
            chatWithSamplingFn,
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

  /// True when this build can apply reply controls
  /// (`mmte_chat_with_sampling_json` present).
  @override
  bool get canChatWithSampling =>
      _chatWithSampling != null && _modelInfo != null;

  /// Answer [question] applying [options] via
  /// `mmte_chat_with_sampling_json`. An older build without
  /// that symbol falls back to [chat] (fixed defaults) and
  /// marks `samplingApplied: false` so the UI can say the
  /// controls were not applied — never faked.
  @override
  RustChatResult chatWithSampling(
    Uint8List modelBytes,
    String question,
    ChatSamplingOptions options,
  ) {
    final chatFn = _chatWithSampling;
    if (chatFn == null) {
      final fallback = chat(modelBytes, question);
      return RustChatResult(
        answer: fallback.answer,
        error: fallback.error,
        samplingApplied: false,
      );
    }
    if (modelBytes.isEmpty) {
      return const RustChatResult.failure('text model file is empty');
    }
    Pointer<Utf8>? questionPtr;
    Pointer<Utf8>? optionsPtr;
    try {
      questionPtr = question.toNativeUtf8();
      optionsPtr = encodeChatSamplingOptions(options).toNativeUtf8();
      final reply = _callWithModelBytes(
        modelBytes,
        (bytes, len) => chatFn(bytes, len, questionPtr!, optionsPtr!),
      );
      if (reply == null) {
        return const RustChatResult.failure('Rust engine chat call failed');
      }
      final parsed = parseRustChatReply(reply);
      return RustChatResult(
        answer: parsed.answer,
        error: parsed.error,
        samplingApplied: parsed.ok,
      );
    } catch (_) {
      return const RustChatResult.failure('Rust engine chat call failed');
    } finally {
      if (questionPtr != null) calloc.free(questionPtr);
      if (optionsPtr != null) calloc.free(optionsPtr);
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

  /// True when this library build can train image models.
  bool get canTrainImage => _trainImage != null;

  /// Train a tiny CNN on labelled images via Rust
  /// (`mmte_train_image_json`). Synchronous native call that can
  /// take seconds to minutes — call it from a background isolate
  /// ([trainImageInIsolate]), never on the UI isolate. Any
  /// failure is an error result with a message the UI can show.
  RustImageTrainResult trainImage(String inputJson) {
    final trainFn = _trainImage;
    if (trainFn == null) {
      return const RustImageTrainResult.failure(
        'image training is unavailable in this Rust engine build',
      );
    }
    Pointer<Utf8>? inputPtr;
    Pointer<Utf8>? resultPtr;
    try {
      inputPtr = inputJson.toNativeUtf8();
      resultPtr = trainFn(inputPtr);
      if (resultPtr == nullptr) {
        return const RustImageTrainResult.failure(
          'Rust engine image training call failed',
        );
      }
      return parseRustImageTrainReply(resultPtr.toDartString());
    } catch (_) {
      return const RustImageTrainResult.failure(
        'Rust engine image training call failed',
      );
    } finally {
      if (resultPtr != null && resultPtr != nullptr) _free(resultPtr);
      if (inputPtr != null) calloc.free(inputPtr);
    }
  }

  /// True when this library build can predict images.
  @override
  bool get canPredictImage => _predictImage != null && _modelInfo != null;

  /// Predict the class of [imageBytes] with the image GGUF in
  /// [modelBytes] via Rust (`mmte_predict_image_json`).
  /// Synchronous native call: the model is re-parsed from bytes
  /// and the image decoded/resized on the calling isolate, so
  /// the UI shows a busy state before calling. Any failure is
  /// an error result with a message the UI can show.
  @override
  RustImagePredictResult predictImage(
    Uint8List modelBytes,
    Uint8List imageBytes,
  ) {
    final predictFn = _predictImage;
    if (predictFn == null) {
      return const RustImagePredictResult.failure(
        'image prediction is unavailable in this Rust engine build',
      );
    }
    if (modelBytes.isEmpty) {
      return const RustImagePredictResult.failure('image model file is empty');
    }
    if (imageBytes.isEmpty) {
      return const RustImagePredictResult.failure('image file is empty');
    }
    Pointer<Utf8>? imagePtr;
    try {
      imagePtr = base64Encode(imageBytes).toNativeUtf8();
      final reply = _callWithModelBytes(
        modelBytes,
        (bytes, len) => predictFn(bytes, len, imagePtr!),
      );
      if (reply == null) {
        return const RustImagePredictResult.failure(
          'Rust engine image prediction call failed',
        );
      }
      return parseRustImagePredictReply(reply);
    } catch (_) {
      return const RustImagePredictResult.failure(
        'Rust engine image prediction call failed',
      );
    } finally {
      if (imagePtr != null) calloc.free(imagePtr);
    }
  }

  /// Call a single-JSON-argument native entry point and return
  /// its reply text, freeing the native reply string. Null on
  /// any failure.
  String? _callJson(
    Pointer<Utf8> Function(Pointer<Utf8> inputJson) call,
    String inputJson,
  ) {
    Pointer<Utf8>? inputPtr;
    Pointer<Utf8>? resultPtr;
    try {
      inputPtr = inputJson.toNativeUtf8();
      resultPtr = call(inputPtr);
      if (resultPtr == nullptr) return null;
      return resultPtr.toDartString();
    } catch (_) {
      return null;
    } finally {
      if (resultPtr != null && resultPtr != nullptr) _free(resultPtr);
      if (inputPtr != null) calloc.free(inputPtr);
    }
  }

  /// True when this library build can train audio models.
  bool get canTrainAudio => _trainAudio != null;

  /// Train an audio classifier on labelled .wav clips via Rust
  /// (`mmte_train_audio_json`). Synchronous native call that can
  /// take seconds to minutes — call it from a background isolate
  /// ([trainAudioInIsolate]), never on the UI isolate. Any
  /// failure is an error result with a message the UI can show.
  RustAudioTrainResult trainAudio(String inputJson) {
    final trainFn = _trainAudio;
    if (trainFn == null) {
      return const RustAudioTrainResult.failure(
        'audio training is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(trainFn, inputJson);
    if (reply == null) {
      return const RustAudioTrainResult.failure(
        'Rust engine audio training call failed',
      );
    }
    return parseRustAudioTrainReply(reply);
  }

  /// True when this library build can predict audio.
  @override
  bool get canPredictAudio => _predictAudio != null && _modelInfo != null;

  /// Predict the class of [wavBytes] with the audio GGUF in
  /// [modelBytes] via Rust (`mmte_predict_audio_json`): model
  /// and clip cross base64-encoded in the single JSON argument.
  /// Synchronous native call, so the UI shows a busy state
  /// before calling. Any failure is an error result with a
  /// message the UI can show.
  @override
  RustAudioPredictResult predictAudio(
    Uint8List modelBytes,
    Uint8List wavBytes,
  ) {
    final predictFn = _predictAudio;
    if (predictFn == null) {
      return const RustAudioPredictResult.failure(
        'audio prediction is unavailable in this Rust engine build',
      );
    }
    if (modelBytes.isEmpty) {
      return const RustAudioPredictResult.failure('audio model file is empty');
    }
    if (wavBytes.isEmpty) {
      return const RustAudioPredictResult.failure('audio file is empty');
    }
    final reply = _callJson(
      predictFn,
      encodeAudioPredictRequest(ggufBytes: modelBytes, wavBytes: wavBytes),
    );
    if (reply == null) {
      return const RustAudioPredictResult.failure(
        'Rust engine audio prediction call failed',
      );
    }
    return parseRustAudioPredictReply(reply);
  }

  /// True when this library build can train forecast models.
  bool get canTrainForecast => _trainForecast != null;

  /// Train a forecast model on a numeric series via Rust
  /// (`mmte_train_forecast_json`). Synchronous native call —
  /// call it from a background isolate
  /// ([trainForecastInIsolate]), never on the UI isolate. Any
  /// failure is an error result with a message the UI can show.
  RustForecastTrainResult trainForecast(String inputJson) {
    final trainFn = _trainForecast;
    if (trainFn == null) {
      return const RustForecastTrainResult.failure(
        'forecast training is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(trainFn, inputJson);
    if (reply == null) {
      return const RustForecastTrainResult.failure(
        'Rust engine forecast training call failed',
      );
    }
    return parseRustForecastTrainReply(reply);
  }

  /// True when this library build can predict forecasts.
  @override
  bool get canPredictForecast => _predictForecast != null && _modelInfo != null;

  /// Predict the next values from [values] with the forecast
  /// GGUF in [modelBytes] via Rust
  /// (`mmte_predict_forecast_json`): the model crosses
  /// base64-encoded in the single JSON argument, like audio
  /// prediction. Synchronous native call, so the UI shows a
  /// busy state before calling. Any failure is an error result
  /// with a message the UI can show.
  @override
  RustForecastPredictResult predictForecast(
    Uint8List modelBytes,
    List<double> values,
  ) {
    final predictFn = _predictForecast;
    if (predictFn == null) {
      return const RustForecastPredictResult.failure(
        'forecast prediction is unavailable in this Rust engine build',
      );
    }
    if (modelBytes.isEmpty) {
      return const RustForecastPredictResult.failure(
        'forecast model file is empty',
      );
    }
    if (values.isEmpty || values.any((v) => !v.isFinite)) {
      return const RustForecastPredictResult.failure(
        'recent values must be finite numbers',
      );
    }
    final reply = _callJson(
      predictFn,
      encodeForecastPredictRequest(ggufBytes: modelBytes, values: values),
    );
    if (reply == null) {
      return const RustForecastPredictResult.failure(
        'Rust engine forecast prediction call failed',
      );
    }
    return parseRustForecastPredictReply(reply);
  }

  /// Predict the next target values from multi-column [rows]
  /// via Rust (`mmte_predict_forecast_json` with `rows`, no
  /// `values`): an older engine build without row support
  /// errors on the missing `values` instead of silently
  /// predicting from one column, and that error is shown.
  @override
  RustForecastPredictResult predictForecastRows(
    Uint8List modelBytes,
    List<List<double>> rows,
  ) {
    final predictFn = _predictForecast;
    if (predictFn == null) {
      return const RustForecastPredictResult.failure(
        'forecast prediction is unavailable in this Rust engine build',
      );
    }
    if (modelBytes.isEmpty) {
      return const RustForecastPredictResult.failure(
        'forecast model file is empty',
      );
    }
    if (rows.isEmpty ||
        rows.any(
          (row) =>
              row.isEmpty ||
              row.length != rows.first.length ||
              row.any((v) => !v.isFinite),
        )) {
      return const RustForecastPredictResult.failure(
        'recent rows must be equal-length rows of finite numbers',
      );
    }
    final reply = _callJson(
      predictFn,
      encodeForecastPredictRequest(ggufBytes: modelBytes, rows: rows),
    );
    if (reply == null) {
      return const RustForecastPredictResult.failure(
        'Rust engine forecast prediction call failed',
      );
    }
    return parseRustForecastPredictReply(reply);
  }

  /// True when this library build can run the CSV tune search.
  bool get canTune => _tune != null;

  /// Search hyper-parameters for the CSV in the request via
  /// Rust (`mmte_tune_json`). Synchronous native call that
  /// trains several models — call it from a background isolate
  /// ([tuneInIsolate]), never on the UI isolate. Any failure
  /// is an error result with a message the UI can show.
  RustTuneResult tune(String inputJson) {
    final tuneFn = _tune;
    if (tuneFn == null) {
      return const RustTuneResult.failure(
        'tune search is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(tuneFn, inputJson);
    if (reply == null) {
      return const RustTuneResult.failure(
        'Rust engine tune search call failed',
      );
    }
    return parseRustTuneReply(reply);
  }

  /// True when this library build can run CSV
  /// cross-validation.
  bool get canCv => _cv != null;

  /// Cross-validate the CSV in the request via Rust
  /// (`mmte_cv_json`). Synchronous native call that trains
  /// one model per fold — call it from a background isolate
  /// ([cvInIsolate]), never on the UI isolate. Any failure
  /// is an error result with a message the UI can show.
  RustCvResult cv(String inputJson) {
    final cvFn = _cv;
    if (cvFn == null) {
      return const RustCvResult.failure(
        'cross-validation is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(cvFn, inputJson);
    if (reply == null) {
      return const RustCvResult.failure(
        'Rust engine cross-validation call failed',
      );
    }
    return parseRustCvReply(reply);
  }

  /// True when this library build can train CSV ensembles.
  bool get canTrainEnsemble => _trainEnsemble != null;

  /// Train an ensemble on the CSV in the request via Rust
  /// (`mmte_train_ensemble_json`). Synchronous native call
  /// that trains several member models — call it from a
  /// background isolate ([trainEnsembleInIsolate]), never on
  /// the UI isolate. Any failure is an error result with a
  /// message the UI can show.
  RustEnsembleResult trainEnsemble(String inputJson) {
    final trainEnsembleFn = _trainEnsemble;
    if (trainEnsembleFn == null) {
      return const RustEnsembleResult.failure(
        'ensemble training is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(trainEnsembleFn, inputJson);
    if (reply == null) {
      return const RustEnsembleResult.failure(
        'Rust engine ensemble training call failed',
      );
    }
    return parseRustEnsembleReply(reply);
  }

  /// True when this library build can predict with ensemble
  /// bundles (either predict entry point + model info, so the
  /// Bot page can describe the bundle before predicting).
  @override
  bool get canPredictEnsemble =>
      (_predictEnsemble != null || _predictEnsembleBase64 != null) &&
      _modelInfo != null;

  /// Predict one feature row with the ensemble GGUF in
  /// [modelBytes] via Rust: raw bytes through
  /// `mmte_predict_ensemble_json` when present, else the
  /// base64 twin. Synchronous native call (the bundle is
  /// re-parsed and every member runs), so the UI shows a busy
  /// state before calling. Any failure is an error result
  /// with a message the UI can show — never a Dart average of
  /// one member.
  @override
  RustEnsemblePredictResult predictEnsemble(
    Uint8List modelBytes,
    List<double> features,
  ) {
    if (modelBytes.isEmpty) {
      return const RustEnsemblePredictResult.failure(
        'ensemble model file is empty',
      );
    }
    if (features.isEmpty || features.any((v) => !v.isFinite)) {
      return const RustEnsemblePredictResult.failure(
        'feature values must be finite numbers',
      );
    }
    final predictFn = _predictEnsemble;
    if (predictFn != null) {
      Pointer<Utf8>? featuresPtr;
      try {
        featuresPtr = encodeFeatures(features).toNativeUtf8();
        final reply = _callWithModelBytes(
          modelBytes,
          (bytes, len) => predictFn(bytes, len, featuresPtr!),
        );
        if (reply == null) {
          return const RustEnsemblePredictResult.failure(
            'Rust engine ensemble prediction call failed',
          );
        }
        return parseRustEnsemblePredictReply(reply);
      } catch (_) {
        return const RustEnsemblePredictResult.failure(
          'Rust engine ensemble prediction call failed',
        );
      } finally {
        if (featuresPtr != null) calloc.free(featuresPtr);
      }
    }
    final base64Fn = _predictEnsembleBase64;
    if (base64Fn == null) {
      return const RustEnsemblePredictResult.failure(
        'ensemble prediction is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(
      base64Fn,
      encodeEnsemblePredictBase64Request(
        ggufBytes: modelBytes,
        features: features,
      ),
    );
    if (reply == null) {
      return const RustEnsemblePredictResult.failure(
        'Rust engine ensemble prediction call failed',
      );
    }
    return parseRustEnsemblePredictReply(reply);
  }

  /// True when this library build can explain tabular models.
  bool get canExplain => _explain != null;

  /// Permutation-importance explain via Rust
  /// (`mmte_explain_json`). Synchronous native call that
  /// scores the dataset 1 + features × repeats times — call
  /// it from a background isolate ([explainInIsolate]), never
  /// on the UI isolate. Any failure is an error result with
  /// a message the UI can show.
  RustExplainResult explain(String inputJson) {
    final explainFn = _explain;
    if (explainFn == null) {
      return const RustExplainResult.failure(
        'explain is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(explainFn, inputJson);
    if (reply == null) {
      return const RustExplainResult.failure('Rust engine explain call failed');
    }
    return parseRustExplainReply(reply);
  }

  /// True when this library build can explain ensemble bundles
  /// (averaged-probability permutation importance).
  bool get canExplainEnsemble => _explainEnsemble != null;

  /// Permutation-importance explain of an ensemble GGUF bundle
  /// via Rust (`mmte_explain_ensemble_json`, request from
  /// [encodeEnsembleExplainRequest]). Synchronous native call —
  /// call it from a background isolate ([explainInIsolate]),
  /// never on the UI isolate.
  RustExplainResult explainEnsemble(String inputJson) {
    final explainFn = _explainEnsemble;
    if (explainFn == null) {
      return const RustExplainResult.failure(
        'ensemble explain is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(explainFn, inputJson);
    if (reply == null) {
      return const RustExplainResult.failure(
        'Rust engine ensemble explain call failed',
      );
    }
    return parseRustExplainReply(reply);
  }

  /// True when this library build can evaluate tabular models
  /// (single model and ensemble bundle alike).
  bool get canEvaluate => _evaluate != null;

  /// Metrics for a trained tabular model on labelled CSV via
  /// Rust (`mmte_evaluate_json`, request from
  /// [encodeEvaluateRequest] / [encodeEnsembleEvaluateRequest]).
  /// Synchronous native call that scores every CSV row — call
  /// it from a background isolate ([evaluateInIsolate]), never
  /// on the UI isolate. Any failure is an error result with a
  /// message the UI can show.
  RustEvaluateResult evaluate(String inputJson) {
    final evaluateFn = _evaluate;
    if (evaluateFn == null) {
      return const RustEvaluateResult.failure(
        'evaluate is unavailable in this Rust engine build',
      );
    }
    final reply = _callJson(evaluateFn, inputJson);
    if (reply == null) {
      return const RustEvaluateResult.failure(
        'Rust engine evaluate call failed',
      );
    }
    return parseRustEvaluateReply(reply);
  }
}
