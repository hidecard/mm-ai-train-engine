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
///
/// The GGUF pair is looked up optionally: an older native library
/// without it still predicts, and GGUF export simply reports
/// unavailable (null) so the UI can point at JSON save instead.
library;

import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show Platform;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

typedef _VersionNative = Pointer<Utf8> Function();
typedef _PredictNative = Pointer<Utf8> Function(
    Pointer<Utf8> modelJson, Pointer<Utf8> featuresJson);
typedef _FreeNative = Void Function(Pointer<Utf8> ptr);
typedef _FreeDart = void Function(Pointer<Utf8> ptr);
typedef _ExportGgufNative = Pointer<Uint8> Function(
    Pointer<Utf8> modelJson, Pointer<Size> outLen);
typedef _FreeBytesNative = Void Function(Pointer<Uint8> ptr, Size len);
typedef _FreeBytesDart = void Function(Pointer<Uint8> ptr, int len);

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

class RustEngine {
  RustEngine._(this._predict, this._free, this.version,
      [this._exportGguf, this._freeBytes]);

  final _PredictNative _predict;
  final _FreeDart _free;

  /// GGUF export pair; both null when the loaded library predates
  /// `mmte_export_gguf` (prediction still works then).
  final _ExportGgufNative? _exportGguf;
  final _FreeBytesDart? _freeBytes;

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
          final versionFn =
              lib.lookupFunction<_VersionNative, _VersionNative>(
                  'mmte_version');
          final predictFn =
              lib.lookupFunction<_PredictNative, _PredictNative>(
                  'mmte_predict_json');
          final freeFn =
              lib.lookupFunction<_FreeNative, _FreeDart>('mmte_free_string');
          final version = versionFn().toDartString();
          if (version.isEmpty) continue;
          // Optional pair: an older library without GGUF export
          // still loads for prediction; export reports unavailable.
          _ExportGgufNative? exportGgufFn;
          _FreeBytesDart? freeBytesFn;
          try {
            exportGgufFn =
                lib.lookupFunction<_ExportGgufNative, _ExportGgufNative>(
                    'mmte_export_gguf');
            freeBytesFn =
                lib.lookupFunction<_FreeBytesNative, _FreeBytesDart>(
                    'mmte_free_bytes');
          } catch (_) {
            exportGgufFn = null;
            freeBytesFn = null;
          }
          _cached = RustEngine._(
              predictFn, freeFn, version, exportGgufFn, freeBytesFn);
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
}
