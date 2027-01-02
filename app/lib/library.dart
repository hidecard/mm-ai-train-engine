/// Model library + app settings (theme, About) for Mm AI Train Engine.
///
/// Storage approach — no new dependency: `path_provider` is not in
/// pubspec (not even transitively) and this feature does not need a
/// heavy plugin, so the app-documents directory comes from a tiny
/// first-party MethodChannel (`mm_ai_train_engine/storage`,
/// implemented in Android `MainActivity.kt` returning `filesDir`
/// and macOS `MainFlutterWindow.swift` returning Application
/// Support), with an environment-based fallback on desktop
/// (Windows `%APPDATA%`, Linux `$XDG_DATA_HOME`/`~/.local/share`,
/// macOS `~/Library/Application Support`). Everything the library
/// and settings persist lives under that one directory:
///
///   <storage>/models/<id>.json|.gguf   model bytes
///   <storage>/models/<id>.companion.json  (MLP GGUF only: the
///       same model's JSON, so "Use in Bot" works — the Dart/Rust
///       MLP predictor takes JSON, not GGUF; ensemble GGUF bundles
///       never get one — no single JSON represents the average)
///   <storage>/models/index.json        library index
///   <storage>/settings.json            theme mode
///
/// File IO is synchronous inside async methods on purpose: model
/// files here are small (tiny MLP JSON / tiny GPT GGUF), and sync
/// IO keeps widget tests deterministic without runAsync plumbing.
/// Writes go to a `.tmp` sibling then rename, so a crash mid-write
/// does not corrupt the index/settings/model file.
library;

import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'model.dart';

/// App version shown in About. Keep in sync with pubspec.yaml
/// (`version: 1.30.0+33`); a widget test asserts this string.
const String appVersion = '1.30.0';
const String appBuildNumber = '34';

enum SavedModelKind { mlp, text, image, audio, forecast, ensemble }

extension SavedModelKindLabel on SavedModelKind {
  String get label => switch (this) {
    SavedModelKind.mlp => 'MLP',
    SavedModelKind.text => 'Text Q&A',
    SavedModelKind.image => 'Image',
    SavedModelKind.audio => 'Audio',
    SavedModelKind.forecast => 'Forecast',
    SavedModelKind.ensemble => 'Ensemble',
  };
  String get storageName => name;
  static SavedModelKind fromStorage(String? value) => switch (value) {
    'text' => SavedModelKind.text,
    'image' => SavedModelKind.image,
    'audio' => SavedModelKind.audio,
    'forecast' => SavedModelKind.forecast,
    'ensemble' => SavedModelKind.ensemble,
    _ => SavedModelKind.mlp,
  };
}

class SavedModel {
  const SavedModel({
    required this.id,
    required this.name,
    required this.kind,
    required this.format,
    required this.sizeBytes,
    required this.savedAt,
    required this.fileName,
    this.companionFileName,
    this.contentHash,
  });

  final String id;
  final String name;
  final SavedModelKind kind;

  /// 'json' or 'gguf'.
  final String format;
  final int sizeBytes;
  final DateTime savedAt;
  final String fileName;

  /// For MLP GGUF entries: the same model's JSON file name.
  final String? companionFileName;

  /// FNV-1a hash of the bytes, used to avoid duplicate entries
  /// when the same model is saved to a file and to the library.
  final String? contentHash;

  SavedModel renamed(String newName) => SavedModel(
    id: id,
    name: newName,
    kind: kind,
    format: format,
    sizeBytes: sizeBytes,
    savedAt: savedAt,
    fileName: fileName,
    companionFileName: companionFileName,
    contentHash: contentHash,
  );

  SavedModel withKind(SavedModelKind newKind) => SavedModel(
    id: id,
    name: name,
    kind: newKind,
    format: format,
    sizeBytes: sizeBytes,
    savedAt: savedAt,
    fileName: fileName,
    companionFileName: companionFileName,
    contentHash: contentHash,
  );

  Map<String, dynamic> toJson() => {
    'id': id,
    'name': name,
    'kind': kind.storageName,
    'format': format,
    'size_bytes': sizeBytes,
    'saved_at': savedAt.toIso8601String(),
    'file_name': fileName,
    'companion_file_name': companionFileName,
    'content_hash': contentHash,
  };

  factory SavedModel.fromJson(Map<String, dynamic> json) => SavedModel(
    id: json['id'].toString(),
    name: json['name'].toString(),
    kind: SavedModelKindLabel.fromStorage(json['kind']?.toString()),
    format: json['format'].toString(),
    sizeBytes: (json['size_bytes'] as num?)?.toInt() ?? 0,
    savedAt:
        DateTime.tryParse(json['saved_at']?.toString() ?? '') ??
        DateTime.fromMillisecondsSinceEpoch(0),
    fileName: json['file_name'].toString(),
    companionFileName: json['companion_file_name']?.toString(),
    contentHash: json['content_hash']?.toString(),
  );
}

/// Library list ordering (v3.2). `newest` is the store's own
/// order; the others are view-only and never rewrite the index.
enum LibrarySort { newest, name, largest }

extension LibrarySortLabel on LibrarySort {
  String get label => switch (this) {
    LibrarySort.newest => 'Newest first',
    LibrarySort.name => 'Name A–Z',
    LibrarySort.largest => 'Largest first',
  };
}

/// Search + kind-filter + sort for the library list (v3.2).
/// Pure and view-only: [models] is not mutated, and an empty
/// query with no kind returns every model. The query matches
/// the name, kind label and format, case-insensitively, so
/// "forecast", "GGUF" and a Myanmar/English name fragment all
/// work. Ties break by name then id so the order is stable
/// across rebuilds.
List<SavedModel> filterSavedModels(
  List<SavedModel> models, {
  String query = '',
  SavedModelKind? kind,
  LibrarySort sort = LibrarySort.newest,
}) {
  final q = query.trim().toLowerCase();
  final result = models.where((m) {
    if (kind != null && m.kind != kind) return false;
    if (q.isEmpty) return true;
    return m.name.toLowerCase().contains(q) ||
        m.kind.label.toLowerCase().contains(q) ||
        m.format.toLowerCase().contains(q);
  }).toList();
  int byName(SavedModel a, SavedModel b) {
    final n = a.name.toLowerCase().compareTo(b.name.toLowerCase());
    return n != 0 ? n : a.id.compareTo(b.id);
  }

  result.sort(switch (sort) {
    LibrarySort.newest => (a, b) {
      final d = b.savedAt.compareTo(a.savedAt);
      return d != 0 ? d : byName(a, b);
    },
    LibrarySort.name => byName,
    LibrarySort.largest => (a, b) {
      final d = b.sizeBytes.compareTo(a.sizeBytes);
      return d != 0 ? d : byName(a, b);
    },
  });
  return result;
}

/// FNV-1a 64-bit, hex. Dedup only — not a security hash.
String contentHashOf(List<int> bytes) {
  var hash = 0xcbf29ce484222325;
  for (final b in bytes) {
    hash ^= b & 0xff;
    hash = (hash * 0x100000001b3) & 0xffffffffffffffff;
  }
  return hash.toRadixString(16).padLeft(16, '0');
}

/// `general.architecture` of a GGUF file's metadata header, or
/// null when [bytes] are not GGUF / the header is malformed or
/// truncated before that key. Pure Dart mirror of the Rust
/// engine's `is_ensemble_gguf` header scan (same caps): it skips
/// metadata values without materializing them, so library kind
/// detection needs no native library. Our writers put
/// `general.architecture` first, so a header prefix is enough.
String? ggufArchitecture(Uint8List bytes) {
  var pos = 0;
  Uint8List? take(int n) {
    if (n < 0 || pos + n > bytes.length) return null;
    final slice = Uint8List.sublistView(bytes, pos, pos + n);
    pos += n;
    return slice;
  }

  int? u32() {
    final b = take(4);
    if (b == null) return null;
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
  }

  // Lengths/counts: reject anything past the caps (and past what a
  // Dart int shift could mangle) instead of trusting the header.
  int? u64Capped(int cap) {
    final b = take(8);
    if (b == null) return null;
    var value = 0;
    for (var i = 7; i >= 0; i--) {
      value = (value << 8) | b[i];
      if (value > cap) return null;
    }
    return value;
  }

  String? string() {
    final len = u64Capped(64 * 1024 * 1024);
    if (len == null) return null;
    final raw = take(len);
    if (raw == null) return null;
    return utf8.decode(raw, allowMalformed: true);
  }

  // Skip one metadata value; returns (ok, stringValue). Fixed-size
  // scalar types: u8/i8/bool, u16/i16, u32/i32/f32, u64/i64/f64.
  (bool, String?) value(int valueType, int depth) {
    if (depth > 4) return (false, null);
    final fixed = switch (valueType) {
      0 || 1 || 7 => 1,
      2 || 3 => 2,
      4 || 5 || 6 => 4,
      10 || 11 || 12 => 8,
      _ => null,
    };
    if (fixed != null) return (take(fixed) != null, null);
    switch (valueType) {
      case 8:
        final text = string();
        return (text != null, text);
      case 9:
        final elemType = u32();
        final count = u64Capped(16 * 1024 * 1024);
        if (elemType == null || count == null) return (false, null);
        for (var i = 0; i < count; i++) {
          if (!value(elemType, depth + 1).$1) return (false, null);
        }
        return (true, null);
      default:
        return (false, null);
    }
  }

  final magic = take(4);
  if (magic == null ||
      magic[0] != 0x47 || // G
      magic[1] != 0x47 || // G
      magic[2] != 0x55 || // U
      magic[3] != 0x46) {
    // F
    return null;
  }
  final version = u32();
  if (version != 2 && version != 3) return null;
  if (u64Capped(100000000) == null) return null; // tensor count
  final kvCount = u64Capped(100000);
  if (kvCount == null) return null;
  for (var i = 0; i < kvCount; i++) {
    final key = string();
    final valueType = u32();
    if (key == null || valueType == null) return null;
    final (ok, text) = value(valueType, 0);
    if (!ok) return null;
    if (key == 'general.architecture') return text;
  }
  return null;
}

/// True when [bytes] are an `mmte-ensemble` GGUF bundle (the
/// `train --ensemble` / `mmte_train_ensemble_json` output).
bool isEnsembleGgufBytes(Uint8List bytes) =>
    ggufArchitecture(bytes) == 'mmte-ensemble';

String formatBytes(int bytes) {
  if (bytes < 1024) return '$bytes B';
  if (bytes < 1024 * 1024) return '${(bytes / 1024).toStringAsFixed(1)} KB';
  return '${(bytes / (1024 * 1024)).toStringAsFixed(2)} MB';
}

String formatSavedDate(DateTime date) {
  final local = date.toLocal();
  String two(int n) => n.toString().padLeft(2, '0');
  return '${local.year}-${two(local.month)}-${two(local.day)} '
      '${two(local.hour)}:${two(local.minute)}';
}

class ModelLibraryStore {
  ModelLibraryStore(this.root);

  /// App storage directory (see library doc comment).
  final Directory root;

  Directory get _modelsDir => Directory('${root.path}/models');
  File get _indexFile => File('${_modelsDir.path}/index.json');
  File get _settingsFile => File('${root.path}/settings.json');

  void _ensureDirs() {
    if (!_modelsDir.existsSync()) _modelsDir.createSync(recursive: true);
  }

  void _writeAtomic(File file, List<int> bytes) {
    file.parent.createSync(recursive: true);
    final tmp = File('${file.path}.tmp');
    tmp.writeAsBytesSync(bytes, flush: true);
    tmp.renameSync(file.path);
  }

  /// All saved models, newest first. Entries whose file vanished
  /// (deleted outside the app) are dropped from the result — the
  /// list never shows a model that is not really on disk. A
  /// corrupt index throws [FormatException] so the UI can say so
  /// instead of silently pretending the library is empty.
  List<SavedModel> list() {
    if (!_indexFile.existsSync()) return const [];
    final Object? decoded;
    try {
      decoded = jsonDecode(_indexFile.readAsStringSync());
    } on FormatException catch (e) {
      throw FormatException('Library index is corrupt: ${e.message}');
    }
    if (decoded is! List) {
      throw const FormatException('Library index is corrupt: not a list');
    }
    final models = <SavedModel>[];
    for (final entry in decoded) {
      if (entry is! Map<String, dynamic>) continue;
      var model = SavedModel.fromJson(entry);
      final file = File('${_modelsDir.path}/${model.fileName}');
      if (!file.existsSync()) continue;
      // Backward compat: ensembles saved before the ensemble kind
      // existed were stored as kind "mlp" (with a companion that
      // must never pose as the bundle). Detect the bundle from its
      // GGUF header and surface it as ensemble; the corrected kind
      // is persisted on the next index write (rename/delete/add).
      if (model.kind == SavedModelKind.mlp &&
          model.format == 'gguf' &&
          _fileIsEnsembleGguf(file)) {
        model = model.withKind(SavedModelKind.ensemble);
      }
      models.add(model);
    }
    models.sort((a, b) => b.savedAt.compareTo(a.savedAt));
    return models;
  }

  /// Header-prefix ensemble check for an on-disk GGUF: our writers
  /// put `general.architecture` first, so 64 KiB settles it; a
  /// foreign bundle with big metadata before that key gets one
  /// larger (4 MiB) rescan before giving up.
  bool _fileIsEnsembleGguf(File file) {
    RandomAccessFile? raf;
    try {
      raf = file.openSync();
      final length = raf.lengthSync();
      final first = raf.readSync(length < 65536 ? length : 65536);
      if (isEnsembleGgufBytes(first)) return true;
      if (length <= 65536) return false;
      raf.setPositionSync(0);
      return isEnsembleGgufBytes(
        raf.readSync(length < 4 * 1024 * 1024 ? length : 4 * 1024 * 1024),
      );
    } catch (_) {
      return false; // unreadable header: keep the stored kind
    } finally {
      raf?.closeSync();
    }
  }

  void _writeIndex(List<SavedModel> models) {
    _ensureDirs();
    _writeAtomic(
      _indexFile,
      utf8.encode(
        const JsonEncoder.withIndent(
          '  ',
        ).convert(models.map((m) => m.toJson()).toList()),
      ),
    );
  }

  /// Add a model to the library. Saving identical bytes again
  /// (same kind+format+hash) returns the existing entry instead
  /// of creating a duplicate.
  SavedModel add({
    required String name,
    required SavedModelKind kind,
    required String format,
    required Uint8List bytes,
    Uint8List? companionJsonBytes,
    DateTime? now,
  }) {
    _ensureDirs();
    // An ensemble GGUF bundle is kind ensemble whatever the caller
    // said (older callers passed mlp), and never keeps a companion
    // JSON: one member must not pose as the averaged bundle.
    final isEnsemble = format == 'gguf' && isEnsembleGgufBytes(bytes);
    final effectiveKind = isEnsemble ? SavedModelKind.ensemble : kind;
    final effectiveCompanion = isEnsemble ? null : companionJsonBytes;
    final hash = contentHashOf(bytes);
    final existing = list();
    for (final model in existing) {
      if (model.kind == effectiveKind &&
          model.format == format &&
          model.contentHash == hash) {
        return model;
      }
    }
    final savedAt = now ?? DateTime.now();
    final id = '${savedAt.microsecondsSinceEpoch.toRadixString(36)}-$hash'
        .substring(0, 24);
    final fileName = '$id.$format';
    _writeAtomic(File('${_modelsDir.path}/$fileName'), bytes);
    String? companionFileName;
    if (effectiveCompanion != null) {
      companionFileName = '$id.companion.json';
      _writeAtomic(
        File('${_modelsDir.path}/$companionFileName'),
        effectiveCompanion,
      );
    }
    final model = SavedModel(
      id: id,
      name: name.trim().isEmpty ? 'Model' : name.trim(),
      kind: effectiveKind,
      format: format,
      sizeBytes: bytes.length,
      savedAt: savedAt,
      fileName: fileName,
      companionFileName: companionFileName,
      contentHash: hash,
    );
    _writeIndex([...existing, model]);
    return model;
  }

  Uint8List readBytes(SavedModel model) =>
      File('${_modelsDir.path}/${model.fileName}').readAsBytesSync();

  /// The JSON that runs this model in the MLP bot: the file
  /// itself for JSON entries, the companion for MLP GGUF entries,
  /// null when neither exists (e.g. a text GGUF).
  Uint8List? readMlpJsonBytes(SavedModel model) {
    // Ensembles predict from the GGUF bundle, never a companion.
    if (model.kind == SavedModelKind.ensemble) return null;
    if (model.format == 'json') return readBytes(model);
    final companion = model.companionFileName;
    if (companion == null) return null;
    final file = File('${_modelsDir.path}/$companion');
    return file.existsSync() ? file.readAsBytesSync() : null;
  }

  SavedModel rename(String id, String newName) {
    final models = list();
    final index = models.indexWhere((m) => m.id == id);
    if (index < 0) throw StateError('Saved model not found: $id');
    final renamed = models[index].renamed(
      newName.trim().isEmpty ? models[index].name : newName.trim(),
    );
    models[index] = renamed;
    _writeIndex(models);
    return renamed;
  }

  /// Duplicate a saved model (v3.3): copies the file (and its
  /// companion JSON, if any) under a fresh id, named
  /// "<name> copy", "<name> copy 2", ... The copy is independent:
  /// renaming or deleting either entry never touches the other.
  /// Unlike [add], identical bytes are expected here, so the
  /// dedup check is bypassed on purpose.
  SavedModel duplicate(String id, {DateTime? now}) {
    final models = list();
    final source = models.firstWhere(
      (m) => m.id == id,
      orElse: () => throw StateError('Saved model not found: $id'),
    );
    final bytes = readBytes(source);
    Uint8List? companionBytes;
    final companion = source.companionFileName;
    if (companion != null) {
      final f = File('${_modelsDir.path}/$companion');
      if (f.existsSync()) companionBytes = f.readAsBytesSync();
    }
    final names = models.map((m) => m.name).toSet();
    var name = '${source.name} copy';
    var n = 2;
    while (names.contains(name)) {
      name = '${source.name} copy ${n++}';
    }
    final savedAt = now ?? DateTime.now();
    final hash = source.contentHash ?? contentHashOf(bytes);
    var newId = '${savedAt.microsecondsSinceEpoch.toRadixString(36)}-$hash'
        .substring(0, 24);
    var suffix = 1;
    final ids = models.map((m) => m.id).toSet();
    while (ids.contains(newId)) {
      newId = '${newId.substring(0, 22)}-${suffix++}';
    }
    final fileName = '$newId.${source.format}';
    _writeAtomic(File('${_modelsDir.path}/$fileName'), bytes);
    String? companionFileName;
    if (companionBytes != null) {
      companionFileName = '$newId.companion.json';
      _writeAtomic(
        File('${_modelsDir.path}/$companionFileName'),
        companionBytes,
      );
    }
    final copy = SavedModel(
      id: newId,
      name: name,
      kind: source.kind,
      format: source.format,
      sizeBytes: bytes.length,
      savedAt: savedAt,
      fileName: fileName,
      companionFileName: companionFileName,
      contentHash: hash,
    );
    _writeIndex([...models, copy]);
    return copy;
  }

  void delete(String id) {
    final models = list();
    final removed = models.where((m) => m.id == id).toList();
    models.removeWhere((m) => m.id == id);
    for (final model in removed) {
      final file = File('${_modelsDir.path}/${model.fileName}');
      if (file.existsSync()) file.deleteSync();
      final companion = model.companionFileName;
      if (companion != null) {
        final companionFile = File('${_modelsDir.path}/$companion');
        if (companionFile.existsSync()) companionFile.deleteSync();
      }
    }
    _writeIndex(models);
  }

  ThemeMode loadThemeMode() {
    try {
      if (!_settingsFile.existsSync()) return ThemeMode.system;
      final decoded = jsonDecode(_settingsFile.readAsStringSync());
      if (decoded is Map<String, dynamic>) {
        return switch (decoded['theme_mode']) {
          'light' => ThemeMode.light,
          'dark' => ThemeMode.dark,
          _ => ThemeMode.system,
        };
      }
    } catch (_) {
      // Corrupt settings: fall back to system theme, never crash.
    }
    return ThemeMode.system;
  }

  void saveThemeMode(ThemeMode mode) {
    _writeAtomic(
      _settingsFile,
      utf8.encode(jsonEncode({'theme_mode': mode.name})),
    );
  }
}

typedef LibraryStoreLoader = Future<ModelLibraryStore> Function();

const MethodChannel _storageChannel = MethodChannel(
  'mm_ai_train_engine/storage',
);

/// Desktop fallback storage dir from environment variables.
/// Returns null when no home/appdata variable is available.
Directory? desktopStorageDir({
  required Map<String, String> env,
  required bool isWindows,
  required bool isMacOS,
  required bool isLinux,
}) {
  if (isWindows) {
    final appData = env['APPDATA'];
    if (appData == null || appData.isEmpty) return null;
    return Directory('$appData\\MmAiTrainEngine');
  }
  final home = env['HOME'];
  if (home == null || home.isEmpty) return null;
  if (isMacOS) {
    return Directory('$home/Library/Application Support/MmAiTrainEngine');
  }
  if (isLinux) {
    final xdg = env['XDG_DATA_HOME'];
    final base = (xdg != null && xdg.isNotEmpty) ? xdg : '$home/.local/share';
    return Directory('$base/mm-ai-train-engine');
  }
  return null;
}

ModelLibraryStore? _cachedDefaultStore;

/// Resolve (once, cached) the real on-device store.
///
/// Order: first-party MethodChannel (Android filesDir, macOS
/// Application Support), then the desktop environment fallback.
/// Under `flutter test` (FLUTTER_TEST=true) with no injected
/// store, a temp directory is used so tests never touch the
/// developer's real library; widget tests that assert library
/// behaviour inject their own temp-dir store.
Future<ModelLibraryStore> loadDefaultLibraryStore() async {
  final cached = _cachedDefaultStore;
  if (cached != null) return cached;
  Directory? dir;
  if (Platform.environment['FLUTTER_TEST'] == 'true') {
    dir = Directory.systemTemp.createTempSync('mm_ai_train_engine_test_');
  } else {
    try {
      final path = await _storageChannel.invokeMethod<String>(
        'getAppDocumentsDir',
      );
      if (path != null && path.isNotEmpty) dir = Directory(path);
    } catch (_) {
      // No channel handler on this platform (Windows/Linux):
      // fall through to the environment fallback.
      dir = null;
    }
    dir ??= desktopStorageDir(
      env: Platform.environment,
      isWindows: Platform.isWindows,
      isMacOS: Platform.isMacOS,
      isLinux: Platform.isLinux,
    );
  }
  if (dir == null) {
    throw StateError(
      'App storage directory မရပါ။ '
      'Could not find an app storage directory on this device.',
    );
  }
  if (!dir.existsSync()) dir.createSync(recursive: true);
  return _cachedDefaultStore = ModelLibraryStore(dir);
}

/// Test hook: forget the cached default store.
void resetDefaultLibraryStoreForTest() => _cachedDefaultStore = null;

// ------------------------------------------------------------------- UI

typedef UseMlpModel = void Function(MmModel model, String name);
typedef UseTextModel = void Function(Uint8List ggufBytes, String name);
typedef UseImageModel = void Function(Uint8List ggufBytes, String name);
typedef UseAudioModel = void Function(Uint8List ggufBytes, String name);
typedef UseForecastModel = void Function(Uint8List ggufBytes, String name);
typedef UseEnsembleModel = void Function(Uint8List ggufBytes, String name);

/// Saved-models page, opened from the app bar (Train/Bot stay the
/// only two bottom-nav pages). Lists real on-disk models only.
class LibraryPage extends StatefulWidget {
  const LibraryPage({
    super.key,
    required this.loadStore,
    required this.onUseInBot,
    required this.onUseTextInBot,
    this.onUseImageInBot,
    this.onUseAudioInBot,
    this.onUseForecastInBot,
    this.onUseEnsembleInBot,
  });

  final LibraryStoreLoader loadStore;
  final UseMlpModel onUseInBot;
  final UseTextModel onUseTextInBot;
  final UseImageModel? onUseImageInBot;
  final UseAudioModel? onUseAudioInBot;
  final UseForecastModel? onUseForecastInBot;
  final UseEnsembleModel? onUseEnsembleInBot;

  @override
  State<LibraryPage> createState() => _LibraryPageState();
}

class _LibraryPageState extends State<LibraryPage> {
  ModelLibraryStore? _store;
  List<SavedModel> _models = const [];
  String? _error;
  bool _loading = true;
  final TextEditingController _searchController = TextEditingController();
  String _query = '';
  SavedModelKind? _kindFilter;
  LibrarySort _sort = LibrarySort.newest;

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  void _clearFilters() {
    setState(() {
      _searchController.clear();
      _query = '';
      _kindFilter = null;
      _sort = LibrarySort.newest;
    });
  }

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final store = await widget.loadStore();
      final models = store.list();
      if (!mounted) return;
      setState(() {
        _store = store;
        _models = models;
        _error = null;
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = '$e';
        _loading = false;
      });
    }
  }

  void _refresh() {
    final store = _store;
    if (store == null) return;
    try {
      setState(() {
        _models = store.list();
        _error = null;
      });
    } catch (e) {
      setState(() => _error = '$e');
    }
  }

  void _showMessage(String message) {
    ScaffoldMessenger.of(
      context,
    ).showSnackBar(SnackBar(content: Text(message)));
  }

  void _useInBot(SavedModel model) {
    final store = _store;
    if (store == null) return;
    try {
      if (model.kind == SavedModelKind.ensemble) {
        final useEnsemble = widget.onUseEnsembleInBot;
        if (useEnsemble == null) {
          _showMessage(
            'ဒီ ensemble model ကို Bot မှာ ဖွင့်မရသေးပါ။ '
            'This ensemble model cannot be opened in the Bot here.',
          );
          return;
        }
        var name = model.name;
        if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
        // The GGUF bundle itself: Bot ensemble prediction averages
        // every member in the Rust engine.
        useEnsemble(store.readBytes(model), name);
      } else if (model.kind == SavedModelKind.forecast) {
        final useForecast = widget.onUseForecastInBot;
        if (useForecast == null) {
          _showMessage(
            'ဒီ forecast model ကို Bot မှာ ဖွင့်မရသေးပါ။ '
            'This forecast model cannot be opened in the Bot here.',
          );
          return;
        }
        var name = model.name;
        if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
        useForecast(store.readBytes(model), name);
      } else if (model.kind == SavedModelKind.audio) {
        final useAudio = widget.onUseAudioInBot;
        if (useAudio == null) {
          _showMessage(
            'ဒီ audio model ကို Bot မှာ ဖွင့်မရသေးပါ။ '
            'This audio model cannot be opened in the Bot here.',
          );
          return;
        }
        var name = model.name;
        if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
        useAudio(store.readBytes(model), name);
      } else if (model.kind == SavedModelKind.image) {
        final useImage = widget.onUseImageInBot;
        if (useImage == null) {
          _showMessage(
            'ဒီ image model ကို Bot မှာ ဖွင့်မရသေးပါ။ '
            'This image model cannot be opened in the Bot here.',
          );
          return;
        }
        var name = model.name;
        if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
        useImage(store.readBytes(model), name);
      } else if (model.kind == SavedModelKind.text) {
        var name = model.name;
        if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
        widget.onUseTextInBot(store.readBytes(model), name);
      } else {
        final jsonBytes = store.readMlpJsonBytes(model);
        if (jsonBytes == null) {
          _showMessage(
            'ဒီ MLP GGUF ကို Bot မှာ သုံးရန် JSON လိုပါတယ်။ '
            'This MLP GGUF has no JSON companion, so the Bot '
            'cannot run it — save the model as JSON from Train.',
          );
          return;
        }
        widget.onUseInBot(
          MmModel.fromJsonString(utf8.decode(jsonBytes)),
          model.name,
        );
      }
      Navigator.of(context).pop();
    } catch (e) {
      _showMessage('Model ဖွင့်မရပါ။ Could not load "${model.name}": $e');
    }
  }

  Future<void> _rename(SavedModel model) async {
    final controller = TextEditingController(text: model.name);
    final newName = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Rename model · နာမည်ပြောင်းပါ'),
        content: TextField(
          controller: controller,
          autofocus: true,
          decoration: const InputDecoration(
            labelText: 'Model name',
            border: OutlineInputBorder(),
          ),
          onSubmitted: (value) => Navigator.pop(context, value),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, controller.text),
            child: const Text('Rename'),
          ),
        ],
      ),
    );
    if (newName == null || newName.trim().isEmpty || !mounted) return;
    try {
      _store?.rename(model.id, newName);
      _refresh();
    } catch (e) {
      _showMessage('နာမည်ပြောင်း မရပါ။ Could not rename: $e');
    }
  }

  void _duplicate(SavedModel model) {
    try {
      final copy = _store?.duplicate(model.id);
      _refresh();
      if (copy != null) {
        _showMessage('ပွားပြီးပါပြီ။ Duplicated as "${copy.name}".');
      }
    } catch (e) {
      _showMessage('ပွား မရပါ။ Could not duplicate: $e');
    }
  }

  Future<void> _delete(SavedModel model) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Delete model? · ဖျက်မှာလား?'),
        content: Text(
          '"${model.name}" (${model.kind.label}, ${model.format.toUpperCase()}, '
          '${formatBytes(model.sizeBytes)}) ကို library ကနေ ဖျက်ပါမယ်။ '
          'This deletes the saved model from this device.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    try {
      _store?.delete(model.id);
      _refresh();
      _showMessage('ဖျက်ပြီးပါပြီ။ Deleted "${model.name}".');
    } catch (e) {
      _showMessage('ဖျက် မရပါ။ Could not delete: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Model library · သိမ်းထားသော model များ'),
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : _error != null
          ? Center(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Text(
                  'Library ဖွင့်မရပါ။ Could not open the model library:\n$_error',
                  textAlign: TextAlign.center,
                ),
              ),
            )
          : _models.isEmpty
          ? const Center(
              child: Padding(
                padding: EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.folder_open, size: 48),
                    SizedBox(height: 12),
                    Text(
                      'သိမ်းထားသော model မရှိသေးပါ။\n'
                      'No saved models yet.\n\n'
                      'Train page မှာ model train လုပ်ပြီး '
                      '"Save to library" (သို့) JSON/GGUF file save လုပ်ပါ။ '
                      'Train a model, then use "Save to library" — '
                      'or save a JSON/GGUF file, which also adds it here.',
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
            )
          : _buildList(context),
    );
  }

  Widget _buildList(BuildContext context) {
    final visible = filterSavedModels(
      _models,
      query: _query,
      kind: _kindFilter,
      sort: _sort,
    );
    final kindsPresent = SavedModelKind.values
        .where((k) => _models.any((m) => m.kind == k))
        .toList();
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(12, 12, 12, 0),
          child: TextField(
            controller: _searchController,
            onChanged: (value) => setState(() => _query = value),
            decoration: InputDecoration(
              prefixIcon: const Icon(Icons.search),
              hintText: 'Search name, kind or format · ရှာပါ',
              border: const OutlineInputBorder(),
              isDense: true,
              suffixIcon: _query.isEmpty
                  ? null
                  : IconButton(
                      tooltip: 'Clear search',
                      icon: const Icon(Icons.clear),
                      onPressed: () => setState(() {
                        _searchController.clear();
                        _query = '';
                      }),
                    ),
            ),
          ),
        ),
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
          child: Row(
            children: [
              ChoiceChip(
                label: const Text('All'),
                selected: _kindFilter == null,
                onSelected: (_) => setState(() => _kindFilter = null),
              ),
              for (final kind in kindsPresent) ...[
                const SizedBox(width: 8),
                ChoiceChip(
                  label: Text(kind.label),
                  selected: _kindFilter == kind,
                  onSelected: (selected) =>
                      setState(() => _kindFilter = selected ? kind : null),
                ),
              ],
              const SizedBox(width: 8),
              PopupMenuButton<LibrarySort>(
                tooltip: 'Sort models',
                initialValue: _sort,
                onSelected: (sort) => setState(() => _sort = sort),
                itemBuilder: (context) => [
                  for (final sort in LibrarySort.values)
                    PopupMenuItem(value: sort, child: Text(sort.label)),
                ],
                child: Chip(
                  avatar: const Icon(Icons.sort, size: 18),
                  label: Text(_sort.label),
                ),
              ),
            ],
          ),
        ),
        Align(
          alignment: Alignment.centerLeft,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
            child: Text(
              '${visible.length} of ${_models.length} models',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ),
        ),
        Expanded(
          child: visible.isEmpty
              ? Center(
                  child: Padding(
                    padding: const EdgeInsets.all(24),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(Icons.search_off, size: 48),
                        const SizedBox(height: 12),
                        const Text(
                          'ကိုက်ညီတဲ့ model မတွေ့ပါ။\n'
                          'No models match this search/filter.',
                          textAlign: TextAlign.center,
                        ),
                        const SizedBox(height: 12),
                        FilledButton(
                          onPressed: _clearFilters,
                          child: const Text('Clear search & filters'),
                        ),
                      ],
                    ),
                  ),
                )
              : ListView.builder(
                  padding: const EdgeInsets.all(12),
                  itemCount: visible.length,
                  itemBuilder: (context, i) => _modelCard(visible[i]),
                ),
        ),
      ],
    );
  }

  Widget _modelCard(SavedModel model) {
    return Card(
      child: ListTile(
        leading: Icon(switch (model.kind) {
          SavedModelKind.text => Icons.forum,
          SavedModelKind.image => Icons.image,
          SavedModelKind.audio => Icons.graphic_eq,
          SavedModelKind.forecast => Icons.show_chart,
          SavedModelKind.ensemble => Icons.hub,
          SavedModelKind.mlp => Icons.account_tree,
        }),
        title: Text(model.name, maxLines: 1, overflow: TextOverflow.ellipsis),
        subtitle: Text(
          '${model.kind.label} · ${model.format.toUpperCase()} · '
          '${formatBytes(model.sizeBytes)} · '
          '${formatSavedDate(model.savedAt)}',
        ),
        trailing: PopupMenuButton<String>(
          tooltip: 'Model actions',
          onSelected: (action) {
            switch (action) {
              case 'use':
                _useInBot(model);
              case 'rename':
                _rename(model);
              case 'duplicate':
                _duplicate(model);
              case 'delete':
                _delete(model);
            }
          },
          itemBuilder: (context) => const [
            PopupMenuItem(
              value: 'use',
              child: ListTile(
                leading: Icon(Icons.chat_bubble),
                title: Text('Use in Bot'),
              ),
            ),
            PopupMenuItem(
              value: 'rename',
              child: ListTile(leading: Icon(Icons.edit), title: Text('Rename')),
            ),
            PopupMenuItem(
              value: 'duplicate',
              child: ListTile(
                leading: Icon(Icons.copy),
                title: Text('Duplicate'),
              ),
            ),
            PopupMenuItem(
              value: 'delete',
              child: ListTile(
                leading: Icon(Icons.delete),
                title: Text('Delete'),
              ),
            ),
          ],
        ),
        onTap: () => _useInBot(model),
      ),
    );
  }
}

/// Settings + About page, opened from the app bar.
class SettingsPage extends StatefulWidget {
  const SettingsPage({
    super.key,
    required this.themeMode,
    required this.onThemeModeChanged,
    required this.engineVersionLabel,
    this.storagePath,
  });

  final ThemeMode themeMode;
  final ValueChanged<ThemeMode> onThemeModeChanged;

  /// e.g. "Rust engine 1.0.0", or an honest "not in this install"
  /// label when the native library is absent.
  final String engineVersionLabel;

  /// Where the library/settings live on this device, if resolved.
  final String? storagePath;

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late ThemeMode _themeMode = widget.themeMode;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('Settings · ဆက်တင်')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text('Theme · အသွင်အပြင်', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          SegmentedButton<ThemeMode>(
            segments: const [
              ButtonSegment(
                value: ThemeMode.system,
                icon: Icon(Icons.brightness_auto),
                label: Text('System'),
              ),
              ButtonSegment(
                value: ThemeMode.light,
                icon: Icon(Icons.light_mode),
                label: Text('Light'),
              ),
              ButtonSegment(
                value: ThemeMode.dark,
                icon: Icon(Icons.dark_mode),
                label: Text('Dark'),
              ),
            ],
            selected: {_themeMode},
            onSelectionChanged: (selection) {
              setState(() => _themeMode = selection.first);
              widget.onThemeModeChanged(selection.first);
            },
          ),
          const SizedBox(height: 8),
          const Text(
            'System = device setting အတိုင်း။ '
            'Your choice is saved on this device.',
          ),
          const SizedBox(height: 24),
          Text('About · အကြောင်း', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          Card(
            child: Column(
              children: [
                const ListTile(
                  leading: Icon(Icons.smart_toy),
                  title: Text('Mm AI Train Engine'),
                  subtitle: Text(
                    'Train models on-device and chat with them as a bot. '
                    'No network, no API key.',
                  ),
                ),
                const Divider(height: 1),
                const ListTile(
                  leading: Icon(Icons.info_outline),
                  title: Text('App version'),
                  subtitle: Text('$appVersion (build $appBuildNumber)'),
                ),
                const Divider(height: 1),
                ListTile(
                  leading: const Icon(Icons.memory),
                  title: const Text('Engine version'),
                  subtitle: Text(widget.engineVersionLabel),
                ),
                const Divider(height: 1),
                const ListTile(
                  leading: Icon(Icons.menu_book_outlined),
                  title: Text('Docs · လမ်းညွှန်'),
                  subtitle: Text(
                    'English + မြန်မာ guide (34 chapters) in the '
                    'project repo under docs/. Questions and ideas: '
                    'GitHub Discussions; bugs: issue templates.',
                  ),
                ),
                const Divider(height: 1),
                const ListTile(
                  leading: Icon(Icons.download_outlined),
                  title: Text('Downloads · ဒေါင်းလုဒ်'),
                  subtitle: Text(
                    'GitHub Releases: desktop app bundles for '
                    'Linux, Windows and macOS (universal), CLI '
                    'archives, Android APK, SHA256SUMS.',
                  ),
                ),
                if (widget.storagePath != null) ...[
                  const Divider(height: 1),
                  ListTile(
                    leading: const Icon(Icons.folder),
                    title: const Text('Library storage'),
                    subtitle: Text(widget.storagePath!),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}
