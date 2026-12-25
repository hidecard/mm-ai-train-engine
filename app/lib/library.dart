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
///       MLP predictor takes JSON, not GGUF)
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
/// (`version: 1.11.0+13`); a widget test asserts this string.
const String appVersion = '1.11.0';
const String appBuildNumber = '13';

enum SavedModelKind { mlp, text, image, audio, forecast }

extension SavedModelKindLabel on SavedModelKind {
  String get label => switch (this) {
    SavedModelKind.mlp => 'MLP',
    SavedModelKind.text => 'Text Q&A',
    SavedModelKind.image => 'Image',
    SavedModelKind.audio => 'Audio',
    SavedModelKind.forecast => 'Forecast',
  };
  String get storageName => name;
  static SavedModelKind fromStorage(String? value) => switch (value) {
    'text' => SavedModelKind.text,
    'image' => SavedModelKind.image,
    'audio' => SavedModelKind.audio,
    'forecast' => SavedModelKind.forecast,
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

/// FNV-1a 64-bit, hex. Dedup only — not a security hash.
String contentHashOf(List<int> bytes) {
  var hash = 0xcbf29ce484222325;
  for (final b in bytes) {
    hash ^= b & 0xff;
    hash = (hash * 0x100000001b3) & 0xffffffffffffffff;
  }
  return hash.toRadixString(16).padLeft(16, '0');
}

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
      final model = SavedModel.fromJson(entry);
      if (File('${_modelsDir.path}/${model.fileName}').existsSync()) {
        models.add(model);
      }
    }
    models.sort((a, b) => b.savedAt.compareTo(a.savedAt));
    return models;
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
    final hash = contentHashOf(bytes);
    final existing = list();
    for (final model in existing) {
      if (model.kind == kind &&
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
    if (companionJsonBytes != null) {
      companionFileName = '$id.companion.json';
      _writeAtomic(
        File('${_modelsDir.path}/$companionFileName'),
        companionJsonBytes,
      );
    }
    final model = SavedModel(
      id: id,
      name: name.trim().isEmpty ? 'Model' : name.trim(),
      kind: kind,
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
  });

  final LibraryStoreLoader loadStore;
  final UseMlpModel onUseInBot;
  final UseTextModel onUseTextInBot;
  final UseImageModel? onUseImageInBot;
  final UseAudioModel? onUseAudioInBot;
  final UseForecastModel? onUseForecastInBot;

  @override
  State<LibraryPage> createState() => _LibraryPageState();
}

class _LibraryPageState extends State<LibraryPage> {
  ModelLibraryStore? _store;
  List<SavedModel> _models = const [];
  String? _error;
  bool _loading = true;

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
      if (model.kind == SavedModelKind.forecast) {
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
          : ListView.builder(
              padding: const EdgeInsets.all(12),
              itemCount: _models.length,
              itemBuilder: (context, i) {
                final model = _models[i];
                return Card(
                  child: ListTile(
                    leading: Icon(switch (model.kind) {
                      SavedModelKind.text => Icons.forum,
                      SavedModelKind.image => Icons.image,
                      SavedModelKind.audio => Icons.graphic_eq,
                      SavedModelKind.forecast => Icons.show_chart,
                      SavedModelKind.mlp => Icons.account_tree,
                    }),
                    title: Text(
                      model.name,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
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
                          child: ListTile(
                            leading: Icon(Icons.edit),
                            title: Text('Rename'),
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
              },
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
