/// Mm AI Train Engine app: Train page + Bot page.
///
/// Train really trains on-device: CSV mode is a pure Dart MLP + Adam
/// (see trainer.dart), with an optional Tune search, cross-validation
/// ensemble training, permutation-importance explain (single
/// model and averaged ensemble bundle) and model evaluation
/// on the loaded training CSV (labelled in-sample in the UI)
/// or on a picked held-out CSV (honest estimate, with feature
/// drift vs the training CSV as reference)
/// through the Rust engine (`mmte_tune_json`, `mmte_cv_json`,
/// `mmte_train_ensemble_json`, `mmte_explain_json`,
/// `mmte_explain_ensemble_json`, `mmte_evaluate_json`); Text Q&A mode trains a tiny GPT through the
/// Rust engine (`mmte_train_text_json`, in a background isolate)
/// Image mode trains a tiny CNN on labelled image classes
/// (`mmte_train_image_json`), Audio mode trains a classifier on
/// labelled .wav classes (`mmte_train_audio_json`) and Forecast
/// mode trains on a pasted numeric series
/// (`mmte_train_forecast_json`), each in a background isolate
/// when the native library is present and explaining clearly
/// when it is not — there is no fake Dart GPT, CNN, audio or
/// forecast model.
/// Bot chats with the active model: bundled sample, imported JSON, or the
/// model just trained on the Train page (MLP feature Q&A, pure Dart with
/// optional Rust prediction). It can also pick a GGUF text model and do
/// free-text Q&A through the Rust engine (`mmte_chat_json`, with
/// reply controls via `mmte_chat_with_sampling_json` when the
/// engine build carries it), or a GGUF
/// image model and predict picked images (`mmte_predict_image_json`),
/// or a GGUF audio model and predict picked .wav files
/// (`mmte_predict_audio_json`), or a GGUF forecast model and
/// predict the next values from recent values typed in
/// (`mmte_predict_forecast_json`), or a GGUF ensemble bundle
/// and predict from feature values typed in
/// (`mmte_predict_ensemble_json`; a library-saved ensemble routes
/// here too), when the native library is
/// present; without it, those buttons
/// explain and the MLP bot keeps working unchanged. Exported JSON is
/// the same format the Rust CLI (`mm-ai-train`) loads.
library;

import 'dart:async';
import 'dart:convert' show utf8;
import 'dart:math' as math;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'library.dart';
import 'model.dart';
import 'pick_file.dart';
import 'rust_engine.dart';
import 'trainer.dart';

/// Saves raw bytes to a file the user chooses, suggesting [fileName]
/// (GGUF export). Returns the saved path (or a platform URI string
/// on Android), or null when the user cancels. Throws on a real
/// failure so the caller can show the message. Injectable so widget
/// tests can fake saving without a platform channel. (Uint8List
/// comes from flutter/services.dart.)
typedef BytesFileSaver =
    Future<String?> Function({
      required String fileName,
      required Uint8List bytes,
    });

/// Default [BytesFileSaver] backed by file_picker's save dialog,
/// the byte twin of `saveTextFileWithFilePicker` in pick_file.dart:
/// bytes are always passed because Android/iOS require them (the
/// platform writes through the Storage Access Framework).
Future<String?> saveBytesFileWithFilePicker({
  required String fileName,
  required Uint8List bytes,
}) {
  return FilePicker.platform.saveFile(
    dialogTitle: 'Save model GGUF',
    fileName: fileName,
    type: FileType.custom,
    allowedExtensions: const ['gguf'],
    bytes: bytes,
  );
}

/// Picks several image files at once for one training class,
/// returning their names + raw bytes, or null when the user
/// cancels. Throws on a real failure so the caller can show the
/// message. Injectable so widget tests can fake picking.
/// (pick_file.dart only has single-file pickers, so the
/// multi-pick lives here.)
typedef ImageFilesPicker = Future<List<PickedBytesFile>?> Function();

/// Default [ImageFilesPicker] backed by file_picker: multiple
/// PNG/JPEG/PGM/PPM files, bytes read (`withData`) so Android
/// Storage Access Framework picks work without a real path or
/// storage permission, exactly like the single-file pickers.
Future<List<PickedBytesFile>?> pickImageFilesWithFilePicker() async {
  final result = await FilePicker.platform.pickFiles(
    type: FileType.custom,
    allowedExtensions: const ['png', 'jpg', 'jpeg', 'pgm', 'ppm'],
    allowMultiple: true,
    withData: true,
  );
  if (result == null || result.files.isEmpty) return null; // cancelled
  final files = <PickedBytesFile>[];
  for (final file in result.files) {
    final bytes = file.bytes;
    if (bytes == null) {
      throw FormatException('Could not read "${file.name}"');
    }
    files.add(PickedBytesFile(name: file.name, bytes: bytes));
  }
  return files;
}

/// Picks several .wav files at once for one audio training
/// class, returning their names + raw bytes, or null when the
/// user cancels. Throws on a real failure so the caller can
/// show the message. Injectable so widget tests can fake picking.
typedef AudioFilesPicker = Future<List<PickedBytesFile>?> Function();

/// Default [AudioFilesPicker] backed by file_picker: multiple
/// .wav files, bytes read (`withData`) so Android Storage Access
/// Framework picks work without a real path or storage
/// permission, exactly like the image multi-picker.
Future<List<PickedBytesFile>?> pickAudioFilesWithFilePicker() async {
  final result = await FilePicker.platform.pickFiles(
    type: FileType.custom,
    allowedExtensions: const ['wav', 'flac'],
    allowMultiple: true,
    withData: true,
  );
  if (result == null || result.files.isEmpty) return null; // cancelled
  final files = <PickedBytesFile>[];
  for (final file in result.files) {
    final bytes = file.bytes;
    if (bytes == null) {
      throw FormatException('Could not read "${file.name}"');
    }
    files.add(PickedBytesFile(name: file.name, bytes: bytes));
  }
  return files;
}

void main() {
  // Never exit silently on a startup/build error: show it on screen so
  // it can be reported (the v0.1.0 APK exited immediately on a phone
  // with nothing visible to diagnose).
  FlutterError.onError = FlutterError.presentError;
  ErrorWidget.builder = (details) => Directionality(
    textDirection: TextDirection.ltr,
    child: Material(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: SingleChildScrollView(
          child: Text(
            'Mm AI Train Engine hit an error:\n\n${details.exceptionAsString()}',
          ),
        ),
      ),
    ),
  );
  runZonedGuarded(
    () => runApp(const MmApp()),
    (error, stack) => debugPrint('Uncaught error: $error\n$stack'),
  );
}

/// App theme (light/dark from the same teal seed): rounded
/// cards/inputs/buttons, 48dp minimum touch targets, and
/// colour-scheme roles throughout — no hard-coded white/black
/// surfaces, so both modes keep readable contrast.
ThemeData _appTheme(Brightness brightness) {
  final scheme = ColorScheme.fromSeed(
    seedColor: Colors.teal,
    brightness: brightness,
  );
  final buttonShape = RoundedRectangleBorder(
    borderRadius: BorderRadius.circular(12),
  );
  final buttonStyle = ButtonStyle(
    minimumSize: const WidgetStatePropertyAll(Size(48, 48)),
    padding: const WidgetStatePropertyAll(
      EdgeInsets.symmetric(horizontal: 16, vertical: 10),
    ),
    shape: WidgetStatePropertyAll(buttonShape),
    tapTargetSize: MaterialTapTargetSize.padded,
  );
  return ThemeData(
    colorScheme: scheme,
    useMaterial3: true,
    scaffoldBackgroundColor: scheme.surface,
    appBarTheme: AppBarTheme(
      backgroundColor: scheme.surface,
      foregroundColor: scheme.onSurface,
      surfaceTintColor: scheme.surfaceTint,
      elevation: 0,
      scrolledUnderElevation: 1,
    ),
    cardTheme: CardThemeData(
      color: scheme.surfaceContainerLow,
      elevation: 0,
      margin: const EdgeInsets.symmetric(vertical: 4),
      clipBehavior: Clip.antiAlias,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: scheme.outlineVariant),
      ),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: scheme.surfaceContainerLowest,
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      labelStyle: TextStyle(color: scheme.onSurfaceVariant),
      hintStyle: TextStyle(color: scheme.onSurfaceVariant),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: scheme.outline),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: scheme.outline),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: scheme.primary, width: 2),
      ),
      errorBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(12),
        borderSide: BorderSide(color: scheme.error),
      ),
    ),
    filledButtonTheme: FilledButtonThemeData(style: buttonStyle),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: buttonStyle.copyWith(
        side: WidgetStatePropertyAll(BorderSide(color: scheme.outline)),
      ),
    ),
    textButtonTheme: TextButtonThemeData(style: buttonStyle),
    segmentedButtonTheme: SegmentedButtonThemeData(
      style: ButtonStyle(
        minimumSize: const WidgetStatePropertyAll(Size(48, 48)),
        shape: WidgetStatePropertyAll(buttonShape),
        tapTargetSize: MaterialTapTargetSize.padded,
      ),
    ),
    chipTheme: ChipThemeData(
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(12),
        side: BorderSide(color: scheme.outlineVariant),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 8),
    ),
    navigationBarTheme: NavigationBarThemeData(
      backgroundColor: scheme.surfaceContainer,
      indicatorColor: scheme.secondaryContainer,
      height: 68,
      labelBehavior: NavigationDestinationLabelBehavior.alwaysShow,
    ),
    navigationRailTheme: NavigationRailThemeData(
      backgroundColor: scheme.surfaceContainerLow,
      indicatorColor: scheme.secondaryContainer,
      minWidth: 80,
    ),
    dividerTheme: DividerThemeData(
      color: scheme.outlineVariant,
      thickness: 1,
      space: 1,
    ),
    listTileTheme: ListTileThemeData(
      minTileHeight: 56,
      iconColor: scheme.onSurfaceVariant,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
    ),
    expansionTileTheme: ExpansionTileThemeData(
      backgroundColor: scheme.surfaceContainerLow,
      collapsedBackgroundColor: scheme.surfaceContainerLow,
      iconColor: scheme.primary,
      collapsedIconColor: scheme.onSurfaceVariant,
      tilePadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
      childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: scheme.outlineVariant),
      ),
      collapsedShape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: scheme.outlineVariant),
      ),
    ),
    sliderTheme: SliderThemeData(
      activeTrackColor: scheme.primary,
      inactiveTrackColor: scheme.surfaceContainerHighest,
      thumbColor: scheme.primary,
      overlayColor: scheme.primary.withValues(alpha: 0.12),
      trackHeight: 4,
    ),
    snackBarTheme: SnackBarThemeData(
      behavior: SnackBarBehavior.floating,
      backgroundColor: scheme.inverseSurface,
      contentTextStyle: TextStyle(color: scheme.onInverseSurface),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: scheme.surfaceContainerHigh,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
    ),
    textTheme: TextTheme(
      headlineSmall: TextStyle(
        fontWeight: FontWeight.w700,
        color: scheme.onSurface,
      ),
      titleMedium: TextStyle(
        fontWeight: FontWeight.w600,
        color: scheme.onSurface,
      ),
      titleSmall: TextStyle(
        fontWeight: FontWeight.w600,
        color: scheme.onSurface,
      ),
      bodyMedium: TextStyle(height: 1.4, color: scheme.onSurface),
      bodySmall: TextStyle(height: 1.35, color: scheme.onSurfaceVariant),
      labelLarge: const TextStyle(fontWeight: FontWeight.w600),
    ),
  );
}

/// Minimum 48dp touch target for key buttons, explicit so it
/// holds even under a plain test theme.
const _minTouchStyle = ButtonStyle(
  minimumSize: WidgetStatePropertyAll(Size(48, 48)),
  tapTargetSize: MaterialTapTargetSize.padded,
);

/// Page padding with a comfortable maximum content width on
/// desktop (content stays ~960dp wide, centred by padding)
/// and 16dp on phones.
EdgeInsets _pagePadding(BuildContext context) {
  final width = MediaQuery.sizeOf(context).width;
  final horizontal = width > 992 ? (width - 960) / 2 : 16.0;
  return EdgeInsets.fromLTRB(horizontal, 16, horizontal, 32);
}

/// Consistent section header: icon in a tonal tile, title,
/// optional Burmese+English subtitle. Wraps/ellipsizes safely
/// at phone width.
class _SectionHeader extends StatelessWidget {
  const _SectionHeader({
    required this.icon,
    required this.title,
    this.subtitle,
  });

  final IconData icon;
  final String title;
  final String? subtitle;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          padding: const EdgeInsets.all(8),
          decoration: BoxDecoration(
            color: scheme.secondaryContainer,
            borderRadius: BorderRadius.circular(12),
          ),
          child: Icon(icon, color: scheme.onSecondaryContainer),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(title, style: Theme.of(context).textTheme.headlineSmall),
              if (subtitle != null) ...[
                const SizedBox(height: 4),
                Text(
                  subtitle!,
                  style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
      ],
    );
  }
}

/// Compact sub-header inside a page (icon + title).
class _SubHeader extends StatelessWidget {
  const _SubHeader({required this.icon, required this.title});

  final IconData icon;
  final String title;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Row(
      children: [
        Icon(icon, size: 20, color: scheme.primary),
        const SizedBox(width: 8),
        Expanded(
          child: Text(title, style: Theme.of(context).textTheme.titleMedium),
        ),
      ],
    );
  }
}

/// Empty state: icon + title + hint, centred.
class _EmptyState extends StatelessWidget {
  const _EmptyState({
    required this.icon,
    required this.title,
    required this.hint,
  });

  final IconData icon;
  final String title;
  final String hint;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerHighest,
                borderRadius: BorderRadius.circular(16),
              ),
              child: Icon(icon, size: 36, color: scheme.onSurfaceVariant),
            ),
            const SizedBox(height: 12),
            Text(
              title,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 4),
            Text(
              hint,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}

class MmApp extends StatefulWidget {
  const MmApp({
    super.key,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.pickBytesFile = pickBytesFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
    this.chatEngine,
    this.textTrainRunner,
    this.imageEngine,
    this.imageTrainRunner,
    this.pickImagesFile = pickImageFilesWithFilePicker,
    this.audioEngine,
    this.audioTrainRunner,
    this.pickAudioFiles = pickAudioFilesWithFilePicker,
    this.forecastTrainRunner,
    this.forecastEngine,
    this.tuneRunner,
    this.cvRunner,
    this.ensembleRunner,
    this.ensembleEngine,
    this.explainRunner,
    this.evaluateRunner,
    this.libraryStoreLoader = loadDefaultLibraryStore,
    this.engineVersionLabel,
  });

  /// Injectable so widget tests can fake picking/saving (no platform
  /// channel), GGUF export, text chat and text training (no native
  /// library). [chatEngine] null means: use the Rust engine when
  /// its native library loaded with chat support, else text Q&A is
  /// unavailable (the Bot page says so and the MLP bot keeps
  /// working). [textTrainRunner] null means: train text models
  /// with the Rust engine in a background isolate when its native
  /// library loaded with training support, else the Train page
  /// says so and CSV training keeps working.
  final TextFilePicker pickTextFile;
  final BytesFilePicker pickBytesFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;
  final GgufExporter exportGguf;
  final ChatEngine? chatEngine;
  final TextTrainRunner? textTrainRunner;

  /// Injectable image prediction engine / image training runner
  /// / multi-image picker for tests. Null engines mean: use the
  /// Rust engine when its native library loaded with image
  /// support, else image training/prediction is unavailable
  /// (the pages say so and CSV/MLP keep working).
  final ImageEngine? imageEngine;
  final ImageTrainRunner? imageTrainRunner;
  final ImageFilesPicker pickImagesFile;

  /// Injectable audio prediction engine / audio training runner
  /// / multi-.wav picker, forecast training runner and forecast
  /// prediction engine for tests. Null engines/runners mean:
  /// use the Rust engine when its native library loaded with
  /// audio/forecast support, else audio/forecast training and
  /// audio/forecast prediction are unavailable (the pages say
  /// so and CSV/MLP keep working).
  final AudioEngine? audioEngine;
  final AudioTrainRunner? audioTrainRunner;
  final AudioFilesPicker pickAudioFiles;
  final ForecastTrainRunner? forecastTrainRunner;
  final ForecastEngine? forecastEngine;

  /// Injectable CSV tune search runner for tests. Null means:
  /// search with the Rust engine in a background isolate when
  /// its native library loaded with `mmte_tune_json`, else the
  /// Train page says tune needs a newer build and normal CSV
  /// training keeps working.
  final TuneRunner? tuneRunner;

  /// Injectable CSV cross-validation / ensemble training
  /// runners for tests. Null means: run with the Rust engine
  /// in a background isolate when its native library loaded
  /// with `mmte_cv_json` / `mmte_train_ensemble_json`, else
  /// the Train page says CV / ensemble training needs a newer
  /// build and normal CSV training keeps working.
  final CvRunner? cvRunner;
  final EnsembleRunner? ensembleRunner;

  /// Injectable ensemble prediction engine / explain runner
  /// for tests. Null means: use the Rust engine when its
  /// native library loaded with ensemble-predict / explain
  /// support, else the pages say so (MY+EN) — no fake Dart
  /// ensemble average or importance numbers.
  final EnsembleEngine? ensembleEngine;
  final ExplainRunner? explainRunner;
  final EvaluateRunner? evaluateRunner;

  /// Model library + settings storage. Injectable so widget
  /// tests use a temp directory instead of the real device
  /// storage (see library.dart for the storage approach).
  final LibraryStoreLoader libraryStoreLoader;

  /// Override for the About engine-version line; null = the
  /// injected chat engine's label, else the loaded Rust engine
  /// version, else an honest "not in this install" label.
  final String? engineVersionLabel;

  @override
  State<MmApp> createState() => _MmAppState();
}

class _MmAppState extends State<MmApp> {
  ThemeMode _themeMode = ThemeMode.system;
  bool _themeChangedByUser = false;

  @override
  void initState() {
    super.initState();
    _loadTheme();
  }

  Future<void> _loadTheme() async {
    try {
      final store = await widget.libraryStoreLoader();
      if (!mounted || _themeChangedByUser) return;
      setState(() => _themeMode = store.loadThemeMode());
    } catch (_) {
      // Storage unavailable: keep the system theme; the library
      // page reports the storage error when opened.
    }
  }

  void _setThemeMode(ThemeMode mode) {
    _themeChangedByUser = true;
    setState(() => _themeMode = mode);
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Mm AI Train Engine',
      theme: _appTheme(Brightness.light),
      darkTheme: _appTheme(Brightness.dark),
      themeMode: _themeMode,
      home: HomePage(
        pickTextFile: widget.pickTextFile,
        pickBytesFile: widget.pickBytesFile,
        saveTextFile: widget.saveTextFile,
        saveBytesFile: widget.saveBytesFile,
        exportGguf: widget.exportGguf,
        chatEngine: widget.chatEngine,
        textTrainRunner: widget.textTrainRunner,
        imageEngine: widget.imageEngine,
        imageTrainRunner: widget.imageTrainRunner,
        pickImagesFile: widget.pickImagesFile,
        audioEngine: widget.audioEngine,
        audioTrainRunner: widget.audioTrainRunner,
        pickAudioFiles: widget.pickAudioFiles,
        forecastTrainRunner: widget.forecastTrainRunner,
        forecastEngine: widget.forecastEngine,
        tuneRunner: widget.tuneRunner,
        cvRunner: widget.cvRunner,
        ensembleRunner: widget.ensembleRunner,
        ensembleEngine: widget.ensembleEngine,
        explainRunner: widget.explainRunner,
        evaluateRunner: widget.evaluateRunner,
        libraryStoreLoader: widget.libraryStoreLoader,
        themeMode: _themeMode,
        onThemeModeChanged: _setThemeMode,
        engineVersionLabel: widget.engineVersionLabel,
      ),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({
    super.key,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.pickBytesFile = pickBytesFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
    this.chatEngine,
    this.textTrainRunner,
    this.imageEngine,
    this.imageTrainRunner,
    this.pickImagesFile = pickImageFilesWithFilePicker,
    this.audioEngine,
    this.audioTrainRunner,
    this.pickAudioFiles = pickAudioFilesWithFilePicker,
    this.forecastTrainRunner,
    this.forecastEngine,
    this.tuneRunner,
    this.cvRunner,
    this.ensembleRunner,
    this.ensembleEngine,
    this.explainRunner,
    this.evaluateRunner,
    this.libraryStoreLoader = loadDefaultLibraryStore,
    this.themeMode = ThemeMode.system,
    this.onThemeModeChanged,
    this.engineVersionLabel,
  });

  final TextFilePicker pickTextFile;
  final BytesFilePicker pickBytesFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;
  final GgufExporter exportGguf;
  final ChatEngine? chatEngine;
  final TextTrainRunner? textTrainRunner;
  final ImageEngine? imageEngine;
  final ImageTrainRunner? imageTrainRunner;
  final ImageFilesPicker pickImagesFile;

  /// Injectable audio prediction engine / audio training runner
  /// / multi-.wav picker, forecast training runner and forecast
  /// prediction engine for tests. Null engines/runners mean:
  /// use the Rust engine when its native library loaded with
  /// audio/forecast support, else audio/forecast training and
  /// audio/forecast prediction are unavailable (the pages say
  /// so and CSV/MLP keep working).
  final AudioEngine? audioEngine;
  final AudioTrainRunner? audioTrainRunner;
  final AudioFilesPicker pickAudioFiles;
  final ForecastTrainRunner? forecastTrainRunner;
  final ForecastEngine? forecastEngine;
  final TuneRunner? tuneRunner;
  final CvRunner? cvRunner;
  final EnsembleRunner? ensembleRunner;
  final EnsembleEngine? ensembleEngine;
  final ExplainRunner? explainRunner;
  final EvaluateRunner? evaluateRunner;
  final LibraryStoreLoader libraryStoreLoader;
  final ThemeMode themeMode;
  final ValueChanged<ThemeMode>? onThemeModeChanged;
  final String? engineVersionLabel;

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  int _index = 0;
  late ThemeMode _themeMode = widget.themeMode;

  @override
  void didUpdateWidget(HomePage old) {
    super.didUpdateWidget(old);
    if (widget.themeMode != old.themeMode) _themeMode = widget.themeMode;
  }

  String get _engineVersionLabel {
    final override = widget.engineVersionLabel;
    if (override != null) return override;
    final chat = widget.chatEngine;
    if (chat != null) return chat.label;
    final engine = RustEngine.tryLoad();
    if (engine != null) return 'Rust engine ${engine.version}';
    return 'Rust engine မပါသေးပါ — Dart engine သုံးနေပါတယ်။ '
        'Rust engine not in this install — using the Dart engine.';
  }

  void _openLibrary() {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (context) => LibraryPage(
          loadStore: widget.libraryStoreLoader,
          onUseInBot: _useInBot,
          onUseTextInBot: _useTextInBot,
          onUseImageInBot: _useImageInBot,
          onUseAudioInBot: _useAudioInBot,
          onUseForecastInBot: _useForecastInBot,
          onUseEnsembleInBot: _useEnsembleInBot,
        ),
      ),
    );
  }

  Future<void> _openSettings() async {
    String? storagePath;
    try {
      storagePath = (await widget.libraryStoreLoader()).root.path;
    } catch (_) {
      storagePath = null; // About still shows versions honestly.
    }
    if (!mounted) return;
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (context) => SettingsPage(
          themeMode: _themeMode,
          engineVersionLabel: _engineVersionLabel,
          storagePath: storagePath,
          onThemeModeChanged: (mode) {
            setState(() => _themeMode = mode);
            widget.onThemeModeChanged?.call(mode);
            // Persist; a storage failure must not break theming.
            widget.libraryStoreLoader().then((store) {
              try {
                store.saveThemeMode(mode);
              } catch (_) {}
            }, onError: (_) {});
          },
        ),
      ),
    );
  }

  MmModel? _activeModel;
  String _activeModelName = 'Bundled sample model';
  String? _loadError;

  // Text model trained on the Train page, handed to the Bot page
  // for chat mode. The revision bumps on every hand-off so Bot
  // re-enters chat even for the same bytes.
  Uint8List? _textModelBytes;
  String? _textModelName;
  int _textModelRevision = 0;

  // Image model trained on the Train page, handed to the Bot
  // page for image prediction. Same revision pattern as text.
  Uint8List? _imageModelBytes;
  String? _imageModelName;
  int _imageModelRevision = 0;

  // Audio model trained on the Train page, handed to the Bot
  // page for audio prediction. Same revision pattern as text.
  Uint8List? _audioModelBytes;
  String? _audioModelName;
  int _audioModelRevision = 0;

  // Forecast model trained on the Train page (or opened from
  // the library), handed to the Bot page for forecast
  // prediction. Same revision pattern as text.
  Uint8List? _forecastModelBytes;
  String? _forecastModelName;
  int _forecastModelRevision = 0;

  // Ensemble bundle trained on the Train page, handed to the
  // Bot page for ensemble prediction. Same revision pattern.
  Uint8List? _ensembleModelBytes;
  String? _ensembleModelName;
  int _ensembleModelRevision = 0;

  @override
  void initState() {
    super.initState();
    _loadBundled();
  }

  Future<void> _loadBundled() async {
    try {
      final text = await rootBundle.loadString('assets/sample_model.json');
      if (mounted) {
        setState(() => _activeModel = MmModel.fromJsonString(text));
      }
    } catch (e) {
      if (mounted) {
        setState(() => _loadError = 'Could not load bundled sample model: $e');
      }
    }
  }

  void _useInBot(MmModel model, String name) {
    setState(() {
      _activeModel = model;
      _activeModelName = name;
      _index = 1;
    });
  }

  void _useTextInBot(Uint8List ggufBytes, String name) {
    setState(() {
      _textModelBytes = ggufBytes;
      _textModelName = name;
      _textModelRevision++;
      _index = 1;
    });
  }

  void _useImageInBot(Uint8List ggufBytes, String name) {
    setState(() {
      _imageModelBytes = ggufBytes;
      _imageModelName = name;
      _imageModelRevision++;
      _index = 1;
    });
  }

  void _useAudioInBot(Uint8List ggufBytes, String name) {
    setState(() {
      _audioModelBytes = ggufBytes;
      _audioModelName = name;
      _audioModelRevision++;
      _index = 1;
    });
  }

  void _useForecastInBot(Uint8List ggufBytes, String name) {
    setState(() {
      _forecastModelBytes = ggufBytes;
      _forecastModelName = name;
      _forecastModelRevision++;
      _index = 1;
    });
  }

  void _useEnsembleInBot(Uint8List ggufBytes, String name) {
    setState(() {
      _ensembleModelBytes = ggufBytes;
      _ensembleModelName = name;
      _ensembleModelRevision++;
      _index = 1;
    });
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      TrainPage(
        onUseInBot: _useInBot,
        onUseTextInBot: _useTextInBot,
        onUseImageInBot: _useImageInBot,
        onUseAudioInBot: _useAudioInBot,
        onUseForecastInBot: _useForecastInBot,
        onUseEnsembleInBot: _useEnsembleInBot,
        pickTextFile: widget.pickTextFile,
        saveTextFile: widget.saveTextFile,
        saveBytesFile: widget.saveBytesFile,
        exportGguf: widget.exportGguf,
        textTrainRunner: widget.textTrainRunner,
        imageTrainRunner: widget.imageTrainRunner,
        pickImagesFile: widget.pickImagesFile,
        audioTrainRunner: widget.audioTrainRunner,
        pickAudioFiles: widget.pickAudioFiles,
        forecastTrainRunner: widget.forecastTrainRunner,
        tuneRunner: widget.tuneRunner,
        cvRunner: widget.cvRunner,
        ensembleRunner: widget.ensembleRunner,
        explainRunner: widget.explainRunner,
        evaluateRunner: widget.evaluateRunner,
        libraryStoreLoader: widget.libraryStoreLoader,
      ),
      BotPage(
        model: _activeModel,
        modelName: _activeModelName,
        loadError: _loadError,
        pickTextFile: widget.pickTextFile,
        pickBytesFile: widget.pickBytesFile,
        chatEngine: widget.chatEngine,
        imageEngine: widget.imageEngine,
        audioEngine: widget.audioEngine,
        forecastEngine: widget.forecastEngine,
        ensembleEngine: widget.ensembleEngine,
        externalTextModelBytes: _textModelBytes,
        externalTextModelName: _textModelName,
        externalTextModelRevision: _textModelRevision,
        externalImageModelBytes: _imageModelBytes,
        externalImageModelName: _imageModelName,
        externalImageModelRevision: _imageModelRevision,
        externalAudioModelBytes: _audioModelBytes,
        externalAudioModelName: _audioModelName,
        externalAudioModelRevision: _audioModelRevision,
        externalForecastModelBytes: _forecastModelBytes,
        externalForecastModelName: _forecastModelName,
        externalForecastModelRevision: _forecastModelRevision,
        externalEnsembleModelBytes: _ensembleModelBytes,
        externalEnsembleModelName: _ensembleModelName,
        externalEnsembleModelRevision: _ensembleModelRevision,
        onImportModel: (model, name) => setState(() {
          _activeModel = model;
          _activeModelName = name;
        }),
      ),
    ];
    final wide = MediaQuery.sizeOf(context).width >= 720;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Mm AI Train Engine'),
        actions: [
          IconButton(
            tooltip: 'Model library',
            icon: const Icon(Icons.folder_open),
            onPressed: _openLibrary,
          ),
          IconButton(
            tooltip: 'Settings',
            icon: const Icon(Icons.settings),
            onPressed: _openSettings,
          ),
        ],
      ),
      body: wide
          ? Row(
              children: [
                NavigationRail(
                  selectedIndex: _index,
                  onDestinationSelected: (i) => setState(() => _index = i),
                  labelType: NavigationRailLabelType.all,
                  destinations: const [
                    NavigationRailDestination(
                      icon: Icon(Icons.school_outlined),
                      selectedIcon: Icon(Icons.school),
                      label: Text('Train'),
                    ),
                    NavigationRailDestination(
                      icon: Icon(Icons.chat_bubble_outline),
                      selectedIcon: Icon(Icons.chat_bubble),
                      label: Text('Bot'),
                    ),
                  ],
                ),
                const VerticalDivider(width: 1),
                Expanded(
                  child: IndexedStack(index: _index, children: pages),
                ),
              ],
            )
          : IndexedStack(index: _index, children: pages),
      bottomNavigationBar: wide
          ? null
          : NavigationBar(
              selectedIndex: _index,
              onDestinationSelected: (i) => setState(() => _index = i),
              destinations: const [
                NavigationDestination(
                  icon: Icon(Icons.school_outlined),
                  selectedIcon: Icon(Icons.school),
                  label: 'Train',
                ),
                NavigationDestination(
                  icon: Icon(Icons.chat_bubble_outline),
                  selectedIcon: Icon(Icons.chat_bubble),
                  label: 'Bot',
                ),
              ],
            ),
    );
  }
}

// ---------------------------------------------------------------- Train page

enum _TrainMode { csv, textQa, image, audio, forecast }

/// One image training class being edited: its name field and
/// the picked image files (names + raw bytes).
class _ImageClassState {
  _ImageClassState(String name)
    : nameController = TextEditingController(text: name);

  final TextEditingController nameController;
  final List<PickedBytesFile> images = [];

  int get totalBytes => images.fold(0, (sum, f) => sum + f.bytes.length);
}

/// One audio training class being edited: its name field and
/// the picked .wav files (names + raw bytes).
class _AudioClassState {
  _AudioClassState(String name)
    : nameController = TextEditingController(text: name);

  final TextEditingController nameController;
  final List<PickedBytesFile> files = [];

  int get totalBytes => files.fold(0, (sum, f) => sum + f.bytes.length);
}

class TrainPage extends StatefulWidget {
  const TrainPage({
    super.key,
    required this.onUseInBot,
    this.onUseTextInBot,
    this.onUseImageInBot,
    this.onUseAudioInBot,
    this.onUseForecastInBot,
    this.onUseEnsembleInBot,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
    this.textTrainRunner,
    this.textTrainAvailable,
    this.imageTrainRunner,
    this.imageTrainAvailable,
    this.pickImagesFile = pickImageFilesWithFilePicker,
    this.audioTrainRunner,
    this.audioTrainAvailable,
    this.pickAudioFiles = pickAudioFilesWithFilePicker,
    this.forecastTrainRunner,
    this.forecastTrainAvailable,
    this.tuneRunner,
    this.tuneAvailable,
    this.cvRunner,
    this.cvAvailable,
    this.ensembleRunner,
    this.ensembleAvailable,
    this.explainRunner,
    this.evaluateRunner,
    this.explainAvailable,
    this.evaluateAvailable,
    this.libraryStoreLoader = loadDefaultLibraryStore,
  });
  final void Function(MmModel model, String name) onUseInBot;

  /// Hand a trained text GGUF to the Bot page's chat mode.
  /// Null hides that button (direct TrainPage use in tests).
  final void Function(Uint8List ggufBytes, String name)? onUseTextInBot;

  /// Hand a trained image GGUF to the Bot page's image
  /// prediction mode. Null hides that button.
  final void Function(Uint8List ggufBytes, String name)? onUseImageInBot;

  /// Hand a trained audio GGUF to the Bot page's audio
  /// prediction mode. Null hides that button.
  final void Function(Uint8List ggufBytes, String name)? onUseAudioInBot;

  /// Hand a trained forecast GGUF to the Bot page's forecast
  /// prediction mode. Null hides that button.
  final void Function(Uint8List ggufBytes, String name)? onUseForecastInBot;

  /// Hand a trained ensemble GGUF bundle to the Bot page's
  /// ensemble prediction mode. Null hides that hand-off (the
  /// button then explains instead of faking a single-model
  /// bot from the bundle).
  final void Function(Uint8List ggufBytes, String name)? onUseEnsembleInBot;
  final TextFilePicker pickTextFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;

  /// GGUF bytes for a model JSON, or null when the Rust engine
  /// build is unavailable (the button then explains and points at
  /// JSON save instead of failing silently).
  final GgufExporter exportGguf;

  /// Text training runner; null = the Rust engine in a background
  /// isolate ([trainTextInIsolate]). Injectable for widget tests.
  final TextTrainRunner? textTrainRunner;

  /// Override for whether text training is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_train_text_json`. Tests use this to show
  /// the no-Rust-engine fallback deterministically.
  final bool? textTrainAvailable;

  /// Image training runner; null = the Rust engine in a
  /// background isolate ([trainImageInIsolate]). Injectable
  /// for widget tests.
  final ImageTrainRunner? imageTrainRunner;

  /// Override for whether image training is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_train_image_json`.
  final bool? imageTrainAvailable;

  /// Multi-image picker for one class. Injectable for tests.
  final ImageFilesPicker pickImagesFile;

  /// Audio training runner; null = the Rust engine in a
  /// background isolate ([trainAudioInIsolate]). Injectable
  /// for widget tests.
  final AudioTrainRunner? audioTrainRunner;

  /// Override for whether audio training is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_train_audio_json`.
  final bool? audioTrainAvailable;

  /// Multi-.wav picker for one class. Injectable for tests.
  final AudioFilesPicker pickAudioFiles;

  /// Forecast training runner; null = the Rust engine in a
  /// background isolate ([trainForecastInIsolate]). Injectable
  /// for widget tests.
  final ForecastTrainRunner? forecastTrainRunner;

  /// Override for whether forecast training is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_train_forecast_json`.
  final bool? forecastTrainAvailable;

  /// CSV tune search runner; null = the Rust engine in a
  /// background isolate ([tuneInIsolate]). Injectable for
  /// widget tests.
  final TuneRunner? tuneRunner;

  /// Override for whether tune is available; null = available
  /// when a runner is injected or the Rust library loaded with
  /// `mmte_tune_json`. Tests use this to show the
  /// no-Rust-engine fallback deterministically.
  final bool? tuneAvailable;

  /// CSV cross-validation runner; null = the Rust engine in a
  /// background isolate ([cvInIsolate]). Injectable for
  /// widget tests.
  final CvRunner? cvRunner;

  /// Override for whether CV is available; null = available
  /// when a runner is injected or the Rust library loaded
  /// with `mmte_cv_json`. Tests use this to show the
  /// no-Rust-engine fallback deterministically.
  final bool? cvAvailable;

  /// CSV ensemble training runner; null = the Rust engine in
  /// a background isolate ([trainEnsembleInIsolate]).
  /// Injectable for widget tests.
  final EnsembleRunner? ensembleRunner;

  /// Override for whether ensemble training is available;
  /// null = available when a runner is injected or the Rust
  /// library loaded with `mmte_train_ensemble_json`.
  final bool? ensembleAvailable;

  /// Explain runner; null = the Rust engine in a background
  /// isolate ([explainInIsolate]). Injectable for tests.
  final ExplainRunner? explainRunner;
  final EvaluateRunner? evaluateRunner;

  /// Override for whether explain is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_explain_json`.
  final bool? explainAvailable;

  /// Override for whether evaluate is available; null =
  /// available when a runner is injected or the Rust library
  /// loaded with `mmte_evaluate_json` (one symbol scores
  /// single models and ensemble bundles alike).
  final bool? evaluateAvailable;

  /// Model library storage: "Save to library" and file saves
  /// (JSON/GGUF) add the trained model here. Injectable for tests.
  final LibraryStoreLoader libraryStoreLoader;

  @override
  State<TrainPage> createState() => _TrainPageState();
}

class _TrainPageState extends State<TrainPage> {
  final _csvController = TextEditingController();
  final _classesController = TextEditingController();
  final _outputNameController = TextEditingController();
  final _hiddenController = TextEditingController(text: '16');
  final _epochsController = TextEditingController(text: '60');
  final _lrController = TextEditingController(text: '0.01');
  final _modelNameController = TextEditingController(text: 'My model');

  CsvTable? _table;
  String? _pickedCsvName;
  String? _parseError;
  String? _labelColumn;
  bool _classification = true;
  bool _training = false;
  bool _stopRequested = false;
  final List<EpochResult> _history = [];
  MmModel? _trainedModel;
  String? _trainError;

  // CSV tune search state (Rust `mmte_tune_json`).
  bool _tuneEnabled = false;
  final _tuneTrialsController = TextEditingController(text: '12');
  bool _tuneTraining = false;
  RustTuneResult? _tuneResult;
  String? _tuneError;

  // CSV cross-validation state (Rust `mmte_cv_json`).
  bool _cvEnabled = false;
  int _cvFolds = 5;
  bool _cvTraining = false;
  RustCvResult? _cvResult;
  String? _cvError;

  // CSV ensemble training state (Rust
  // `mmte_train_ensemble_json`). Mutually exclusive with
  // Tune: both replace what the main Train button does.
  bool _ensembleEnabled = false;
  int _ensembleMembers = 5;
  bool _ensembleTraining = false;
  RustEnsembleResult? _ensembleResult;
  String? _ensembleError;

  // Explain state (Rust `mmte_explain_json`): permutation
  // importance of the just-trained CSV model on the current
  // CSV text. No Dart fallback.
  bool _explainBusy = false;
  RustExplainResult? _explainResult;
  String? _explainError;

  // Evaluate state (Rust `mmte_evaluate_json`): metrics for
  // the just-trained CSV model / ensemble, either on the
  // current CSV text (the training data — in-sample/
  // optimistic, labelled as such) or on a picked held-out CSV
  // (the honest estimate, with drift vs the training CSV as
  // reference when it is loaded). No Dart fallback.
  bool _evaluateBusy = false;
  RustEvaluateResult? _evaluateResult;
  String? _evaluateError;

  // Picked held-out CSV for evaluate (name + text). Kept
  // separate from the training CSV above: picking/clearing it
  // never touches the training data or the trained model.
  PickedTextFile? _heldOutCsv;
  bool _heldOutPicking = false;

  // What the last evaluate run scored, for the result panel
  // label: held-out file name vs training data, and whether a
  // drift reference was sent.
  bool _evaluateHeldOut = false;
  String? _evaluateSourceName;
  bool _evaluateReferenceSent = false;

  // Text Q&A mode state.
  _TrainMode _mode = _TrainMode.csv;
  final _qaController = TextEditingController();
  final _qaModelNameController = TextEditingController(text: 'My Q&A model');
  String _qaFormat = 'qa'; // 'qa' (JSONL) | 'text' (plain text)
  String _qaArch = 'mmte'; // 'mmte' (tiny GPT) | 'llama' (llama GGUF)
  String? _pickedQaName;
  double _qaEpochs = 60;
  bool _textTraining = false;
  RustTextTrainResult? _textTrainResult;
  String? _textTrainError;

  // Image mode state.
  final List<_ImageClassState> _imageClasses = [
    _ImageClassState('Class 1'),
    _ImageClassState('Class 2'),
  ];
  final _imageModelNameController = TextEditingController(
    text: 'My image model',
  );
  double _imageEpochs = 30;
  int _imageSize = 16;
  bool _imageTraining = false;
  RustImageTrainResult? _imageTrainResult;
  String? _imageTrainError;

  // Audio mode state.
  final List<_AudioClassState> _audioClasses = [
    _AudioClassState('Class 1'),
    _AudioClassState('Class 2'),
  ];
  final _audioModelNameController = TextEditingController(
    text: 'My audio model',
  );
  double _audioEpochs = 60;
  bool _audioTraining = false;
  RustAudioTrainResult? _audioTrainResult;
  String? _audioTrainError;

  // Forecast mode state.
  final _forecastSeriesController = TextEditingController();
  final _forecastWindowController = TextEditingController(text: '24');
  final _forecastHorizonController = TextEditingController(text: '6');
  final _forecastEpochsController = TextEditingController(text: '100');
  final _forecastModelNameController = TextEditingController(
    text: 'My forecast model',
  );
  final _forecastTargetController = TextEditingController();
  final _forecastExtraColumnsController = TextEditingController();
  String _forecastModelKind = 'mlp';
  bool _forecastTraining = false;
  RustForecastTrainResult? _forecastTrainResult;
  String? _forecastTrainError;

  bool get _textTrainAvailable =>
      widget.textTrainAvailable ??
      (widget.textTrainRunner != null ||
          (RustEngine.tryLoad()?.canTrainText ?? false));

  TextTrainRunner get _textTrainRunner =>
      widget.textTrainRunner ?? trainTextInIsolate;

  bool get _imageTrainAvailable =>
      widget.imageTrainAvailable ??
      (widget.imageTrainRunner != null ||
          (RustEngine.tryLoad()?.canTrainImage ?? false));

  ImageTrainRunner get _imageTrainRunner =>
      widget.imageTrainRunner ?? trainImageInIsolate;

  bool get _audioTrainAvailable =>
      widget.audioTrainAvailable ??
      (widget.audioTrainRunner != null ||
          (RustEngine.tryLoad()?.canTrainAudio ?? false));

  AudioTrainRunner get _audioTrainRunner =>
      widget.audioTrainRunner ?? trainAudioInIsolate;

  bool get _forecastTrainAvailable =>
      widget.forecastTrainAvailable ??
      (widget.forecastTrainRunner != null ||
          (RustEngine.tryLoad()?.canTrainForecast ?? false));

  ForecastTrainRunner get _forecastTrainRunner =>
      widget.forecastTrainRunner ?? trainForecastInIsolate;

  bool get _tuneAvailable =>
      widget.tuneAvailable ??
      (widget.tuneRunner != null || (RustEngine.tryLoad()?.canTune ?? false));

  TuneRunner get _tuneRunner => widget.tuneRunner ?? tuneInIsolate;

  bool get _cvAvailable =>
      widget.cvAvailable ??
      (widget.cvRunner != null || (RustEngine.tryLoad()?.canCv ?? false));

  CvRunner get _cvRunner => widget.cvRunner ?? cvInIsolate;

  bool get _ensembleAvailable =>
      widget.ensembleAvailable ??
      (widget.ensembleRunner != null ||
          (RustEngine.tryLoad()?.canTrainEnsemble ?? false));

  EnsembleRunner get _ensembleRunner =>
      widget.ensembleRunner ?? trainEnsembleInIsolate;

  bool get _explainAvailable =>
      widget.explainAvailable ??
      (widget.explainRunner != null ||
          (RustEngine.tryLoad()?.canExplain ?? false));

  ExplainRunner get _explainRunner => widget.explainRunner ?? explainInIsolate;

  /// Ensemble explain needs the newer ensemble-explain symbol (or
  /// an injected runner, which handles both request shapes); an
  /// older library that only explains single models says so.
  bool get _ensembleExplainAvailable =>
      widget.explainAvailable ??
      (widget.explainRunner != null ||
          (RustEngine.tryLoad()?.canExplainEnsemble ?? false));

  bool get _evaluateAvailable =>
      widget.evaluateAvailable ??
      (widget.evaluateRunner != null ||
          (RustEngine.tryLoad()?.canEvaluate ?? false));

  EvaluateRunner get _evaluateRunner =>
      widget.evaluateRunner ?? evaluateInIsolate;

  /// Any CSV-mode work in flight (Dart train / tune / CV /
  /// ensemble): the CSV controls lock while one runs.
  bool get _csvBusy =>
      _training ||
      _tuneTraining ||
      _cvTraining ||
      _ensembleTraining ||
      _explainBusy ||
      _evaluateBusy;

  @override
  void dispose() {
    for (final c in [
      _csvController,
      _classesController,
      _outputNameController,
      _hiddenController,
      _epochsController,
      _lrController,
      _modelNameController,
      _qaController,
      _qaModelNameController,
      _imageModelNameController,
      _audioModelNameController,
      _forecastSeriesController,
      _forecastWindowController,
      _forecastHorizonController,
      _forecastEpochsController,
      _forecastModelNameController,
      _forecastTargetController,
      _forecastExtraColumnsController,
      _tuneTrialsController,
    ]) {
      c.dispose();
    }
    for (final cls in _imageClasses) {
      cls.nameController.dispose();
    }
    for (final cls in _audioClasses) {
      cls.nameController.dispose();
    }
    super.dispose();
  }

  void _parse() {
    try {
      final table = parseCsv(_csvController.text);
      setState(() {
        _table = table;
        _parseError = null;
        if (_labelColumn == null || !table.header.contains(_labelColumn)) {
          _labelColumn = table.header.last;
        }
      });
    } catch (e) {
      setState(() {
        _table = null;
        _parseError = e.toString();
      });
    }
  }

  Future<void> _loadSample() async {
    final text = await rootBundle.loadString('assets/sample.csv');
    _csvController.text = text;
    _classesController.text = 'alpha,beta,gamma';
    setState(() => _pickedCsvName = null);
    _parse();
  }

  Future<void> _pickCsv() async {
    final PickedTextFile? picked;
    try {
      picked = await widget.pickTextFile(extensions: const ['csv', 'txt']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick CSV file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    _csvController.text = file.text;
    setState(() => _pickedCsvName = file.name);
    _parse();
  }

  Future<void> _train() async {
    final table = _table;
    if (table == null || _labelColumn == null) return;
    final hidden = _hiddenController.text
        .split(',')
        .map((s) => int.tryParse(s.trim()))
        .whereType<int>()
        .where((n) => n > 0)
        .toList();
    final epochs = int.tryParse(_epochsController.text) ?? 60;
    final lr = double.tryParse(_lrController.text) ?? 0.01;
    setState(() {
      _training = true;
      _stopRequested = false;
      _history.clear();
      _trainedModel = null;
      _trainError = null;
      _tuneResult = null;
      _tuneError = null;
      _ensembleResult = null;
      _ensembleError = null;
      _explainResult = null;
      _explainError = null;
      _evaluateResult = null;
      _evaluateError = null;
      _evaluateHeldOut = false;
      _evaluateSourceName = null;
      _evaluateReferenceSent = false;
    });
    try {
      final trainer = Trainer.fromCsv(
        table,
        TrainConfig(
          classification: _classification,
          labelColumn: _labelColumn!,
          customClasses: _classesController.text
              .split(',')
              .map((s) => s.trim())
              .where((s) => s.isNotEmpty)
              .toList(),
          outputNames: _outputNameController.text
              .split(',')
              .map((s) => s.trim())
              .where((s) => s.isNotEmpty)
              .toList(),
          hidden: hidden.isEmpty ? const [16] : hidden,
          epochs: epochs,
          learningRate: lr,
        ),
      );
      EpochResult? last;
      for (var epoch = 0; epoch < epochs; epoch++) {
        if (_stopRequested) break;
        last = trainer.trainEpoch();
        if (mounted) {
          setState(() => _history.add(last!));
        }
        await Future<void>.delayed(Duration.zero);
      }
      if (last != null && mounted) {
        setState(() {
          _trainedModel = trainer.toModel(
            finalLoss: last!.loss,
            finalAccuracy: last.accuracy,
          );
        });
      }
    } catch (e) {
      if (mounted) setState(() => _trainError = e.toString());
    } finally {
      if (mounted) setState(() => _training = false);
    }
  }

  /// Tune search (`mmte_tune_json`): random search over
  /// lr/hidden/epochs on the pasted CSV, in a background
  /// isolate. No Dart fallback — without the Rust engine the
  /// toggle card already explained, and a failure here shows
  /// the engine's own error after a MY+EN prefix.
  Future<void> _trainTune() async {
    final label = _labelColumn;
    final trials = int.tryParse(_tuneTrialsController.text.trim());
    String? error;
    if (_table == null || label == null) {
      error =
          'CSV data အရင် ထည့်ပါ။ '
          'Paste CSV data (with a header row) first.';
    } else if (trials == null || trials < 1 || trials > 100) {
      error =
          'Trials က 1 ကနေ 100 အတွင်း ဖြစ်ရပါမယ်။ '
          'Trials must be between 1 and 100.';
    }
    if (error != null) {
      setState(() => _tuneError = error);
      return;
    }
    setState(() {
      _tuneTraining = true;
      _tuneResult = null;
      _tuneError = null;
      _trainedModel = null;
      _trainError = null;
      _ensembleResult = null;
      _ensembleError = null;
      _explainResult = null;
      _explainError = null;
      _evaluateResult = null;
      _evaluateError = null;
      _evaluateHeldOut = false;
      _evaluateSourceName = null;
      _evaluateReferenceSent = false;
    });
    RustTuneResult result;
    try {
      result = await _tuneRunner(
        encodeTuneRequest(
          csv: _csvController.text,
          label: label!,
          search: 'random',
          trials: trials!,
          seed: 42,
        ),
      );
    } catch (e) {
      result = RustTuneResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _tuneTraining = false;
      if (result.ok) {
        _tuneResult = result;
      } else {
        _tuneError =
            'Tune မရပါ။ Could not tune: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveTuneGguf() async {
    final bytes = _tuneResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName()}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final modelJson = _tuneResult?.modelJson;
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.mlp,
      format: 'gguf',
      bytes: bytes,
      companionJsonBytes: modelJson == null
          ? null
          : Uint8List.fromList(utf8.encode(modelJson)),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveTuneToLibrary() async {
    final bytes = _tuneResult?.ggufBytes;
    if (bytes == null) return;
    final modelJson = _tuneResult?.modelJson;
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.mlp,
      format: 'gguf',
      bytes: bytes,
      companionJsonBytes: modelJson == null
          ? null
          : Uint8List.fromList(utf8.encode(modelJson)),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_modelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  /// Use the tuned model in the Bot MLP flow. That flow runs
  /// the model JSON, so it needs the reply's `model_json`;
  /// without it, say so honestly instead of faking a bot model
  /// from the GGUF (Save GGUF / library still work).
  void _useTunedInBot() {
    final modelJson = _tuneResult?.modelJson;
    if (modelJson == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          duration: Duration(seconds: 6),
          content: Text(
            'ဒီ engine reply မှာ model JSON မပါလို့ Bot မှာ သုံးမရသေးပါ — '
            'GGUF အဖြစ် သိမ်းထားနိုင်ပါတယ်။ '
            'This engine reply carried no model JSON, so the Bot '
            'cannot run the tuned model yet — Save GGUF still works.',
          ),
        ),
      );
      return;
    }
    try {
      widget.onUseInBot(
        MmModel.fromJsonString(modelJson),
        _modelNameController.text,
      );
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Bot မှာ သုံးမရပါ။ Could not use the tuned model in Bot: $e',
          ),
        ),
      );
    }
  }

  /// Shared hyper-parameter check for the Rust CSV paths
  /// (CV / ensemble): the Train page's hidden/epochs/lr
  /// fields, validated for an instant MY+EN message instead
  /// of a round trip. Returns the error, or null when valid.
  String? _csvHyperParamError(List<int> hidden, int? epochs, double? lr) {
    if (hidden.isEmpty) {
      return 'Hidden units ထည့်ပါ (ဥပမာ 16)။ '
          'Enter hidden units (e.g. 16).';
    } else if (epochs == null || epochs < 1) {
      return 'Epochs က 1 နှင့်အထက် ဖြစ်ရပါမယ်။ '
          'Epochs must be at least 1.';
    } else if (lr == null || !lr.isFinite || lr <= 0) {
      return 'Learning rate က 0 ထက် ကြီးရပါမယ်။ '
          'Learning rate must be greater than 0.';
    }
    return null;
  }

  List<int> get _csvHidden => _hiddenController.text
      .split(',')
      .map((s) => int.tryParse(s.trim()))
      .whereType<int>()
      .where((n) => n > 0)
      .toList();

  /// Cross-validation (`mmte_cv_json`): train/validate one
  /// model per fold on the pasted CSV, in a background
  /// isolate. No Dart fallback and no Dart-computed metrics
  /// — without the Rust engine the toggle card already
  /// explained, and a failure here shows the engine's own
  /// error after a MY+EN prefix.
  Future<void> _runCv() async {
    final label = _labelColumn;
    final hidden = _csvHidden;
    final epochs = int.tryParse(_epochsController.text.trim());
    final lr = double.tryParse(_lrController.text.trim());
    String? error;
    if (_table == null || label == null) {
      error =
          'CSV data အရင် ထည့်ပါ။ '
          'Paste CSV data (with a header row) first.';
    } else if (_cvFolds > _table!.rows.length) {
      error =
          'Folds ($_cvFolds) က data row (${_table!.rows.length}) '
          'ထက် များနေပါတယ်။ Folds ($_cvFolds) must not exceed '
          'the number of data rows (${_table!.rows.length}).';
    } else {
      error = _csvHyperParamError(hidden, epochs, lr);
    }
    if (error != null) {
      setState(() => _cvError = error);
      return;
    }
    setState(() {
      _cvTraining = true;
      _cvResult = null;
      _cvError = null;
    });
    RustCvResult result;
    try {
      result = await _cvRunner(
        encodeCvRequest(
          csv: _csvController.text,
          label: label!,
          folds: _cvFolds,
          seed: 42,
          task: _classification ? 'classification' : 'regression',
          hidden: hidden,
          epochs: epochs!,
          lr: lr!,
        ),
      );
      // The reply must echo the folds asked for; anything
      // else is not the CV run the user requested.
      if (result.ok && result.folds != _cvFolds) {
        result = RustCvResult.failure(
          'engine ran ${result.folds} folds, not the '
          '$_cvFolds requested',
        );
      }
    } catch (e) {
      result = RustCvResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _cvTraining = false;
      if (result.ok) {
        _cvResult = result;
      } else {
        _cvError =
            'Cross-validation မရပါ။ Could not run '
            'cross-validation: ${result.error ?? 'unknown error'}';
      }
    });
  }

  /// Ensemble training (`mmte_train_ensemble_json`): train
  /// several member models on the pasted CSV and combine
  /// them, in a background isolate. Replaces the normal Dart
  /// Train while the Ensemble toggle is on. No Dart fallback
  /// — without the Rust engine the toggle card already
  /// explained, and a failure here shows the engine's own
  /// error after a MY+EN prefix.
  Future<void> _trainEnsemble() async {
    final label = _labelColumn;
    final hidden = _csvHidden;
    final epochs = int.tryParse(_epochsController.text.trim());
    final lr = double.tryParse(_lrController.text.trim());
    String? error;
    if (_table == null || label == null) {
      error =
          'CSV data အရင် ထည့်ပါ။ '
          'Paste CSV data (with a header row) first.';
    } else {
      error = _csvHyperParamError(hidden, epochs, lr);
    }
    if (error != null) {
      setState(() => _ensembleError = error);
      return;
    }
    setState(() {
      _ensembleTraining = true;
      _ensembleResult = null;
      _ensembleError = null;
      _trainedModel = null;
      _trainError = null;
      _tuneResult = null;
      _tuneError = null;
      _explainResult = null;
      _explainError = null;
      _evaluateResult = null;
      _evaluateError = null;
      _evaluateHeldOut = false;
      _evaluateSourceName = null;
      _evaluateReferenceSent = false;
      _history.clear();
    });
    RustEnsembleResult result;
    try {
      result = await _ensembleRunner(
        encodeEnsembleRequest(
          csv: _csvController.text,
          label: label!,
          members: _ensembleMembers,
          seed: 42,
          task: _classification ? 'classification' : 'regression',
          hidden: hidden,
          epochs: epochs!,
          lr: lr!,
        ),
      );
      // The reply must echo the member count asked for;
      // anything else is not the ensemble the user requested.
      if (result.ok && result.members != _ensembleMembers) {
        result = RustEnsembleResult.failure(
          'engine trained ${result.members} members, not the '
          '$_ensembleMembers requested',
        );
      }
    } catch (e) {
      result = RustEnsembleResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _ensembleTraining = false;
      if (result.ok) {
        _ensembleResult = result;
      } else {
        _ensembleError =
            'Ensemble train မရပါ။ Could not train the '
            'ensemble: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveEnsembleGguf() async {
    final bytes = _ensembleResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName()}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.ensemble,
      format: 'gguf',
      bytes: bytes,
      // No companion JSON: the library routes the bundle itself
      // to Bot ensemble prediction.
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveEnsembleToLibrary() async {
    final bytes = _ensembleResult?.ggufBytes;
    if (bytes == null) return;
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.ensemble,
      format: 'gguf',
      bytes: bytes,
      // No companion JSON: the library routes the bundle itself
      // to Bot ensemble prediction.
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_modelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  /// Use the trained ensemble in the Bot ensemble mode: the
  /// GGUF bundle bytes go to the Bot page, which predicts
  /// with every member averaged in the Rust engine — never a
  /// single member's model JSON (that would silently differ
  /// from the bundle). Without the hand-off callback (direct
  /// TrainPage use), say so honestly; Save GGUF / library
  /// still work.
  void _useEnsembleInBot() {
    final bytes = _ensembleResult?.ggufBytes;
    final handOff = widget.onUseEnsembleInBot;
    if (bytes == null || handOff == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          duration: Duration(seconds: 6),
          content: Text(
            'Ensemble ကို Bot မှာ သုံးရန် GGUF bundle ကို Bot page '
            'ဆီ ပို့ရပါမယ် — ဒီနေရာကနေ မရသေးပါ၊ GGUF အဖြစ် '
            'သိမ်းထားနိုင်ပါတယ်။ '
            'Using the ensemble in Bot needs the GGUF bundle '
            'hand-off to the Bot page, which is not available '
            'here — Save GGUF still works.',
          ),
        ),
      );
      return;
    }
    handOff(bytes, _modelNameController.text);
  }

  /// Explain features (`mmte_explain_json`): permutation
  /// importance of the just-trained single model (Dart-trained
  /// CSV model, or the tune winner's model JSON) on the current
  /// CSV text + label, in a background isolate. No Dart
  /// fallback — without the Rust engine the button area
  /// already explained, and a failure here shows the
  /// engine's own error after a MY+EN prefix.
  Future<void> _runExplain() async {
    final modelJson = _trainedModel?.toJsonString() ?? _tuneResult?.modelJson;
    if (_csvReadyForExplain() && modelJson == null) {
      setState(
        () => _explainError =
            'အရင် Train လုပ်ပါ။ '
            'Train a CSV model first, then explain its features.',
      );
      return;
    }
    if (modelJson == null) return; // CSV error already shown
    await _runExplainRequest(
      encodeExplainRequest(
        modelJson: modelJson,
        csv: _csvController.text,
        label: _labelColumn!,
        repeats: 10,
        seed: 42,
      ),
    );
  }

  /// Explain the trained ensemble (`mmte_explain_ensemble_json`):
  /// permutation importance of the bundle's averaged predictions
  /// (mean class probabilities / mean outputs) on the current CSV
  /// text + label — never one member's importance posing as the
  /// ensemble's.
  Future<void> _runEnsembleExplain() async {
    final bytes = _ensembleResult?.ggufBytes;
    if (_csvReadyForExplain() && bytes == null) {
      setState(
        () => _explainError =
            'အရင် Ensemble train လုပ်ပါ။ '
            'Train an ensemble first, then explain its features.',
      );
      return;
    }
    if (bytes == null) return; // CSV error already shown
    await _runExplainRequest(
      encodeEnsembleExplainRequest(
        ggufBytes: bytes,
        csv: _csvController.text,
        label: _labelColumn!,
        repeats: 10,
        seed: 42,
      ),
    );
  }

  /// Shared explain preconditions: CSV text + label column present.
  /// Shows the MY+EN error and returns false when not.
  bool _csvReadyForExplain() {
    if (_table != null &&
        _labelColumn != null &&
        _csvController.text.trim().isNotEmpty) {
      return true;
    }
    setState(
      () => _explainError =
          'CSV data အရင် ထည့်ပါ။ '
          'Paste CSV data (with a header row) first.',
    );
    return false;
  }

  Future<void> _runExplainRequest(String requestJson) async {
    setState(() {
      _explainBusy = true;
      _explainResult = null;
      _explainError = null;
    });
    RustExplainResult result;
    try {
      result = await _explainRunner(requestJson);
    } catch (e) {
      result = RustExplainResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _explainBusy = false;
      if (result.ok) {
        _explainResult = result;
      } else {
        _explainError =
            'Explain မရပါ။ Could not explain features: '
            '${result.error ?? 'unknown error'}';
      }
    });
  }

  /// Single model available to evaluate (Dart-trained CSV
  /// model, or the tune winner's model JSON).
  String? get _evaluateModelJson =>
      _trainedModel?.toJsonString() ?? _tuneResult?.modelJson;

  bool get _hasEvaluateModel =>
      _evaluateModelJson != null || _ensembleResult?.ggufBytes != null;

  /// Drift reference for held-out evaluate: the training CSV,
  /// automatically, when it is loaded and parses. Null (no
  /// drift) when there is no usable training CSV — the result
  /// panel says so instead of faking a drift view.
  String? get _evaluateReferenceCsv =>
      (_table != null && _csvController.text.trim().isNotEmpty)
      ? _csvController.text
      : null;

  /// Pick a held-out CSV for evaluate. The training CSV and
  /// trained model are untouched; cancelling changes nothing.
  Future<void> _pickHeldOutCsv() async {
    setState(() {
      _heldOutPicking = true;
      _evaluateError = null;
    });
    final PickedTextFile? picked;
    try {
      picked = await widget.pickTextFile(extensions: const ['csv', 'txt']);
    } catch (e) {
      if (mounted) {
        setState(() {
          _heldOutPicking = false;
          _evaluateError =
              'Held-out CSV ရွေးမရပါ။ '
              'Could not pick held-out CSV file: $e';
        });
      }
      return;
    }
    if (!mounted) return;
    setState(() {
      _heldOutPicking = false;
      if (picked != null) _heldOutCsv = picked;
    });
  }

  void _clearHeldOutCsv() {
    setState(() => _heldOutCsv = null);
  }

  /// Evaluate model (`mmte_evaluate_json`): metrics for the
  /// just-trained single model (Dart-trained CSV model, or the
  /// tune winner's model JSON), in a background isolate.
  /// [heldOut] false scores the current CSV text — the
  /// training data, labelled in-sample/optimistic, never
  /// held-out. [heldOut] true scores the picked held-out CSV
  /// (honest estimate; label column = the current label
  /// field) with the training CSV as drift reference when it
  /// is loaded. No Dart fallback.
  Future<void> _runEvaluate({bool heldOut = false}) async {
    final modelJson = _evaluateModelJson;
    if (!_evaluateReady(heldOut: heldOut)) return;
    if (modelJson == null) {
      setState(
        () => _evaluateError =
            'အရင် Train လုပ်ပါ။ '
            'Train a CSV model first, then evaluate it.',
      );
      return;
    }
    final reference = heldOut ? _evaluateReferenceCsv : null;
    await _runEvaluateRequest(
      encodeEvaluateRequest(
        modelJson: modelJson,
        csv: heldOut ? _heldOutCsv!.text : _csvController.text,
        label: _labelColumn!,
        referenceCsv: reference,
      ),
      heldOut: heldOut,
      sourceName: heldOut ? _heldOutCsv!.name : null,
      referenceSent: reference != null,
    );
  }

  /// Evaluate the trained ensemble (`mmte_evaluate_json` with
  /// the GGUF bundle): metrics of the bundle's averaged
  /// predictions (mean class probabilities / mean outputs) —
  /// never one member's metrics posing as the ensemble's.
  /// In-sample or held-out exactly like [_runEvaluate].
  Future<void> _runEnsembleEvaluate({bool heldOut = false}) async {
    final bytes = _ensembleResult?.ggufBytes;
    if (!_evaluateReady(heldOut: heldOut)) return;
    if (bytes == null) {
      setState(
        () => _evaluateError =
            'အရင် Ensemble train လုပ်ပါ။ '
            'Train an ensemble first, then evaluate it.',
      );
      return;
    }
    final reference = heldOut ? _evaluateReferenceCsv : null;
    await _runEvaluateRequest(
      encodeEnsembleEvaluateRequest(
        ggufBytes: bytes,
        csv: heldOut ? _heldOutCsv!.text : _csvController.text,
        label: _labelColumn!,
        referenceCsv: reference,
      ),
      heldOut: heldOut,
      sourceName: heldOut ? _heldOutCsv!.name : null,
      referenceSent: reference != null,
    );
  }

  /// Shared evaluate preconditions. In-sample needs the
  /// training CSV + label column; held-out needs a picked
  /// held-out CSV and the current label field (its header must
  /// carry that label column — the engine checks feature
  /// columns and class names and errors clearly). Shows the
  /// MY+EN error and returns false when not ready.
  bool _evaluateReady({required bool heldOut}) {
    if (!heldOut) {
      if (_table != null &&
          _labelColumn != null &&
          _csvController.text.trim().isNotEmpty) {
        return true;
      }
      setState(
        () => _evaluateError =
            'CSV data အရင် ထည့်ပါ။ '
            'Paste CSV data (with a header row) first.',
      );
      return false;
    }
    final heldOutCsv = _heldOutCsv;
    if (heldOutCsv == null) {
      setState(
        () => _evaluateError =
            'Held-out CSV အရင် ရွေးပါ။ '
            'Pick a held-out CSV first, then evaluate it.',
      );
      return false;
    }
    final label = _labelColumn;
    if (label == null || label.trim().isEmpty) {
      setState(
        () => _evaluateError =
            'Label column အရင် ရွေးပါ။ '
            'Load the training CSV and choose its label column '
            'first — the held-out CSV uses that same label column.',
      );
      return false;
    }
    if (heldOutCsv.text.trim().isEmpty) {
      setState(
        () => _evaluateError =
            'Held-out CSV က ဗလာ ဖြစ်နေပါတယ်။ '
            'The held-out CSV "${heldOutCsv.name}" is empty — '
            'pick a labelled CSV with a header row.',
      );
      return false;
    }
    final header = heldOutCsv.text
        .split('\n')
        .first
        .split(',')
        .map((h) => h.trim().replaceAll('"', ''))
        .toList();
    if (!header.contains(label)) {
      setState(
        () => _evaluateError =
            'Held-out CSV မှာ label column "$label" မရှိပါ။ '
            'The held-out CSV "${heldOutCsv.name}" has no label '
            'column "$label" (header: ${header.join(', ')}). '
            'It must use the same label column as the training CSV.',
      );
      return false;
    }
    return true;
  }

  Future<void> _runEvaluateRequest(
    String requestJson, {
    required bool heldOut,
    required String? sourceName,
    required bool referenceSent,
  }) async {
    setState(() {
      _evaluateBusy = true;
      _evaluateResult = null;
      _evaluateError = null;
      _evaluateHeldOut = heldOut;
      _evaluateSourceName = sourceName;
      _evaluateReferenceSent = referenceSent;
    });
    RustEvaluateResult result;
    try {
      result = await _evaluateRunner(requestJson);
    } catch (e) {
      result = RustEvaluateResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _evaluateBusy = false;
      if (result.ok) {
        _evaluateResult = result;
      } else {
        _evaluateError =
            'Evaluate မရပါ။ Could not evaluate the model: '
            '${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _exportJson() async {
    final model = _trainedModel;
    if (model == null) return;
    final json = model.toJsonString();
    await showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Export model JSON'),
        content: SizedBox(
          width: 560,
          child: SingleChildScrollView(child: SelectableText(json)),
        ),
        actions: [
          TextButton(
            onPressed: () async {
              await Clipboard.setData(ClipboardData(text: json));
              if (context.mounted) Navigator.pop(context);
            },
            child: const Text('Copy to clipboard'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Close'),
          ),
        ],
      ),
    );
  }

  /// Suggested file name base from the model name, made file-safe.
  String _suggestedBaseName([TextEditingController? controller]) {
    final base = (controller ?? _modelNameController).text
        .trim()
        .replaceAll(RegExp(r'[^A-Za-z0-9._-]+'), '-')
        .replaceAll(RegExp(r'^-+|-+$'), '');
    return base.isEmpty ? 'model' : base;
  }

  /// Add a trained model to the on-device library. Returns false
  /// (never throws) when storage is unavailable, so a file save
  /// that already succeeded still reports success honestly.
  Future<bool> _addToLibrary({
    required String name,
    required SavedModelKind kind,
    required String format,
    required Uint8List bytes,
    Uint8List? companionJsonBytes,
  }) async {
    try {
      final store = await widget.libraryStoreLoader();
      store.add(
        name: name,
        kind: kind,
        format: format,
        bytes: bytes,
        companionJsonBytes: companionJsonBytes,
      );
      return true;
    } catch (_) {
      return false;
    }
  }

  String _librarySuffix(bool added) => added
      ? ' · library ထဲ သိမ်းပြီး (added to library)'
      : ' · library ထဲ မသိမ်းရပါ (could not add to library)';

  Future<void> _saveMlpToLibrary() async {
    final model = _trainedModel;
    if (model == null) return;
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.mlp,
      format: 'json',
      bytes: Uint8List.fromList(utf8.encode(model.toJsonString())),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_modelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  Future<void> _saveTextToLibrary() async {
    final bytes = _textTrainResult?.ggufBytes;
    if (bytes == null) return;
    final added = await _addToLibrary(
      name: _qaModelNameController.text,
      kind: SavedModelKind.text,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_qaModelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  Future<void> _saveJson() async {
    final model = _trainedModel;
    if (model == null) return;
    final fileName = '${_suggestedBaseName()}.json';
    final String? savedPath;
    try {
      savedPath = await widget.saveTextFile(
        fileName: fileName,
        text: model.toJsonString(),
      );
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not save model file: $e')),
        );
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.mlp,
      format: 'json',
      bytes: Uint8List.fromList(utf8.encode(model.toJsonString())),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model JSON to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveGguf() async {
    final model = _trainedModel;
    if (model == null) return;
    Uint8List? bytes;
    try {
      bytes = widget.exportGguf(model.toJsonString());
    } catch (_) {
      bytes = null; // exporter failure = unavailable path below
    }
    if (!mounted) return;
    if (bytes == null || bytes.isEmpty) {
      // No Rust engine build in this install (or export failed):
      // say so plainly and point at JSON save, which always works.
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          duration: Duration(seconds: 6),
          content: Text(
            'GGUF သိမ်းရန် Rust engine build လိုပါတယ်။ '
            'GGUF save needs the Rust engine build — '
            'JSON save still works (Save model JSON file).',
          ),
        ),
      );
      return;
    }
    final fileName = '${_suggestedBaseName()}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _modelNameController.text,
      kind: SavedModelKind.mlp,
      format: 'gguf',
      bytes: bytes,
      companionJsonBytes: Uint8List.fromList(utf8.encode(model.toJsonString())),
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  // ------------------------------------------------------- Text Q&A mode

  /// Sample Q&A the button loads (JSONL, English + Myanmar) — the
  /// same shape `mm-ai-train train-text --data qa.jsonl` trains on.
  static const String _sampleQa =
      '{"question": "What is the capital of Myanmar?", "answer": "The capital of Myanmar is Naypyidaw."}\n'
      '{"question": "What is the biggest city in Myanmar?", "answer": "The biggest city in Myanmar is Yangon."}\n'
      '{"question": "Where does the sun rise?", "answer": "The sun rises in the east."}\n'
      '{"question": "Where does the sun set?", "answer": "The sun sets in the west."}\n'
      '{"question": "What do cats eat?", "answer": "Cats eat fish."}\n'
      '{"question": "What is the main food of Myanmar?", "answer": "The main food of Myanmar is rice."}\n'
      '{"question": "မြန်မာနိုင်ငံ၏ မြို့တော်က ဘာလဲ?", "answer": "မြန်မာနိုင်ငံ၏ မြို့တော်သည် နေပြည်တော် ဖြစ်သည်။"}\n'
      '{"question": "မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့က ဘာလဲ?", "answer": "မြန်မာနိုင်ငံ၏ အကြီးဆုံးမြို့သည် ရန်ကုန်မြို့ ဖြစ်သည်။"}\n'
      '{"question": "နေက ဘယ်ဘက်က ထွက်သလဲ?", "answer": "နေသည် အရှေ့ဘက်မှ ထွက်သည်။"}\n'
      '{"question": "မင်္ဂလာပါ", "answer": "မင်္ဂလာပါ။ နေကောင်းပါသလား?"}\n'
      '{"question": "Hello", "answer": "Hello! How are you?"}\n'
      '{"question": "What is Mm AI Train Engine?", "answer": "Mm AI Train Engine is a free offline AI training engine."}';

  void _loadSampleQa() {
    setState(() {
      _qaController.text = _sampleQa;
      _qaFormat = 'qa';
      _pickedQaName = null;
      _textTrainResult = null;
      _textTrainError = null;
    });
  }

  Future<void> _pickQaFile() async {
    final PickedTextFile? picked;
    try {
      picked = await widget.pickTextFile(
        extensions: const ['jsonl', 'ndjson', 'txt'],
      );
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick Q&A file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    setState(() {
      _qaController.text = file.text;
      _pickedQaName = file.name;
      // A .txt that is not JSONL is plain text; .jsonl is Q&A.
      _qaFormat =
          (file.name.toLowerCase().endsWith('.txt') &&
              !file.text.trimLeft().startsWith('{'))
          ? 'text'
          : 'qa';
      _textTrainResult = null;
      _textTrainError = null;
    });
  }

  Future<void> _trainText() async {
    final data = _qaController.text;
    if (data.trim().isEmpty) {
      setState(
        () => _textTrainError =
            'Q&A data အရင် ထည့်ပါ။ Paste Q&A data or load the sample first.',
      );
      return;
    }
    // Same 256 KB on-device cap the native side enforces; check
    // here too so the message is instant instead of after a round
    // trip through the isolate.
    final dataBytes = utf8.encode(data).length;
    if (dataBytes > 256 * 1024) {
      setState(
        () => _textTrainError =
            'Data က 256 KB ထက် ကြီးနေပါတယ် ($dataBytes bytes)။ '
            'Data is $dataBytes bytes, over the 256 KB on-device '
            'limit — use fewer pairs, or train larger data with '
            'the CLI (mm-ai-train train-text).',
      );
      return;
    }
    setState(() {
      _textTraining = true;
      _textTrainResult = null;
      _textTrainError = null;
    });
    RustTextTrainResult result;
    try {
      // Background isolate (default runner): the synchronous
      // native training never blocks the UI.
      result = await _textTrainRunner(
        encodeTextTrainRequest(
          data: data,
          format: _qaFormat,
          arch: _qaArch,
          epochs: _qaEpochs.round(),
        ),
      );
      // An older native build ignores the unknown `arch` field and
      // trains mmte; its reply echoes no arch (parsed as 'mmte').
      // Never present that model as the requested architecture.
      if (result.ok && result.arch != _qaArch) {
        result = RustTextTrainResult.failure(
          'this Rust engine build does not support the '
          '"$_qaArch" architecture yet (it trained '
          '"${result.arch}"); update the app/engine, or train with '
          'the CLI (mm-ai-train train-text --arch $_qaArch)',
        );
      }
    } catch (e) {
      result = RustTextTrainResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _textTraining = false;
      if (result.ok) {
        _textTrainResult = result;
      } else {
        _textTrainError =
            'Train မရပါ။ Could not train: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveTrainedGguf() async {
    final bytes = _textTrainResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName(_qaModelNameController)}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _qaModelNameController.text,
      kind: SavedModelKind.text,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  void _useTrainedTextInBot() {
    final bytes = _textTrainResult?.ggufBytes;
    final onUse = widget.onUseTextInBot;
    if (bytes == null || onUse == null) return;
    var name = _qaModelNameController.text.trim();
    if (name.isEmpty) name = 'Text model';
    if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
    onUse(bytes, name);
  }

  // ---------------------------------------------------------- Image mode

  Future<void> _pickImagesForClass(_ImageClassState cls) async {
    final List<PickedBytesFile>? picked;
    try {
      picked = await widget.pickImagesFile();
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick images: $e')));
      }
      return;
    }
    if (picked == null || picked.isEmpty || !mounted) return; // cancelled
    setState(() {
      cls.images.addAll(picked!);
      _imageTrainResult = null;
      _imageTrainError = null;
    });
  }

  void _addImageClass() {
    setState(() {
      _imageClasses.add(_ImageClassState('Class ${_imageClasses.length + 1}'));
      _imageTrainResult = null;
    });
  }

  void _removeImageClass(_ImageClassState cls) {
    setState(() {
      _imageClasses.remove(cls);
      _imageTrainResult = null;
    });
    cls.nameController.dispose();
  }

  Future<void> _trainImage() async {
    // Validate here for instant MY+EN messages; the native side
    // enforces the same caps again (it is the authority).
    final names = [for (final c in _imageClasses) c.nameController.text.trim()];
    String? error;
    if (names.any((n) => n.isEmpty)) {
      error = 'အမျိုးအစားတိုင်းကို နာမည်ပေးပါ။ Name every class first.';
    } else if (names.map((n) => n.toLowerCase()).toSet().length !=
        names.length) {
      error = 'အမျိုးအစားနာမည်တွေ မထပ်ရပါ။ Class names must be different.';
    } else if (_imageClasses.any((c) => c.images.isEmpty)) {
      final empty = names[_imageClasses.indexWhere((c) => c.images.isEmpty)];
      error =
          '"$empty" အတွက် ပုံ ထည့်ပါ။ Add images for "$empty" '
          '(at least 1 per class; 10 or more is better).';
    }
    final totalImages = _imageClasses.fold(
      0,
      (sum, c) => sum + c.images.length,
    );
    final totalBytes = _imageClasses.fold(0, (sum, c) => sum + c.totalBytes);
    if (error == null && totalImages > 500) {
      error =
          'ပုံ $totalImages ပုံက on-device limit 500 ပုံ ထက် များနေပါတယ်။ '
          '$totalImages images is over the 500-image on-device limit — '
          'use fewer images, or train with the CLI (mm-ai-train train-image).';
    }
    if (error == null && totalBytes > 16 * 1024 * 1024) {
      error =
          'ပုံတွေ စုစုပေါင်းက on-device limit 16 MB ထက် ကြီးနေပါတယ်။ '
          'Images total over the 16 MB on-device limit — use fewer or '
          'smaller images, or train with the CLI (mm-ai-train train-image).';
    }
    if (error != null) {
      setState(() => _imageTrainError = error);
      return;
    }
    setState(() {
      _imageTraining = true;
      _imageTrainResult = null;
      _imageTrainError = null;
    });
    RustImageTrainResult result;
    try {
      // Background isolate (default runner): the synchronous
      // native training never blocks the UI.
      result = await _imageTrainRunner(
        encodeImageTrainRequest(
          classes: [
            for (var i = 0; i < _imageClasses.length; i++)
              ImageClassData(
                name: names[i],
                images: [for (final f in _imageClasses[i].images) f.bytes],
              ),
          ],
          epochs: _imageEpochs.round(),
          imageSize: _imageSize,
        ),
      );
    } catch (e) {
      result = RustImageTrainResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _imageTraining = false;
      if (result.ok) {
        _imageTrainResult = result;
      } else {
        _imageTrainError =
            'Train မရပါ။ Could not train: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveImageGguf() async {
    final bytes = _imageTrainResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName(_imageModelNameController)}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _imageModelNameController.text,
      kind: SavedModelKind.image,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveImageToLibrary() async {
    final bytes = _imageTrainResult?.ggufBytes;
    if (bytes == null) return;
    final added = await _addToLibrary(
      name: _imageModelNameController.text,
      kind: SavedModelKind.image,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_imageModelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  void _useTrainedImageInBot() {
    final bytes = _imageTrainResult?.ggufBytes;
    final onUse = widget.onUseImageInBot;
    if (bytes == null || onUse == null) return;
    var name = _imageModelNameController.text.trim();
    if (name.isEmpty) name = 'Image model';
    if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
    onUse(bytes, name);
  }

  Widget _buildImageTrain(BuildContext context) {
    final available = _imageTrainAvailable;
    final result = _imageTrainResult;
    final totalImages = _imageClasses.fold(
      0,
      (sum, c) => sum + c.images.length,
    );
    return ListView(
      padding: _pagePadding(context),
      children: [
        const _SectionHeader(
          icon: Icons.image,
          title: 'Train an image model',
          subtitle:
              'အမျိုးအစားတစ်ခုချင်းစီအတွက် ပုံတွေ ရွေးပြီး tiny CNN ကို '
              'ဒီ device ပေါ်မှာပဲ train ပါ။ '
              'Trains a tiny CNN on-device — no network, no API key. '
              'Images become small grayscale squares (colour and aspect '
              'ratio are not kept), so it suits simple, distinct classes — '
              'it is not a big vision model.',
        ),
        const SizedBox(height: 12),
        _modeToggle(),
        const SizedBox(height: 12),
        if (!available) ...[
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.memory),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Image train ရန် Rust engine build လိုပါတယ်။ '
                      'ဒီ install မှာ Rust engine မပါသေးလို့ image model '
                      'train မရသေးပါ — CSV train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
                      'Image training needs the Rust engine build, '
                      'which is not in this install yet. '
                      'CSV training still works.',
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        for (var i = 0; i < _imageClasses.length; i++) ...[
          _imageClassCard(context, i, _imageClasses[i]),
          const SizedBox(height: 12),
        ],
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            OutlinedButton.icon(
              onPressed: (_imageTraining || _imageClasses.length >= 20)
                  ? null
                  : _addImageClass,
              icon: const Icon(Icons.add),
              label: const Text('Add class'),
            ),
            Text(
              '$totalImages image(s) total · on-device limit '
              '500 images / 16 MB',
            ),
          ],
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            const Text('Epochs'),
            Expanded(
              child: Slider(
                value: _imageEpochs,
                min: 5,
                max: 100,
                divisions: 19,
                label: '${_imageEpochs.round()}',
                onChanged: _imageTraining
                    ? null
                    : (v) => setState(() => _imageEpochs = v),
              ),
            ),
            SizedBox(width: 72, child: Text('${_imageEpochs.round()} epochs')),
          ],
        ),
        const Text('More epochs = learns the classes better, takes longer.'),
        const SizedBox(height: 12),
        SegmentedButton<int>(
          segments: const [
            ButtonSegment(value: 16, label: Text('16×16')),
            ButtonSegment(value: 24, label: Text('24×24')),
            ButtonSegment(value: 32, label: Text('32×32')),
          ],
          selected: {_imageSize},
          onSelectionChanged: _imageTraining
              ? null
              : (s) => setState(() => _imageSize = s.first),
        ),
        const SizedBox(height: 8),
        const Text(
          'Grayscale input size. Bigger = more detail, slower training.',
        ),
        const SizedBox(height: 12),
        _numberField(_imageModelNameController, 'Model name'),
        const SizedBox(height: 16),
        Row(
          children: [
            FilledButton.icon(
              onPressed: (!available || _imageTraining) ? null : _trainImage,
              icon: const Icon(Icons.play_arrow),
              label: Text(_imageTraining ? 'Training…' : 'Train image model'),
            ),
          ],
        ),
        if (_imageTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ train နေပါတယ်၊ စောင့်ပါ… '
            'Training on this device — please wait. '
            'Loss and accuracy show when training finishes.',
          ),
        ],
        if (_imageTrainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _imageTrainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (result != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Trained: ${_imageModelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'loss ${result.lossFirst.toStringAsFixed(4)} → '
                    '${result.lossLast.toStringAsFixed(4)} · '
                    'train accuracy '
                    '${(result.accuracyLast * 100).toStringAsFixed(1)}% · '
                    '${result.validationAccuracy != null ? 'validation accuracy ${(result.validationAccuracy! * 100).toStringAsFixed(1)}%' : 'no validation split (5+ images/class needed)'} · '
                    '${result.epochs} epochs · ${result.images} image(s) · '
                    'input ${result.inputSize}×${result.inputSize} grayscale · '
                    'GGUF ${((result.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  Text(
                    'classes: ${[for (var i = 0; i < result.classes.length; i++) '${result.classes[i]} (${result.classCounts[i]})'].join(', ')}',
                  ),
                  if (result.history.length >= 2) ...[
                    const SizedBox(height: 8),
                    SizedBox(
                      height: 64,
                      width: double.infinity,
                      child: CustomPaint(
                        painter: _LossPainter([
                          for (final h in result.history) h.loss,
                        ], Theme.of(context).colorScheme.primary),
                      ),
                    ),
                    const Text('loss by epoch'),
                  ],
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      if (widget.onUseImageInBot != null)
                        FilledButton.icon(
                          onPressed: _useTrainedImageInBot,
                          icon: const Icon(Icons.image),
                          label: const Text('Use in Bot'),
                        ),
                      OutlinedButton.icon(
                        onPressed: _saveImageGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveImageToLibrary,
                        icon: const Icon(Icons.library_add),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _imageClassCard(
    BuildContext context,
    int index,
    _ImageClassState cls,
  ) {
    final count = cls.images.length;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: cls.nameController,
                    enabled: !_imageTraining,
                    decoration: InputDecoration(
                      labelText: 'Class ${index + 1} name',
                      hintText: 'e.g. cat',
                      border: const OutlineInputBorder(),
                    ),
                    onChanged: (_) => setState(() {}),
                  ),
                ),
                if (_imageClasses.length > 2)
                  IconButton(
                    tooltip: 'Remove class',
                    icon: const Icon(Icons.delete_outline),
                    onPressed: _imageTraining
                        ? null
                        : () => _removeImageClass(cls),
                  ),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                OutlinedButton.icon(
                  onPressed: _imageTraining
                      ? null
                      : () => _pickImagesForClass(cls),
                  icon: const Icon(Icons.add_photo_alternate),
                  label: const Text('Add images'),
                ),
                Text(
                  count == 0
                      ? 'no images yet'
                      : '$count image(s) · '
                            '${(cls.totalBytes / 1024).toStringAsFixed(0)} KB',
                ),
              ],
            ),
            if (count > 0) ...[
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  for (final file in cls.images)
                    SizedBox(
                      width: 156,
                      child: Chip(
                        avatar: ClipOval(
                          child: Image.memory(
                            file.bytes,
                            width: 24,
                            height: 24,
                            fit: BoxFit.cover,
                            // PGM/PPM cannot render in Flutter; the
                            // Rust engine still trains on them.
                            errorBuilder: (context, error, stack) =>
                                const Icon(Icons.image, size: 18),
                          ),
                        ),
                        label: Text(
                          file.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                        onDeleted: _imageTraining
                            ? null
                            : () => setState(() {
                                cls.images.remove(file);
                                _imageTrainResult = null;
                              }),
                      ),
                    ),
                ],
              ),
            ],
            if (count < 5) ...[
              const SizedBox(height: 8),
              Text(
                'Tip: 5+ images per class enables validation '
                'accuracy; 10+ is better. PNG/JPEG/PGM/PPM.',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ],
        ),
      ),
    );
  }

  // ---------------------------------------------------------- Audio mode

  Future<void> _pickAudioForClass(_AudioClassState cls) async {
    final List<PickedBytesFile>? picked;
    try {
      picked = await widget.pickAudioFiles();
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not pick .wav files: $e')),
        );
      }
      return;
    }
    if (picked == null || picked.isEmpty || !mounted) return; // cancelled
    setState(() {
      cls.files.addAll(picked!);
      _audioTrainResult = null;
      _audioTrainError = null;
    });
  }

  void _addAudioClass() {
    setState(() {
      _audioClasses.add(_AudioClassState('Class ${_audioClasses.length + 1}'));
      _audioTrainResult = null;
    });
  }

  void _removeAudioClass(_AudioClassState cls) {
    setState(() {
      _audioClasses.remove(cls);
      _audioTrainResult = null;
    });
    cls.nameController.dispose();
  }

  Future<void> _trainAudio() async {
    // Validate here for instant MY+EN messages; the native side
    // enforces its own caps again (it is the authority).
    final names = [for (final c in _audioClasses) c.nameController.text.trim()];
    String? error;
    if (names.any((n) => n.isEmpty)) {
      error = 'အမျိုးအစားတိုင်းကို နာမည်ပေးပါ။ Name every class first.';
    } else if (names.map((n) => n.toLowerCase()).toSet().length !=
        names.length) {
      error = 'အမျိုးအစားနာမည်တွေ မထပ်ရပါ။ Class names must be different.';
    } else if (_audioClasses.any((c) => c.files.isEmpty)) {
      final empty = names[_audioClasses.indexWhere((c) => c.files.isEmpty)];
      error =
          '"$empty" အတွက် .wav ဖိုင် ထည့်ပါ။ Add .wav/.flac files for '
          '"$empty" (at least 1 per class; 10 or more is better).';
    }
    final totalFiles = _audioClasses.fold(0, (sum, c) => sum + c.files.length);
    final totalBytes = _audioClasses.fold(0, (sum, c) => sum + c.totalBytes);
    if (error == null && totalFiles > 200) {
      error =
          '.wav ဖိုင် $totalFiles ခုက on-device limit 200 ထက် များနေပါတယ်။ '
          '$totalFiles .wav files is over the 200-file on-device '
          'limit — use fewer files, or train with the CLI.';
    }
    if (error == null && totalBytes > 32 * 1024 * 1024) {
      error =
          '.wav ဖိုင်တွေ စုစုပေါင်းက on-device limit 32 MB ထက် ကြီးနေပါတယ်။ '
          '.wav files total over the 32 MB on-device limit — use '
          'fewer or shorter clips, or train with the CLI.';
    }
    if (error != null) {
      setState(() => _audioTrainError = error);
      return;
    }
    setState(() {
      _audioTraining = true;
      _audioTrainResult = null;
      _audioTrainError = null;
    });
    RustAudioTrainResult result;
    try {
      // Background isolate (default runner): the synchronous
      // native training never blocks the UI.
      result = await _audioTrainRunner(
        encodeAudioTrainRequest(
          classes: [
            for (var i = 0; i < _audioClasses.length; i++)
              AudioClassData(
                name: names[i],
                files: [for (final f in _audioClasses[i].files) f.bytes],
              ),
          ],
          epochs: _audioEpochs.round(),
          hidden: const [32],
        ),
      );
    } catch (e) {
      result = RustAudioTrainResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _audioTraining = false;
      if (result.ok) {
        _audioTrainResult = result;
      } else {
        _audioTrainError =
            'Train မရပါ။ Could not train: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveAudioGguf() async {
    final bytes = _audioTrainResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName(_audioModelNameController)}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _audioModelNameController.text,
      kind: SavedModelKind.audio,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveAudioToLibrary() async {
    final bytes = _audioTrainResult?.ggufBytes;
    if (bytes == null) return;
    final added = await _addToLibrary(
      name: _audioModelNameController.text,
      kind: SavedModelKind.audio,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_audioModelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  void _useTrainedAudioInBot() {
    final bytes = _audioTrainResult?.ggufBytes;
    final onUse = widget.onUseAudioInBot;
    if (bytes == null || onUse == null) return;
    var name = _audioModelNameController.text.trim();
    if (name.isEmpty) name = 'Audio model';
    if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
    onUse(bytes, name);
  }

  Widget _buildAudioTrain(BuildContext context) {
    final available = _audioTrainAvailable;
    final result = _audioTrainResult;
    final totalFiles = _audioClasses.fold(0, (sum, c) => sum + c.files.length);
    return ListView(
      padding: _pagePadding(context),
      children: [
        const _SectionHeader(
          icon: Icons.graphic_eq,
          title: 'Train an audio model',
          subtitle:
              'အမျိုးအစားတစ်ခုချင်းစီအတွက် .wav အသံဖိုင်တွေ ရွေးပြီး '
              'ဒီ device ပေါ်မှာပဲ train ပါ။ '
              'Trains a small audio classifier on-device — no network, '
              'no API key. Short, distinct .wav clips per class work '
              'best; it is not a big speech model.',
        ),
        const SizedBox(height: 12),
        _modeToggle(),
        const SizedBox(height: 12),
        if (!available) ...[
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.memory),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Audio train ရန် Rust engine build လိုပါတယ်။ '
                      'ဒီ install မှာ Rust engine မပါသေးလို့ audio model '
                      'train မရသေးပါ — CSV train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
                      'Audio training needs the Rust engine build, '
                      'which is not in this install yet. '
                      'CSV training still works.',
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        for (var i = 0; i < _audioClasses.length; i++) ...[
          _audioClassCard(context, i, _audioClasses[i]),
          const SizedBox(height: 12),
        ],
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            OutlinedButton.icon(
              onPressed: (_audioTraining || _audioClasses.length >= 20)
                  ? null
                  : _addAudioClass,
              icon: const Icon(Icons.add),
              label: const Text('Add class'),
            ),
            Text(
              '$totalFiles .wav file(s) total · on-device limit '
              '200 files / 32 MB',
            ),
          ],
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            const Text('Epochs'),
            Expanded(
              child: Slider(
                value: _audioEpochs,
                min: 10,
                max: 200,
                divisions: 19,
                label: '${_audioEpochs.round()}',
                onChanged: _audioTraining
                    ? null
                    : (v) => setState(() => _audioEpochs = v),
              ),
            ),
            SizedBox(width: 72, child: Text('${_audioEpochs.round()} epochs')),
          ],
        ),
        const Text('More epochs = learns the classes better, takes longer.'),
        const SizedBox(height: 12),
        _numberField(_audioModelNameController, 'Model name'),
        const SizedBox(height: 16),
        Row(
          children: [
            FilledButton.icon(
              onPressed: (!available || _audioTraining) ? null : _trainAudio,
              icon: const Icon(Icons.play_arrow),
              label: Text(_audioTraining ? 'Training…' : 'Train audio model'),
            ),
          ],
        ),
        if (_audioTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ train နေပါတယ်၊ စောင့်ပါ… '
            'Training on this device — please wait. '
            'Loss and accuracy show when training finishes.',
          ),
        ],
        if (_audioTrainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _audioTrainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (result != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Trained: ${_audioModelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'loss ${result.loss.toStringAsFixed(4)} · '
                    'train accuracy '
                    '${(result.accuracy * 100).toStringAsFixed(1)}% · '
                    'GGUF ${((result.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  Text('classes: ${result.classes.join(', ')}'),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      if (widget.onUseAudioInBot != null)
                        FilledButton.icon(
                          onPressed: _useTrainedAudioInBot,
                          icon: const Icon(Icons.graphic_eq),
                          label: const Text('Use in Bot'),
                        ),
                      OutlinedButton.icon(
                        onPressed: _saveAudioGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveAudioToLibrary,
                        icon: const Icon(Icons.library_add),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _audioClassCard(
    BuildContext context,
    int index,
    _AudioClassState cls,
  ) {
    final count = cls.files.length;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: cls.nameController,
                    enabled: !_audioTraining,
                    decoration: InputDecoration(
                      labelText: 'Class ${index + 1} name',
                      hintText: 'e.g. cat',
                      border: const OutlineInputBorder(),
                    ),
                    onChanged: (_) => setState(() {}),
                  ),
                ),
                if (_audioClasses.length > 2)
                  IconButton(
                    tooltip: 'Remove class',
                    icon: const Icon(Icons.delete_outline),
                    onPressed: _audioTraining
                        ? null
                        : () => _removeAudioClass(cls),
                  ),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                OutlinedButton.icon(
                  onPressed: _audioTraining
                      ? null
                      : () => _pickAudioForClass(cls),
                  icon: const Icon(Icons.audio_file),
                  label: const Text('Add .wav/.flac files'),
                ),
                Text(
                  count == 0
                      ? 'no .wav files yet'
                      : '$count .wav file(s) · '
                            '${(cls.totalBytes / 1024).toStringAsFixed(0)} KB',
                ),
              ],
            ),
            if (count > 0) ...[
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  for (final file in cls.files)
                    SizedBox(
                      width: 156,
                      child: Chip(
                        avatar: const Icon(Icons.graphic_eq, size: 18),
                        label: Text(
                          file.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                        onDeleted: _audioTraining
                            ? null
                            : () => setState(() {
                                cls.files.remove(file);
                                _audioTrainResult = null;
                              }),
                      ),
                    ),
                ],
              ),
            ],
            if (count < 5) ...[
              const SizedBox(height: 8),
              Text(
                'Tip: 10+ short .wav clips per class is better. '
                '.wav/.flac only.',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ],
        ),
      ),
    );
  }

  // ------------------------------------------------------- Forecast mode

  /// Sample series the button loads: 48 daily values with a
  /// weekly pattern, enough for the default window/horizon.
  static const String _sampleSeries =
      '12, 15, 14, 18, 22, 30, 26, 13, 16, 15, 19, 23, 31, 27, '
      '14, 17, 16, 20, 24, 32, 28, 15, 18, 17, 21, 25, 33, 29, '
      '16, 19, 18, 22, 26, 34, 30, 17, 20, 19, 23, 27, 35, 31, '
      '18, 21, 20, 24, 28, 36';

  void _loadSampleSeries() {
    setState(() {
      _forecastSeriesController.text = _sampleSeries;
      // The sample is a single series; clear the column fields
      // so it stays a valid univariate paste.
      _forecastTargetController.clear();
      _forecastExtraColumnsController.clear();
      _forecastTrainResult = null;
      _forecastTrainError = null;
    });
  }

  /// Forecast columns from the target/extra fields, or the
  /// error to show. Empty list = univariate (legacy) training.
  (List<String>, String?) _forecastColumns() {
    try {
      return (
        buildForecastColumns(
          target: _forecastTargetController.text,
          extraColumns: _forecastExtraColumnsController.text,
        ),
        null,
      );
    } on FormatException catch (e) {
      return (
        const [],
        'Column နာမည်တွေ စစ်ပါ။ Check the column names: ${e.message}',
      );
    }
  }

  /// Numbers from the pasted series: comma/space/newline
  /// separated. Null (with the bad token) when a token is not a
  /// finite number.
  (List<double>?, String?) _parseSeries() {
    final tokens = _forecastSeriesController.text
        .split(RegExp(r'[,\s;]+'))
        .where((t) => t.isNotEmpty);
    final values = <double>[];
    for (final token in tokens) {
      final value = double.tryParse(token);
      if (value == null || !value.isFinite) return (null, token);
      values.add(value);
    }
    return (values, null);
  }

  Future<void> _trainForecast() async {
    final window = int.tryParse(_forecastWindowController.text.trim());
    final horizon = int.tryParse(_forecastHorizonController.text.trim());
    final epochs = int.tryParse(_forecastEpochsController.text.trim());
    final (columns, columnsError) = _forecastColumns();
    final multivariate = columns.length > 1;
    List<double> series = const [];
    List<List<double>> rows = const [];
    String? error = columnsError;
    if (error == null && multivariate) {
      try {
        rows = parseForecastRows(
          _forecastSeriesController.text,
          columnCount: columns.length,
          columns: columns,
        );
      } on FormatException catch (e) {
        error = 'Row တွေ စစ်ပါ။ Check the rows: ${e.message}';
      }
      if (error == null && rows.isEmpty) {
        error =
            'Row တွေ အရင် ထည့်ပါ။ '
            'Paste one row per line first '
            '(${columns.join(', ')} values per row).';
      }
    } else if (error == null) {
      final (parsed, badToken) = _parseSeries();
      if (badToken != null) {
        error =
            '"$badToken" က ကိန်းဂဏန်း မဟုတ်ပါ။ '
            '"$badToken" is not a number — paste numbers separated '
            'by commas, spaces or new lines.';
      } else if (parsed == null || parsed.isEmpty) {
        error =
            'ကိန်းဂဏန်းတွေ အရင် ထည့်ပါ။ '
            'Paste a series of numbers first, or load the sample.';
      } else {
        series = parsed;
      }
    }
    final points = multivariate ? rows.length : series.length;
    if (error == null && (window == null || window < 1)) {
      error = 'Window က 1 နှင့်အထက် ဖြစ်ရပါမယ်။ Window must be 1 or more.';
    } else if (error == null && (horizon == null || horizon < 1)) {
      error = 'Horizon က 1 နှင့်အထက် ဖြစ်ရပါမယ်။ Horizon must be 1 or more.';
    } else if (error == null && (epochs == null || epochs < 1)) {
      error = 'Epochs က 1 နှင့်အထက် ဖြစ်ရပါမယ်။ Epochs must be 1 or more.';
    } else if (error == null && points <= window! + horizon!) {
      error =
          '${multivariate ? 'Row' : 'ကိန်းဂဏန်း'} $points ခုက window '
          '$window + horizon $horizon အတွက် မလုံလောက်ပါ။ '
          '$points ${multivariate ? 'rows' : 'values'} is not enough '
          'for window $window + horizon $horizon — paste more '
          '${multivariate ? 'rows' : 'values'} or use a smaller '
          'window/horizon.';
    }
    if (error != null) {
      setState(() => _forecastTrainError = error);
      return;
    }
    setState(() {
      _forecastTraining = true;
      _forecastTrainResult = null;
      _forecastTrainError = null;
    });
    RustForecastTrainResult result;
    try {
      // Background isolate (default runner): the synchronous
      // native training never blocks the UI.
      result = await _forecastTrainRunner(
        encodeForecastTrainRequest(
          series: series,
          rows: rows,
          columns: columns,
          target: columns.isEmpty ? null : columns.first,
          window: window!,
          horizon: horizon!,
          epochs: epochs!,
          model: _forecastModelKind,
        ),
      );
      // An older engine build may ignore columns/target and
      // train a univariate model; its reply echoes no columns.
      // Never present that as the requested column model.
      if (result.ok &&
          columns.isNotEmpty &&
          (result.columns.join(',') != columns.join(',') ||
              result.target != columns.first)) {
        result = RustForecastTrainResult.failure(
          'this Rust engine build does not support forecast '
          'columns yet (it did not echo columns '
          '${columns.join(', ')}); update the app/engine, or '
          'clear the target/extra column fields to train a '
          'single series',
        );
      }
    } catch (e) {
      result = RustForecastTrainResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _forecastTraining = false;
      if (result.ok) {
        _forecastTrainResult = result;
      } else {
        _forecastTrainError =
            'Train မရပါ။ Could not train: ${result.error ?? 'unknown error'}';
      }
    });
  }

  Future<void> _saveForecastGguf() async {
    final bytes = _forecastTrainResult?.ggufBytes;
    if (bytes == null) return;
    final fileName = '${_suggestedBaseName(_forecastModelNameController)}.gguf';
    final String? savedPath;
    try {
      savedPath = await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    final added = await _addToLibrary(
      name: _forecastModelNameController.text,
      kind: SavedModelKind.forecast,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Saved model GGUF to $savedPath${_librarySuffix(added)}'),
      ),
    );
  }

  Future<void> _saveForecastToLibrary() async {
    final bytes = _forecastTrainResult?.ggufBytes;
    if (bytes == null) return;
    final added = await _addToLibrary(
      name: _forecastModelNameController.text,
      kind: SavedModelKind.forecast,
      format: 'gguf',
      bytes: bytes,
    );
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          added
              ? 'Library ထဲ သိမ်းပြီးပါပြီ။ Saved "${_forecastModelNameController.text}" to the library.'
              : 'Library ထဲ မသိမ်းရပါ။ Could not save to the library.',
        ),
      ),
    );
  }

  void _useTrainedForecastInBot() {
    final bytes = _forecastTrainResult?.ggufBytes;
    final onUse = widget.onUseForecastInBot;
    if (bytes == null || onUse == null) return;
    var name = _forecastModelNameController.text.trim();
    if (name.isEmpty) name = 'Forecast model';
    if (!name.toLowerCase().endsWith('.gguf')) name = '$name.gguf';
    onUse(bytes, name);
  }

  Widget _buildForecastTrain(BuildContext context) {
    final available = _forecastTrainAvailable;
    final result = _forecastTrainResult;
    final (columns, _) = _forecastColumns();
    final multivariate = columns.length > 1;
    final (series, _) = _parseSeries();
    var count = series?.length ?? 0;
    if (multivariate) {
      try {
        count = parseForecastRows(
          _forecastSeriesController.text,
          columnCount: columns.length,
          columns: columns,
        ).length;
      } on FormatException {
        count = 0;
      }
    }
    return ListView(
      padding: _pagePadding(context),
      children: [
        const _SectionHeader(
          icon: Icons.show_chart,
          title: 'Train a forecast model',
          subtitle:
              'ကိန်းဂဏန်း အစဉ်လိုက် ထည့်ပြီး နောက်တန်ဖိုးတွေကို '
              'ဒီ device ပေါ်မှာပဲ ခန့်မှန်းပါ။ '
              'Paste a series of numbers (e.g. daily sales) and train '
              'on-device to forecast the next values — no network, '
              'no API key.',
        ),
        const SizedBox(height: 12),
        _modeToggle(),
        const SizedBox(height: 12),
        if (!available) ...[
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.memory),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Forecast train ရန် Rust engine build လိုပါတယ်။ '
                      'ဒီ install မှာ Rust engine မပါသေးလို့ forecast '
                      'model train မရသေးပါ — CSV train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
                      'Forecast training needs the Rust engine build, '
                      'which is not in this install yet. '
                      'CSV training still works.',
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            FilledButton.tonalIcon(
              onPressed: _forecastTraining ? null : _loadSampleSeries,
              icon: const Icon(Icons.dataset),
              label: const Text('Load sample series'),
            ),
            if (count > 0)
              Text(multivariate ? '$count row(s)' : '$count value(s)'),
          ],
        ),
        const SizedBox(height: 12),
        TextField(
          controller: _forecastSeriesController,
          maxLines: 6,
          enabled: !_forecastTraining,
          keyboardType: multivariate
              ? TextInputType.multiline
              : TextInputType.number,
          decoration: InputDecoration(
            labelText: multivariate
                ? 'Rows (one row per line: ${columns.join(', ')})'
                : 'Series (numbers, comma/space/newline separated)',
            hintText: multivariate
                ? '12, 30, 2\n15, 31, 0\n14, 29, 5'
                : '12, 15, 14, 18, 22, …',
            border: const OutlineInputBorder(),
          ),
          onChanged: (_) => setState(() {}),
        ),
        const SizedBox(height: 12),
        Wrap(
          spacing: 12,
          runSpacing: 12,
          children: [
            SizedBox(
              width: 180,
              child: TextField(
                controller: _forecastTargetController,
                enabled: !_forecastTraining,
                decoration: const InputDecoration(
                  labelText: 'Target column (optional)',
                  hintText: 'sales',
                  border: OutlineInputBorder(),
                ),
                onChanged: (_) => setState(() {}),
              ),
            ),
            SizedBox(
              width: 260,
              child: TextField(
                controller: _forecastExtraColumnsController,
                enabled: !_forecastTraining,
                decoration: const InputDecoration(
                  labelText: 'Extra columns (comma names, optional)',
                  hintText: 'temp, rain',
                  border: OutlineInputBorder(),
                ),
                onChanged: (_) => setState(() {}),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        const Text(
          'Extra column တွေ ထည့်ရင် row တစ်ကြောင်းစီမှာ '
          'target, extra… အစဉ်အတိုင်း တန်ဖိုးတွေ ထည့်ပါ။ '
          'Optional: with extra columns, paste one row per line '
          'with values in target, extra… order (a header line '
          'naming the columns also works). Leave both empty for '
          'a single series.',
        ),
        const SizedBox(height: 12),
        Wrap(
          spacing: 12,
          runSpacing: 12,
          children: [
            _numberField(_forecastWindowController, 'Window (past values)'),
            _numberField(_forecastHorizonController, 'Horizon (forecast)'),
            _numberField(_forecastEpochsController, 'Epochs'),
            _numberField(_forecastModelNameController, 'Model name'),
          ],
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          children: [
            ChoiceChip(
              label: const Text('MLP'),
              selected: _forecastModelKind == 'mlp',
              onSelected: _forecastTraining
                  ? null
                  : (_) => setState(() => _forecastModelKind = 'mlp'),
            ),
            ChoiceChip(
              label: const Text('GRU'),
              selected: _forecastModelKind == 'gru',
              onSelected: _forecastTraining
                  ? null
                  : (_) => setState(() => _forecastModelKind = 'gru'),
            ),
          ],
        ),
        const SizedBox(height: 8),
        const Text(
          'Window = past values the model looks at; horizon = how '
          'many next values to forecast. GRU reads the window one '
          'value at a time (slower, can fit trends better).',
        ),
        const SizedBox(height: 16),
        Row(
          children: [
            FilledButton.icon(
              onPressed: (!available || _forecastTraining)
                  ? null
                  : _trainForecast,
              icon: const Icon(Icons.play_arrow),
              label: Text(
                _forecastTraining ? 'Training…' : 'Train forecast model',
              ),
            ),
          ],
        ),
        if (_forecastTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ train နေပါတယ်၊ စောင့်ပါ… '
            'Training on this device — please wait.',
          ),
        ],
        if (_forecastTrainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _forecastTrainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (result != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Trained: ${_forecastModelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'validation MAE ${result.valMae.toStringAsFixed(4)} · '
                    'naive MAE ${result.naiveValMae.toStringAsFixed(4)} · '
                    'GGUF ${((result.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  if (result.columns.isNotEmpty)
                    Text(
                      'columns: ${result.columns.join(', ')} · '
                      'target: ${result.target ?? result.columns.first}',
                    ),
                  const SizedBox(height: 8),
                  Text(
                    'Forecast: '
                    '${result.forecast.map((v) => v.toStringAsFixed(2)).join(', ')}',
                    style: Theme.of(context).textTheme.titleSmall,
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      if (widget.onUseForecastInBot != null)
                        FilledButton.icon(
                          onPressed: _useTrainedForecastInBot,
                          icon: const Icon(Icons.chat_bubble),
                          label: const Text('Use in Bot'),
                        ),
                      OutlinedButton.icon(
                        onPressed: _saveForecastGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveForecastToLibrary,
                        icon: const Icon(Icons.library_add),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _modeToggle() {
    final busy =
        _training ||
        _tuneTraining ||
        _textTraining ||
        _imageTraining ||
        _audioTraining ||
        _forecastTraining;
    // One horizontally scrolling chip row, not a
    // SegmentedButton: five modes do not fit one segmented row
    // at phone width, and wrapping to two rows would push the
    // form below it down the page.
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: [
          for (final (mode, icon, label) in const [
            (_TrainMode.csv, Icons.table_chart, 'CSV'),
            (_TrainMode.textQa, Icons.forum, 'Text Q&A'),
            (_TrainMode.image, Icons.image, 'Image'),
            (_TrainMode.audio, Icons.graphic_eq, 'Audio'),
            (_TrainMode.forecast, Icons.show_chart, 'Forecast'),
          ]) ...[
            ChoiceChip(
              avatar: Icon(icon, size: 18),
              label: Text(label),
              showCheckmark: false,
              selected: _mode == mode,
              onSelected: busy ? null : (_) => setState(() => _mode = mode),
            ),
            const SizedBox(width: 8),
          ],
        ],
      ),
    );
  }

  Widget _buildTextTrain(BuildContext context) {
    final available = _textTrainAvailable;
    final result = _textTrainResult;
    final data = _qaController.text;
    final lineCount = data.trim().isEmpty ? 0 : data.trim().split('\n').length;
    return ListView(
      padding: _pagePadding(context),
      children: [
        const _SectionHeader(
          icon: Icons.forum,
          title: 'Train a text Q&A model',
          subtitle:
              'မေးခွန်း/အဖြေ ထည့်ပြီး tiny text model ကို ဒီ device ပေါ်မှာပဲ train ပါ။ '
              'Trains a tiny text model on-device — no network, no API key. '
              'Small data, small model: it learns your Q&A, it is not a big LLM.',
        ),
        const SizedBox(height: 12),
        _modeToggle(),
        const SizedBox(height: 12),
        if (!available) ...[
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.memory),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Text Q&A train ရန် Rust engine build လိုပါတယ်။ '
                      'ဒီ install မှာ Rust engine မပါသေးလို့ text model '
                      'train မရသေးပါ — CSV train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
                      'Text Q&A training needs the Rust engine build, '
                      'which is not in this install yet. '
                      'CSV training still works.',
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            FilledButton.tonalIcon(
              onPressed: _textTraining ? null : _loadSampleQa,
              icon: const Icon(Icons.dataset),
              label: const Text('Load sample Q&A'),
            ),
            OutlinedButton.icon(
              onPressed: _textTraining ? null : _pickQaFile,
              icon: const Icon(Icons.folder_open),
              label: const Text('Pick .jsonl/.txt file'),
            ),
            if (_pickedQaName != null)
              Chip(
                avatar: const Icon(Icons.description, size: 18),
                label: Text(_pickedQaName!),
              ),
            if (lineCount > 0) Text('$lineCount line(s)'),
          ],
        ),
        const SizedBox(height: 12),
        SegmentedButton<String>(
          segments: const [
            ButtonSegment(value: 'qa', label: Text('Q&A JSONL')),
            ButtonSegment(value: 'text', label: Text('Plain text')),
          ],
          selected: {_qaFormat},
          onSelectionChanged: _textTraining
              ? null
              : (s) => setState(() => _qaFormat = s.first),
        ),
        const SizedBox(height: 8),
        SegmentedButton<String>(
          segments: const [
            ButtonSegment(value: 'mmte', label: Text('MMTE GPT')),
            ButtonSegment(value: 'llama', label: Text('Llama GGUF')),
          ],
          selected: {_qaArch},
          onSelectionChanged: _textTraining
              ? null
              : (s) => setState(() => _qaArch = s.first),
        ),
        const SizedBox(height: 4),
        Text(
          _qaArch == 'llama'
              ? 'Llama architecture GGUF — the llama.cpp format '
                    '(verified in CI in real llama.cpp; tiny model). '
                    'Chat/save work the same in this app.'
              : 'MMTE GPT — this engine\'s own tiny GPT architecture '
                    '(default).',
          style: Theme.of(context).textTheme.bodySmall,
        ),
        const SizedBox(height: 8),
        TextField(
          controller: _qaController,
          maxLines: 10,
          enabled: !_textTraining,
          decoration: InputDecoration(
            labelText: _qaFormat == 'qa'
                ? 'Q&A data (one {"question","answer"} JSON per line)'
                : 'Plain text data',
            hintText: _qaFormat == 'qa'
                ? '{"question": "Hello", "answer": "Hello! How are you?"}'
                : 'Paste the text to learn…',
            border: const OutlineInputBorder(),
          ),
          onChanged: (_) => setState(() {}),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            const Text('Epochs'),
            Expanded(
              child: Slider(
                value: _qaEpochs,
                min: 10,
                max: 200,
                divisions: 19,
                label: '${_qaEpochs.round()}',
                onChanged: _textTraining
                    ? null
                    : (v) => setState(() => _qaEpochs = v),
              ),
            ),
            SizedBox(width: 72, child: Text('${_qaEpochs.round()} epochs')),
          ],
        ),
        const Text(
          'More epochs = learns the answers better, takes longer. '
          'Data limit 256 KB on-device.',
        ),
        const SizedBox(height: 12),
        _numberField(_qaModelNameController, 'Model name'),
        const SizedBox(height: 16),
        Row(
          children: [
            FilledButton.icon(
              onPressed: (!available || _textTraining) ? null : _trainText,
              icon: const Icon(Icons.play_arrow),
              label: Text(_textTraining ? 'Training…' : 'Train text model'),
            ),
          ],
        ),
        if (_textTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ train နေပါတယ်၊ စောင့်ပါ… '
            'Training on this device — please wait. '
            'Loss shows when training finishes.',
          ),
        ],
        if (_textTrainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _textTrainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (result != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Trained: ${_qaModelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'arch ${result.arch} · '
                    'loss ${result.lossFirst.toStringAsFixed(4)} → '
                    '${result.lossLast.toStringAsFixed(4)} · '
                    '${result.epochs} epochs · '
                    '${result.pairs} Q&A pair(s) '
                    '(${result.documents} document(s)) · '
                    'GGUF ${((result.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      if (widget.onUseTextInBot != null)
                        FilledButton.icon(
                          onPressed: _useTrainedTextInBot,
                          icon: const Icon(Icons.chat_bubble),
                          label: const Text('Use in Bot'),
                        ),
                      OutlinedButton.icon(
                        onPressed: _saveTrainedGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveTextToLibrary,
                        icon: const Icon(Icons.folder_open),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    if (_mode == _TrainMode.textQa) return _buildTextTrain(context);
    if (_mode == _TrainMode.image) return _buildImageTrain(context);
    if (_mode == _TrainMode.audio) return _buildAudioTrain(context);
    if (_mode == _TrainMode.forecast) return _buildForecastTrain(context);
    final last = _history.isEmpty ? null : _history.last;
    return ListView(
      padding: _pagePadding(context),
      children: [
        const _SectionHeader(
          icon: Icons.table_chart,
          title: 'Train a model',
          subtitle:
              'CSV data ထည့်ပြီး model ကို ဒီ device ပေါ်မှာပဲ train ပါ။ '
              'Trains on-device — no network, no API key.',
        ),
        const SizedBox(height: 12),
        _modeToggle(),
        const SizedBox(height: 16),
        const _SubHeader(icon: Icons.table_chart, title: 'CSV data'),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            FilledButton.tonalIcon(
              style: _minTouchStyle,
              onPressed: _loadSample,
              icon: const Icon(Icons.dataset),
              label: const Text('Load sample CSV'),
            ),
            OutlinedButton.icon(
              style: _minTouchStyle,
              onPressed: _pickCsv,
              icon: const Icon(Icons.folder_open),
              label: const Text('Pick CSV file'),
            ),
            if (_pickedCsvName != null)
              Chip(
                avatar: const Icon(Icons.description, size: 18),
                label: Text(_pickedCsvName!),
              ),
            if (_table != null)
              Text(
                '${_table!.rows.length} rows × ${_table!.header.length} columns',
              ),
          ],
        ),
        const SizedBox(height: 8),
        TextField(
          controller: _csvController,
          maxLines: 8,
          decoration: const InputDecoration(
            labelText: 'CSV data (header row + rows)',
            hintText: 'x1,x2,label\n-2,-2,alpha\n2,-1,beta',
            border: OutlineInputBorder(),
          ),
          onChanged: (_) => _parse(),
        ),
        if (_parseError != null && _csvController.text.isNotEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _parseError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        const SizedBox(height: 12),
        Wrap(
          spacing: 12,
          runSpacing: 12,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            if (_table != null)
              DropdownButton<String>(
                value: _labelColumn,
                hint: const Text('Label column'),
                items: _table!.header
                    .map((h) => DropdownMenuItem(value: h, child: Text(h)))
                    .toList(),
                onChanged: (v) => setState(() => _labelColumn = v),
              ),
            SegmentedButton<bool>(
              segments: const [
                ButtonSegment(value: true, label: Text('Classification')),
                ButtonSegment(value: false, label: Text('Regression')),
              ],
              selected: {_classification},
              onSelectionChanged: (s) =>
                  setState(() => _classification = s.first),
            ),
          ],
        ),
        const SizedBox(height: 12),
        if (_classification)
          TextField(
            controller: _classesController,
            decoration: const InputDecoration(
              labelText: 'Custom class names (optional, comma-separated)',
              hintText: 'cat,dog,bird',
              border: OutlineInputBorder(),
            ),
          )
        else
          TextField(
            controller: _outputNameController,
            decoration: const InputDecoration(
              labelText: 'Output name',
              hintText: 'price',
              border: OutlineInputBorder(),
            ),
          ),
        const SizedBox(height: 12),
        Wrap(
          spacing: 12,
          runSpacing: 12,
          children: [
            _numberField(_hiddenController, 'Hidden units (e.g. 16,8)'),
            _numberField(_epochsController, 'Epochs'),
            _numberField(_lrController, 'Learning rate'),
            _numberField(_modelNameController, 'Model name'),
          ],
        ),
        const SizedBox(height: 16),
        const _SubHeader(icon: Icons.tune, title: 'Training options'),
        const SizedBox(height: 4),
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Tune (search best)'),
          subtitle: const Text(
            'lr / hidden / epochs ကို အကောင်းဆုံး ရှာပေးပါတယ် (Rust engine)။ '
            'Random search for the best lr / hidden / epochs '
            'instead of the values above.',
          ),
          value: _tuneEnabled,
          onChanged: _csvBusy
              ? null
              : (v) => setState(() {
                  _tuneEnabled = v;
                  // Tune and Ensemble both replace the main
                  // Train action; only one can be on.
                  if (v) _ensembleEnabled = false;
                  _tuneError = null;
                }),
        ),
        if (_tuneEnabled) ...[
          Wrap(
            spacing: 12,
            runSpacing: 12,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [_numberField(_tuneTrialsController, 'Trials')],
          ),
          const SizedBox(height: 8),
          if (!_tuneAvailable)
            _rustUnavailableCard(
              'Tune ရန် Rust engine build လိုပါတယ်။ '
              'ဒီ install မှာ Rust engine မပါသေးလို့ tune '
              'မရသေးပါ — ပုံမှန် Train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
              'Tune needs the Rust engine build, which is '
              'not in this install yet. '
              'Normal Train still works.',
            ),
        ],
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Cross-validation (CV)'),
          subtitle: const Text(
            'Data ကို fold ခွဲပြီး fold တိုင်းမှာ train/validate လုပ်ကာ '
            'ပျမ်းမျှ ရလဒ် ပြပါတယ် (Rust engine)။ '
            'Split the data into folds, train and validate per '
            'fold, and show the mean score.',
          ),
          value: _cvEnabled,
          onChanged: _csvBusy
              ? null
              : (v) => setState(() {
                  _cvEnabled = v;
                  _cvError = null;
                }),
        ),
        if (_cvEnabled) ...[
          Wrap(
            spacing: 12,
            runSpacing: 12,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              const Text('Folds'),
              SegmentedButton<int>(
                segments: const [
                  ButtonSegment(value: 3, label: Text('3 folds')),
                  ButtonSegment(value: 5, label: Text('5 folds')),
                  ButtonSegment(value: 10, label: Text('10 folds')),
                ],
                selected: {_cvFolds},
                onSelectionChanged: _csvBusy
                    ? null
                    : (s) => setState(() {
                        _cvFolds = s.first;
                        _cvError = null;
                      }),
              ),
              FilledButton.tonalIcon(
                onPressed: (_table == null || _csvBusy || !_cvAvailable)
                    ? null
                    : _runCv,
                icon: const Icon(Icons.fact_check),
                label: Text(_cvTraining ? 'Running CV…' : 'Run CV'),
              ),
            ],
          ),
          const SizedBox(height: 8),
          if (!_cvAvailable)
            _rustUnavailableCard(
              'Cross-validation ရန် Rust engine build လိုပါတယ်။ '
              'ဒီ install မှာ Rust engine မပါသေးလို့ CV '
              'မရသေးပါ — ပုံမှန် Train ကို ဆက်သုံးနိုင်ပါတယ်။\n'
              'Cross-validation needs the Rust engine build, '
              'which is not in this install yet. '
              'Normal Train still works.',
            ),
        ],
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Ensemble (many models)'),
          subtitle: const Text(
            'Model အများကြီး train ပြီး ပေါင်းစပ်ထားတဲ့ model '
            'တစ်ခု ထုတ်ပါတယ် (Rust engine)။ Train several '
            'member models and combine them into one model — '
            'the Train button below trains the ensemble.',
          ),
          value: _ensembleEnabled,
          onChanged: _csvBusy
              ? null
              : (v) => setState(() {
                  _ensembleEnabled = v;
                  // Tune and Ensemble both replace the main
                  // Train action; only one can be on.
                  if (v) _tuneEnabled = false;
                  _ensembleError = null;
                }),
        ),
        if (_ensembleEnabled) ...[
          Wrap(
            spacing: 12,
            runSpacing: 12,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              const Text('Members'),
              SegmentedButton<int>(
                segments: const [
                  ButtonSegment(value: 3, label: Text('3 members')),
                  ButtonSegment(value: 5, label: Text('5 members')),
                  ButtonSegment(value: 7, label: Text('7 members')),
                ],
                selected: {_ensembleMembers},
                onSelectionChanged: _csvBusy
                    ? null
                    : (s) => setState(() {
                        _ensembleMembers = s.first;
                        _ensembleError = null;
                      }),
              ),
            ],
          ),
          const SizedBox(height: 8),
          if (!_ensembleAvailable)
            _rustUnavailableCard(
              'Ensemble train ရန် Rust engine build လိုပါတယ်။ '
              'ဒီ install မှာ Rust engine မပါသေးလို့ ensemble '
              'မရသေးပါ — Ensemble ကို ပိတ်ပြီး ပုံမှန် Train ကို '
              'ဆက်သုံးနိုင်ပါတယ်။\n'
              'Ensemble training needs the Rust engine build, '
              'which is not in this install yet. Turn Ensemble '
              'off and normal Train still works.',
            ),
        ],
        const SizedBox(height: 16),
        Row(
          children: [
            FilledButton.icon(
              onPressed: _tuneEnabled
                  ? ((_table == null || _csvBusy || !_tuneAvailable)
                        ? null
                        : _trainTune)
                  : _ensembleEnabled
                  ? ((_table == null || _csvBusy || !_ensembleAvailable)
                        ? null
                        : _trainEnsemble)
                  : (_table == null || _csvBusy ? null : _train),
              icon: const Icon(Icons.play_arrow),
              label: Text(
                _tuneEnabled
                    ? (_tuneTraining ? 'Tuning…' : 'Run tune search')
                    : _ensembleEnabled
                    ? (_ensembleTraining
                          ? 'Training ensemble…'
                          : 'Train ensemble')
                    : (_training ? 'Training…' : 'Train'),
              ),
            ),
            const SizedBox(width: 8),
            if (_training)
              OutlinedButton.icon(
                onPressed: () => setState(() => _stopRequested = true),
                icon: const Icon(Icons.stop),
                label: const Text('Stop'),
              ),
          ],
        ),
        if (_trainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _trainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (_tuneTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ tune ရှာနေပါတယ်၊ စောင့်ပါ… '
            'Searching on this device — please wait.',
          ),
        ],
        if (_tuneError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _tuneError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (_tuneResult != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Tuned: ${_modelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'Best: lr ${_tuneResult!.best!.lr} · '
                    'hidden ${_tuneResult!.best!.hidden.join(',')} · '
                    'epochs ${_tuneResult!.best!.epochs} · '
                    'validation metric '
                    '${_tuneResult!.valMetric.toStringAsFixed(4)} · '
                    'GGUF ${((_tuneResult!.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Trials (${_tuneResult!.trials.length}):',
                    style: Theme.of(context).textTheme.titleSmall,
                  ),
                  for (var i = 0; i < _tuneResult!.trials.length; i++)
                    Text(
                      '#${i + 1} lr ${_tuneResult!.trials[i].lr} · '
                      'hidden ${_tuneResult!.trials[i].hidden.join(',')} · '
                      'epochs ${_tuneResult!.trials[i].epochs} · '
                      'val ${_tuneResult!.trials[i].valMetric.toStringAsFixed(4)}',
                    ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.icon(
                        onPressed: _useTunedInBot,
                        icon: const Icon(Icons.chat_bubble),
                        label: const Text('Use in Bot'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _csvBusy ? null : _runExplain,
                        icon: const Icon(Icons.bar_chart),
                        label: Text(
                          _explainBusy ? 'Explaining…' : 'Explain features',
                        ),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveTuneGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveTuneToLibrary,
                        icon: const Icon(Icons.folder_open),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
        if (_cvTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ cross-validation လုပ်နေပါတယ်၊ စောင့်ပါ… '
            'Running cross-validation on this device — please wait.',
          ),
        ],
        if (_cvError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _cvError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (_cvResult != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Cross-validation: ${_cvResult!.folds} folds',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    'Mean ${_cvResult!.metric}: '
                    '${_cvResult!.meanMetric.toStringAsFixed(4)} '
                    '± ${_cvResult!.stdMetric.toStringAsFixed(4)}',
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Fold results (${_cvResult!.foldMetrics.length}):',
                    style: Theme.of(context).textTheme.titleSmall,
                  ),
                  for (var i = 0; i < _cvResult!.foldMetrics.length; i++)
                    Text(
                      'Fold ${i + 1}: '
                      '${_cvResult!.foldMetrics[i].toStringAsFixed(4)}',
                    ),
                ],
              ),
            ),
          ),
        ],
        if (_ensembleTraining) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'ဒီ device ပေါ်မှာ ensemble train နေပါတယ်၊ စောင့်ပါ… '
            'Training the ensemble on this device — please wait.',
          ),
        ],
        if (_ensembleError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _ensembleError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (_ensembleResult != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Ensemble trained: ${_modelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    '${_ensembleResult!.members} members'
                    '${_ensembleResult!.valMetric != null ? ' · validation ${_ensembleResult!.metric} ${_ensembleResult!.valMetric!.toStringAsFixed(4)}' : ''}'
                    ' · GGUF ${((_ensembleResult!.ggufBytes?.length ?? 0) / 1024).toStringAsFixed(0)} KB',
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.icon(
                        onPressed: _useEnsembleInBot,
                        icon: const Icon(Icons.chat_bubble),
                        label: const Text('Use in Bot'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _csvBusy ? null : _runEnsembleExplain,
                        icon: const Icon(Icons.bar_chart),
                        label: Text(
                          _explainBusy ? 'Explaining…' : 'Explain features',
                        ),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveEnsembleGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveEnsembleToLibrary,
                        icon: const Icon(Icons.folder_open),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
        if (_explainEvaluateUnavailableCard() case final card?) ...[
          const SizedBox(height: 12),
          card,
        ],
        if (_explainBusy) ...[
          const SizedBox(height: 12),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'Feature importance တိုင်းနေပါတယ်၊ စောင့်ပါ… '
            'Measuring feature importance — please wait.',
          ),
        ],
        if (_explainError != null)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              _explainError!,
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ),
        if (_explainResult != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Feature importance (permutation)',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  if (_explainResult!.isEnsemble)
                    Text(
                      'Ensemble · ${_explainResult!.members} members '
                      'averaged',
                    ),
                  Text(
                    'Baseline ${_explainResult!.metric}: '
                    '${_explainResult!.baseline.toStringAsFixed(4)} · '
                    '${_explainResult!.rows} rows'
                    '${_explainResult!.repeats != null ? ' · ${_explainResult!.repeats} shuffles per feature' : ''}',
                  ),
                  const SizedBox(height: 4),
                  const Text(
                    'Bar = share of total importance. Importance '
                    'is how much the score drops when that column '
                    'is shuffled — reliance on this data, not '
                    'causation. Correlated features can hide '
                    'each other.',
                  ),
                  const SizedBox(height: 8),
                  for (final feature in _explainResult!.features)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Expanded(
                                child: Text(
                                  feature.name,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                ),
                              ),
                              const SizedBox(width: 8),
                              Flexible(
                                child: Text(
                                  '${(feature.share * 100).toStringAsFixed(1)}% · '
                                  '${feature.importance.toStringAsFixed(4)} '
                                  '± ${feature.std.toStringAsFixed(4)}',
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  textAlign: TextAlign.right,
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 4),
                          LinearProgressIndicator(
                            value: feature.share.clamp(0.0, 1.0),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
        if (_history.isNotEmpty) ...[
          const SizedBox(height: 16),
          Text(
            'Epoch ${last!.epoch}: loss ${last.loss.toStringAsFixed(6)}'
            '${last.accuracy != null ? '  accuracy ${(last.accuracy! * 100).toStringAsFixed(1)}%' : ''}',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: 8),
          SizedBox(
            height: 80,
            child: CustomPaint(
              painter: _LossPainter(
                _history.map((e) => e.loss).toList(),
                Theme.of(context).colorScheme.primary,
              ),
              size: Size.infinite,
            ),
          ),
        ],
        if (_trainedModel != null) ...[
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Trained: ${_modelNameController.text}',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(
                    '${_trainedModel!.taskName} · ${_trainedModel!.outputSpec} · '
                    '${_trainedModel!.paramCount} parameters · '
                    'final loss ${_trainedModel!.finalLoss.toStringAsFixed(6)}'
                    '${_trainedModel!.finalAccuracy != null ? ' · accuracy ${(_trainedModel!.finalAccuracy! * 100).toStringAsFixed(1)}%' : ''}',
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.icon(
                        onPressed: () => widget.onUseInBot(
                          _trainedModel!,
                          _modelNameController.text,
                        ),
                        icon: const Icon(Icons.chat_bubble),
                        label: const Text('Use in Bot'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _csvBusy ? null : _runExplain,
                        icon: const Icon(Icons.bar_chart),
                        label: Text(
                          _explainBusy ? 'Explaining…' : 'Explain features',
                        ),
                      ),
                      OutlinedButton.icon(
                        onPressed: _exportJson,
                        icon: const Icon(Icons.download),
                        label: const Text('Export model JSON'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveJson,
                        icon: const Icon(Icons.save_alt),
                        label: const Text('Save model JSON file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveGguf,
                        icon: const Icon(Icons.archive),
                        label: const Text('Save GGUF file'),
                      ),
                      OutlinedButton.icon(
                        onPressed: _saveMlpToLibrary,
                        icon: const Icon(Icons.folder_open),
                        label: const Text('Save to library'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
        const SizedBox(height: 16),
        _evaluateSection(),
        if (_evaluateResult != null) ...[
          const SizedBox(height: 16),
          _evaluateResultCard(),
        ],
      ],
    );
  }

  /// Evaluate section: the two honest choices side by side —
  /// (a) training data (in-sample, optimistic) and (b) a
  /// picked held-out CSV (honest estimate, drift vs the
  /// training CSV as reference). Always shown in CSV mode so
  /// the feature is findable before training; buttons enable
  /// once a model exists. Works for the single model and the
  /// ensemble bundle, each labelled.
  Widget _evaluateSection() {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final hasSingle = _evaluateModelJson != null;
    final hasEnsemble = _ensembleResult?.ggufBytes != null;
    final busy = _csvBusy || _heldOutPicking;
    final canEvaluate = _evaluateAvailable && !busy;
    final label = _labelColumn;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const _SectionHeader(
              icon: Icons.fact_check,
              title: 'Model evaluation',
              subtitle:
                  'Model ကို စစ်ဆေးပါ။ Check the trained model — '
                  'on its training data, or on new held-out data '
                  'for an honest estimate.',
            ),
            const SizedBox(height: 12),
            if (!_hasEvaluateModel) ...[
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.school, color: scheme.onSurfaceVariant),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'အရင် CSV model train လုပ်ပါ၊ ပြီးမှ ဒီမှာ '
                      'evaluate လုပ်နိုင်ပါတယ်။ Held-out CSV ကိုတော့ '
                      'အရင် ရွေးထားနိုင်ပါတယ်။\n'
                      'Train a CSV model first, then evaluate it '
                      'here. You can pick the held-out CSV ahead '
                      'of time.',
                      style: theme.textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
            ],
            if (!_evaluateAvailable && _hasEvaluateModel) ...[
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.memory, color: scheme.onSurfaceVariant),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Evaluate model ရန် Rust engine build '
                      'လိုပါတယ်။ ဒီ install မှာ Rust engine '
                      'မပါသေးလို့ metrics မရသေးပါ — Train / Bot '
                      'ကို ဆက်သုံးနိုင်ပါတယ်။\n'
                      'Evaluate model needs the Rust engine '
                      'build, which is not in this install yet. '
                      'Train and Bot still work.',
                      style: theme.textTheme.bodyMedium,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
            ],
            const _SubHeader(
              icon: Icons.dataset,
              title: 'Training data (in-sample)',
            ),
            const SizedBox(height: 4),
            Text(
              'Training data ပေါ်မှာပဲ တိုင်းတာပါ — model က '
              'မြင်ပြီးသားမို့ အမှတ်တွေ ပိုကောင်းနေနိုင်ပါတယ် '
              '(optimistic)။\n'
              'Scores the loaded training CSV. The model has '
              'already seen it, so numbers are optimistic.',
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                if (hasSingle)
                  OutlinedButton.icon(
                    style: _minTouchStyle,
                    onPressed: canEvaluate ? () => _runEvaluate() : null,
                    icon: const Icon(Icons.fact_check),
                    label: Text(
                      _evaluateBusy
                          ? 'Evaluating…'
                          : 'Evaluate on training data',
                    ),
                  ),
                if (hasEnsemble)
                  OutlinedButton.icon(
                    style: _minTouchStyle,
                    onPressed: canEvaluate
                        ? () => _runEnsembleEvaluate()
                        : null,
                    icon: const Icon(Icons.groups),
                    label: Text(
                      _evaluateBusy
                          ? 'Evaluating…'
                          : 'Evaluate ensemble on training data',
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 16),
            const _SubHeader(
              icon: Icons.new_releases,
              title: 'Held-out CSV (honest estimate)',
            ),
            const SizedBox(height: 4),
            Text(
              'Model မမြင်ဖူးသေးတဲ့ labelled CSV အသစ်နဲ့ '
              'တိုင်းတာပါ — အမှန်ဆုံး အမှတ်ပါ။ Label column က '
              'အပေါ်က label field အတိုင်းပဲ သုံးပါတယ်'
              '${label == null ? '' : ' ("$label")'}။ Training '
              'CSV ရှိရင် feature drift ကိုပါ အလိုအလျောက် '
              'ပြပေးပါတယ်။\n'
              'Scores a new labelled CSV the model has not '
              'seen — the honest estimate. The label column is '
              'the current label field'
              '${label == null ? '' : ' ("$label")'}. Feature '
              'drift vs the training CSV is shown automatically '
              'when the training CSV is loaded.',
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                FilledButton.tonalIcon(
                  style: _minTouchStyle,
                  onPressed: busy ? null : _pickHeldOutCsv,
                  icon: const Icon(Icons.folder_open),
                  label: Text(
                    _heldOutPicking
                        ? 'Picking…'
                        : _heldOutCsv == null
                        ? 'Pick held-out CSV'
                        : 'Replace held-out CSV',
                  ),
                ),
                if (_heldOutCsv != null) ...[
                  Chip(
                    avatar: const Icon(Icons.description, size: 18),
                    label: Text(
                      _heldOutCsv!.name,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  TextButton.icon(
                    style: _minTouchStyle,
                    onPressed: busy ? null : _clearHeldOutCsv,
                    icon: const Icon(Icons.clear),
                    label: const Text('Clear'),
                  ),
                ],
              ],
            ),
            if (_heldOutCsv == null) ...[
              const SizedBox(height: 4),
              Text(
                'Held-out CSV မရွေးရသေးပါ။ '
                'No held-out CSV picked yet.',
                style: theme.textTheme.bodySmall,
              ),
            ],
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                if (hasSingle)
                  FilledButton.icon(
                    style: _minTouchStyle,
                    onPressed: (canEvaluate && _heldOutCsv != null)
                        ? () => _runEvaluate(heldOut: true)
                        : null,
                    icon: const Icon(Icons.fact_check),
                    label: Text(
                      _evaluateBusy ? 'Evaluating…' : 'Evaluate held-out CSV',
                    ),
                  ),
                if (hasEnsemble)
                  FilledButton.icon(
                    style: _minTouchStyle,
                    onPressed: (canEvaluate && _heldOutCsv != null)
                        ? () => _runEnsembleEvaluate(heldOut: true)
                        : null,
                    icon: const Icon(Icons.groups),
                    label: Text(
                      _evaluateBusy
                          ? 'Evaluating…'
                          : 'Evaluate ensemble on held-out CSV',
                    ),
                  ),
              ],
            ),
            if (_evaluateBusy) ...[
              const SizedBox(height: 12),
              const LinearProgressIndicator(),
              const SizedBox(height: 8),
              const Text(
                'Model ကို တိုင်းနေပါတယ်၊ စောင့်ပါ… '
                'Evaluating the model — please wait.',
              ),
            ],
            if (_evaluateError != null) ...[
              const SizedBox(height: 12),
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.error_outline, color: scheme.error),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      _evaluateError!,
                      style: TextStyle(color: scheme.error),
                    ),
                  ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }

  /// PSI heuristic band: <0.1 small, 0.1–0.25 moderate,
  /// >0.25 large. A rule of thumb, not a guarantee — the
  /// panel labels it heuristic wherever it appears.
  String _psiBand(double psi) =>
      psi < 0.1 ? 'small' : (psi <= 0.25 ? 'moderate' : 'large');

  /// Honest MY+EN card when explain cannot run in this
  /// install (no Rust engine, or an older build without the
  /// symbol), shown once a model exists to explain. Evaluate
  /// carries its own unavailable note in its section. Null
  /// when explain can run (or no model yet).
  Widget? _explainEvaluateUnavailableCard() {
    final singlePresent = _trainedModel != null || _tuneResult != null;
    final explainMissing =
        (singlePresent && !_explainAvailable) ||
        (_ensembleResult != null && !_ensembleExplainAvailable);
    if (!explainMissing) return null;
    return _rustUnavailableCard(
      'Explain features ရန် Rust engine build လိုပါတယ်။ '
      'ဒီ install မှာ Rust engine မပါသေးလို့ feature '
      'importance မရသေးပါ — Train / Bot ကို ဆက်သုံးနိုင်ပါတယ်။\n'
      'Explain features needs the Rust engine build, '
      'which is not in this install yet. '
      'Train and Bot still work.'
      '${_ensembleResult != null && !_ensembleExplainAvailable ? ' Ensemble explain needs the newer ensemble-explain build.' : ''}',
    );
  }

  /// Metric value for the evaluate panel: 4 decimals, or `n/a`
  /// for an undefined metric (the engine reports null, never
  /// NaN — the notes say why).
  String _fmtMetric(double? value) =>
      value == null ? 'n/a' : value.toStringAsFixed(4);

  /// Drift features PSI-descending (parser already sorts;
  /// re-sorted here so directly-constructed results render
  /// in the same honest order).
  List<RustEvaluateDriftFeature> _sortedDriftFeatures(RustEvaluateDrift drift) {
    final features = [...drift.features];
    features.sort((a, b) {
      final byPsi = b.psi.compareTo(a.psi);
      if (byPsi != 0) return byPsi;
      return (a.index ?? 0).compareTo(b.index ?? 0);
    });
    return features;
  }

  /// Evaluate results panel. The label naming which data was
  /// scored — training data (in-sample/optimistic) or the
  /// held-out file (honest estimate) — sits directly under
  /// the title, before any metric. Drift vs the training CSV
  /// follows the metrics when present. Every row wraps or
  /// ellipsizes — no overflow at phone width.
  Widget _evaluateResultCard() {
    final result = _evaluateResult!;
    final theme = Theme.of(context);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(
                  _evaluateHeldOut ? Icons.new_releases : Icons.dataset,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    _evaluateHeldOut
                        ? 'Evaluation (held-out data)'
                        : 'Evaluation (training data)',
                    style: theme.textTheme.titleMedium,
                  ),
                ),
              ],
            ),
            if (result.isEnsemble)
              Text('Ensemble · ${result.members} members averaged'),
            const SizedBox(height: 4),
            if (_evaluateHeldOut)
              Text(
                'Held-out data "${_evaluateSourceName ?? 'held-out CSV'}" '
                'ပေါ်မှာ တိုင်းထားတာပါ — model မမြင်ဖူးသေးတဲ့ '
                'data မို့ အမှန်ဆုံး အမှတ်ပါ။\n'
                'Held-out: scored on '
                '"${_evaluateSourceName ?? 'held-out CSV'}", data '
                'the model was not trained on — the honest '
                'estimate.',
              )
            else
              const Text(
                'Training data ပေါ်မှာပဲ တိုင်းထားတာပါ (in-sample) — '
                'model က ဒီ data ကို မြင်ပြီးသားမို့ အမှတ်တွေ '
                'ပိုကောင်းနေနိုင်ပါတယ်၊ held-out မဟုတ်ပါ။\n'
                'In-sample: scored on the training data currently '
                'loaded. The model has already seen this data, so '
                'these numbers are optimistic — not held-out. '
                'Cross-validation or new data gives an honest '
                'estimate.',
              ),
            const SizedBox(height: 8),
            Text(
              '${result.rows} rows'
              '${result.labelColumn != null ? ' · label "${result.labelColumn}"' : ''}',
            ),
            const SizedBox(height: 4),
            if (result.isClassification) ...[
              Wrap(
                spacing: 16,
                runSpacing: 4,
                children: [
                  Text(
                    'Accuracy ${_fmtMetric(result.accuracy)}'
                    '${result.accuracy != null ? ' (${(result.accuracy! * 100).toStringAsFixed(1)}%)' : ''}',
                  ),
                  Text('Log loss ${_fmtMetric(result.logLoss)}'),
                  Text('Brier ${_fmtMetric(result.brierScore)}'),
                  if (result.brierScoreBinary != null)
                    Text(
                      'Brier (binary) '
                      '${_fmtMetric(result.brierScoreBinary)}',
                    ),
                  Text('ROC AUC ${_fmtMetric(result.rocAucMacro)}'),
                  Text('PR AUC ${_fmtMetric(result.prAucMacro)}'),
                ],
              ),
              if (result.calibrationEce != null) ...[
                const SizedBox(height: 8),
                Text(
                  'Calibration ECE '
                  '${_fmtMetric(result.calibrationEce)} '
                  '(max bin gap '
                  '${_fmtMetric(result.calibrationMaxError)})'
                  '${result.eceReliable == false ? ' — based on only ${result.rows} rows, unreliable at this sample size' : ''}',
                ),
                if (result.calibrationBins.any((bin) => bin.count > 0)) ...[
                  const SizedBox(height: 4),
                  const Text('Calibration bins (predicted vs observed):'),
                  for (final bin in result.calibrationBins)
                    if (bin.count > 0)
                      Text(
                        '${bin.lower.toStringAsFixed(1)}–'
                        '${bin.upper.toStringAsFixed(1)}: '
                        'n=${bin.count}, predicted '
                        '${_fmtMetric(bin.meanPredicted)}, observed '
                        '${_fmtMetric(bin.observedFrequency)}',
                      ),
                ],
              ],
              const SizedBox(height: 8),
              Text(
                'Per class (precision / recall / F1):',
                style: theme.textTheme.titleSmall,
              ),
              for (final cls in result.perClass)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          cls.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Flexible(
                        child: Text(
                          'P ${_fmtMetric(cls.precision)} · '
                          'R ${_fmtMetric(cls.recall)} · '
                          'F1 ${_fmtMetric(cls.f1)} · '
                          'n=${cls.support}',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.right,
                        ),
                      ),
                    ],
                  ),
                ),
              const SizedBox(height: 8),
              Text(
                'Confusion (true → predicted):',
                style: theme.textTheme.titleSmall,
              ),
              for (var i = 0; i < result.confusion.length; i++)
                Text(
                  '${result.classNames[i]} → '
                  '${[for (var j = 0; j < result.confusion[i].length; j++) '${result.classNames[j]} ${result.confusion[i][j]}'].join(', ')}',
                ),
            ] else ...[
              Wrap(
                spacing: 16,
                runSpacing: 4,
                children: [
                  Text('MAE ${_fmtMetric(result.mae)}'),
                  Text('RMSE ${_fmtMetric(result.rmse)}'),
                  Text('R² ${_fmtMetric(result.r2)}'),
                ],
              ),
              const SizedBox(height: 8),
              Text('Per output:', style: theme.textTheme.titleSmall),
              for (final output in result.outputs)
                Text(
                  '${output.name}: MAE ${_fmtMetric(output.mae)} · '
                  'RMSE ${_fmtMetric(output.rmse)} · '
                  'R² ${_fmtMetric(output.r2)}',
                ),
            ],
            if (result.drift != null) ...[
              const SizedBox(height: 16),
              const Divider(),
              const SizedBox(height: 12),
              const _SubHeader(
                icon: Icons.compare_arrows,
                title: 'Feature drift vs training data',
              ),
              const SizedBox(height: 4),
              Text(
                'Training data (reference ${result.drift!.referenceRows} '
                'rows) နဲ့ ဒီ data (${result.drift!.evalRows} rows) '
                'ကို နှိုင်းထားတာပါ။ PSI က heuristic အဆင့်ပဲ '
                'ဖြစ်ပါတယ် — အာမခံချက် မဟုတ်ပါ။\n'
                'Compared with the training data (reference '
                '${result.drift!.referenceRows} rows vs '
                '${result.drift!.evalRows} evaluated rows). PSI '
                'bands are a heuristic rule of thumb — small '
                '<0.1, moderate 0.1–0.25, large >0.25 — not a '
                'guarantee or a statistical test.',
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 8),
              for (final feature in _sortedDriftFeatures(result.drift!))
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              feature.name,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.titleSmall,
                            ),
                          ),
                          const SizedBox(width: 8),
                          Flexible(
                            child: Text(
                              'PSI ${_fmtMetric(feature.psi)} · '
                              '${_psiBand(feature.psi)} (heuristic)',
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              textAlign: TextAlign.right,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 2),
                      Wrap(
                        spacing: 16,
                        runSpacing: 2,
                        children: [
                          Text(
                            'mean shift '
                            '${feature.meanShiftStd == null ? 'n/a (constant reference)' : '${_fmtMetric(feature.meanShiftStd)} ref-std'}',
                          ),
                          Text(
                            'mean ${_fmtMetric(feature.referenceMean)} '
                            '→ ${_fmtMetric(feature.evalMean)}',
                          ),
                          Text(
                            'std ${_fmtMetric(feature.referenceStd)} '
                            '→ ${_fmtMetric(feature.evalStd)}',
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
            ] else if (_evaluateHeldOut) ...[
              const SizedBox(height: 16),
              const Divider(),
              const SizedBox(height: 12),
              const _SubHeader(
                icon: Icons.compare_arrows,
                title: 'Feature drift vs training data',
              ),
              const SizedBox(height: 4),
              Text(
                _evaluateReferenceSent
                    ? 'Drift မပြနိုင်ပါ — Rust engine build က '
                          'reference_csv ကို မသိသေးလို့ ဖြစ်နိုင်ပါတယ်၊ '
                          'engine အသစ် လိုပါတယ်။\n'
                          'Drift is not shown — this Rust engine '
                          'build may not support reference_csv yet; '
                          'a newer engine build is needed for drift.'
                    : 'Drift မပြနိုင်ပါ — training CSV မရှိလို့ '
                          'reference မပို့နိုင်ခဲ့ပါ။ Training CSV '
                          'ကို load ထားပြီး ထပ် evaluate လုပ်ပါ။\n'
                          'Drift is not shown — no training CSV '
                          'was loaded to use as the reference. '
                          'Load the training CSV and evaluate again.',
                style: theme.textTheme.bodySmall,
              ),
            ],
            if (result.notes.isNotEmpty) ...[
              const SizedBox(height: 8),
              for (final note in result.notes)
                Text('• $note', style: theme.textTheme.bodySmall),
            ],
          ],
        ),
      ),
    );
  }

  /// Honest MY+EN card for a Rust-only CSV feature whose
  /// symbol is missing from this install's engine build.
  Widget _rustUnavailableCard(String text) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Icon(Icons.memory),
            const SizedBox(width: 12),
            Expanded(
              child: Text(text, style: Theme.of(context).textTheme.bodyMedium),
            ),
          ],
        ),
      ),
    );
  }

  Widget _numberField(TextEditingController controller, String label) {
    return SizedBox(
      // Two fields fit side by side at 360px phone width.
      width: 156,
      child: TextField(
        controller: controller,
        decoration: InputDecoration(
          labelText: label,
          border: const OutlineInputBorder(),
        ),
      ),
    );
  }
}

class _LossPainter extends CustomPainter {
  _LossPainter(this.losses, this.color);
  final List<double> losses;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    if (losses.length < 2) return;
    final maxLoss = losses.reduce(math.max);
    final minLoss = losses.reduce(math.min);
    final range = math.max(maxLoss - minLoss, 1e-12);
    final paint = Paint()
      ..color = color
      ..strokeWidth = 2
      ..style = PaintingStyle.stroke;
    final path = Path();
    for (var i = 0; i < losses.length; i++) {
      final x = size.width * i / (losses.length - 1);
      final y =
          size.height - (losses[i] - minLoss) / range * (size.height - 8) - 4;
      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }
    canvas.drawPath(path, paint);
  }

  @override
  bool shouldRepaint(_LossPainter old) => old.losses.length != losses.length;
}

// ------------------------------------------------------------------ Bot page

class _Message {
  _Message(
    this.text, {
    required this.fromBot,
    this.probabilities,
    this.imageBytes,
  });
  final String text;
  final bool fromBot;
  final List<(String, double)>? probabilities;

  /// Picked image shown above the text (image prediction).
  final Uint8List? imageBytes;
}

class BotPage extends StatefulWidget {
  const BotPage({
    super.key,
    required this.model,
    required this.modelName,
    required this.loadError,
    required this.onImportModel,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.pickBytesFile = pickBytesFileWithFilePicker,
    this.rustEngine,
    this.tryLoadRustEngine = true,
    this.chatEngine,
    this.imageEngine,
    this.audioEngine,
    this.forecastEngine,
    this.ensembleEngine,
    this.externalTextModelBytes,
    this.externalTextModelName,
    this.externalTextModelRevision = 0,
    this.externalImageModelBytes,
    this.externalImageModelName,
    this.externalImageModelRevision = 0,
    this.externalAudioModelBytes,
    this.externalAudioModelName,
    this.externalAudioModelRevision = 0,
    this.externalForecastModelBytes,
    this.externalForecastModelName,
    this.externalForecastModelRevision = 0,
    this.externalEnsembleModelBytes,
    this.externalEnsembleModelName,
    this.externalEnsembleModelRevision = 0,
  });
  final MmModel? model;
  final String modelName;
  final String? loadError;
  final void Function(MmModel model, String name) onImportModel;
  final TextFilePicker pickTextFile;
  final BytesFilePicker pickBytesFile;

  /// Injectable for tests; when null and [tryLoadRustEngine] is true,
  /// the native Rust library is loaded if present. Absent/failing
  /// library = pure-Dart engine, exactly as before.
  final RustEngine? rustEngine;
  final bool tryLoadRustEngine;

  /// Injectable text Q&A engine for tests. When null, the Rust
  /// engine above is used if it loaded with chat support; otherwise
  /// text Q&A is unavailable and picking a GGUF text model shows a
  /// clear message while the MLP bot keeps working.
  final ChatEngine? chatEngine;

  /// A text GGUF trained on the Train page ("Use in Bot"): when
  /// [externalTextModelRevision] changes and the bytes are
  /// non-null, the bot validates them and enters text chat mode
  /// with them, exactly like a picked GGUF file. Without a
  /// chat-capable engine it explains (MY+EN) instead.
  final Uint8List? externalTextModelBytes;
  final String? externalTextModelName;
  final int externalTextModelRevision;

  /// Injectable image prediction engine for tests. When null,
  /// the Rust engine above is used if it loaded with image
  /// support; otherwise image prediction is unavailable and
  /// picking a GGUF image model shows a clear message while
  /// the MLP bot keeps working.
  final ImageEngine? imageEngine;

  /// An image GGUF trained on the Train page ("Use in Bot"):
  /// when [externalImageModelRevision] changes and the bytes
  /// are non-null, the bot validates them and enters image
  /// prediction mode, exactly like a picked GGUF file. Without
  /// an image-capable engine it explains (MY+EN) instead.
  final Uint8List? externalImageModelBytes;
  final String? externalImageModelName;
  final int externalImageModelRevision;

  /// Injectable audio prediction engine for tests. When null,
  /// the Rust engine above is used if it loaded with audio
  /// support; otherwise audio prediction is unavailable and
  /// picking a GGUF audio model shows a clear message while
  /// the MLP bot keeps working.
  final AudioEngine? audioEngine;

  /// An audio GGUF trained on the Train page ("Use in Bot"):
  /// when [externalAudioModelRevision] changes and the bytes
  /// are non-null, the bot validates them and enters audio
  /// prediction mode, exactly like a picked GGUF file. Without
  /// an audio-capable engine it explains (MY+EN) instead.
  final Uint8List? externalAudioModelBytes;
  final String? externalAudioModelName;
  final int externalAudioModelRevision;

  /// Injectable forecast prediction engine for tests. When
  /// null, the Rust engine above is used if it loaded with
  /// forecast support; otherwise forecast prediction is
  /// unavailable and picking a GGUF forecast model shows a
  /// clear message while the MLP bot keeps working. There is
  /// no fake Dart forecast fallback.
  final ForecastEngine? forecastEngine;

  /// A forecast GGUF trained on the Train page ("Use in Bot")
  /// or opened from the library: when
  /// [externalForecastModelRevision] changes and the bytes are
  /// non-null, the bot validates them and enters forecast
  /// prediction mode, exactly like a picked GGUF file. Without
  /// a forecast-capable engine it explains (MY+EN) instead.
  final Uint8List? externalForecastModelBytes;
  final String? externalForecastModelName;
  final int externalForecastModelRevision;

  /// Injectable ensemble prediction engine for tests. When
  /// null, the Rust engine above is used if it loaded with
  /// ensemble-predict support; otherwise ensemble prediction
  /// is unavailable and picking a GGUF ensemble bundle shows
  /// a clear message while the MLP bot keeps working. There
  /// is no fake Dart ensemble fallback.
  final EnsembleEngine? ensembleEngine;

  /// An ensemble GGUF bundle trained on the Train page ("Use
  /// in Bot"): when [externalEnsembleModelRevision] changes
  /// and the bytes are non-null, the bot validates them and
  /// enters ensemble prediction mode, exactly like a picked
  /// GGUF file. Without an ensemble-capable engine it
  /// explains (MY+EN) instead.
  final Uint8List? externalEnsembleModelBytes;
  final String? externalEnsembleModelName;
  final int externalEnsembleModelRevision;

  @override
  State<BotPage> createState() => _BotPageState();
}

class _BotPageState extends State<BotPage> {
  final _inputController = TextEditingController();
  final _scrollController = ScrollController();
  final List<_Message> _messages = [];
  final List<double> _answers = [];
  MmModel? _greetedModel;
  String? _pickedModelFileName;
  RustEngine? _rustEngine;
  bool _rustLoadTried = false;

  // Text Q&A mode: the picked GGUF file's bytes are kept here and
  // passed to the chat engine on every question (stateless FFI).
  // Null bytes = MLP feature bot mode, exactly as before.
  Uint8List? _textModelBytes;
  String? _textModelFileName;
  RustModelInfo? _textModelInfo;
  bool _chatBusy = false;

  // Reply controls for text Q&A. Defaults match the fixed
  // engine defaults exactly, so untouched controls answer as
  // before; applied only when the engine carries
  // mmte_chat_with_sampling_json (see _samplingSupported).
  ChatSamplingOptions _sampling = ChatSamplingOptions.defaults;

  // Image prediction mode: same stateless-bytes pattern as
  // text chat. Null bytes = not in image mode. Text chat and
  // image mode are mutually exclusive; entering one leaves
  // the other.
  Uint8List? _imageModelBytes;
  String? _imageModelFileName;
  RustModelInfo? _imageModelInfo;
  bool _imageBusy = false;

  // Audio prediction mode: same stateless-bytes pattern.
  // Text chat, image and audio modes are mutually exclusive;
  // entering one leaves the others.
  Uint8List? _audioModelBytes;
  String? _audioModelFileName;
  RustModelInfo? _audioModelInfo;
  bool _audioBusy = false;

  // Forecast prediction mode: same stateless-bytes pattern.
  // Text chat, image, audio and forecast modes are mutually
  // exclusive; entering one leaves the others. The recent
  // values are typed comma-separated into
  // [_forecastValuesController]; there is no Dart forecast
  // math — prediction only runs in the Rust engine.
  Uint8List? _forecastModelBytes;
  String? _forecastModelFileName;
  RustModelInfo? _forecastModelInfo;
  bool _forecastBusy = false;
  final _forecastValuesController = TextEditingController();

  // Ensemble prediction mode: same stateless-bytes pattern.
  // All GGUF modes are mutually exclusive; entering one
  // leaves the others. Feature values are typed
  // comma-separated into [_ensembleValuesController]; there
  // is no Dart ensemble math — prediction only runs in the
  // Rust engine, averaging every member.
  Uint8List? _ensembleModelBytes;
  String? _ensembleModelFileName;
  RustModelInfo? _ensembleModelInfo;
  bool _ensembleBusy = false;
  final _ensembleValuesController = TextEditingController();

  bool get _chatMode => _textModelBytes != null;
  bool get _imageMode => _imageModelBytes != null;
  bool get _audioMode => _audioModelBytes != null;
  bool get _forecastMode => _forecastModelBytes != null;
  bool get _ensembleMode => _ensembleModelBytes != null;

  /// Leave audio mode without touching messages (callers that
  /// enter another mode clear/re-greet themselves).
  void _clearAudioMode() {
    _audioModelBytes = null;
    _audioModelFileName = null;
    _audioModelInfo = null;
    _audioBusy = false;
  }

  /// Leave forecast mode without touching messages (callers
  /// that enter another mode clear/re-greet themselves).
  void _clearForecastMode() {
    _forecastModelBytes = null;
    _forecastModelFileName = null;
    _forecastModelInfo = null;
    _forecastBusy = false;
  }

  /// Leave ensemble mode without touching messages (callers
  /// that enter another mode clear/re-greet themselves).
  void _clearEnsembleMode() {
    _ensembleModelBytes = null;
    _ensembleModelFileName = null;
    _ensembleModelInfo = null;
    _ensembleBusy = false;
  }

  RustEngine? get _engine {
    if (widget.rustEngine != null) return widget.rustEngine;
    if (!widget.tryLoadRustEngine) return null;
    if (!_rustLoadTried) {
      _rustLoadTried = true;
      _rustEngine = RustEngine.tryLoad();
    }
    return _rustEngine;
  }

  /// Engine that can answer text questions, or null when text Q&A
  /// is unavailable in this install (no native library, or a build
  /// predating `mmte_chat_json`).
  ChatEngine? get _chatEngine {
    final injected = widget.chatEngine;
    if (injected != null) return injected.canChat ? injected : null;
    final engine = _engine;
    return (engine != null && engine.canChat) ? engine : null;
  }

  /// True when reply controls will actually be applied: the
  /// chat engine supports sampling and its build carries
  /// `mmte_chat_with_sampling_json`. False = answers use the
  /// engine's fixed defaults and the controls say so.
  bool get _samplingSupported {
    final engine = _chatEngine;
    return engine is SamplingChatEngine && engine.canChatWithSampling;
  }

  /// Engine that can predict images, or null when image
  /// prediction is unavailable in this install (no native
  /// library, or a build predating `mmte_predict_image_json`).
  ImageEngine? get _imageEngine {
    final injected = widget.imageEngine;
    if (injected != null) {
      return injected.canPredictImage ? injected : null;
    }
    final engine = _engine;
    return (engine != null && engine.canPredictImage) ? engine : null;
  }

  /// Engine that can predict audio, or null when audio
  /// prediction is unavailable in this install (no native
  /// library, or a build predating `mmte_predict_audio_json`).
  AudioEngine? get _audioEngine {
    final injected = widget.audioEngine;
    if (injected != null) {
      return injected.canPredictAudio ? injected : null;
    }
    final engine = _engine;
    return (engine != null && engine.canPredictAudio) ? engine : null;
  }

  /// Engine that can predict forecasts, or null when forecast
  /// prediction is unavailable in this install (no native
  /// library, or a build predating
  /// `mmte_predict_forecast_json`).
  ForecastEngine? get _forecastEngine {
    final injected = widget.forecastEngine;
    if (injected != null) {
      return injected.canPredictForecast ? injected : null;
    }
    final engine = _engine;
    return (engine != null && engine.canPredictForecast) ? engine : null;
  }

  /// Engine that can predict with ensemble bundles, or null
  /// when ensemble prediction is unavailable in this install
  /// (no native library, or a build predating
  /// `mmte_predict_ensemble_json`).
  EnsembleEngine? get _ensembleEngine {
    final injected = widget.ensembleEngine;
    if (injected != null) {
      return injected.canPredictEnsemble ? injected : null;
    }
    final engine = _engine;
    return (engine != null && engine.canPredictEnsemble) ? engine : null;
  }

  @override
  void dispose() {
    _inputController.dispose();
    _scrollController.dispose();
    _forecastValuesController.dispose();
    _ensembleValuesController.dispose();
    super.dispose();
  }

  @override
  void initState() {
    super.initState();
    if (widget.externalEnsembleModelBytes != null) {
      _enterExternalEnsembleModel();
    } else if (widget.externalForecastModelBytes != null) {
      _enterExternalForecastModel();
    } else if (widget.externalAudioModelBytes != null) {
      _enterExternalAudioModel();
    } else if (widget.externalImageModelBytes != null) {
      _enterExternalImageModel();
    } else if (widget.externalTextModelBytes != null) {
      _enterExternalTextModel();
    } else {
      _maybeGreet();
    }
  }

  @override
  void didUpdateWidget(BotPage old) {
    super.didUpdateWidget(old);
    if (widget.externalEnsembleModelRevision !=
            old.externalEnsembleModelRevision &&
        widget.externalEnsembleModelBytes != null) {
      // "Use in Bot" from the Train page: enter ensemble
      // mode with the GGUF bundle, whatever mode we were in.
      _enterExternalEnsembleModel();
      return;
    }
    if (widget.externalForecastModelRevision !=
            old.externalForecastModelRevision &&
        widget.externalForecastModelBytes != null) {
      // "Use in Bot" from the Train page / library: enter
      // forecast mode with the GGUF, whatever mode we were in.
      _enterExternalForecastModel();
      return;
    }
    if (widget.externalAudioModelRevision != old.externalAudioModelRevision &&
        widget.externalAudioModelBytes != null) {
      // "Use in Bot" from the Train page: enter audio mode
      // with the just-trained GGUF, whatever mode we were in.
      _enterExternalAudioModel();
      return;
    }
    if (widget.externalImageModelRevision != old.externalImageModelRevision &&
        widget.externalImageModelBytes != null) {
      // "Use in Bot" from the Train page: enter image mode
      // with the just-trained GGUF, whatever mode we were in.
      _enterExternalImageModel();
      return;
    }
    if (widget.externalTextModelRevision != old.externalTextModelRevision &&
        widget.externalTextModelBytes != null) {
      // "Use in Bot" from the Train page: enter chat mode with
      // the just-trained GGUF, whatever mode we were in.
      _enterExternalTextModel();
      return;
    }
    if (_chatMode ||
        _imageMode ||
        _audioMode ||
        _forecastMode ||
        _ensembleMode) {
      // A new MLP model arrived behind text chat mode (e.g. trained
      // on the Train page): keep the chat untouched; leaving chat
      // mode re-greets with the new model.
      if (!identical(widget.model, _greetedModel)) _greetedModel = null;
      return;
    }
    if (!identical(widget.model, _greetedModel)) {
      _messages.clear();
      _answers.clear();
      _maybeGreet();
    }
  }

  void _maybeGreet() {
    final model = widget.model;
    if (model == null) return;
    _greetedModel = model;
    _messages.add(
      _Message(
        'မင်္ဂလာပါ! Hello, I am the ${widget.modelName} bot.\n'
        'Task: ${model.taskName} · ${model.outputSpec}\n'
        'I will ask for each feature. You can also type all values comma-separated.',
        fromBot: true,
      ),
    );
    _askNext();
  }

  void _askNext() {
    final model = widget.model!;
    if (_answers.length < model.featureNames.length) {
      _messages.add(
        _Message('${model.featureNames[_answers.length]} = ?', fromBot: true),
      );
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _send() {
    final text = _inputController.text.trim();
    if (text.isEmpty ||
        _chatBusy ||
        _imageMode ||
        _audioMode ||
        _forecastMode ||
        _ensembleMode) {
      return;
    }
    if (_chatMode) {
      _sendChat(text);
      return;
    }
    final model = widget.model;
    if (model == null) return;
    _inputController.clear();
    setState(() {
      _messages.add(_Message(text, fromBot: false));
      if (_answers.isEmpty && text.contains(',')) {
        final parts = text
            .split(',')
            .map((s) => double.tryParse(s.trim()))
            .toList();
        if (parts.length == model.featureNames.length &&
            parts.every((v) => v != null && v.isFinite)) {
          _answers.addAll(parts.whereType<double>());
        } else {
          _messages.add(
            _Message(
              'Please enter ${model.featureNames.length} numbers (${model.featureNames.join(', ')}).',
              fromBot: true,
            ),
          );
          _askNext();
          _scrollToBottom();
          return;
        }
      } else {
        final value = double.tryParse(text);
        if (value == null || !value.isFinite) {
          _messages.add(
            _Message(
              'Please enter a number for ${model.featureNames[_answers.length]}.',
              fromBot: true,
            ),
          );
          _askNext();
          _scrollToBottom();
          return;
        }
        _answers.add(value);
      }
      if (_answers.length < model.featureNames.length) {
        _askNext();
      } else {
        _replyPrediction(model);
        _answers.clear();
        _messages.add(
          _Message(
            'Next round — ${model.featureNames.first} = ?',
            fromBot: true,
          ),
        );
      }
      _scrollToBottom();
    });
  }

  void _replyPrediction(MmModel model) {
    // Rust engine when the native library loaded; any failure or
    // shape mismatch falls back to the pure-Dart engine.
    final rust = _engine?.predict(model.toJsonString(), _answers);
    if (model.classification) {
      final rustProbs =
          (rust?.probabilities != null &&
              rust!.probabilities!.length == model.classNames.length)
          ? rust.probabilities!
          : null;
      final probs = rustProbs ?? model.probabilities(_answers);
      var best = 0;
      for (var i = 1; i < probs.length; i++) {
        if (probs[i] > probs[best]) best = i;
      }
      _messages.add(
        _Message(
          'Prediction: ${model.classNames[best]}',
          fromBot: true,
          probabilities: [
            for (var i = 0; i < probs.length; i++)
              (model.classNames[i], probs[i]),
          ],
        ),
      );
    } else {
      final rustOutputs =
          (rust?.outputs != null &&
              rust!.outputs!.length == model.outputNames.length)
          ? rust.outputs!
          : null;
      final outputs = rustOutputs ?? model.predict(_answers);
      final text = [
        for (var i = 0; i < outputs.length; i++)
          '${model.outputNames[i]} = ${outputs[i].toStringAsFixed(4)}',
      ].join(', ');
      _messages.add(_Message('Prediction: $text', fromBot: true));
    }
  }

  /// One text Q&A round: user bubble, "thinking" bubble while the
  /// (synchronous) native generation runs, then the answer bubble —
  /// or a clear MY+EN error / no-reply bubble. Never throws.
  Future<void> _sendChat(String question) async {
    final engine = _chatEngine;
    final bytes = _textModelBytes;
    if (engine == null || bytes == null) return;
    _inputController.clear();
    final thinking = _Message('စဉ်းစားနေပါတယ်… Thinking…', fromBot: true);
    setState(() {
      _chatBusy = true;
      _messages.add(_Message(question, fromBot: false));
      _messages.add(thinking);
    });
    _scrollToBottom();
    // Let the thinking bubble paint before the synchronous native
    // call blocks this isolate for generation.
    await Future<void>.delayed(const Duration(milliseconds: 50));
    RustChatResult result;
    try {
      // Reply controls only when the engine can apply them;
      // otherwise fixed defaults (the controls panel says a
      // newer engine is needed — never faked).
      result = (engine is SamplingChatEngine && engine.canChatWithSampling)
          ? engine.chatWithSampling(bytes, question, _sampling)
          : engine.chat(bytes, question);
    } catch (e) {
      result = RustChatResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _chatBusy = false;
      _messages.remove(thinking);
      if (result.error != null) {
        _messages.add(
          _Message(
            'အဖြေ မရပါ။ Could not get an answer: ${result.error}',
            fromBot: true,
          ),
        );
      } else if (result.answer == null || result.answer!.trim().isEmpty) {
        _messages.add(
          _Message(
            'အဖြေ မထွက်ပါ — နောက်တစ်ခါ မေးကြည့်ပါ။ '
            'No reply generated — please ask again.',
            fromBot: true,
          ),
        );
      } else {
        _messages.add(_Message(result.answer!.trim(), fromBot: true));
      }
    });
    _scrollToBottom();
  }

  /// "Pick GGUF text model": with a chat-capable engine, pick the
  /// file, validate it really is a text model, and enter chat mode.
  /// Without one, explain (MY+EN) and leave the MLP bot untouched.
  Future<void> _pickGgufTextModel() async {
    final engine = _chatEngine;
    if (engine == null) {
      // No native library (or a build predating mmte_chat_json):
      // text Q&A cannot run — there is no Dart GPT fallback — so
      // say so plainly instead of opening a picker that leads
      // nowhere. The MLP bot below keeps working exactly as before.
      setState(() {
        _messages.add(
          _Message(
            'Text မေးဖြေ (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
            'ဒီ install မှာ Rust engine မပါသေးလို့ text model chat မရသေးပါ — '
            'အောက်က MLP bot ကို ဆက်သုံးနိုင်ပါတယ်။\n'
            'Text Q&A with a GGUF model needs the Rust engine build, '
            'which is not in this install yet. '
            'The MLP bot below still works.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['gguf']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick GGUF file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    if (!isGgufBytes(file.bytes)) {
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က GGUF file မဟုတ်ပါ။ '
            '"${file.name}" is not a GGUF file — pick a .gguf text model '
            'exported by mm-ai-train (train-text / export).',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(file.bytes);
    } catch (_) {
      info = null;
    }
    if (!mounted) return;
    if (info == null) {
      String? detail;
      try {
        detail = engine.modelInfoError(file.bytes);
      } catch (_) {
        detail = null;
      }
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" ကို ဖွင့်မရပါ။ Could not load "${file.name}"'
            '${detail != null ? ': $detail' : ''}',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    if (!info.isText) {
      final rejected = info;
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က ${rejected.kind} model ဖြစ်လို့ text chat မရပါ။ '
            'Text (mmte-gpt/llama) GGUF ကို ရွေးပါ။\n'
            '"${file.name}" is ${rejected.kind == 'mlp' ? 'an MLP' : 'an ${rejected.kind}'} '
            'model (${rejected.architecture}), not a text model — '
            'pick a text (mmte-gpt/llama) GGUF for chat.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final textInfo = info;
    setState(() {
      _imageModelBytes = null;
      _imageModelFileName = null;
      _imageModelInfo = null;
      _imageBusy = false;
      _clearAudioMode();
      _clearForecastMode();
      _clearEnsembleMode();
      _textModelBytes = file.bytes;
      _textModelFileName = file.name;
      _textModelInfo = textInfo;
      _messages.clear();
      _answers.clear();
      _messages.add(
        _Message(
          'မင်္ဂလာပါ! Hello, I am the ${file.name} text bot '
          '(${textInfo.name}).\n'
          'မေးခွန်း မေးပါ။ Ask me a question.',
          fromBot: true,
        ),
      );
    });
    _scrollToBottom();
  }

  /// Enter text chat mode with the GGUF handed over from the
  /// Train page, validating it through the chat engine first —
  /// the same checks a picked GGUF file gets. Without a
  /// chat-capable engine (or for bytes that do not validate),
  /// explain in the message list and leave the current bot
  /// untouched; never throws.
  void _enterExternalTextModel() {
    final bytes = widget.externalTextModelBytes;
    if (bytes == null) return;
    final name = widget.externalTextModelName ?? 'Text model.gguf';
    final engine = _chatEngine;
    if (engine == null) {
      _messages.add(
        _Message(
          'Text မေးဖြေ (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
          'ဒီ install မှာ Rust engine မပါသေးလို့ train လုပ်ထားတဲ့ '
          'text model နဲ့ chat မရသေးပါ — GGUF file အဖြစ် သိမ်းထားနိုင်ပါတယ်။\n'
          'Chatting with the trained text model needs the Rust '
          'engine build, which is not in this install yet. '
          'You can still save it as a GGUF file from the Train page.',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(bytes);
    } catch (_) {
      info = null;
    }
    if (info == null || !info.isText) {
      String? detail;
      try {
        detail = engine.modelInfoError(bytes);
      } catch (_) {
        detail = null;
      }
      _messages.add(
        _Message(
          '"$name" ကို ဖွင့်မရပါ။ Could not load the trained model '
          '"$name"${detail != null ? ': $detail' : ''}',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    final textInfo = info;
    _imageModelBytes = null;
    _imageModelFileName = null;
    _imageModelInfo = null;
    _imageBusy = false;
    _clearAudioMode();
    _clearForecastMode();
    _clearEnsembleMode();
    _textModelBytes = bytes;
    _textModelFileName = name;
    _textModelInfo = textInfo;
    _chatBusy = false;
    _messages.clear();
    _answers.clear();
    _messages.add(
      _Message(
        'မင်္ဂလာပါ! Hello, I am the $name text bot '
        '(${textInfo.name}).\n'
        'မေးခွန်း မေးပါ။ Ask me a question.',
        fromBot: true,
      ),
    );
    _scrollToBottom();
  }

  /// Enter image prediction mode with validated GGUF [bytes],
  /// leaving text chat mode if it was active. Mutates state
  /// directly (callers in initState/didUpdateWidget rely on
  /// that; the picker wraps it in setState).
  void _enterImageMode(Uint8List bytes, String name, RustModelInfo info) {
    _clearAudioMode();
    _clearForecastMode();
    _clearEnsembleMode();
    _textModelBytes = null;
    _textModelFileName = null;
    _textModelInfo = null;
    _chatBusy = false;
    _imageModelBytes = bytes;
    _imageModelFileName = name;
    _imageModelInfo = info;
    _imageBusy = false;
    _messages.clear();
    _answers.clear();
    _messages.add(
      _Message(
        'မင်္ဂလာပါ! Hello, I am the $name image bot.\n'
        '${info.classes.isEmpty ? '' : 'Classes: ${info.classes.join(', ')}\n'}'
        'ပုံတစ်ပုံ ရွေးပြီး စစ်ပါ။ '
        'Pick an image and I will predict its class.',
        fromBot: true,
      ),
    );
    _scrollToBottom();
  }

  /// "Pick GGUF image model": with an image-capable engine,
  /// pick the file, validate it really is an image model, and
  /// enter image mode. Without one, explain (MY+EN) and leave
  /// the current bot untouched.
  Future<void> _pickGgufImageModel() async {
    final engine = _imageEngine;
    if (engine == null) {
      setState(() {
        _messages.add(
          _Message(
            'Image model (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
            'ဒီ install မှာ Rust engine မပါသေးလို့ image model '
            'သုံးမရသေးပါ — အောက်က MLP bot ကို ဆက်သုံးနိုင်ပါတယ်။\n'
            'Image prediction with a GGUF model needs the Rust '
            'engine build, which is not in this install yet. '
            'The MLP bot below still works.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['gguf']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick GGUF file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    if (!isGgufBytes(file.bytes)) {
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က GGUF file မဟုတ်ပါ။ '
            '"${file.name}" is not a GGUF file — pick a .gguf image '
            'model exported by mm-ai-train (train-image / export).',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(file.bytes);
    } catch (_) {
      info = null;
    }
    if (!mounted) return;
    if (info == null) {
      String? detail;
      try {
        detail = engine.modelInfoError(file.bytes);
      } catch (_) {
        detail = null;
      }
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" ကို ဖွင့်မရပါ။ Could not load "${file.name}"'
            '${detail != null ? ': $detail' : ''}',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    if (!info.isImage) {
      final rejected = info;
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က ${rejected.kind} model ဖြစ်လို့ image '
            'predict မရပါ။ Image (mmte-cnn) GGUF ကို ရွေးပါ။\n'
            '"${file.name}" is a ${rejected.kind} model '
            '(${rejected.architecture}), not an image model — '
            'pick an image (mmte-cnn) GGUF'
            '${rejected.isText ? ', or use "Pick GGUF text model" for chat' : ''}.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final imageInfo = info;
    setState(() => _enterImageMode(file.bytes, file.name, imageInfo));
  }

  /// Enter image mode with the GGUF handed over from the Train
  /// page, validating it through the image engine first — the
  /// same checks a picked GGUF file gets. Without an
  /// image-capable engine (or for bytes that do not validate),
  /// explain in the message list and leave the current bot
  /// untouched; never throws.
  void _enterExternalImageModel() {
    final bytes = widget.externalImageModelBytes;
    if (bytes == null) return;
    final name = widget.externalImageModelName ?? 'Image model.gguf';
    final engine = _imageEngine;
    if (engine == null) {
      _messages.add(
        _Message(
          'Image model (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
          'ဒီ install မှာ Rust engine မပါသေးလို့ train လုပ်ထားတဲ့ '
          'image model နဲ့ predict မရသေးပါ — GGUF file အဖြစ် '
          'သိမ်းထားနိုင်ပါတယ်။\n'
          'Predicting with the trained image model needs the Rust '
          'engine build, which is not in this install yet. '
          'You can still save it as a GGUF file from the Train page.',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(bytes);
    } catch (_) {
      info = null;
    }
    if (info == null || !info.isImage) {
      String? detail;
      try {
        detail = engine.modelInfoError(bytes);
      } catch (_) {
        detail = null;
      }
      _messages.add(
        _Message(
          '"$name" ကို ဖွင့်မရပါ။ Could not load the trained model '
          '"$name"${detail != null ? ': $detail' : ''}',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    _enterImageMode(bytes, name, info);
  }

  /// Leave image mode and return to the MLP feature bot,
  /// re-greeting with the current MLP model.
  void _exitImageMode() {
    setState(() {
      _imageModelBytes = null;
      _imageModelFileName = null;
      _imageModelInfo = null;
      _imageBusy = false;
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
    _scrollToBottom();
  }

  /// One image prediction round: pick an image, show it with a
  /// "predicting" bubble while the (synchronous) native decode
  /// + CNN run, then the prediction bubble with per-class
  /// probabilities — or a clear MY+EN error bubble.
  Future<void> _pickImageToPredict() async {
    final engine = _imageEngine;
    final bytes = _imageModelBytes;
    if (engine == null || bytes == null || _imageBusy) return;
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(
        extensions: const ['png', 'jpg', 'jpeg', 'pgm', 'ppm'],
      );
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick image: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    final thinking = _Message('စစ်နေပါတယ်… Predicting…', fromBot: true);
    setState(() {
      _imageBusy = true;
      _messages.add(
        _Message(file.name, fromBot: false, imageBytes: file.bytes),
      );
      _messages.add(thinking);
    });
    _scrollToBottom();
    // Let the bubbles paint before the synchronous native call
    // blocks this isolate for decode + prediction.
    await Future<void>.delayed(const Duration(milliseconds: 50));
    RustImagePredictResult result;
    try {
      result = engine.predictImage(bytes, file.bytes);
    } catch (e) {
      result = RustImagePredictResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _imageBusy = false;
      _messages.remove(thinking);
      if (result.error != null) {
        _messages.add(
          _Message(
            'Predict မရပါ။ Could not predict this image: ${result.error}',
            fromBot: true,
          ),
        );
      } else {
        _messages.add(
          _Message(
            'Prediction: ${result.predicted}',
            fromBot: true,
            probabilities: [
              for (var i = 0; i < result.classes.length; i++)
                (result.classes[i], result.probabilities[i]),
            ],
          ),
        );
      }
    });
    _scrollToBottom();
  }

  /// Enter audio prediction mode with validated GGUF [bytes],
  /// leaving text chat / image mode if active. Mutates state
  /// directly (callers in initState/didUpdateWidget rely on
  /// that; the picker wraps it in setState).
  void _enterAudioMode(Uint8List bytes, String name, RustModelInfo info) {
    _textModelBytes = null;
    _textModelFileName = null;
    _textModelInfo = null;
    _chatBusy = false;
    _imageModelBytes = null;
    _imageModelFileName = null;
    _imageModelInfo = null;
    _imageBusy = false;
    _clearForecastMode();
    _clearEnsembleMode();
    _audioModelBytes = bytes;
    _audioModelFileName = name;
    _audioModelInfo = info;
    _audioBusy = false;
    _messages.clear();
    _answers.clear();
    _messages.add(
      _Message(
        'မင်္ဂလာပါ! Hello, I am the $name audio bot.\n'
        '${info.classes.isEmpty ? '' : 'Classes: ${info.classes.join(', ')}\n'}'
        '.wav ဖိုင်တစ်ခု ရွေးပြီး စစ်ပါ။ '
        'Pick a .wav file and I will predict its class.',
        fromBot: true,
      ),
    );
    _scrollToBottom();
  }

  /// "Pick GGUF audio model": with an audio-capable engine,
  /// pick the file, validate it really is an audio model, and
  /// enter audio mode. Without one, explain (MY+EN) and leave
  /// the current bot untouched.
  Future<void> _pickGgufAudioModel() async {
    final engine = _audioEngine;
    if (engine == null) {
      setState(() {
        _messages.add(
          _Message(
            'Audio model (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
            'ဒီ install မှာ Rust engine မပါသေးလို့ audio model '
            'သုံးမရသေးပါ — အောက်က MLP bot ကို ဆက်သုံးနိုင်ပါတယ်။\n'
            'Audio prediction with a GGUF model needs the Rust '
            'engine build, which is not in this install yet. '
            'The MLP bot below still works.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['gguf']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick GGUF file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    if (!isGgufBytes(file.bytes)) {
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က GGUF file မဟုတ်ပါ။ '
            '"${file.name}" is not a GGUF file — pick a .gguf audio '
            'model exported by mm-ai-train (train-audio / export).',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(file.bytes);
    } catch (_) {
      info = null;
    }
    if (!mounted) return;
    if (info == null) {
      String? detail;
      try {
        detail = engine.modelInfoError(file.bytes);
      } catch (_) {
        detail = null;
      }
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" ကို ဖွင့်မရပါ။ Could not load "${file.name}"'
            '${detail != null ? ': $detail' : ''}',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    if (!info.isAudio) {
      final rejected = info;
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က ${rejected.kind} model ဖြစ်လို့ audio '
            'predict မရပါ။ Audio GGUF ကို ရွေးပါ။\n'
            '"${file.name}" is a ${rejected.kind} model '
            '(${rejected.architecture}), not an audio model — '
            'pick an audio GGUF'
            '${rejected.isText ? ', or use "Pick GGUF text model" for chat' : ''}'
            '${rejected.isImage ? ', or use "Pick GGUF image model"' : ''}.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final audioInfo = info;
    setState(() => _enterAudioMode(file.bytes, file.name, audioInfo));
  }

  /// Enter audio mode with the GGUF handed over from the Train
  /// page, validating it through the audio engine first — the
  /// same checks a picked GGUF file gets. Without an
  /// audio-capable engine (or for bytes that do not validate),
  /// explain in the message list and leave the current bot
  /// untouched; never throws.
  void _enterExternalAudioModel() {
    final bytes = widget.externalAudioModelBytes;
    if (bytes == null) return;
    final name = widget.externalAudioModelName ?? 'Audio model.gguf';
    final engine = _audioEngine;
    if (engine == null) {
      _messages.add(
        _Message(
          'Audio model (GGUF) အတွက် Rust engine build လိုပါတယ်။ '
          'ဒီ install မှာ Rust engine မပါသေးလို့ train လုပ်ထားတဲ့ '
          'audio model နဲ့ predict မရသေးပါ — GGUF file အဖြစ် '
          'သိမ်းထားနိုင်ပါတယ်။\n'
          'Predicting with the trained audio model needs the Rust '
          'engine build, which is not in this install yet. '
          'You can still save it as a GGUF file from the Train page.',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(bytes);
    } catch (_) {
      info = null;
    }
    if (info == null || !info.isAudio) {
      String? detail;
      try {
        detail = engine.modelInfoError(bytes);
      } catch (_) {
        detail = null;
      }
      _messages.add(
        _Message(
          '"$name" ကို ဖွင့်မရပါ။ Could not load the trained model '
          '"$name"${detail != null ? ': $detail' : ''}',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    _enterAudioMode(bytes, name, info);
  }

  /// Leave audio mode and return to the MLP feature bot,
  /// re-greeting with the current MLP model.
  void _exitAudioMode() {
    setState(() {
      _clearAudioMode();
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
    _scrollToBottom();
  }

  /// One audio prediction round: pick a .wav, show its name
  /// with a "predicting" bubble while the (synchronous) native
  /// decode + classifier run, then the prediction bubble with
  /// per-class probabilities — or a clear MY+EN error bubble.
  Future<void> _pickWavToPredict() async {
    final engine = _audioEngine;
    final bytes = _audioModelBytes;
    if (engine == null || bytes == null || _audioBusy) return;
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['wav', 'flac']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick .wav file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    final thinking = _Message('စစ်နေပါတယ်… Predicting…', fromBot: true);
    setState(() {
      _audioBusy = true;
      _messages.add(_Message(file.name, fromBot: false));
      _messages.add(thinking);
    });
    _scrollToBottom();
    // Let the bubbles paint before the synchronous native call
    // blocks this isolate for decode + prediction.
    await Future<void>.delayed(const Duration(milliseconds: 50));
    RustAudioPredictResult result;
    try {
      result = engine.predictAudio(bytes, file.bytes);
    } catch (e) {
      result = RustAudioPredictResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _audioBusy = false;
      _messages.remove(thinking);
      if (result.error != null) {
        _messages.add(
          _Message(
            'Predict မရပါ။ Could not predict this audio: ${result.error}',
            fromBot: true,
          ),
        );
      } else {
        _messages.add(
          _Message(
            'Prediction: ${result.label}',
            fromBot: true,
            probabilities: [
              for (var i = 0; i < result.classes.length; i++)
                (result.classes[i], result.probabilities[i]),
            ],
          ),
        );
      }
    });
    _scrollToBottom();
  }

  /// Greeting for forecast mode, naming the window/horizon
  /// when the model info carries them.
  String _forecastGreeting(String name, RustModelInfo? info) {
    final window = info?.window;
    final horizon = info?.horizon;
    final shape = (window != null && horizon != null)
        ? 'Window $window past values → forecast $horizon next values.\n'
        : '';
    if (info != null && info.isMultivariateForecast) {
      final target = info.target ?? info.columns.first;
      return 'မင်္ဂလာပါ! Hello, I am the $name forecast bot.\n'
          '$shape'
          'Columns: ${info.columns.join(', ')} · target: $target\n'
          'Row တစ်ကြောင်းစီမှာ ${info.columns.join(', ')} '
          'အစဉ်အတိုင်း တန်ဖိုးတွေ ထည့်ပါ။ '
          'Type one row per line with values in '
          '${info.columns.join(', ')} order below, then tap Predict.';
    }
    return 'မင်္ဂလာပါ! Hello, I am the $name forecast bot.\n'
        '$shape'
        'နောက်ဆုံး တန်ဖိုးတွေကို ကော်မာခြားပြီး ထည့်ပါ။ '
        'Type the recent values comma-separated below, then '
        'tap Predict.';
  }

  /// Enter forecast prediction mode with validated GGUF
  /// [bytes], leaving the other modes if active. Mutates state
  /// directly (callers in initState/didUpdateWidget rely on
  /// that; the picker wraps it in setState).
  void _enterForecastMode(Uint8List bytes, String name, RustModelInfo info) {
    _textModelBytes = null;
    _textModelFileName = null;
    _textModelInfo = null;
    _chatBusy = false;
    _imageModelBytes = null;
    _imageModelFileName = null;
    _imageModelInfo = null;
    _imageBusy = false;
    _clearAudioMode();
    _clearEnsembleMode();
    _forecastModelBytes = bytes;
    _forecastModelFileName = name;
    _forecastModelInfo = info;
    _forecastBusy = false;
    _forecastValuesController.clear();
    _messages.clear();
    _answers.clear();
    _messages.add(_Message(_forecastGreeting(name, info), fromBot: true));
    _scrollToBottom();
  }

  /// Honest no-engine message for forecast prediction: there
  /// is no fake Dart forecast fallback.
  void _forecastUnavailableMessage({required bool trained}) {
    _messages.add(
      _Message(
        'Forecast predict ရန် Rust engine build လိုပါတယ်။ '
        'ဒီ install မှာ Rust engine မပါသေးလို့ forecast model '
        'နဲ့ predict မရသေးပါ'
        '${trained ? ' — GGUF file အဖြစ် သိမ်းထားနိုင်ပါတယ်' : ' — အောက်က MLP bot ကို ဆက်သုံးနိုင်ပါတယ်'}။\n'
        'Forecast prediction with a GGUF model needs the Rust '
        'engine build, which is not in this install yet. '
        '${trained ? 'You can still save it as a GGUF file from the Train page.' : 'The MLP bot below still works.'}',
        fromBot: true,
      ),
    );
    _scrollToBottom();
  }

  /// "Pick GGUF forecast model": with a forecast-capable
  /// engine, pick the file, validate it really is a forecast
  /// model, and enter forecast mode. Without one, explain
  /// (MY+EN) and leave the current bot untouched.
  Future<void> _pickGgufForecastModel() async {
    final engine = _forecastEngine;
    if (engine == null) {
      setState(() => _forecastUnavailableMessage(trained: false));
      return;
    }
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['gguf']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick GGUF file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    if (!isGgufBytes(file.bytes)) {
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က GGUF file မဟုတ်ပါ။ '
            '"${file.name}" is not a GGUF file — pick a .gguf forecast '
            'model exported by mm-ai-train (train-forecast / export).',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(file.bytes);
    } catch (_) {
      info = null;
    }
    if (!mounted) return;
    if (info == null) {
      String? detail;
      try {
        detail = engine.modelInfoError(file.bytes);
      } catch (_) {
        detail = null;
      }
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" ကို ဖွင့်မရပါ။ Could not load "${file.name}"'
            '${detail != null ? ': $detail' : ''}',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    if (!info.isForecast) {
      final rejected = info;
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က ${rejected.kind} model ဖြစ်လို့ forecast '
            'predict မရပါ။ Forecast (mmte-forecast) GGUF ကို ရွေးပါ။\n'
            '"${file.name}" is a ${rejected.kind} model '
            '(${rejected.architecture}), not a forecast model — '
            'pick a forecast (mmte-forecast) GGUF'
            '${rejected.isText ? ', or use "Pick GGUF text model" for chat' : ''}'
            '${rejected.isImage ? ', or use "Pick GGUF image model"' : ''}'
            '${rejected.isAudio ? ', or use "Pick GGUF audio model"' : ''}.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final forecastInfo = info;
    setState(() => _enterForecastMode(file.bytes, file.name, forecastInfo));
  }

  /// Enter forecast mode with the GGUF handed over from the
  /// Train page / library, validating it through the forecast
  /// engine first — the same checks a picked GGUF file gets.
  /// Without a forecast-capable engine (or for bytes that do
  /// not validate), explain in the message list and leave the
  /// current bot untouched; never throws.
  void _enterExternalForecastModel() {
    final bytes = widget.externalForecastModelBytes;
    if (bytes == null) return;
    final name = widget.externalForecastModelName ?? 'Forecast model.gguf';
    final engine = _forecastEngine;
    if (engine == null) {
      _forecastUnavailableMessage(trained: true);
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(bytes);
    } catch (_) {
      info = null;
    }
    if (info == null || !info.isForecast) {
      String? detail;
      try {
        detail = engine.modelInfoError(bytes);
      } catch (_) {
        detail = null;
      }
      _messages.add(
        _Message(
          '"$name" ကို ဖွင့်မရပါ။ Could not load the forecast model '
          '"$name"${detail != null ? ': $detail' : ''}',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    _enterForecastMode(bytes, name, info);
  }

  /// Leave forecast mode and return to the MLP feature bot,
  /// re-greeting with the current MLP model.
  void _exitForecastMode() {
    setState(() {
      _clearForecastMode();
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
    _scrollToBottom();
  }

  /// One forecast prediction round. Univariate models: parse
  /// the recent values typed comma/space/newline-separated.
  /// Multi-column models (metadata `columns` > 1): parse one
  /// row per line, values in column order, and predict through
  /// the row interface — an engine without row support gets an
  /// honest MY+EN message, never a one-column fallback. Bad
  /// input = a clear MY+EN message and the engine is not
  /// called. The prediction itself only runs in Rust.
  Future<void> _predictForecast() async {
    final engine = _forecastEngine;
    final bytes = _forecastModelBytes;
    if (engine == null || bytes == null || _forecastBusy) return;
    final info = _forecastModelInfo;
    final multivariate = info != null && info.isMultivariateForecast;
    final window = info?.window;
    final text = _forecastValuesController.text;
    List<double> values = const [];
    List<List<double>> rows = const [];
    String? error;
    if (multivariate) {
      try {
        rows = parseForecastRows(
          text,
          columnCount: info.columns.length,
          columns: info.columns,
        );
      } on FormatException catch (e) {
        error = 'Row တွေ စစ်ပါ။ Check the rows: ${e.message}';
      }
      if (error == null && rows.isEmpty) {
        error =
            'နောက်ဆုံး row တွေ အရင် ထည့်ပါ။ '
            'Type the recent rows first, one row per line '
            '(${info.columns.join(', ')} per row'
            '${window != null ? ', at least $window rows' : ''}).';
      } else if (error == null && window != null && rows.length < window) {
        error =
            'Row ${rows.length} ကြောင်းပဲ ရှိပါတယ် — ဒီ model က '
            'နောက်ဆုံး $window ကြောင်း လိုပါတယ်။ '
            'Only ${rows.length} row(s) — this model needs '
            'the last $window rows (its window).';
      } else if (error == null && engine is! MultivariateForecastEngine) {
        error =
            'ဒီ multi-column forecast model ကို predict ရန် '
            'engine အသစ် လိုပါတယ်။ '
            'This multi-column forecast model '
            '(${info.columns.join(', ')}) needs a newer Rust '
            'engine build with row prediction — this install '
            'cannot predict it, and no single-column guess was made.';
      }
    } else {
      final tokens = text
          .split(RegExp(r'[,\s;]+'))
          .where((t) => t.isNotEmpty)
          .toList();
      final parsed = <double>[];
      String? badToken;
      for (final token in tokens) {
        final value = double.tryParse(token);
        if (value == null || !value.isFinite) {
          badToken = token;
          break;
        }
        parsed.add(value);
      }
      values = parsed;
      if (badToken != null) {
        error =
            '"$badToken" က ကိန်းဂဏန်း မဟုတ်ပါ။ '
            '"$badToken" is not a number — type recent values '
            'separated by commas, e.g. 12, 15, 14, 18.';
      } else if (values.isEmpty) {
        error =
            'နောက်ဆုံး တန်ဖိုးတွေ အရင် ထည့်ပါ။ '
            'Type the recent values first, comma-separated'
            '${window != null ? ' (at least $window values)' : ''}.';
      } else if (window != null && values.length < window) {
        error =
            'တန်ဖိုး ${values.length} ခုပဲ ရှိပါတယ် — ဒီ model က '
            'နောက်ဆုံး $window ခု လိုပါတယ်။ '
            'Only ${values.length} value(s) — this model needs '
            'the last $window values (its window).';
      }
    }
    if (error != null) {
      setState(() {
        _messages.add(_Message(error!, fromBot: true));
      });
      _scrollToBottom();
      return;
    }
    final thinking = _Message('ခန့်မှန်းနေပါတယ်… Predicting…', fromBot: true);
    setState(() {
      _forecastBusy = true;
      _messages.add(
        _Message(
          multivariate
              ? text.trim()
              : values.map((v) => v.toString()).join(', '),
          fromBot: false,
        ),
      );
      _messages.add(thinking);
    });
    _scrollToBottom();
    // Let the bubbles paint before the synchronous native call
    // blocks this isolate for prediction.
    await Future<void>.delayed(const Duration(milliseconds: 50));
    RustForecastPredictResult result;
    try {
      result = multivariate
          ? (engine as MultivariateForecastEngine).predictForecastRows(
              bytes,
              rows,
            )
          : engine.predictForecast(bytes, values);
      // A reply echoing different columns than the model
      // metadata is not this model's forecast; say so.
      if (multivariate &&
          result.error == null &&
          result.columns.isNotEmpty &&
          result.columns.join(',') != info.columns.join(',')) {
        result = RustForecastPredictResult.failure(
          'engine replied for columns ${result.columns.join(', ')}, '
          'not this model\'s ${info.columns.join(', ')}',
        );
      }
    } catch (e) {
      result = RustForecastPredictResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _forecastBusy = false;
      _messages.remove(thinking);
      if (result.error != null) {
        _messages.add(
          _Message(
            'Predict မရပါ။ Could not forecast: ${result.error}',
            fromBot: true,
          ),
        );
      } else {
        final lines = [
          for (var i = 0; i < result.forecast.length; i++)
            '${i + 1}. ${result.forecast[i].toStringAsFixed(4)}',
        ];
        _messages.add(
          _Message(
            'Forecast (next ${result.horizon} values):\n'
            '${lines.join('\n')}',
            fromBot: true,
          ),
        );
      }
    });
    _scrollToBottom();
  }

  /// Greeting for ensemble mode, naming members/features
  /// when the model info carries them.
  String _ensembleGreeting(String name, RustModelInfo? info) {
    final members = info?.members;
    final features = info?.features ?? const <String>[];
    return 'မင်္ဂလာပါ! Hello, I am the $name ensemble bot.\n'
        '${members != null ? '$members member models, averaged. ' : ''}'
        '${features.isEmpty ? '' : 'Features: ${features.join(', ')}\n'}'
        'Feature တန်ဖိုးတွေကို ကော်မာခြားပြီး ထည့်ပါ။ '
        'Type the feature values comma-separated below'
        '${features.isEmpty ? '' : ' (${features.join(', ')} order)'}, '
        'then tap Predict.';
  }

  /// Enter ensemble prediction mode with validated GGUF
  /// [bytes], leaving the other modes if active. Mutates
  /// state directly (callers in initState/didUpdateWidget
  /// rely on that; the picker wraps it in setState).
  void _enterEnsembleMode(Uint8List bytes, String name, RustModelInfo info) {
    _textModelBytes = null;
    _textModelFileName = null;
    _textModelInfo = null;
    _chatBusy = false;
    _imageModelBytes = null;
    _imageModelFileName = null;
    _imageModelInfo = null;
    _imageBusy = false;
    _clearAudioMode();
    _clearForecastMode();
    _ensembleModelBytes = bytes;
    _ensembleModelFileName = name;
    _ensembleModelInfo = info;
    _ensembleBusy = false;
    _ensembleValuesController.clear();
    _messages.clear();
    _answers.clear();
    _messages.add(_Message(_ensembleGreeting(name, info), fromBot: true));
    _scrollToBottom();
  }

  /// Honest no-engine message for ensemble prediction: there
  /// is no fake Dart ensemble fallback (one member's answer
  /// is not the bundle's averaged answer).
  void _ensembleUnavailableMessage({required bool trained}) {
    _messages.add(
      _Message(
        'Ensemble predict ရန် Rust engine build လိုပါတယ်။ '
        'ဒီ install မှာ Rust engine မပါသေးလို့ ensemble model '
        'နဲ့ predict မရသေးပါ'
        '${trained ? ' — GGUF file အဖြစ် သိမ်းထားနိုင်ပါတယ်' : ' — အောက်က MLP bot ကို ဆက်သုံးနိုင်ပါတယ်'}။\n'
        'Ensemble prediction with a GGUF bundle needs the Rust '
        'engine build, which is not in this install yet. '
        '${trained ? 'You can still save it as a GGUF file from the Train page.' : 'The MLP bot below still works.'}',
        fromBot: true,
      ),
    );
    _scrollToBottom();
  }

  /// "Pick GGUF ensemble model": with an ensemble-capable
  /// engine, pick the file, validate it really is an
  /// ensemble bundle, and enter ensemble mode. Without one,
  /// explain (MY+EN) and leave the current bot untouched.
  Future<void> _pickGgufEnsembleModel() async {
    final engine = _ensembleEngine;
    if (engine == null) {
      setState(() => _ensembleUnavailableMessage(trained: false));
      return;
    }
    final PickedBytesFile? picked;
    try {
      picked = await widget.pickBytesFile(extensions: const ['gguf']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not pick GGUF file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    if (!isGgufBytes(file.bytes)) {
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က GGUF file မဟုတ်ပါ။ '
            '"${file.name}" is not a GGUF file — pick a .gguf '
            'ensemble bundle exported by mm-ai-train '
            '(train --ensemble).',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(file.bytes);
    } catch (_) {
      info = null;
    }
    if (!mounted) return;
    if (info == null) {
      String? detail;
      try {
        detail = engine.modelInfoError(file.bytes);
      } catch (_) {
        detail = null;
      }
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" ကို ဖွင့်မရပါ။ Could not load "${file.name}"'
            '${detail != null ? ': $detail' : ''}',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    if (!info.isEnsemble) {
      final rejected = info;
      setState(() {
        _messages.add(
          _Message(
            '"${file.name}" က ${rejected.kind} model ဖြစ်လို့ ensemble '
            'predict မရပါ။ Ensemble (mmte-ensemble) GGUF ကို ရွေးပါ။\n'
            '"${file.name}" is a ${rejected.kind} model '
            '(${rejected.architecture}), not an ensemble bundle — '
            'pick an ensemble (mmte-ensemble) GGUF'
            '${rejected.isText ? ', or use "Pick GGUF text model" for chat' : ''}'
            '${rejected.isImage ? ', or use "Pick GGUF image model"' : ''}'
            '${rejected.isAudio ? ', or use "Pick GGUF audio model"' : ''}'
            '${rejected.isForecast ? ', or use "Pick GGUF forecast model"' : ''}.',
            fromBot: true,
          ),
        );
      });
      _scrollToBottom();
      return;
    }
    final ensembleInfo = info;
    setState(() => _enterEnsembleMode(file.bytes, file.name, ensembleInfo));
  }

  /// Enter ensemble mode with the GGUF bundle handed over
  /// from the Train page, validating it through the ensemble
  /// engine first — the same checks a picked GGUF file gets.
  /// Without an ensemble-capable engine (or for bytes that do
  /// not validate), explain in the message list and leave
  /// the current bot untouched; never throws.
  void _enterExternalEnsembleModel() {
    final bytes = widget.externalEnsembleModelBytes;
    if (bytes == null) return;
    final name = widget.externalEnsembleModelName ?? 'Ensemble model.gguf';
    final engine = _ensembleEngine;
    if (engine == null) {
      _ensembleUnavailableMessage(trained: true);
      return;
    }
    RustModelInfo? info;
    try {
      info = engine.modelInfo(bytes);
    } catch (_) {
      info = null;
    }
    if (info == null || !info.isEnsemble) {
      String? detail;
      try {
        detail = engine.modelInfoError(bytes);
      } catch (_) {
        detail = null;
      }
      _messages.add(
        _Message(
          '"$name" ကို ဖွင့်မရပါ။ Could not load the ensemble model '
          '"$name"${detail != null ? ': $detail' : ''}',
          fromBot: true,
        ),
      );
      _scrollToBottom();
      return;
    }
    _enterEnsembleMode(bytes, name, info);
  }

  /// Leave ensemble mode and return to the MLP feature bot,
  /// re-greeting with the current MLP model.
  void _exitEnsembleMode() {
    setState(() {
      _clearEnsembleMode();
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
    _scrollToBottom();
  }

  /// One ensemble prediction round: parse the feature values
  /// typed comma/space-separated, check the count against
  /// the bundle's feature list when known, and predict in
  /// Rust (every member averaged). Bad input = a clear MY+EN
  /// message and the engine is not called.
  Future<void> _predictEnsemble() async {
    final engine = _ensembleEngine;
    final bytes = _ensembleModelBytes;
    if (engine == null || bytes == null || _ensembleBusy) return;
    final features = _ensembleModelInfo?.features ?? const <String>[];
    final text = _ensembleValuesController.text;
    final tokens = text
        .split(RegExp(r'[,\s;]+'))
        .where((t) => t.isNotEmpty)
        .toList();
    final values = <double>[];
    String? badToken;
    for (final token in tokens) {
      final value = double.tryParse(token);
      if (value == null || !value.isFinite) {
        badToken = token;
        break;
      }
      values.add(value);
    }
    String? error;
    if (badToken != null) {
      error =
          '"$badToken" က ကိန်းဂဏန်း မဟုတ်ပါ။ '
          '"$badToken" is not a number — type feature values '
          'separated by commas'
          '${features.isEmpty ? '' : ' (${features.join(', ')})'}.';
    } else if (values.isEmpty) {
      error =
          'Feature တန်ဖိုးတွေ အရင် ထည့်ပါ။ '
          'Type the feature values first, comma-separated'
          '${features.isEmpty ? '' : ' (${features.join(', ')})'}.';
    } else if (features.isNotEmpty && values.length != features.length) {
      error =
          'တန်ဖိုး ${values.length} ခု ထည့်ထားပါတယ် — ဒီ ensemble က '
          '${features.length} ခု လိုပါတယ် (${features.join(', ')})။ '
          'You typed ${values.length} value(s) — this ensemble '
          'needs ${features.length} (${features.join(', ')}).';
    }
    if (error != null) {
      setState(() {
        _messages.add(_Message(error!, fromBot: true));
      });
      _scrollToBottom();
      return;
    }
    final thinking = _Message('ခန့်မှန်းနေပါတယ်… Predicting…', fromBot: true);
    setState(() {
      _ensembleBusy = true;
      _messages.add(
        _Message(values.map((v) => v.toString()).join(', '), fromBot: false),
      );
      _messages.add(thinking);
    });
    _scrollToBottom();
    // Let the bubbles paint before the synchronous native call
    // blocks this isolate for prediction.
    await Future<void>.delayed(const Duration(milliseconds: 50));
    RustEnsemblePredictResult result;
    try {
      result = engine.predictEnsemble(bytes, values);
      // A reply whose class/output names contradict the
      // bundle metadata is not this bundle's prediction.
      final info = _ensembleModelInfo;
      if (result.error == null && info != null) {
        if (result.isClassification &&
            info.classes.isNotEmpty &&
            result.classes.join(',') != info.classes.join(',')) {
          result = RustEnsemblePredictResult.failure(
            'engine replied for classes ${result.classes.join(', ')}, '
            'not this bundle\'s ${info.classes.join(', ')}',
          );
        } else if (!result.isClassification &&
            info.outputs.isNotEmpty &&
            result.outputNames.join(',') != info.outputs.join(',')) {
          result = RustEnsemblePredictResult.failure(
            'engine replied for outputs '
            '${result.outputNames.join(', ')}, not this '
            'bundle\'s ${info.outputs.join(', ')}',
          );
        }
      }
    } catch (e) {
      result = RustEnsemblePredictResult.failure('$e');
    }
    if (!mounted) return;
    setState(() {
      _ensembleBusy = false;
      _messages.remove(thinking);
      if (result.error != null) {
        _messages.add(
          _Message(
            'Predict မရပါ။ Could not predict with the ensemble: '
            '${result.error}',
            fromBot: true,
          ),
        );
      } else if (result.isClassification) {
        _messages.add(
          _Message(
            'Prediction: ${result.predicted} '
            '(${result.members} members averaged)',
            fromBot: true,
            probabilities: [
              for (var i = 0; i < result.classes.length; i++)
                (result.classes[i], result.probabilities[i]),
            ],
          ),
        );
      } else {
        final lines = [
          for (var i = 0; i < result.outputs.length; i++)
            '${result.outputNames[i]} = '
                '${result.outputs[i].toStringAsFixed(4)}',
        ];
        _messages.add(
          _Message(
            'Prediction (${result.members} members averaged): '
            '${lines.join(', ')}',
            fromBot: true,
          ),
        );
      }
    });
    _scrollToBottom();
  }

  /// Leave text chat mode and return to the MLP feature bot,
  /// re-greeting with the current MLP model.
  void _exitChatMode() {
    setState(() {
      _textModelBytes = null;
      _textModelFileName = null;
      _textModelInfo = null;
      _chatBusy = false;
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
    _scrollToBottom();
  }

  void _restart() {
    if (_ensembleMode) {
      final name = _ensembleModelFileName ?? 'ensemble model';
      setState(() {
        _messages.clear();
        _messages.add(
          _Message(_ensembleGreeting(name, _ensembleModelInfo), fromBot: true),
        );
      });
      return;
    }
    if (_forecastMode) {
      final name = _forecastModelFileName ?? 'forecast model';
      setState(() {
        _messages.clear();
        _messages.add(
          _Message(_forecastGreeting(name, _forecastModelInfo), fromBot: true),
        );
      });
      return;
    }
    if (_audioMode) {
      final name = _audioModelFileName ?? 'audio model';
      final info = _audioModelInfo;
      setState(() {
        _messages.clear();
        _messages.add(
          _Message(
            'မင်္ဂလာပါ! Hello, I am the $name audio bot.\n'
            '${info == null || info.classes.isEmpty ? '' : 'Classes: ${info.classes.join(', ')}\n'}'
            '.wav ဖိုင်တစ်ခု ရွေးပြီး စစ်ပါ။ '
            'Pick a .wav file and I will predict its class.',
            fromBot: true,
          ),
        );
      });
      return;
    }
    if (_imageMode) {
      final name = _imageModelFileName ?? 'image model';
      final info = _imageModelInfo;
      setState(() {
        _messages.clear();
        _messages.add(
          _Message(
            'မင်္ဂလာပါ! Hello, I am the $name image bot.\n'
            '${info == null || info.classes.isEmpty ? '' : 'Classes: ${info.classes.join(', ')}\n'}'
            'ပုံတစ်ပုံ ရွေးပြီး စစ်ပါ။ '
            'Pick an image and I will predict its class.',
            fromBot: true,
          ),
        );
      });
      return;
    }
    if (_chatMode) {
      final name = _textModelFileName ?? 'text model';
      setState(() {
        _messages.clear();
        _messages.add(
          _Message(
            'မင်္ဂလာပါ! Hello, I am the $name text bot.\n'
            'မေးခွန်း မေးပါ။ Ask me a question.',
            fromBot: true,
          ),
        );
      });
      return;
    }
    setState(() {
      _messages.clear();
      _answers.clear();
      _greetedModel = null;
      _maybeGreet();
    });
  }

  Future<void> _importJson() async {
    final controller = TextEditingController();
    final result = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Import model JSON'),
        content: SizedBox(
          width: 560,
          child: TextField(
            controller: controller,
            maxLines: 10,
            decoration: const InputDecoration(
              hintText: 'Paste exported model JSON here',
              border: OutlineInputBorder(),
            ),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, controller.text),
            child: const Text('Import'),
          ),
        ],
      ),
    );
    if (result == null || result.trim().isEmpty) return;
    try {
      final model = MmModel.fromJsonString(result);
      setState(() => _pickedModelFileName = null);
      if (_chatMode) _exitChatMode(); // imported MLP takes over the bot
      if (_imageMode) _exitImageMode();
      if (_audioMode) _exitAudioMode();
      if (_forecastMode) _exitForecastMode();
      if (_ensembleMode) _exitEnsembleMode();
      widget.onImportModel(model, 'Imported model');
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Import failed: $e')));
      }
    }
  }

  Future<void> _pickModelJson() async {
    final PickedTextFile? picked;
    try {
      picked = await widget.pickTextFile(extensions: const ['json']);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Could not pick model file: $e')),
        );
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    try {
      final model = MmModel.fromJsonString(file.text);
      setState(() => _pickedModelFileName = file.name);
      if (_chatMode) _exitChatMode(); // imported MLP takes over the bot
      if (_imageMode) _exitImageMode();
      if (_audioMode) _exitAudioMode();
      if (_forecastMode) _exitForecastMode();
      if (_ensembleMode) _exitEnsembleMode();
      widget.onImportModel(model, 'Imported model (${file.name})');
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Import failed: $e')));
      }
    }
  }

  /// One reply-control slider: label + hint on the left, the
  /// current value on the right, slider below (48dp+ touch).
  Widget _samplingSlider({
    required String label,
    required String hint,
    required String valueLabel,
    required double value,
    required double min,
    required double max,
    required int divisions,
    required ValueChanged<double> onChanged,
  }) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(label, style: theme.textTheme.titleSmall),
                    Text(hint, style: theme.textTheme.bodySmall),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              Chip(label: Text(valueLabel)),
            ],
          ),
          Slider(
            value: value,
            min: min,
            max: max,
            divisions: divisions,
            label: valueLabel,
            onChanged: _chatBusy ? null : onChanged,
          ),
        ],
      ),
    );
  }

  /// Collapsible reply controls for text Q&A (temperature /
  /// top-k / top-p / repetition penalty). Defaults match the
  /// engine defaults (0.7 / 40 / 1.0 off / 1.0 off), so an
  /// untouched panel answers exactly as before. When the
  /// engine build cannot apply them, the subtitle and a note
  /// say a newer engine is needed and answers use defaults.
  Widget _replyControls() {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final supported = _samplingSupported;
    final options = _sampling;
    String fixed(double v) => v.toStringAsFixed(2);
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
      child: Card(
        margin: EdgeInsets.zero,
        child: ExpansionTile(
          leading: Icon(Icons.tune, color: scheme.primary),
          title: const Text('Reply controls'),
          subtitle: Text(
            supported
                ? 'Temperature '
                      '${fixed(options.temperature)} · top-k '
                      '${options.topK == 0 ? 'off' : options.topK} · '
                      'top-p ${options.topP >= 1.0 ? 'off' : fixed(options.topP)} · '
                      'repetition '
                      '${options.repetitionPenalty <= 1.0 ? 'off' : fixed(options.repetitionPenalty)}'
                : 'Engine အသစ် လိုပါတယ် — အဖြေတွေက default '
                      'အတိုင်းပဲ ထွက်ပါမယ်။ Needs a newer Rust '
                      'engine — answers use engine defaults.',
          ),
          children: [
            // Bounded + scrollable so expanding the controls
            // on a small phone never pushes the composer off
            // screen or overflows the column.
            ConstrainedBox(
              constraints: BoxConstraints(
                // Height-aware: small phones keep the composer
                // and message list on screen; taller screens
                // show more controls without scrolling.
                maxHeight: (MediaQuery.sizeOf(context).height - 620).clamp(
                  140.0,
                  340.0,
                ),
              ),
              child: SingleChildScrollView(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    if (!supported) ...[
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Icon(
                            Icons.info_outline,
                            color: scheme.onSurfaceVariant,
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              'ဒီ Rust engine build မှာ reply controls '
                              'မပါသေးလို့ slider တွေ ပြောင်းလည်း '
                              'အဖြေမှာ မသက်ရောက်ပါ — default အတိုင်းပဲ '
                              'ဖြေပါမယ်။\n'
                              'This Rust engine build has no reply '
                              'controls yet, so moving these sliders '
                              'does not change answers — the engine '
                              'defaults are used. A newer engine build '
                              'applies them.',
                              style: theme.textTheme.bodySmall,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                    ],
                    _samplingSlider(
                      label: 'Temperature',
                      hint:
                          'အပူချိန် — higher = more varied, 0 = most predictable',
                      valueLabel: fixed(options.temperature),
                      value: options.temperature,
                      min: 0,
                      max: 1.5,
                      divisions: 30,
                      onChanged: (v) => setState(
                        () => _sampling = options.copyWith(temperature: v),
                      ),
                    ),
                    _samplingSlider(
                      label: 'Top-k',
                      hint: 'အကောင်းဆုံး k ခုထဲကပဲ ရွေးပါ — 0 = off',
                      valueLabel: options.topK == 0
                          ? '0 (off)'
                          : '${options.topK}',
                      value: options.topK.toDouble(),
                      min: 0,
                      max: 100,
                      divisions: 100,
                      onChanged: (v) => setState(
                        () => _sampling = options.copyWith(topK: v.round()),
                      ),
                    ),
                    _samplingSlider(
                      label: 'Top-p',
                      hint: 'Nucleus cutoff — 1.00 = off',
                      valueLabel: options.topP >= 1.0
                          ? '1.00 (off)'
                          : fixed(options.topP),
                      value: options.topP,
                      min: 0.05,
                      max: 1.0,
                      divisions: 95,
                      onChanged: (v) =>
                          setState(() => _sampling = options.copyWith(topP: v)),
                    ),
                    _samplingSlider(
                      label: 'Repetition penalty',
                      hint: 'စကားထပ်တာ လျှော့ပါ — 1.00 = off',
                      valueLabel: options.repetitionPenalty <= 1.0
                          ? '1.00 (off)'
                          : fixed(options.repetitionPenalty),
                      value: options.repetitionPenalty,
                      min: 1.0,
                      max: 2.0,
                      divisions: 20,
                      onChanged: (v) => setState(
                        () =>
                            _sampling = options.copyWith(repetitionPenalty: v),
                      ),
                    ),
                    const SizedBox(height: 4),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        OutlinedButton.icon(
                          style: _minTouchStyle,
                          onPressed: (_chatBusy || options.isDefault)
                              ? null
                              : () => setState(
                                  () =>
                                      _sampling = ChatSamplingOptions.defaults,
                                ),
                          icon: const Icon(Icons.restart_alt),
                          label: const Text('Reset defaults'),
                        ),
                        Text(
                          'Defaults: temperature 0.70 · top-k 40 · '
                          'top-p 1.00 (off) · repetition 1.00 (off)',
                          style: theme.textTheme.bodySmall,
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final model = widget.model;
    final chatEngine = _chatEngine;
    final imageEngine = _imageEngine;
    final audioEngine = _audioEngine;
    final forecastEngine = _forecastEngine;
    final ensembleEngine = _ensembleEngine;
    // Engine chip names what will actually answer: the chat
    // engine in text mode, the image engine in image mode, else
    // the Rust predictor when loaded, else Dart.
    final engineLabel = (_ensembleMode && ensembleEngine != null)
        ? '${ensembleEngine.label} · ensemble'
        : (_forecastMode && forecastEngine != null)
        ? '${forecastEngine.label} · forecast'
        : (_audioMode && audioEngine != null)
        ? '${audioEngine.label} · audio'
        : (_imageMode && imageEngine != null)
        ? '${imageEngine.label} · image'
        : (_chatMode && chatEngine != null)
        ? '${chatEngine.label} · text chat'
        : _engine != null
        ? 'Rust engine ${_engine!.version}'
        : chatEngine != null
        ? chatEngine.label
        : imageEngine != null
        ? imageEngine.label
        : audioEngine != null
        ? audioEngine.label
        : forecastEngine != null
        ? forecastEngine.label
        : ensembleEngine != null
        ? ensembleEngine.label
        : 'Dart engine';
    final pageWidth = MediaQuery.sizeOf(context).width;
    final sidePadding = pageWidth > 992 ? (pageWidth - 960) / 2 : 0.0;
    return Padding(
      padding: EdgeInsets.symmetric(horizontal: sidePadding),
      child: Column(
        children: [
          // Compact header: a ListTile + wrapping button row ate most
          // of a small phone's height (message list down to a sliver),
          // so title/subtitle ellipsize and the controls are two fixed
          // rows — the two pick buttons side by side, the rest in a
          // horizontally scrolling row.
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 8, 4),
            child: Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: Theme.of(context).colorScheme.secondaryContainer,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Icon(
                    Icons.smart_toy,
                    color: Theme.of(context).colorScheme.onSecondaryContainer,
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        _ensembleMode
                            ? (_ensembleModelFileName ?? 'Ensemble model')
                            : _forecastMode
                            ? (_forecastModelFileName ?? 'Forecast model')
                            : _audioMode
                            ? (_audioModelFileName ?? 'Audio model')
                            : _imageMode
                            ? (_imageModelFileName ?? 'Image model')
                            : _chatMode
                            ? (_textModelFileName ?? 'Text model')
                            : widget.modelName,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context).textTheme.titleMedium,
                      ),
                      Text(
                        _ensembleMode
                            ? 'Ensemble prediction'
                                  '${_ensembleModelInfo?.members == null ? '' : ' · ${_ensembleModelInfo!.members} members'}'
                                  '${_ensembleModelInfo == null || _ensembleModelInfo!.features.isEmpty ? '' : ' · features: ${_ensembleModelInfo!.features.join(', ')}'}'
                            : _forecastMode
                            ? 'Forecast prediction'
                                  '${_forecastModelInfo?.window == null ? '' : ' · window ${_forecastModelInfo!.window}'}'
                                  '${_forecastModelInfo?.horizon == null ? '' : ' · horizon ${_forecastModelInfo!.horizon}'}'
                                  '${_forecastModelInfo == null || _forecastModelInfo!.columns.isEmpty ? '' : ' · columns: ${_forecastModelInfo!.columns.join(', ')}'}'
                            : _audioMode
                            ? 'Audio classification'
                                  '${_audioModelInfo == null || _audioModelInfo!.classes.isEmpty ? '' : ' · classes: ${_audioModelInfo!.classes.join(', ')}'}'
                            : _imageMode
                            ? 'Image classification'
                                  '${_imageModelInfo == null || _imageModelInfo!.classes.isEmpty ? '' : ' · classes: ${_imageModelInfo!.classes.join(', ')}'}'
                                  '${_imageModelInfo?.inputSize == null ? '' : ' · ${_imageModelInfo!.inputSize}×${_imageModelInfo!.inputSize} grayscale'}'
                            : _chatMode
                            ? 'Text Q&A · ${_textModelInfo?.name ?? 'tiny GPT text model'}'
                                  ' (${_textModelInfo?.architecture ?? 'mmte-gpt'})'
                            : model == null
                            ? (widget.loadError ?? 'Loading model…')
                            : '${model.taskName} · ${model.outputSpec} · features: ${model.featureNames.join(', ')}',
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                    ],
                  ),
                ),
                IconButton(
                  tooltip: 'Restart chat',
                  icon: const Icon(Icons.refresh),
                  onPressed:
                      (_chatMode ||
                          _imageMode ||
                          _audioMode ||
                          _forecastMode ||
                          _ensembleMode ||
                          model != null)
                      ? _restart
                      : null,
                ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
            child: Column(
              children: [
                Row(
                  children: [
                    Expanded(
                      child: OutlinedButton.icon(
                        style: _minTouchStyle,
                        onPressed: _pickModelJson,
                        icon: const Icon(Icons.folder_open),
                        label: const Text(
                          'Pick model JSON',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: OutlinedButton.icon(
                        style: _minTouchStyle,
                        onPressed: _chatBusy ? null : _pickGgufTextModel,
                        icon: const Icon(Icons.forum),
                        label: const Text(
                          'Pick GGUF text model',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                  ],
                ),
                SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  child: Row(
                    children: [
                      if (_chatMode)
                        TextButton.icon(
                          onPressed: _chatBusy ? null : _exitChatMode,
                          icon: const Icon(Icons.numbers),
                          label: const Text('Back to MLP bot'),
                        ),
                      if (_imageMode)
                        TextButton.icon(
                          onPressed: _imageBusy ? null : _exitImageMode,
                          icon: const Icon(Icons.numbers),
                          label: const Text('Back to MLP bot'),
                        ),
                      if (_audioMode)
                        TextButton.icon(
                          onPressed: _audioBusy ? null : _exitAudioMode,
                          icon: const Icon(Icons.numbers),
                          label: const Text('Back to MLP bot'),
                        ),
                      if (_forecastMode)
                        TextButton.icon(
                          onPressed: _forecastBusy ? null : _exitForecastMode,
                          icon: const Icon(Icons.numbers),
                          label: const Text('Back to MLP bot'),
                        ),
                      if (_ensembleMode)
                        TextButton.icon(
                          onPressed: _ensembleBusy ? null : _exitEnsembleMode,
                          icon: const Icon(Icons.numbers),
                          label: const Text('Back to MLP bot'),
                        ),
                      TextButton.icon(
                        onPressed:
                            (_chatBusy ||
                                _imageBusy ||
                                _audioBusy ||
                                _forecastBusy ||
                                _ensembleBusy)
                            ? null
                            : _pickGgufImageModel,
                        icon: const Icon(Icons.image),
                        label: const Text('Pick GGUF image model'),
                      ),
                      TextButton.icon(
                        onPressed:
                            (_chatBusy ||
                                _imageBusy ||
                                _audioBusy ||
                                _forecastBusy ||
                                _ensembleBusy)
                            ? null
                            : _pickGgufAudioModel,
                        icon: const Icon(Icons.graphic_eq),
                        label: const Text('Pick GGUF audio model'),
                      ),
                      TextButton.icon(
                        onPressed:
                            (_chatBusy ||
                                _imageBusy ||
                                _audioBusy ||
                                _forecastBusy ||
                                _ensembleBusy)
                            ? null
                            : _pickGgufForecastModel,
                        icon: const Icon(Icons.show_chart),
                        label: const Text('Pick GGUF forecast model'),
                      ),
                      TextButton.icon(
                        onPressed:
                            (_chatBusy ||
                                _imageBusy ||
                                _audioBusy ||
                                _forecastBusy ||
                                _ensembleBusy)
                            ? null
                            : _pickGgufEnsembleModel,
                        icon: const Icon(Icons.groups),
                        label: const Text('Pick GGUF ensemble model'),
                      ),
                      TextButton.icon(
                        onPressed: _importJson,
                        icon: const Icon(Icons.content_paste),
                        label: const Text('Paste model JSON'),
                      ),
                      const SizedBox(width: 8),
                      Chip(
                        avatar: Icon(
                          (_engine != null ||
                                  chatEngine != null ||
                                  imageEngine != null ||
                                  audioEngine != null ||
                                  forecastEngine != null ||
                                  ensembleEngine != null)
                              ? Icons.memory
                              : Icons.code,
                          size: 18,
                        ),
                        label: Text(engineLabel),
                      ),
                      if (_ensembleMode && _ensembleModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_ensembleModelFileName!),
                        ),
                      ] else if (_forecastMode &&
                          _forecastModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_forecastModelFileName!),
                        ),
                      ] else if (_audioMode && _audioModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_audioModelFileName!),
                        ),
                      ] else if (_imageMode && _imageModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_imageModelFileName!),
                        ),
                      ] else if (_chatMode && _textModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_textModelFileName!),
                        ),
                      ] else if (_pickedModelFileName != null) ...[
                        const SizedBox(width: 8),
                        Chip(
                          avatar: const Icon(Icons.description, size: 18),
                          label: Text(_pickedModelFileName!),
                        ),
                      ],
                    ],
                  ),
                ),
              ],
            ),
          ),
          const Divider(height: 1),
          Expanded(
            child:
                (model == null &&
                    !_chatMode &&
                    !_imageMode &&
                    !_audioMode &&
                    !_forecastMode &&
                    !_ensembleMode &&
                    _messages.isEmpty)
                ? _EmptyState(
                    icon: Icons.smart_toy,
                    title: widget.loadError ?? 'Loading bundled model…',
                    hint:
                        'Model တစ်ခု ရွေးပါ ဒါမှမဟုတ် Train page မှာ '
                        'train လုပ်ပါ။ Pick a model above, or train '
                        'one on the Train page.',
                  )
                : ListView.builder(
                    controller: _scrollController,
                    padding: const EdgeInsets.all(12),
                    itemCount: _messages.length,
                    itemBuilder: (context, i) => _bubble(context, _messages[i]),
                  ),
          ),
          if (_chatMode) _replyControls(),
          if (_ensembleMode)
            Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    child: TextField(
                      controller: _ensembleValuesController,
                      enabled: !_ensembleBusy,
                      minLines: 1,
                      maxLines: 3,
                      keyboardType: TextInputType.number,
                      textInputAction: TextInputAction.send,
                      decoration: InputDecoration(
                        labelText: 'Feature values (comma-separated)',
                        hintText:
                            (_ensembleModelInfo?.features.isNotEmpty ?? false)
                            ? '${_ensembleModelInfo!.features.join(', ')} '
                                  'in order, e.g. 1.2, 3.4'
                            : 'e.g. 1.2, 3.4',
                        border: const OutlineInputBorder(),
                      ),
                      onSubmitted: (_) => _predictEnsemble(),
                    ),
                  ),
                  const SizedBox(width: 8),
                  FilledButton.icon(
                    onPressed: _ensembleBusy ? null : _predictEnsemble,
                    icon: const Icon(Icons.groups),
                    label: Text(_ensembleBusy ? 'Predicting…' : 'Predict'),
                  ),
                ],
              ),
            )
          else if (_forecastMode)
            Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    child: TextField(
                      controller: _forecastValuesController,
                      enabled: !_forecastBusy,
                      minLines: 1,
                      maxLines:
                          (_forecastModelInfo?.isMultivariateForecast ?? false)
                          ? 6
                          : 3,
                      keyboardType:
                          (_forecastModelInfo?.isMultivariateForecast ?? false)
                          ? TextInputType.multiline
                          : TextInputType.number,
                      textInputAction: TextInputAction.send,
                      decoration: InputDecoration(
                        labelText:
                            (_forecastModelInfo?.isMultivariateForecast ??
                                false)
                            ? 'Recent rows (one row per line)'
                            : 'Recent values (comma-separated)',
                        hintText:
                            (_forecastModelInfo?.isMultivariateForecast ??
                                false)
                            ? '${_forecastModelInfo!.columns.join(', ')} '
                                  'per line'
                                  '${_forecastModelInfo!.window == null ? '' : ' — last ${_forecastModelInfo!.window} rows'}'
                            : _forecastModelInfo?.window != null
                            ? 'Last ${_forecastModelInfo!.window} values, e.g. 12, 15, 14, …'
                            : 'e.g. 12, 15, 14, 18, …',
                        border: const OutlineInputBorder(),
                      ),
                      onSubmitted: (_) => _predictForecast(),
                    ),
                  ),
                  const SizedBox(width: 8),
                  FilledButton.icon(
                    onPressed: _forecastBusy ? null : _predictForecast,
                    icon: const Icon(Icons.show_chart),
                    label: Text(_forecastBusy ? 'Predicting…' : 'Predict'),
                  ),
                ],
              ),
            )
          else if (_audioMode)
            Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: _audioBusy ? null : _pickWavToPredict,
                      icon: const Icon(Icons.audio_file),
                      label: Text(
                        _audioBusy
                            ? 'Predicting…'
                            : 'Pick .wav/.flac to predict',
                      ),
                    ),
                  ),
                ],
              ),
            )
          else if (_imageMode)
            Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: _imageBusy ? null : _pickImageToPredict,
                      icon: const Icon(Icons.add_photo_alternate),
                      label: Text(
                        _imageBusy ? 'Predicting…' : 'Pick image to predict',
                      ),
                    ),
                  ),
                ],
              ),
            )
          else
            Container(
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.surfaceContainerLow,
                border: Border(
                  top: BorderSide(
                    color: Theme.of(context).colorScheme.outlineVariant,
                  ),
                ),
              ),
              child: SafeArea(
                top: false,
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: _inputController,
                          enabled: !_chatBusy,
                          keyboardType: _chatMode
                              ? TextInputType.text
                              : TextInputType.number,
                          textInputAction: TextInputAction.send,
                          decoration: InputDecoration(
                            hintText: _chatMode
                                ? 'Ask a question… မေးခွန်းမေးပါ…'
                                : 'Type a number…',
                            border: const OutlineInputBorder(),
                          ),
                          onSubmitted: (_) => _send(),
                        ),
                      ),
                      const SizedBox(width: 8),
                      FilledButton.icon(
                        style: _minTouchStyle,
                        onPressed: ((_chatMode || model != null) && !_chatBusy)
                            ? _send
                            : null,
                        icon: const Icon(Icons.send),
                        label: const Text('Send'),
                      ),
                    ],
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _bubble(BuildContext context, _Message message) {
    final scheme = Theme.of(context).colorScheme;
    final alignment = message.fromBot
        ? Alignment.centerLeft
        : Alignment.centerRight;
    final color = message.fromBot
        ? scheme.surfaceContainerHighest
        : scheme.primaryContainer;
    final maxBubble = MediaQuery.sizeOf(context).width * 0.85;
    return Align(
      alignment: alignment,
      child: Container(
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        constraints: BoxConstraints(
          maxWidth: maxBubble > 520 ? 520 : maxBubble,
        ),
        decoration: BoxDecoration(
          color: color,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: scheme.outlineVariant),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            if (message.imageBytes != null) ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(8),
                child: Image.memory(
                  message.imageBytes!,
                  width: 180,
                  height: 180,
                  fit: BoxFit.contain,
                  // PGM/PPM cannot render in Flutter; the Rust
                  // engine still predicts from them.
                  errorBuilder: (context, error, stack) => const SizedBox(
                    width: 180,
                    height: 80,
                    child: Icon(Icons.image, size: 40),
                  ),
                ),
              ),
              const SizedBox(height: 8),
            ],
            Text(message.text),
            if (message.probabilities != null) ...[
              const SizedBox(height: 8),
              for (final (name, prob) in message.probabilities!)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      SizedBox(
                        width: 64,
                        child: Text(
                          name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: 8),
                      SizedBox(
                        width: 96,
                        child: LinearProgressIndicator(value: prob),
                      ),
                      const SizedBox(width: 8),
                      Text(prob.toStringAsFixed(4)),
                    ],
                  ),
                ),
            ],
          ],
        ),
      ),
    );
  }
}
