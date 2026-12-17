/// Mm AI Train Engine app: Train page + Bot page.
///
/// Train really trains on-device (pure Dart MLP + Adam, see trainer.dart).
/// Bot chats with the active model: bundled sample, imported JSON, or the
/// model just trained on the Train page. Exported JSON is the same format
/// the Rust CLI (`mm-ai-train`) loads.
library;

import 'dart:async';
import 'dart:math' as math;

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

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
typedef BytesFileSaver = Future<String?> Function(
    {required String fileName, required Uint8List bytes});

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

class MmApp extends StatelessWidget {
  const MmApp({
    super.key,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
  });

  /// Injectable so widget tests can fake picking/saving (no platform
  /// channel) and GGUF export (no native library).
  final TextFilePicker pickTextFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;
  final GgufExporter exportGguf;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Mm AI Train Engine',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
        useMaterial3: true,
      ),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
            seedColor: Colors.teal, brightness: Brightness.dark),
        useMaterial3: true,
      ),
      themeMode: ThemeMode.system,
      home: HomePage(
        pickTextFile: pickTextFile,
        saveTextFile: saveTextFile,
        saveBytesFile: saveBytesFile,
        exportGguf: exportGguf,
      ),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({
    super.key,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
  });

  final TextFilePicker pickTextFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;
  final GgufExporter exportGguf;

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  int _index = 0;
  MmModel? _activeModel;
  String _activeModelName = 'Bundled sample model';
  String? _loadError;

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

  @override
  Widget build(BuildContext context) {
    final pages = [
      TrainPage(
        onUseInBot: _useInBot,
        pickTextFile: widget.pickTextFile,
        saveTextFile: widget.saveTextFile,
        saveBytesFile: widget.saveBytesFile,
        exportGguf: widget.exportGguf,
      ),
      BotPage(
        model: _activeModel,
        modelName: _activeModelName,
        loadError: _loadError,
        pickTextFile: widget.pickTextFile,
        onImportModel: (model, name) => setState(() {
          _activeModel = model;
          _activeModelName = name;
        }),
      ),
    ];
    final wide = MediaQuery.sizeOf(context).width >= 720;
    return Scaffold(
      appBar: AppBar(title: const Text('Mm AI Train Engine')),
      body: wide
          ? Row(
              children: [
                NavigationRail(
                  selectedIndex: _index,
                  onDestinationSelected: (i) => setState(() => _index = i),
                  labelType: NavigationRailLabelType.all,
                  destinations: const [
                    NavigationRailDestination(
                        icon: Icon(Icons.school), label: Text('Train')),
                    NavigationRailDestination(
                        icon: Icon(Icons.chat_bubble), label: Text('Bot')),
                  ],
                ),
                const VerticalDivider(width: 1),
                Expanded(child: IndexedStack(index: _index, children: pages)),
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
                    icon: Icon(Icons.school), label: 'Train'),
                NavigationDestination(
                    icon: Icon(Icons.chat_bubble), label: 'Bot'),
              ],
            ),
    );
  }
}

// ---------------------------------------------------------------- Train page

class TrainPage extends StatefulWidget {
  const TrainPage({
    super.key,
    required this.onUseInBot,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.saveTextFile = saveTextFileWithFilePicker,
    this.saveBytesFile = saveBytesFileWithFilePicker,
    this.exportGguf = exportGgufWithRustEngine,
  });
  final void Function(MmModel model, String name) onUseInBot;
  final TextFilePicker pickTextFile;
  final TextFileSaver saveTextFile;
  final BytesFileSaver saveBytesFile;

  /// GGUF bytes for a model JSON, or null when the Rust engine
  /// build is unavailable (the button then explains and points at
  /// JSON save instead of failing silently).
  final GgufExporter exportGguf;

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
    ]) {
      c.dispose();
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
        ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text('Could not pick CSV file: $e')));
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
              finalLoss: last!.loss, finalAccuracy: last.accuracy);
        });
      }
    } catch (e) {
      if (mounted) setState(() => _trainError = e.toString());
    } finally {
      if (mounted) setState(() => _training = false);
    }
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
  String _suggestedBaseName() {
    final base = _modelNameController.text
        .trim()
        .replaceAll(RegExp(r'[^A-Za-z0-9._-]+'), '-')
        .replaceAll(RegExp(r'^-+|-+$'), '');
    return base.isEmpty ? 'model' : base;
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
            SnackBar(content: Text('Could not save model file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Saved model JSON to $savedPath')));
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
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
        duration: Duration(seconds: 6),
        content: Text(
          'GGUF သိမ်းရန် Rust engine build လိုပါတယ်။ '
          'GGUF save needs the Rust engine build — '
          'JSON save still works (Save model JSON file).',
        ),
      ));
      return;
    }
    final fileName = '${_suggestedBaseName()}.gguf';
    final String? savedPath;
    try {
      savedPath =
          await widget.saveBytesFile(fileName: fileName, bytes: bytes);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text('Could not save GGUF file: $e')));
      }
      return;
    }
    if (savedPath == null || !mounted) return; // cancelled: change nothing
    ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Saved model GGUF to $savedPath')));
  }

  @override
  Widget build(BuildContext context) {
    final last = _history.isEmpty ? null : _history.last;
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('Train a model',
            style: Theme.of(context).textTheme.headlineSmall),
        const Text('CSV data ထည့်ပြီး model ကို ဒီ device ပေါ်မှာပဲ train ပါ။ '
            'Trains on-device — no network, no API key.'),
        const SizedBox(height: 12),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            FilledButton.tonalIcon(
              onPressed: _loadSample,
              icon: const Icon(Icons.dataset),
              label: const Text('Load sample CSV'),
            ),
            OutlinedButton.icon(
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
                  '${_table!.rows.length} rows × ${_table!.header.length} columns'),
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
            child: Text(_parseError!,
                style:
                    TextStyle(color: Theme.of(context).colorScheme.error)),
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
        Row(
          children: [
            FilledButton.icon(
              onPressed: _table == null || _training ? null : _train,
              icon: const Icon(Icons.play_arrow),
              label: Text(_training ? 'Training…' : 'Train'),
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
            child: Text(_trainError!,
                style:
                    TextStyle(color: Theme.of(context).colorScheme.error)),
          ),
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
                  Text('Trained: ${_modelNameController.text}',
                      style: Theme.of(context).textTheme.titleMedium),
                  Text(
                      '${_trainedModel!.taskName} · ${_trainedModel!.outputSpec} · '
                      '${_trainedModel!.paramCount} parameters · '
                      'final loss ${_trainedModel!.finalLoss.toStringAsFixed(6)}'
                      '${_trainedModel!.finalAccuracy != null ? ' · accuracy ${(_trainedModel!.finalAccuracy! * 100).toStringAsFixed(1)}%' : ''}'),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.icon(
                        onPressed: () => widget.onUseInBot(
                            _trainedModel!, _modelNameController.text),
                        icon: const Icon(Icons.chat_bubble),
                        label: const Text('Use in Bot'),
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

  Widget _numberField(TextEditingController controller, String label) {
    return SizedBox(
      width: 180,
      child: TextField(
        controller: controller,
        decoration: InputDecoration(
            labelText: label, border: const OutlineInputBorder()),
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
  _Message(this.text, {required this.fromBot, this.probabilities});
  final String text;
  final bool fromBot;
  final List<(String, double)>? probabilities;
}

class BotPage extends StatefulWidget {
  const BotPage({
    super.key,
    required this.model,
    required this.modelName,
    required this.loadError,
    required this.onImportModel,
    this.pickTextFile = pickTextFileWithFilePicker,
    this.rustEngine,
    this.tryLoadRustEngine = true,
  });
  final MmModel? model;
  final String modelName;
  final String? loadError;
  final void Function(MmModel model, String name) onImportModel;
  final TextFilePicker pickTextFile;

  /// Injectable for tests; when null and [tryLoadRustEngine] is true,
  /// the native Rust library is loaded if present. Absent/failing
  /// library = pure-Dart engine, exactly as before.
  final RustEngine? rustEngine;
  final bool tryLoadRustEngine;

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

  RustEngine? get _engine {
    if (widget.rustEngine != null) return widget.rustEngine;
    if (!widget.tryLoadRustEngine) return null;
    if (!_rustLoadTried) {
      _rustLoadTried = true;
      _rustEngine = RustEngine.tryLoad();
    }
    return _rustEngine;
  }

  @override
  void initState() {
    super.initState();
    _maybeGreet();
  }

  @override
  void didUpdateWidget(BotPage old) {
    super.didUpdateWidget(old);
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
    _messages.add(_Message(
      'မင်္ဂလာပါ! Hello, I am the ${widget.modelName} bot.\n'
      'Task: ${model.taskName} · ${model.outputSpec}\n'
      'I will ask for each feature. You can also type all values comma-separated.',
      fromBot: true,
    ));
    _askNext();
  }

  void _askNext() {
    final model = widget.model!;
    if (_answers.length < model.featureNames.length) {
      _messages.add(
          _Message('${model.featureNames[_answers.length]} = ?', fromBot: true));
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
    final model = widget.model;
    final text = _inputController.text.trim();
    if (model == null || text.isEmpty) return;
    _inputController.clear();
    setState(() {
      _messages.add(_Message(text, fromBot: false));
      if (_answers.isEmpty && text.contains(',')) {
        final parts =
            text.split(',').map((s) => double.tryParse(s.trim())).toList();
        if (parts.length == model.featureNames.length &&
            parts.every((v) => v != null && v.isFinite)) {
          _answers.addAll(parts.whereType<double>());
        } else {
          _messages.add(_Message(
              'Please enter ${model.featureNames.length} numbers (${model.featureNames.join(', ')}).',
              fromBot: true));
          _askNext();
          _scrollToBottom();
          return;
        }
      } else {
        final value = double.tryParse(text);
        if (value == null || !value.isFinite) {
          _messages.add(_Message(
              'Please enter a number for ${model.featureNames[_answers.length]}.',
              fromBot: true));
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
        _messages.add(_Message(
            'Next round — ${model.featureNames.first} = ?',
            fromBot: true));
      }
      _scrollToBottom();
    });
  }

  void _replyPrediction(MmModel model) {
    // Rust engine when the native library loaded; any failure or
    // shape mismatch falls back to the pure-Dart engine.
    final rust = _engine?.predict(model.toJsonString(), _answers);
    if (model.classification) {
      final rustProbs = (rust?.probabilities != null &&
              rust!.probabilities!.length == model.classNames.length)
          ? rust.probabilities!
          : null;
      final probs = rustProbs ?? model.probabilities(_answers);
      var best = 0;
      for (var i = 1; i < probs.length; i++) {
        if (probs[i] > probs[best]) best = i;
      }
      _messages.add(_Message(
        'Prediction: ${model.classNames[best]}',
        fromBot: true,
        probabilities: [
          for (var i = 0; i < probs.length; i++)
            (model.classNames[i], probs[i])
        ],
      ));
    } else {
      final rustOutputs = (rust?.outputs != null &&
              rust!.outputs!.length == model.outputNames.length)
          ? rust.outputs!
          : null;
      final outputs = rustOutputs ?? model.predict(_answers);
      final text = [
        for (var i = 0; i < outputs.length; i++)
          '${model.outputNames[i]} = ${outputs[i].toStringAsFixed(4)}'
      ].join(', ');
      _messages.add(_Message('Prediction: $text', fromBot: true));
    }
  }

  void _restart() {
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
              child: const Text('Cancel')),
          FilledButton(
              onPressed: () => Navigator.pop(context, controller.text),
              child: const Text('Import')),
        ],
      ),
    );
    if (result == null || result.trim().isEmpty) return;
    try {
      final model = MmModel.fromJsonString(result);
      setState(() => _pickedModelFileName = null);
      widget.onImportModel(model, 'Imported model');
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Import failed: $e')));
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
            SnackBar(content: Text('Could not pick model file: $e')));
      }
      return;
    }
    if (picked == null || !mounted) return; // cancelled: change nothing
    final file = picked;
    try {
      final model = MmModel.fromJsonString(file.text);
      setState(() => _pickedModelFileName = file.name);
      widget.onImportModel(model, 'Imported model (${file.name})');
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Import failed: $e')));
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final model = widget.model;
    return Column(
      children: [
        ListTile(
          leading: const Icon(Icons.smart_toy),
          title: Text(widget.modelName),
          subtitle: Text(model == null
              ? (widget.loadError ?? 'Loading model…')
              : '${model.taskName} · ${model.outputSpec} · features: ${model.featureNames.join(', ')}'),
          trailing: IconButton(
            tooltip: 'Restart chat',
            icon: const Icon(Icons.refresh),
            onPressed: model == null ? null : _restart,
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
          child: Wrap(
            spacing: 8,
            runSpacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              OutlinedButton.icon(
                onPressed: _pickModelJson,
                icon: const Icon(Icons.folder_open),
                label: const Text('Pick model JSON'),
              ),
              TextButton.icon(
                onPressed: _importJson,
                icon: const Icon(Icons.content_paste),
                label: const Text('Paste model JSON'),
              ),
              Chip(
                avatar: Icon(
                    _engine != null ? Icons.memory : Icons.code,
                    size: 18),
                label: Text(_engine != null
                    ? 'Rust engine ${_engine!.version}'
                    : 'Dart engine'),
              ),
              if (_pickedModelFileName != null)
                Chip(
                  avatar: const Icon(Icons.description, size: 18),
                  label: Text(_pickedModelFileName!),
                ),
            ],
          ),
        ),
        const Divider(height: 1),
        Expanded(
          child: model == null
              ? Center(
                  child: Text(widget.loadError ?? 'Loading bundled model…'))
              : ListView.builder(
                  controller: _scrollController,
                  padding: const EdgeInsets.all(12),
                  itemCount: _messages.length,
                  itemBuilder: (context, i) => _bubble(context, _messages[i]),
                ),
        ),
        Padding(
          padding: const EdgeInsets.all(12),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _inputController,
                  keyboardType: TextInputType.number,
                  decoration: const InputDecoration(
                    hintText: 'Type a number…',
                    border: OutlineInputBorder(),
                  ),
                  onSubmitted: (_) => _send(),
                ),
              ),
              const SizedBox(width: 8),
              FilledButton.icon(
                onPressed: model == null ? null : _send,
                icon: const Icon(Icons.send),
                label: const Text('Send'),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _bubble(BuildContext context, _Message message) {
    final scheme = Theme.of(context).colorScheme;
    final alignment =
        message.fromBot ? Alignment.centerLeft : Alignment.centerRight;
    final color = message.fromBot
        ? scheme.surfaceContainerHighest
        : scheme.primaryContainer;
    return Align(
      alignment: alignment,
      child: Container(
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        constraints: const BoxConstraints(maxWidth: 520),
        decoration: BoxDecoration(
          color: color,
          borderRadius: BorderRadius.circular(16),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(message.text),
            if (message.probabilities != null) ...[
              const SizedBox(height: 8),
              for (final (name, prob) in message.probabilities!)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      SizedBox(width: 80, child: Text(name)),
                      SizedBox(
                        width: 140,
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
