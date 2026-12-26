/// v1.6 app UI: forecast multivariate columns, CSV tune search.
///
/// Unit tests cover the pure parsing/encode/parse contract
/// (columns, rows, tune result); widget tests drive the Train
/// page (multivariate forecast train incl. the old-engine echo
/// check, tune toggle -> best/trials -> Use in Bot / library)
/// and the Bot page (multi-column rows predict) with injected
/// fakes — no native library involved.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0,
  1, 2, 3, 4, 5, 6, 7, 8,
]);

/// Minimal valid MmModel JSON (2 features -> 2 classes), as a
/// tune reply's `model_json`.
String fakeModelJson() => jsonEncode({
  'format': 'mm-ai-train-engine-model',
  'version': 1,
  'task': 'classification',
  'activation': 'relu',
  'sizes': [2, 2],
  'feature_names': ['x1', 'x2'],
  'label_name': 'label',
  'class_names': ['alpha', 'beta'],
  'output_names': <String>[],
  'standardization': {
    'mean': [0.0, 0.0],
    'std': [1.0, 1.0],
  },
  'target_standardization': {'mean': <double>[], 'std': <double>[]},
  'final_loss': 0.1,
  'final_accuracy': 0.9,
  'params': [
    {
      'name': 'layer0.weight',
      'shape': [2, 2],
      'data': [1.0, 0.0, 0.0, 1.0],
    },
    {
      'name': 'layer0.bias',
      'shape': [2],
      'data': [0.0, 0.0],
    },
  ],
});

const multiInfo = RustModelInfo(
  kind: 'forecast',
  name: 'window-MLP forecast model',
  architecture: 'mmte-forecast',
  isText: false,
  window: 3,
  horizon: 2,
  columns: ['sales', 'temp'],
  target: 'sales',
);

class FakeMultiForecastEngine implements MultivariateForecastEngine {
  List<List<double>>? lastRows;
  int rowPredictCalls = 0;
  int predictCalls = 0;

  @override
  String get label => 'Fake multi forecast engine';

  @override
  bool get canPredictForecast => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) => multiInfo;

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustForecastPredictResult predictForecast(
    Uint8List modelBytes,
    List<double> values,
  ) {
    predictCalls++;
    return const RustForecastPredictResult.failure('univariate not expected');
  }

  @override
  RustForecastPredictResult predictForecastRows(
    Uint8List modelBytes,
    List<List<double>> rows,
  ) {
    rowPredictCalls++;
    lastRows = rows;
    return const RustForecastPredictResult(
      forecast: [21.5, 22.25],
      window: 3,
      horizon: 2,
      columns: ['sales', 'temp'],
      target: 'sales',
    );
  }
}

/// Forecast trainer fake that echoes columns/target like the
/// new engine (or not, for the old-engine test).
class FakeForecastTrainer {
  FakeForecastTrainer({this.echo = true});
  final bool echo;
  final List<String> requests = [];

  Future<RustForecastTrainResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final columns = (decoded['columns'] as List?)?.cast<String>() ?? const [];
    return RustForecastTrainResult(
      valMae: 1.0,
      naiveValMae: 2.0,
      forecast: const [20.0, 21.0],
      ggufBytes: fakeGgufBytes,
      columns: echo ? columns : const [],
      target: echo ? decoded['target'] as String? : null,
    );
  }
}

class FakeTuneRunner {
  final List<String> requests = [];

  Future<RustTuneResult> call(String inputJson) async {
    requests.add(inputJson);
    return parseRustTuneReply(
      jsonEncode({
        'ok': true,
        'best': {'lr': 0.03, 'hidden': 32, 'epochs': 80},
        'val_metric': 0.95,
        'trials': [
          {'lr': 0.01, 'hidden': 16, 'epochs': 60, 'val_metric': 0.9},
          {'lr': 0.03, 'hidden': 32, 'epochs': 80, 'val_metric': 0.95},
          {'lr': 0.005, 'hidden': 8, 'epochs': 40, 'val_metric': 0.85},
        ],
        'model_gguf_base64': base64Encode(fakeGgufBytes),
        'model_json': fakeModelJson(),
      }),
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Size size = const Size(390, 844),
  ForecastEngine? forecastEngine,
  ForecastTrainRunner? forecastTrainRunner,
  TuneRunner? tuneRunner,
  BytesFilePicker? pickBytesFile,
  LibraryStoreLoader? libraryStoreLoader,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
        useMaterial3: true,
      ),
      home: HomePage(
        pickTextFile: ({required extensions}) async => null,
        pickBytesFile: pickBytesFile ?? ({required extensions}) async => null,
        forecastEngine: forecastEngine,
        forecastTrainRunner: forecastTrainRunner,
        tuneRunner: tuneRunner,
        libraryStoreLoader: libraryStoreLoader ?? loadDefaultLibraryStore,
      ),
    ),
  );
  await tester.pump();
}

Future<void> scrollTrainTo(WidgetTester tester, Finder finder) async {
  final positions = tester
      .stateList<ScrollableState>(
        find.descendant(
          of: find.byType(TrainPage),
          matching: find.byType(Scrollable),
        ),
      )
      // The vertical page list only: at desktop width the
      // horizontal mode-chip row has the larger viewport.
      .where((state) => state.axisDirection == AxisDirection.down)
      .map((state) => state.position)
      .toList();
  final position = positions.reduce(
    (a, b) => a.viewportDimension >= b.viewportDimension ? a : b,
  );
  position.jumpTo(0);
  await tester.pump();
  for (var i = 0; i < 40; i++) {
    if (finder.evaluate().isNotEmpty) {
      await tester.ensureVisible(finder);
      await tester.pumpAndSettle();
      return;
    }
    if (position.pixels >= position.maxScrollExtent) break;
    position.jumpTo((position.pixels + 300).clamp(0, position.maxScrollExtent));
    await tester.pump();
  }
  await tester.pumpAndSettle();
}

void main() {
  group('buildForecastColumns', () {
    test('both empty = univariate, target first then extras', () {
      expect(buildForecastColumns(target: '', extraColumns: ''), isEmpty);
      expect(buildForecastColumns(target: ' sales ', extraColumns: ''), [
        'sales',
      ]);
      expect(
        buildForecastColumns(target: 'sales', extraColumns: 'temp, rain ,'),
        ['sales', 'temp', 'rain'],
      );
    });

    test('extra without target, duplicates, numeric names throw', () {
      expect(
        () => buildForecastColumns(target: '', extraColumns: 'temp'),
        throwsFormatException,
      );
      expect(
        () => buildForecastColumns(target: 'sales', extraColumns: 'Sales'),
        throwsFormatException,
      );
      expect(
        () => buildForecastColumns(target: 'sales', extraColumns: 'temp,temp'),
        throwsFormatException,
      );
      expect(
        () => buildForecastColumns(target: '42', extraColumns: ''),
        throwsFormatException,
      );
    });
  });

  group('parseForecastRows', () {
    test('one row per line, comma/space separated', () {
      expect(parseForecastRows('12, 30\n15 31\n\n14,29', columnCount: 2), [
        [12.0, 30.0],
        [15.0, 31.0],
        [14.0, 29.0],
      ]);
    });

    test('header line in another order is undone', () {
      expect(
        parseForecastRows(
          'temp,sales\n30,12\n31,15',
          columnCount: 2,
          columns: const ['sales', 'temp'],
        ),
        [
          [12.0, 30.0],
          [15.0, 31.0],
        ],
      );
    });

    test('wrong width and bad tokens throw with the line', () {
      expect(
        () => parseForecastRows('12,30\n15', columnCount: 2),
        throwsA(
          isA<FormatException>().having(
            (e) => e.message,
            'message',
            contains('line 2'),
          ),
        ),
      );
      expect(
        () => parseForecastRows('12,oops', columnCount: 2),
        throwsFormatException,
      );
      expect(
        () => parseForecastRows(
          'foo,bar\n1,2',
          columnCount: 2,
          columns: const ['sales', 'temp'],
        ),
        throwsFormatException,
      );
    });
  });

  group('forecast train/predict contract', () {
    test('multivariate request: rows + columns + target, no series', () {
      final decoded =
          jsonDecode(
                encodeForecastTrainRequest(
                  rows: const [
                    [12.0, 30.0],
                    [15.0, 31.0],
                  ],
                  columns: const ['sales', 'temp'],
                  target: 'sales',
                  window: 3,
                  horizon: 2,
                  epochs: 50,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded['rows'], [
        [12.0, 30.0],
        [15.0, 31.0],
      ]);
      expect(decoded['columns'], ['sales', 'temp']);
      expect(decoded['target'], 'sales');
      expect(decoded.containsKey('series'), isFalse);
    });

    test('univariate request unchanged; target-only names the column', () {
      final plain =
          jsonDecode(encodeForecastTrainRequest(series: const [1.0, 2.0]))
              as Map<String, dynamic>;
      expect(plain['series'], [1.0, 2.0]);
      expect(plain.containsKey('columns'), isFalse);
      expect(plain.containsKey('rows'), isFalse);
      final named =
          jsonDecode(
                encodeForecastTrainRequest(
                  series: const [1.0, 2.0],
                  columns: const ['sales'],
                  target: 'sales',
                ),
              )
              as Map<String, dynamic>;
      expect(named['columns'], ['sales']);
      expect(named['target'], 'sales');
    });

    test('train reply echo parses; old reply has no echo', () {
      final echoed = parseRustForecastTrainReply(
        jsonEncode({
          'ok': true,
          'val_mae': 1.0,
          'naive_val_mae': 2.0,
          'forecast': [20.0],
          'columns': ['sales', 'temp'],
          'target': 'sales',
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      );
      expect(echoed.ok, isTrue);
      expect(echoed.columns, ['sales', 'temp']);
      expect(echoed.target, 'sales');
      final old = parseRustForecastTrainReply(
        jsonEncode({
          'ok': true,
          'val_mae': 1.0,
          'naive_val_mae': 2.0,
          'forecast': [20.0],
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      );
      expect(old.ok, isTrue);
      expect(old.columns, isEmpty);
      expect(old.target, isNull);
    });

    test('model info parses columns/target; malformed rejected', () {
      final info = parseRustModelInfo(
        '{"kind":"forecast","name":"f","architecture":"mmte-forecast",'
        '"is_text":false,"window":3,"horizon":2,'
        '"columns":["sales","temp"],"target":"sales"}',
      );
      expect(info!.isMultivariateForecast, isTrue);
      expect(info.columns, ['sales', 'temp']);
      expect(info.target, 'sales');
      expect(
        parseRustModelInfo(
          '{"kind":"forecast","name":"f","architecture":"mmte-forecast",'
          '"is_text":false,"columns":"sales"}',
        ),
        isNull,
      );
    });

    test('predict rows request has rows and no values', () {
      final decoded =
          jsonDecode(
                encodeForecastPredictRequest(
                  ggufBytes: fakeGgufBytes,
                  rows: const [
                    [12.0, 30.0],
                  ],
                ),
              )
              as Map<String, dynamic>;
      expect(decoded['rows'], [
        [12.0, 30.0],
      ]);
      expect(decoded.containsKey('values'), isFalse);
      final plain =
          jsonDecode(
                encodeForecastPredictRequest(
                  ggufBytes: fakeGgufBytes,
                  values: const [1.0, 2.0],
                ),
              )
              as Map<String, dynamic>;
      expect(plain['values'], [1.0, 2.0]);
      expect(plain.containsKey('rows'), isFalse);
    });
  });

  group('tune contract', () {
    test('request shape: csv, label, search, trials, seed', () {
      final decoded =
          jsonDecode(
                encodeTuneRequest(
                  csv: 'x1,x2,label\n1,2,alpha',
                  label: 'label',
                  trials: 7,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded, {
        'csv': 'x1,x2,label\n1,2,alpha',
        'label': 'label',
        'search': 'random',
        'trials': 7,
        'seed': 42,
      });
    });

    test('reply parses best, trials, GGUF and model JSON', () {
      final result = parseRustTuneReply(
        jsonEncode({
          'ok': true,
          'best': {'lr': 0.03, 'hidden': 32, 'epochs': 80},
          'val_metric': 0.95,
          'trials': [
            {
              'lr': 0.01,
              'hidden': [16, 8],
              'epochs': 60,
              'val_metric': 0.9,
            },
            {'lr': 0.03, 'hidden': 32, 'epochs': 80, 'val_metric': 0.95},
          ],
          'model_gguf_base64': base64Encode(fakeGgufBytes),
          'model_json': fakeModelJson(),
        }),
      );
      expect(result.ok, isTrue);
      expect(result.best!.lr, 0.03);
      expect(result.best!.hidden, [32]);
      expect(result.best!.epochs, 80);
      expect(result.valMetric, 0.95);
      expect(result.trials, hasLength(2));
      expect(result.trials.first.hidden, [16, 8]);
      expect(result.ggufBytes, fakeGgufBytes);
      expect(result.modelJson, fakeModelJson());
    });

    test('error and malformed replies become failures', () {
      expect(
        parseRustTuneReply('{"ok":false,"error":"bad csv"}').error,
        'bad csv',
      );
      for (final reply in [
        'not json',
        '{"ok":true}',
        jsonEncode({
          'ok': true,
          'best': {'lr': 0.03, 'hidden': 32, 'epochs': 80},
          'val_metric': 0.95,
          'trials': <Object>[],
          'model_gguf_base64': base64Encode(fakeGgufBytes),
        }),
        jsonEncode({
          'ok': true,
          'best': {'lr': 0.03, 'hidden': 32, 'epochs': 80},
          'val_metric': 0.95,
          'trials': [
            {'lr': 0.03, 'hidden': 32, 'epochs': 80, 'val_metric': 0.95},
          ],
          // Not GGUF magic.
          'model_gguf_base64': base64Encode([1, 2, 3, 4]),
        }),
      ]) {
        expect(parseRustTuneReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('no native library -> tune isolate reports unavailable', () async {
      RustEngine.resetForTest();
      final result = await tuneInIsolate(
        encodeTuneRequest(csv: 'x,label\n1,a', label: 'label'),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('unavailable'));
    });
  });

  testWidgets('Train forecast multivariate: rows + columns reach the '
      'engine, result shows columns (phone)', (tester) async {
    final trainer = FakeForecastTrainer();
    await pumpApp(tester, forecastTrainRunner: trainer.call);
    await tester.ensureVisible(find.text('Forecast'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Forecast'));
    await tester.pumpAndSettle();

    final rowsText = [
      for (var i = 0; i < 40; i++) '${10 + i}, ${30 + i % 5}, ${i % 3}',
    ].join('\n');
    await scrollTrainTo(
      tester,
      find.widgetWithText(
        TextField,
        'Series (numbers, comma/space/newline separated)',
      ),
    );
    await tester.enterText(find.byType(TextField).first, rowsText);
    await scrollTrainTo(
      tester,
      find.widgetWithText(TextField, 'Target column (optional)'),
    );
    await tester.enterText(
      find.widgetWithText(TextField, 'Target column (optional)'),
      'sales',
    );
    await tester.enterText(
      find.widgetWithText(TextField, 'Extra columns (comma names, optional)'),
      'temp, rain',
    );
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('40 row(s)'));
    expect(find.text('40 row(s)'), findsOneWidget);
    await scrollTrainTo(tester, find.text('Train forecast model'));
    await tester.tap(find.text('Train forecast model'));
    await tester.pumpAndSettle();

    expect(trainer.requests, hasLength(1));
    final decoded = jsonDecode(trainer.requests.single) as Map<String, dynamic>;
    expect(decoded['columns'], ['sales', 'temp', 'rain']);
    expect(decoded['target'], 'sales');
    expect(decoded.containsKey('series'), isFalse);
    expect((decoded['rows'] as List), hasLength(40));
    expect((decoded['rows'] as List).first, [10.0, 30.0, 0.0]);
    await scrollTrainTo(tester, find.textContaining('columns: sales'));
    expect(
      find.textContaining('columns: sales, temp, rain · target: sales'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('Train forecast multivariate on an old engine (no echo) '
      'is an honest error, no model card', (tester) async {
    final trainer = FakeForecastTrainer(echo: false);
    await pumpApp(tester, forecastTrainRunner: trainer.call);
    await tester.ensureVisible(find.text('Forecast'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Forecast'));
    await tester.pumpAndSettle();
    final rowsText = [
      for (var i = 0; i < 40; i++) '${10 + i}, ${30 + i}',
    ].join('\n');
    await tester.enterText(find.byType(TextField).first, rowsText);
    await scrollTrainTo(
      tester,
      find.widgetWithText(TextField, 'Target column (optional)'),
    );
    await tester.enterText(
      find.widgetWithText(TextField, 'Target column (optional)'),
      'sales',
    );
    await tester.enterText(
      find.widgetWithText(TextField, 'Extra columns (comma names, optional)'),
      'temp',
    );
    await scrollTrainTo(tester, find.text('Train forecast model'));
    await tester.tap(find.text('Train forecast model'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('does not support forecast columns yet'),
      findsOneWidget,
    );
    expect(find.textContaining('Trained:'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot multivariate forecast: rows in, forecast out; '
      'bad row width never calls the engine', (tester) async {
    final engine = FakeMultiForecastEngine();
    await pumpApp(
      tester,
      forecastEngine: engine,
      pickBytesFile: ({required extensions}) async =>
          PickedBytesFile(name: 'sales.gguf', bytes: fakeGgufBytes),
    );
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Columns: sales, temp'), findsOneWidget);
    expect(find.text('Recent rows (one row per line)'), findsOneWidget);

    // Wrong width: clear message, engine not called.
    await tester.enterText(find.byType(TextField).last, '12\n15\n14');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(find.textContaining('expected 2'), findsOneWidget);
    expect(engine.rowPredictCalls, 0);
    expect(engine.predictCalls, 0);

    await tester.enterText(
      find.byType(TextField).last,
      '12, 30\n15, 31\n14, 29',
    );
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(engine.rowPredictCalls, 1);
    expect(engine.lastRows, [
      [12.0, 30.0],
      [15.0, 31.0],
      [14.0, 29.0],
    ]);
    expect(find.textContaining('Forecast (next 2 values):'), findsOneWidget);
    expect(find.textContaining('1. 21.5000'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('CSV tune: toggle -> search -> best + trials -> '
      'save to library -> Use in Bot (phone)', (tester) async {
    final tune = FakeTuneRunner();
    final libraryDir = Directory.systemTemp.createTempSync('mm_tune_test_');
    addTearDown(() => libraryDir.deleteSync(recursive: true));
    final store = ModelLibraryStore(libraryDir);
    await pumpApp(
      tester,
      tuneRunner: tune.call,
      libraryStoreLoader: () async => store,
    );
    await tester.enterText(
      find.byType(TextField).first,
      'x1,x2,label\n-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta',
    );
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Tune (search best)'));
    await tester.tap(find.text('Tune (search best)'));
    await tester.pumpAndSettle();
    expect(find.widgetWithText(TextField, 'Trials'), findsOneWidget);
    await tester.enterText(find.widgetWithText(TextField, 'Trials'), '3');
    await scrollTrainTo(tester, find.text('Run tune search'));
    await tester.tap(find.text('Run tune search'));
    await tester.pumpAndSettle();

    expect(tune.requests, hasLength(1));
    final decoded = jsonDecode(tune.requests.single) as Map<String, dynamic>;
    expect(decoded['label'], 'label');
    expect(decoded['search'], 'random');
    expect(decoded['trials'], 3);
    expect(decoded['seed'], 42);
    expect(decoded['csv'], contains('x1,x2,label'));

    await scrollTrainTo(tester, find.textContaining('Best: lr 0.03'));
    expect(find.textContaining('hidden 32'), findsWidgets);
    expect(find.textContaining('validation metric 0.9500'), findsOneWidget);
    expect(find.text('Trials (3):'), findsOneWidget);
    expect(find.textContaining('#2 lr 0.03'), findsOneWidget);

    await scrollTrainTo(tester, find.text('Save to library'));
    await tester.tap(find.text('Save to library'));
    await tester.pumpAndSettle();
    final saved = store.list();
    expect(saved, hasLength(1));
    expect(saved.single.kind, SavedModelKind.mlp);
    expect(saved.single.format, 'gguf');
    expect(store.readMlpJsonBytes(saved.single), isNotNull);

    await scrollTrainTo(tester, find.text('Use in Bot'));
    await tester.tap(find.text('Use in Bot'));
    await tester.pumpAndSettle();
    expect(find.textContaining('features: x1, x2'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('CSV tune without the Rust engine explains honestly', (
    tester,
  ) async {
    RustEngine.resetForTest();
    await pumpApp(tester);
    await tester.enterText(
      find.byType(TextField).first,
      'x1,x2,label\n-2,-2,alpha\n2,-1,beta',
    );
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Tune (search best)'));
    await tester.tap(find.text('Tune (search best)'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('Tune needs the Rust engine build'),
      findsOneWidget,
    );
    expect(find.textContaining('Rust engine build လိုပါတယ်'), findsOneWidget);
    await scrollTrainTo(tester, find.text('Run tune search'));
    final button = tester.widget<FilledButton>(
      find.ancestor(
        of: find.text('Run tune search'),
        matching: find.byWidgetPredicate((w) => w is FilledButton),
      ),
    );
    expect(button.onPressed, isNull);
    expect(tester.takeException(), isNull);
  });
}
