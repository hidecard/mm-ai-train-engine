/// v1.7 app UI: CSV cross-validation + ensemble training.
///
/// Unit tests cover the pure encode/parse contract for
/// `mmte_cv_json` and `mmte_train_ensemble_json`; widget
/// tests drive the Train page (CV toggle -> folds -> Run CV
/// -> per-fold + mean±std card; Ensemble toggle -> members
/// -> Train ensemble -> member count -> library / Use in
/// Bot; Tune/Ensemble mutual exclusion; honest no-Rust
/// fallback) with injected fakes — no native library.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0,
  1, 2, 3, 4, 5, 6, 7, 8,
]);

/// Minimal valid MmModel JSON (2 features -> 2 classes), as
/// an ensemble reply's `model_json`.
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

class FakeCvRunner {
  final List<String> requests = [];

  Future<RustCvResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final folds = decoded['folds'] as int;
    return parseRustCvReply(
      jsonEncode({
        'ok': true,
        'folds': folds,
        'metric': 'accuracy',
        'fold_metrics': [for (var i = 0; i < folds; i++) 0.9 + 0.01 * i],
        'mean_metric': 0.91,
        'std_metric': 0.02,
      }),
    );
  }
}

class FakeEnsembleRunner {
  final List<String> requests = [];

  Future<RustEnsembleResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    return parseRustEnsembleReply(
      jsonEncode({
        'ok': true,
        'members': decoded['members'],
        'metric': 'accuracy',
        'val_metric': 0.95,
        'model_gguf_base64': base64Encode(fakeGgufBytes),
        'model_json': fakeModelJson(),
      }),
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  CvRunner? cvRunner,
  EnsembleRunner? ensembleRunner,
  LibraryStoreLoader? libraryStoreLoader,
}) async {
  tester.view.physicalSize = const Size(390, 844);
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
        pickBytesFile: ({required extensions}) async => null,
        cvRunner: cvRunner,
        ensembleRunner: ensembleRunner,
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

const sampleCsv =
    'x1,x2,label\n'
    '-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta\n-1,0,alpha\n3,3,beta';

void main() {
  group('cv contract', () {
    test('request shape: csv, label, folds, seed, task, hyper-params', () {
      final decoded =
          jsonDecode(
                encodeCvRequest(
                  csv: 'x1,x2,label\n1,2,alpha',
                  label: 'label',
                  folds: 3,
                  task: 'regression',
                  hidden: const [16, 8],
                  epochs: 80,
                  lr: 0.03,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded, {
        'csv': 'x1,x2,label\n1,2,alpha',
        'label': 'label',
        'folds': 3,
        'seed': 42,
        'task': 'regression',
        'hidden': [16, 8],
        'epochs': 80,
        'lr': 0.03,
      });
    });

    test('reply parses folds, per-fold metrics, mean and std', () {
      final result = parseRustCvReply(
        jsonEncode({
          'ok': true,
          'folds': 3,
          'metric': 'accuracy',
          'fold_metrics': [0.9, 0.92, 0.88],
          'mean_metric': 0.9,
          'std_metric': 0.02,
        }),
      );
      expect(result.ok, isTrue);
      expect(result.folds, 3);
      expect(result.metric, 'accuracy');
      expect(result.foldMetrics, [0.9, 0.92, 0.88]);
      expect(result.meanMetric, 0.9);
      expect(result.stdMetric, 0.02);
      // Metric name may be absent: labelled generically.
      final unnamed = parseRustCvReply(
        jsonEncode({
          'ok': true,
          'folds': 2,
          'fold_metrics': [1.5, 1.7],
          'mean_metric': 1.6,
          'std_metric': 0.1,
        }),
      );
      expect(unnamed.ok, isTrue);
      expect(unnamed.metric, 'metric');
    });

    test('error and malformed replies become failures', () {
      expect(
        parseRustCvReply('{"ok":false,"error":"bad csv"}').error,
        'bad csv',
      );
      for (final reply in [
        'not json',
        '{"ok":true}',
        // fold_metrics length must equal folds.
        jsonEncode({
          'ok': true,
          'folds': 5,
          'fold_metrics': [0.9, 0.9],
          'mean_metric': 0.9,
          'std_metric': 0.0,
        }),
        // Negative std is malformed.
        jsonEncode({
          'ok': true,
          'folds': 2,
          'fold_metrics': [0.9, 0.9],
          'mean_metric': 0.9,
          'std_metric': -0.1,
        }),
        // Mean/std are required; Dart never computes them.
        jsonEncode({
          'ok': true,
          'folds': 2,
          'fold_metrics': [0.9, 0.9],
        }),
      ]) {
        expect(parseRustCvReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('no native library -> cv isolate reports unavailable', () async {
      RustEngine.resetForTest();
      final result = await cvInIsolate(
        encodeCvRequest(csv: 'x,label\n1,a', label: 'label'),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('unavailable'));
    });
  });

  group('ensemble contract', () {
    test('request shape: csv, label, members, seed, task, hyper-params', () {
      final decoded =
          jsonDecode(
                encodeEnsembleRequest(
                  csv: 'x1,x2,label\n1,2,alpha',
                  label: 'label',
                  members: 7,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded, {
        'csv': 'x1,x2,label\n1,2,alpha',
        'label': 'label',
        'members': 7,
        'seed': 42,
        'task': 'classification',
        'hidden': [16],
        'epochs': 60,
        'lr': 0.01,
      });
    });

    test('reply parses members, metric, GGUF and model JSON', () {
      final result = parseRustEnsembleReply(
        jsonEncode({
          'ok': true,
          'members': 5,
          'metric': 'accuracy',
          'val_metric': 0.95,
          'model_gguf_base64': base64Encode(fakeGgufBytes),
          'model_json': fakeModelJson(),
        }),
      );
      expect(result.ok, isTrue);
      expect(result.members, 5);
      expect(result.metric, 'accuracy');
      expect(result.valMetric, 0.95);
      expect(result.ggufBytes, fakeGgufBytes);
      expect(result.modelJson, fakeModelJson());
      // Optional fields may be absent.
      final bare = parseRustEnsembleReply(
        jsonEncode({
          'ok': true,
          'members': 3,
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      );
      expect(bare.ok, isTrue);
      expect(bare.valMetric, isNull);
      expect(bare.modelJson, isNull);
    });

    test('error and malformed replies become failures', () {
      expect(
        parseRustEnsembleReply('{"ok":false,"error":"bad csv"}').error,
        'bad csv',
      );
      for (final reply in [
        'not json',
        '{"ok":true}',
        jsonEncode({
          'ok': true,
          'members': 0,
          'model_gguf_base64': base64Encode(fakeGgufBytes),
        }),
        jsonEncode({
          'ok': true,
          'members': 5,
          // Not GGUF magic.
          'model_gguf_base64': base64Encode([1, 2, 3, 4]),
        }),
      ]) {
        expect(parseRustEnsembleReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('no native library -> ensemble isolate unavailable', () async {
      RustEngine.resetForTest();
      final result = await trainEnsembleInIsolate(
        encodeEnsembleRequest(csv: 'x,label\n1,a', label: 'label'),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('unavailable'));
    });
  });

  testWidgets('CSV CV: toggle -> folds selector -> Run CV -> '
      'per-fold + mean±std card (phone)', (tester) async {
    final cv = FakeCvRunner();
    await pumpApp(tester, cvRunner: cv.call);
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();

    // Selector and Run CV stay hidden until the toggle is on.
    expect(find.text('3 folds'), findsNothing);
    expect(find.text('Run CV'), findsNothing);
    await scrollTrainTo(tester, find.text('Cross-validation (CV)'));
    await tester.tap(find.text('Cross-validation (CV)'));
    await tester.pumpAndSettle();
    expect(find.text('3 folds'), findsOneWidget);
    expect(find.text('5 folds'), findsOneWidget);
    expect(find.text('10 folds'), findsOneWidget);
    expect(find.text('Run CV'), findsOneWidget);

    await tester.tap(find.text('3 folds'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Run CV'));
    await tester.tap(find.text('Run CV'));
    await tester.pumpAndSettle();

    expect(cv.requests, hasLength(1));
    final decoded = jsonDecode(cv.requests.single) as Map<String, dynamic>;
    expect(decoded['label'], 'label');
    expect(decoded['folds'], 3);
    expect(decoded['seed'], 42);
    expect(decoded['task'], 'classification');
    expect(decoded['hidden'], [16]);
    expect(decoded['epochs'], 60);
    expect(decoded['lr'], 0.01);
    expect(decoded['csv'], contains('x1,x2,label'));

    await scrollTrainTo(tester, find.textContaining('Mean accuracy:'));
    expect(find.text('Cross-validation: 3 folds'), findsOneWidget);
    expect(
      find.textContaining('Mean accuracy: 0.9100 ± 0.0200'),
      findsOneWidget,
    );
    expect(find.text('Fold results (3):'), findsOneWidget);
    expect(find.text('Fold 1: 0.9000'), findsOneWidget);
    expect(find.text('Fold 3: 0.9200'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('CSV CV: folds over the row count errors without '
      'calling the engine', (tester) async {
    final cv = FakeCvRunner();
    await pumpApp(tester, cvRunner: cv.call);
    await tester.enterText(
      find.byType(TextField).first,
      'x1,x2,label\n-2,-2,alpha\n2,-1,beta',
    );
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Cross-validation (CV)'));
    await tester.tap(find.text('Cross-validation (CV)'));
    await tester.pumpAndSettle();
    // Default 5 folds over 2 data rows.
    await scrollTrainTo(tester, find.text('Run CV'));
    await tester.tap(find.text('Run CV'));
    await tester.pumpAndSettle();
    expect(cv.requests, isEmpty);
    await scrollTrainTo(
      tester,
      find.textContaining('must not exceed the number of data rows'),
    );
    expect(
      find.textContaining('must not exceed the number of data rows'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('CSV ensemble: toggle -> members -> Train ensemble -> '
      'member count -> library -> Use in Bot (phone)', (tester) async {
    final ensemble = FakeEnsembleRunner();
    final libraryDir = Directory.systemTemp.createTempSync('mm_ens_test_');
    addTearDown(() => libraryDir.deleteSync(recursive: true));
    final store = ModelLibraryStore(libraryDir);
    await pumpApp(
      tester,
      ensembleRunner: ensemble.call,
      libraryStoreLoader: () async => store,
    );
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();

    expect(find.text('3 members'), findsNothing);
    expect(find.text('Train ensemble'), findsNothing);
    await scrollTrainTo(tester, find.text('Ensemble (many models)'));
    await tester.tap(find.text('Ensemble (many models)'));
    await tester.pumpAndSettle();
    expect(find.text('3 members'), findsOneWidget);
    expect(find.text('5 members'), findsOneWidget);
    expect(find.text('7 members'), findsOneWidget);

    await tester.tap(find.text('7 members'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train ensemble'));
    await tester.tap(find.text('Train ensemble'));
    await tester.pumpAndSettle();

    expect(ensemble.requests, hasLength(1));
    final decoded =
        jsonDecode(ensemble.requests.single) as Map<String, dynamic>;
    expect(decoded['label'], 'label');
    expect(decoded['members'], 7);
    expect(decoded['seed'], 42);
    expect(decoded['task'], 'classification');
    expect(decoded['hidden'], [16]);
    expect(decoded['csv'], contains('x1,x2,label'));

    await scrollTrainTo(tester, find.textContaining('7 members'));
    expect(find.textContaining('Ensemble trained:'), findsOneWidget);
    expect(
      find.textContaining('7 members · validation accuracy 0.9500'),
      findsOneWidget,
    );

    await scrollTrainTo(tester, find.text('Save to library'));
    await tester.tap(find.text('Save to library'));
    await tester.pumpAndSettle();
    final saved = store.list();
    expect(saved, hasLength(1));
    // v1.9: ensembles save under their own kind with no
    // companion member JSON posing as the bundle.
    expect(saved.single.kind, SavedModelKind.ensemble);
    expect(saved.single.format, 'gguf');
    expect(store.readMlpJsonBytes(saved.single), isNull);

    await scrollTrainTo(tester, find.text('Use in Bot'));
    await tester.tap(find.text('Use in Bot'));
    await tester.pumpAndSettle();
    // v1.8: Use in Bot hands the GGUF bundle to Bot ensemble
    // mode; this test injects no ensemble engine, so Bot
    // explains honestly instead of running one member.
    expect(
      find.textContaining('Ensemble prediction with a GGUF bundle'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('Tune and Ensemble toggles are mutually exclusive', (
    tester,
  ) async {
    await pumpApp(
      tester,
      cvRunner: FakeCvRunner().call,
      ensembleRunner: FakeEnsembleRunner().call,
    );
    await scrollTrainTo(tester, find.text('Tune (search best)'));
    await tester.tap(find.text('Tune (search best)'));
    await tester.pumpAndSettle();
    expect(find.widgetWithText(TextField, 'Trials'), findsOneWidget);

    await scrollTrainTo(tester, find.text('Ensemble (many models)'));
    await tester.tap(find.text('Ensemble (many models)'));
    await tester.pumpAndSettle();
    expect(find.widgetWithText(TextField, 'Trials'), findsNothing);
    await scrollTrainTo(tester, find.text('5 members'));
    expect(find.text('5 members'), findsOneWidget);

    await scrollTrainTo(tester, find.text('Tune (search best)'));
    await tester.tap(find.text('Tune (search best)'));
    await tester.pumpAndSettle();
    expect(find.text('5 members'), findsNothing);
    expect(find.widgetWithText(TextField, 'Trials'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('CSV CV and ensemble without the Rust engine explain '
      'honestly and stay disabled', (tester) async {
    RustEngine.resetForTest();
    await pumpApp(tester);
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();

    await scrollTrainTo(tester, find.text('Cross-validation (CV)'));
    await tester.tap(find.text('Cross-validation (CV)'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('Cross-validation needs the Rust engine build'),
      findsOneWidget,
    );
    expect(find.textContaining('Rust engine build လိုပါတယ်'), findsWidgets);
    await scrollTrainTo(tester, find.text('Run CV'));
    final cvButton = tester.widget<FilledButton>(
      find.ancestor(
        of: find.text('Run CV'),
        matching: find.byWidgetPredicate((w) => w is FilledButton),
      ),
    );
    expect(cvButton.onPressed, isNull);

    await scrollTrainTo(tester, find.text('Ensemble (many models)'));
    await tester.tap(find.text('Ensemble (many models)'));
    await tester.pumpAndSettle();
    await scrollTrainTo(
      tester,
      find.textContaining('Ensemble training needs the Rust engine build'),
    );
    expect(
      find.textContaining('Ensemble training needs the Rust engine build'),
      findsOneWidget,
    );
    await scrollTrainTo(tester, find.text('Train ensemble'));
    final trainButton = tester.widget<FilledButton>(
      find.ancestor(
        of: find.text('Train ensemble'),
        matching: find.byWidgetPredicate((w) => w is FilledButton),
      ),
    );
    expect(trainButton.onPressed, isNull);
    expect(tester.takeException(), isNull);
  });
}
