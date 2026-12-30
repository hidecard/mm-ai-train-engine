/// v2.1 app UI: Train "Evaluate model" (`mmte_evaluate_json`).
///
/// Unit tests cover the pure encode/parse contract (single +
/// ensemble request shapes, classification/regression replies,
/// undefined metrics as null, error/malformed replies);
/// widget tests drive Train CSV -> Evaluate model -> metrics
/// panel with the in-sample label, the ensemble button, the
/// error state, and the honest no-Rust-engine message — with
/// injected fakes, no native library.
import 'dart:convert';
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

const sampleCsv =
    'x1,x2,label\n'
    '-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta\n-1,0,alpha\n3,3,beta';

/// Classification reply shaped exactly like the Rust FFI
/// (EvaluateReport::to_json body + ok/kind/ece_reliable).
Map<String, dynamic> classificationReply({bool ensemble = false}) => {
  'ok': true,
  'kind': ensemble ? 'ensemble' : 'mlp',
  if (ensemble) 'architecture': 'mmte-ensemble',
  if (ensemble) 'members': 5,
  'ece_reliable': false,
  'task': 'classification',
  'model': ensemble ? 'ensemble (5 members)' : 'mlp',
  'rows': 6,
  'label_column': 'label',
  'feature_names': ['x1', 'x2'],
  'classification': {
    'class_names': ['alpha', 'beta'],
    'accuracy': 0.8333,
    'log_loss': 0.2105,
    'brier_score': 0.1234,
    'brier_score_binary': 0.0617,
    'roc_auc_macro_ovr': 0.8889,
    'roc_auc_classes_defined': 2,
    'roc_auc_per_class': [0.8889, 0.8889],
    'pr_auc_macro_ovr': 0.9167,
    'pr_auc_classes_defined': 2,
    'pr_auc_per_class': [0.9167, 0.9167],
    'calibration': {
      'basis': 'top-label',
      'samples': 6,
      'ece': 0.0833,
      'maximum_calibration_error': 0.25,
      'bins': [
        {
          'lower': 0.0,
          'upper': 0.5,
          'count': 0,
          'mean_predicted': null,
          'observed_frequency': null,
        },
        {
          'lower': 0.5,
          'upper': 1.0,
          'count': 6,
          'mean_predicted': 0.9167,
          'observed_frequency': 0.8333,
        },
      ],
    },
    'calibration_per_class': [null, null],
    'per_class': [
      {
        'name': 'alpha',
        'precision': 1.0,
        'recall': 0.6667,
        'f1': 0.8,
        'support': 3,
        'predicted': 2,
      },
      {
        'name': 'beta',
        'precision': 0.75,
        'recall': 1.0,
        'f1': 0.8571,
        'support': 3,
        'predicted': 4,
      },
    ],
    'macro_avg': {'precision': 0.875, 'recall': 0.8333, 'f1': 0.8286},
    'weighted_avg': {'precision': 0.875, 'recall': 0.8333, 'f1': 0.8286},
    'confusion_matrix': [
      [2, 1],
      [0, 3],
    ],
    'confusion_row_normalized': [
      [0.6667, 0.3333],
      [0.0, 1.0],
    ],
  },
  'regression': null,
  'drift': null,
  'notes': [
    'calibration ECE/bins are based on only 6 rows; bins with few '
        'examples are noisy and ECE is unreliable at this sample size',
  ],
};

class FakeEvaluateRunner {
  final List<String> requests = [];
  RustEvaluateResult result = parseRustEvaluateReply(
    jsonEncode(classificationReply()),
  );

  Future<RustEvaluateResult> call(String inputJson) async {
    requests.add(inputJson);
    return result;
  }
}

class FakeEnsembleTrainer {
  Future<RustEnsembleResult> call(String inputJson) async {
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    return parseRustEnsembleReply(
      jsonEncode({
        'ok': true,
        'kind': 'ensemble',
        'architecture': 'mmte-ensemble',
        'members': decoded['members'],
        'metric': 'accuracy',
        'val_metric': 0.95,
        'model_gguf_base64': base64Encode(fakeGgufBytes),
      }),
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  Size size = const Size(390, 844),
  EnsembleRunner? ensembleRunner,
  EvaluateRunner? evaluateRunner,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.teal,
          brightness: brightness,
        ),
        useMaterial3: true,
      ),
      home: HomePage(
        pickTextFile: ({required extensions}) async => null,
        pickBytesFile: ({required extensions}) async => null,
        ensembleRunner: ensembleRunner,
        evaluateRunner: evaluateRunner,
        libraryStoreLoader: loadDefaultLibraryStore,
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

Future<void> trainSampleCsv(WidgetTester tester) async {
  await tester.enterText(find.byType(TextField).first, sampleCsv);
  await tester.pumpAndSettle();
  // The FilledButton, not the bottom-nav 'Train' label.
  final trainButton = find.byIcon(Icons.play_arrow);
  await scrollTrainTo(tester, trainButton);
  await tester.tap(trainButton);
  await tester.pumpAndSettle();
}

void main() {
  group('evaluate contract', () {
    test('single request shape: model_json, csv, label (no repeats)', () {
      final decoded =
          jsonDecode(
                encodeEvaluateRequest(
                  modelJson: '{"format":"x"}',
                  csv: sampleCsv,
                  label: 'label',
                ),
              )
              as Map<String, dynamic>;
      expect(decoded, {
        'model_json': '{"format":"x"}',
        'csv': sampleCsv,
        'label': 'label',
      });
    });

    test('ensemble request shape: model_gguf_base64, csv, label', () {
      final decoded =
          jsonDecode(
                encodeEnsembleEvaluateRequest(
                  ggufBytes: fakeGgufBytes,
                  csv: sampleCsv,
                  label: 'label',
                ),
              )
              as Map<String, dynamic>;
      expect(
        base64Decode(decoded['model_gguf_base64'] as String),
        fakeGgufBytes,
      );
      expect(decoded['csv'], sampleCsv);
      expect(decoded['label'], 'label');
      expect(decoded.containsKey('model_json'), isFalse);
    });

    test('classification reply parses headline/per-class/confusion', () {
      final result = parseRustEvaluateReply(
        jsonEncode(classificationReply(ensemble: true)),
      );
      expect(result.ok, isTrue);
      expect(result.isClassification, isTrue);
      expect(result.isEnsemble, isTrue);
      expect(result.members, 5);
      expect(result.rows, 6);
      expect(result.labelColumn, 'label');
      expect(result.eceReliable, isFalse);
      expect(result.accuracy, closeTo(0.8333, 1e-9));
      expect(result.logLoss, closeTo(0.2105, 1e-9));
      expect(result.brierScore, closeTo(0.1234, 1e-9));
      expect(result.rocAucMacro, closeTo(0.8889, 1e-9));
      expect(result.prAucMacro, closeTo(0.9167, 1e-9));
      expect(result.calibrationEce, closeTo(0.0833, 1e-9));
      expect(result.calibrationBins, hasLength(2));
      expect(result.calibrationBins.first.meanPredicted, isNull);
      expect(result.perClass.map((c) => c.name), ['alpha', 'beta']);
      expect(result.perClass.first.f1, 0.8);
      expect(result.perClass.first.support, 3);
      expect(result.confusion, [
        [2, 1],
        [0, 3],
      ]);
      expect(result.notes.single, contains('unreliable'));
    });

    test('undefined metrics stay null (single-class AUC, constant R2)', () {
      // JSON round-trip so nested maps are Map<String, dynamic>
      // and a null metric can be assigned.
      final single =
          jsonDecode(jsonEncode(classificationReply())) as Map<String, dynamic>;
      (single['classification'] as Map<String, dynamic>)['roc_auc_macro_ovr'] =
          null;
      final parsed = parseRustEvaluateReply(jsonEncode(single));
      expect(parsed.ok, isTrue);
      expect(parsed.rocAucMacro, isNull);

      final regression = parseRustEvaluateReply(
        jsonEncode({
          'ok': true,
          'kind': 'mlp',
          'ece_reliable': null,
          'task': 'regression',
          'rows': 3,
          'label_column': 'target',
          'classification': null,
          'regression': {
            'outputs': [
              {
                'name': 'target',
                'mae': 3.0,
                'rmse': 3.0,
                'r2': null,
                'mean_actual': 3.0,
                'mean_predicted': 0.0,
              },
            ],
            'mae': 3.0,
            'rmse': 3.0,
            'r2': null,
          },
          'drift': null,
          'notes': ['R² is n/a for output "target"'],
        }),
      );
      expect(regression.ok, isTrue);
      expect(regression.isClassification, isFalse);
      expect(regression.eceReliable, isNull);
      expect(regression.mae, 3.0);
      expect(regression.r2, isNull);
      expect(regression.outputs.single.r2, isNull);
    });

    test('error and malformed replies become failures', () {
      expect(
        parseRustEvaluateReply(
          '{"ok":false,"error":"label column \\"nope\\" not found"}',
        ).error,
        contains('not found'),
      );
      expect(
        parseRustEvaluateReply('{"error":"bad csv"}').error,
        contains('bad csv'),
      );
      for (final reply in [
        'not json',
        '{"ok":true,"task":"classification","rows":0,"classification":{}}',
        '{"ok":true,"task":"clustering","rows":6}',
        // Confusion matrix does not match the class count.
        jsonEncode({
          ...classificationReply(),
          'classification': {
            ...(classificationReply()['classification']
                as Map<String, dynamic>),
            'confusion_matrix': [
              [2, 1],
            ],
          },
        }),
        // Ensemble kind without a member count.
        jsonEncode({...classificationReply(), 'kind': 'ensemble'}),
      ]) {
        expect(parseRustEvaluateReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('no native library -> evaluate isolate unavailable', () async {
      RustEngine.resetForTest();
      final result = await evaluateInIsolate(
        encodeEvaluateRequest(modelJson: '{}', csv: sampleCsv, label: 'label'),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('unavailable'));
    });
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets(
      'Train CSV -> Evaluate model -> in-sample metrics (${brightness.name}, phone)',
      (tester) async {
        final evaluate = FakeEvaluateRunner();
        await pumpApp(
          tester,
          brightness: brightness,
          evaluateRunner: evaluate.call,
        );
        await trainSampleCsv(tester);

        await scrollTrainTo(tester, find.text('Evaluate on training data'));
        await tester.tap(find.text('Evaluate on training data'));
        await tester.pumpAndSettle();

        expect(evaluate.requests, hasLength(1));
        final decoded =
            jsonDecode(evaluate.requests.single) as Map<String, dynamic>;
        expect(decoded['label'], 'label');
        expect(decoded['csv'], contains('x1,x2,label'));
        expect(decoded.containsKey('repeats'), isFalse);
        final modelJson =
            jsonDecode(decoded['model_json'] as String) as Map<String, dynamic>;
        expect(modelJson['feature_names'], ['x1', 'x2']);

        await scrollTrainTo(tester, find.text('Evaluation (training data)'));
        // Honest label before the numbers: in-sample, optimistic.
        expect(
          find.textContaining('In-sample: scored on the training data'),
          findsOneWidget,
        );
        expect(find.textContaining('not held-out'), findsOneWidget);
        expect(find.textContaining('Accuracy 0.8333'), findsOneWidget);
        expect(find.textContaining('Log loss 0.2105'), findsOneWidget);
        expect(find.textContaining('Brier 0.1234'), findsOneWidget);
        expect(find.textContaining('ROC AUC 0.8889'), findsOneWidget);
        expect(find.textContaining('Calibration ECE 0.0833'), findsOneWidget);
        expect(
          find.textContaining('unreliable at this sample size'),
          findsWidgets,
        );
        expect(
          find.textContaining('P 1.0000 · R 0.6667 · F1 0.8000 · n=3'),
          findsOneWidget,
        );
        expect(find.textContaining('alpha → alpha 2, beta 1'), findsOneWidget);
        expect(find.textContaining('beta → alpha 0, beta 3'), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets('Train ensemble -> Evaluate model scores the bundle', (
    tester,
  ) async {
    final evaluate = FakeEvaluateRunner()
      ..result = parseRustEvaluateReply(
        jsonEncode(classificationReply(ensemble: true)),
      );
    await pumpApp(
      tester,
      ensembleRunner: FakeEnsembleTrainer().call,
      evaluateRunner: evaluate.call,
    );
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Ensemble (many models)'));
    await tester.tap(find.text('Ensemble (many models)'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train ensemble'));
    await tester.tap(find.text('Train ensemble'));
    await tester.pumpAndSettle();

    await scrollTrainTo(
      tester,
      find.text('Evaluate ensemble on training data'),
    );
    await tester.tap(find.text('Evaluate ensemble on training data'));
    await tester.pumpAndSettle();

    expect(evaluate.requests, hasLength(1));
    final decoded =
        jsonDecode(evaluate.requests.single) as Map<String, dynamic>;
    expect(base64Decode(decoded['model_gguf_base64'] as String), fakeGgufBytes);
    expect(decoded.containsKey('model_json'), isFalse);
    expect(decoded['label'], 'label');

    await scrollTrainTo(tester, find.text('Evaluation (training data)'));
    expect(
      find.textContaining('Ensemble · 5 members averaged'),
      findsOneWidget,
    );
    expect(
      find.textContaining('In-sample: scored on the training data'),
      findsOneWidget,
    );
    expect(find.textContaining('Accuracy 0.8333'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Evaluate error state shows the engine message', (tester) async {
    final evaluate = FakeEvaluateRunner()
      ..result = const RustEvaluateResult.failure(
        'evaluate: label column "nope" not found',
      );
    await pumpApp(tester, evaluateRunner: evaluate.call);
    await trainSampleCsv(tester);
    await scrollTrainTo(tester, find.text('Evaluate on training data'));
    await tester.tap(find.text('Evaluate on training data'));
    await tester.pumpAndSettle();
    await scrollTrainTo(
      tester,
      find.textContaining('Could not evaluate the model'),
    );
    expect(find.textContaining('Could not evaluate the model'), findsOneWidget);
    expect(find.textContaining('not found'), findsOneWidget);
    expect(find.text('Evaluation (training data)'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Evaluate without the Rust engine explains honestly', (
    tester,
  ) async {
    RustEngine.resetForTest();
    await pumpApp(tester);
    await trainSampleCsv(tester);
    // Explain's honest message rides in its card above; the
    // evaluate note lives in the Model evaluation section.
    await scrollTrainTo(
      tester,
      find.textContaining('Explain features needs the Rust engine build'),
    );
    expect(
      find.textContaining('Explain features needs the Rust engine build'),
      findsOneWidget,
    );
    await scrollTrainTo(
      tester,
      find.textContaining('Evaluate model needs the Rust engine build'),
    );
    expect(
      find.textContaining('Evaluate model needs the Rust engine build'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });
}
