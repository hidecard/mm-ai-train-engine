/// v2.2 app UI: held-out evaluate + drift, Bot reply
/// controls (sampling), and Train/Bot polish overflow checks.
///
/// Unit tests cover the encode/parse contracts (reference_csv
/// in single + ensemble requests, drift parsing/sorting,
/// malformed drift, sampling options encoding/defaults);
/// widget tests drive Train -> pick held-out CSV -> evaluate
/// (request carries held-out csv + training reference_csv,
/// drift rows render PSI-sorted), the in-sample label, the
/// ensemble held-out path, sampling controls (render, change,
/// reset, values reach the fake chat engine, unsupported
/// engine note + fallback), and phone/desktop x light/dark
/// pumps with no overflow. All fakes injected — no native
/// library, no platform channel.
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0,
  1, 2, 3, 4, 5, 6, 7, 8,
]);

const sampleCsv =
    'x1,x2,label\n'
    '-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta\n-1,0,alpha\n3,3,beta';

const heldOutCsv =
    'x1,x2,label\n'
    '-3,-1,alpha\n3,0,beta\n-1,3,alpha\n2,2,beta';

/// Classification reply shaped like the Rust FFI. Drift
/// features are deliberately NOT PSI-sorted here (x1 before
/// x2) so the parser/UI sorting is what orders them; x2 has a
/// null mean_shift_std_units (constant reference).
Map<String, dynamic> classificationReply({
  bool ensemble = false,
  bool drift = false,
}) => {
  'ok': true,
  'kind': ensemble ? 'ensemble' : 'mlp',
  if (ensemble) 'architecture': 'mmte-ensemble',
  if (ensemble) 'members': 5,
  'ece_reliable': false,
  'task': 'classification',
  'model': ensemble ? 'ensemble (5 members)' : 'mlp',
  'rows': 4,
  'label_column': 'label',
  'feature_names': ['x1', 'x2'],
  'classification': {
    'class_names': ['alpha', 'beta'],
    'accuracy': 1.0,
    'log_loss': 0.1,
    'brier_score': 0.05,
    'brier_score_binary': 0.025,
    'roc_auc_macro_ovr': 1.0,
    'pr_auc_macro_ovr': 1.0,
    'calibration': {'ece': 0.05, 'maximum_calibration_error': 0.1, 'bins': []},
    'per_class': [
      {
        'name': 'alpha',
        'precision': 1.0,
        'recall': 1.0,
        'f1': 1.0,
        'support': 2,
        'predicted': 2,
      },
      {
        'name': 'beta',
        'precision': 1.0,
        'recall': 1.0,
        'f1': 1.0,
        'support': 2,
        'predicted': 2,
      },
    ],
    'confusion_matrix': [
      [2, 0],
      [0, 2],
    ],
  },
  'regression': null,
  'drift': drift
      ? {
          'reference_rows': 6,
          'eval_rows': 4,
          'bins': 10,
          'max_psi': 0.31,
          'psi_thresholds':
              'heuristic rule of thumb: <0.1 stable, '
              '<0.25 moderate, >=0.25 significant (not a statistical test)',
          'features': [
            {
              'index': 0,
              'name': 'x1',
              'reference_mean': 0.0,
              'reference_std': 2.0,
              'eval_mean': 1.0,
              'eval_std': 2.5,
              'mean_shift': 1.0,
              'mean_shift_std_units': 0.5,
              'psi': 0.05,
              'level': 'stable',
            },
            {
              'index': 1,
              'name': 'x2',
              'reference_mean': 0.0,
              'reference_std': 0.0,
              'eval_mean': 1.0,
              'eval_std': 1.0,
              'mean_shift': 1.0,
              'mean_shift_std_units': null,
              'psi': 0.31,
              'level': 'significant',
            },
          ],
        }
      : null,
  'notes': <String>[],
};

/// Fake evaluate runner: drift reply iff the request carried
/// a reference_csv (like the real engine), ensemble reply iff
/// the bundle form was sent.
class FakeEvaluateRunner {
  final List<String> requests = [];

  Future<RustEvaluateResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    return parseRustEvaluateReply(
      jsonEncode(
        classificationReply(
          ensemble: decoded.containsKey('model_gguf_base64'),
          drift: decoded.containsKey('reference_csv'),
        ),
      ),
    );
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

const textInfo = RustModelInfo(
  kind: 'text',
  name: 'tiny GPT text model',
  architecture: 'mmte-gpt',
  isText: true,
);

/// Fake sampling-capable chat engine: records the options it
/// was asked with.
class FakeSamplingChatEngine implements SamplingChatEngine {
  FakeSamplingChatEngine({this.canSample = true});

  final bool canSample;
  final List<String> questions = [];
  final List<ChatSamplingOptions> sampledOptions = [];
  final List<String> plainQuestions = [];

  @override
  String get label => 'Fake sampling engine';

  @override
  bool get canChat => true;

  @override
  bool get canChatWithSampling => canSample;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) => textInfo;

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustChatResult chat(Uint8List modelBytes, String question) {
    plainQuestions.add(question);
    return const RustChatResult(answer: 'Plain answer.');
  }

  @override
  RustChatResult chatWithSampling(
    Uint8List modelBytes,
    String question,
    ChatSamplingOptions options,
  ) {
    questions.add(question);
    sampledOptions.add(options);
    return const RustChatResult(
      answer: 'Sampled answer.',
      samplingApplied: true,
    );
  }
}

/// Fake plain chat engine (older build): no sampling surface.
class FakePlainChatEngine implements ChatEngine {
  final List<String> questions = [];

  @override
  String get label => 'Fake plain engine';

  @override
  bool get canChat => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) => textInfo;

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustChatResult chat(Uint8List modelBytes, String question) {
    questions.add(question);
    return const RustChatResult(answer: 'Plain answer.');
  }
}

MmModel sampleModel() => MmModel.fromJsonString('''
{
  "format": "mm-ai-train-engine-model", "version": 1,
  "task": "classification", "activation": "relu",
  "sizes": [2, 3],
  "feature_names": ["x1", "x2"], "label_name": "label",
  "class_names": ["alpha", "beta", "gamma"], "output_names": [],
  "standardization": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
  "target_standardization": {"mean": [], "std": []},
  "final_loss": 0.1, "final_accuracy": 1.0,
  "params": [
    {"name": "layer0.weight", "shape": [2, 3],
     "data": [2.0, 0.0, 0.0, 0.0, 2.0, 0.0]},
    {"name": "layer0.bias", "shape": [3], "data": [0.0, 0.0, -1.0]}
  ]
}
''');

Future<void> pumpHome(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  Size size = const Size(390, 844),
  EnsembleRunner? ensembleRunner,
  EvaluateRunner? evaluateRunner,
  ChatEngine? chatEngine,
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
        pickTextFile: ({required extensions}) async =>
            const PickedTextFile(name: 'heldout.csv', text: heldOutCsv),
        pickBytesFile: ({required extensions}) async =>
            PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes),
        chatEngine: chatEngine,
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
  for (var i = 0; i < 60; i++) {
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
  final trainButton = find.byIcon(Icons.play_arrow);
  await scrollTrainTo(tester, trainButton);
  await tester.tap(trainButton);
  await tester.pumpAndSettle();
}

Future<void> pumpBot(
  WidgetTester tester, {
  required ChatEngine chatEngine,
  Brightness brightness = Brightness.light,
  Size size = const Size(390, 844),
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
      home: Scaffold(
        body: BotPage(
          model: sampleModel(),
          modelName: 'Sample',
          loadError: null,
          onImportModel: (_, __) {},
          tryLoadRustEngine: false,
          chatEngine: chatEngine,
          pickBytesFile: ({required extensions}) async =>
              PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes),
        ),
      ),
    ),
  );
  await tester.pump();
}

Future<void> enterChatMode(WidgetTester tester) async {
  await tester.tap(find.text('Pick GGUF text model'));
  await tester.pumpAndSettle();
  expect(find.text('Reply controls'), findsOneWidget);
}

Future<void> askQuestion(WidgetTester tester, String question) async {
  await tester.enterText(find.byType(TextField).last, question);
  await tester.tap(find.text('Send'));
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 150));
  await tester.pumpAndSettle();
}

void main() {
  group('held-out evaluate contract', () {
    test('reference_csv encoded for single + ensemble, absent when empty', () {
      final single =
          jsonDecode(
                encodeEvaluateRequest(
                  modelJson: '{}',
                  csv: heldOutCsv,
                  label: 'label',
                  referenceCsv: sampleCsv,
                ),
              )
              as Map<String, dynamic>;
      expect(single['csv'], heldOutCsv);
      expect(single['reference_csv'], sampleCsv);
      expect(single['label'], 'label');

      final ensemble =
          jsonDecode(
                encodeEnsembleEvaluateRequest(
                  ggufBytes: fakeGgufBytes,
                  csv: heldOutCsv,
                  label: 'label',
                  referenceCsv: sampleCsv,
                ),
              )
              as Map<String, dynamic>;
      expect(ensemble['reference_csv'], sampleCsv);
      expect(ensemble.containsKey('model_json'), isFalse);

      for (final reference in [null, '', '   ']) {
        final decoded =
            jsonDecode(
                  encodeEvaluateRequest(
                    modelJson: '{}',
                    csv: sampleCsv,
                    label: 'label',
                    referenceCsv: reference,
                  ),
                )
                as Map<String, dynamic>;
        expect(decoded.containsKey('reference_csv'), isFalse);
      }
    });

    test('drift parses typed, PSI-sorted, nullable mean shift', () {
      final result = parseRustEvaluateReply(
        jsonEncode(classificationReply(drift: true)),
      );
      expect(result.ok, isTrue);
      final drift = result.drift;
      expect(drift, isNotNull);
      expect(drift!.referenceRows, 6);
      expect(drift.evalRows, 4);
      expect(drift.bins, 10);
      expect(drift.maxPsi, closeTo(0.31, 1e-9));
      expect(drift.psiThresholds, contains('heuristic'));
      // Sorted PSI descending even though the reply was not.
      expect(drift.features.map((f) => f.name), ['x2', 'x1']);
      expect(drift.features.first.psi, closeTo(0.31, 1e-9));
      expect(drift.features.first.meanShiftStd, isNull);
      expect(drift.features.first.level, 'significant');
      expect(drift.features.last.meanShiftStd, closeTo(0.5, 1e-9));
      expect(drift.features.last.referenceMean, 0.0);
      expect(drift.features.last.evalMean, 1.0);
    });

    test('absent/null drift is fine, wrong-shape drift is malformed', () {
      expect(
        parseRustEvaluateReply(jsonEncode(classificationReply())).drift,
        isNull,
      );
      final absent =
          jsonDecode(jsonEncode(classificationReply())) as Map<String, dynamic>
            ..remove('drift');
      final absentResult = parseRustEvaluateReply(jsonEncode(absent));
      expect(absentResult.ok, isTrue);
      expect(absentResult.drift, isNull);

      Map<String, dynamic> withDrift(Object? drift) =>
          jsonDecode(jsonEncode(classificationReply())) as Map<String, dynamic>
            ..['drift'] = drift;
      for (final bad in [
        'drift',
        {'reference_rows': 6, 'eval_rows': 4, 'features': 'x'},
        {'eval_rows': 4, 'features': []},
        {
          'reference_rows': 6,
          'eval_rows': 4,
          'features': [
            {
              'name': 'x1',
              'reference_mean': 0,
              'reference_std': 1,
              'eval_mean': 0,
              'eval_std': 1,
              'mean_shift': 0,
              'mean_shift_std_units': 0,
              'psi': 'high',
            },
          ],
        },
        {
          'reference_rows': 6,
          'eval_rows': 4,
          'features': [
            {
              'name': 'x1',
              'reference_mean': 0,
              'reference_std': 1,
              'eval_mean': 0,
              'eval_std': 1,
              'mean_shift': 0,
              'mean_shift_std_units': 'far',
              'psi': 0.1,
            },
          ],
        },
      ]) {
        final result = parseRustEvaluateReply(jsonEncode(withDrift(bad)));
        expect(result.ok, isFalse, reason: '$bad');
        expect(result.error, contains('malformed'));
      }
    });

    test('sampling options defaults match engine, encode shape', () {
      const defaults = ChatSamplingOptions.defaults;
      expect(defaults.temperature, 0.7);
      expect(defaults.topK, 40);
      expect(defaults.topP, 1.0);
      expect(defaults.repetitionPenalty, 1.0);
      expect(defaults.isDefault, isTrue);
      expect(jsonDecode(encodeChatSamplingOptions(defaults)), {
        'temperature': 0.7,
        'top_k': 40,
        'top_p': 1.0,
        'repetition_penalty': 1.0,
      });
      final custom = defaults.copyWith(
        temperature: 1.2,
        topK: 0,
        topP: 0.9,
        repetitionPenalty: 1.3,
        tokens: 80,
        seed: 42,
      );
      expect(custom.isDefault, isFalse);
      expect(jsonDecode(encodeChatSamplingOptions(custom)), {
        'temperature': 1.2,
        'top_k': 0,
        'top_p': 0.9,
        'repetition_penalty': 1.3,
        'tokens': 80,
        'seed': 42,
      });
    });
  });

  testWidgets('held-out picker flow: request, label, drift sorted', (
    tester,
  ) async {
    final evaluate = FakeEvaluateRunner();
    await pumpHome(tester, evaluateRunner: evaluate.call);
    await trainSampleCsv(tester);

    await scrollTrainTo(tester, find.text('Model evaluation'));
    expect(find.text('Training data (in-sample)'), findsOneWidget);
    expect(find.text('Held-out CSV (honest estimate)'), findsOneWidget);
    expect(find.textContaining('No held-out CSV picked yet.'), findsOneWidget);

    await scrollTrainTo(tester, find.text('Pick held-out CSV'));
    await tester.tap(find.text('Pick held-out CSV'));
    await tester.pumpAndSettle();
    expect(find.text('heldout.csv'), findsOneWidget);
    expect(find.text('Replace held-out CSV'), findsOneWidget);

    await scrollTrainTo(tester, find.text('Evaluate held-out CSV'));
    await tester.tap(find.text('Evaluate held-out CSV'));
    await tester.pumpAndSettle();

    expect(evaluate.requests, hasLength(1));
    final decoded =
        jsonDecode(evaluate.requests.single) as Map<String, dynamic>;
    expect(decoded['csv'], heldOutCsv);
    expect(decoded['reference_csv'], sampleCsv);
    expect(decoded['label'], 'label');
    expect(decoded.containsKey('model_json'), isTrue);

    await scrollTrainTo(tester, find.text('Evaluation (held-out data)'));
    expect(
      find.textContaining('Held-out: scored on "heldout.csv"'),
      findsOneWidget,
    );
    expect(find.textContaining('honest'), findsWidgets);
    await scrollTrainTo(tester, find.text('Feature drift vs training data'));
    expect(find.textContaining('PSI 0.3100'), findsOneWidget);
    expect(find.textContaining('large (heuristic)'), findsOneWidget);
    expect(find.textContaining('PSI 0.0500'), findsOneWidget);
    expect(find.textContaining('small (heuristic)'), findsOneWidget);
    expect(find.textContaining('not a guarantee'), findsOneWidget);
    expect(
      find.textContaining('mean shift n/a (constant reference)'),
      findsOneWidget,
    );
    expect(find.textContaining('mean shift 0.5000 ref-std'), findsOneWidget);
    // PSI descending: x2 (0.31) renders above x1 (0.05).
    final x2Y = tester.getTopLeft(find.textContaining('PSI 0.3100')).dy;
    final x1Y = tester.getTopLeft(find.textContaining('PSI 0.0500')).dy;
    expect(x2Y, lessThan(x1Y));
    expect(tester.takeException(), isNull);

    // Clear removes the picked file (result stays labelled).
    await scrollTrainTo(tester, find.text('Clear'));
    await tester.tap(find.text('Clear'));
    await tester.pumpAndSettle();
    expect(find.text('heldout.csv'), findsNothing);
    expect(find.text('Pick held-out CSV'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('in-sample evaluate still labelled, no reference sent', (
    tester,
  ) async {
    final evaluate = FakeEvaluateRunner();
    await pumpHome(tester, evaluateRunner: evaluate.call);
    await trainSampleCsv(tester);

    await scrollTrainTo(tester, find.text('Evaluate on training data'));
    await tester.tap(find.text('Evaluate on training data'));
    await tester.pumpAndSettle();

    final decoded =
        jsonDecode(evaluate.requests.single) as Map<String, dynamic>;
    expect(decoded['csv'], sampleCsv);
    expect(decoded.containsKey('reference_csv'), isFalse);

    await scrollTrainTo(tester, find.text('Evaluation (training data)'));
    expect(
      find.textContaining('In-sample: scored on the training data'),
      findsOneWidget,
    );
    expect(find.text('Feature drift vs training data'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('ensemble held-out evaluate scores bundle with drift', (
    tester,
  ) async {
    final evaluate = FakeEvaluateRunner();
    await pumpHome(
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

    await scrollTrainTo(tester, find.text('Pick held-out CSV'));
    await tester.tap(find.text('Pick held-out CSV'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Evaluate ensemble on held-out CSV'));
    await tester.tap(find.text('Evaluate ensemble on held-out CSV'));
    await tester.pumpAndSettle();

    final decoded =
        jsonDecode(evaluate.requests.single) as Map<String, dynamic>;
    expect(base64Decode(decoded['model_gguf_base64'] as String), fakeGgufBytes);
    expect(decoded['csv'], heldOutCsv);
    expect(decoded['reference_csv'], sampleCsv);

    await scrollTrainTo(tester, find.text('Evaluation (held-out data)'));
    expect(
      find.textContaining('Ensemble · 5 members averaged'),
      findsOneWidget,
    );
    await scrollTrainTo(tester, find.text('Feature drift vs training data'));
    expect(find.textContaining('PSI 0.3100'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('sampling controls render, change, reset, reach engine', (
    tester,
  ) async {
    final engine = FakeSamplingChatEngine();
    await pumpBot(tester, chatEngine: engine);
    await enterChatMode(tester);

    // Collapsed summary shows the defaults.
    expect(find.textContaining('Temperature 0.70'), findsOneWidget);
    await tester.tap(find.text('Reply controls'));
    await tester.pumpAndSettle();
    expect(find.byType(Slider), findsNWidgets(4));
    expect(find.text('Temperature'), findsOneWidget);
    expect(find.text('Top-k'), findsOneWidget);
    expect(find.text('Top-p'), findsOneWidget);
    expect(find.text('Repetition penalty'), findsOneWidget);
    expect(find.text('1.00 (off)'), findsWidgets);
    expect(find.text('Reset defaults'), findsOneWidget);

    // Change temperature, then reset back to defaults.
    final temperature = find.byType(Slider).first;
    await tester.ensureVisible(temperature);
    await tester.pumpAndSettle();
    await tester.drag(temperature, const Offset(80, 0));
    await tester.pumpAndSettle();
    expect(find.text('0.70'), findsNothing);

    await tester.ensureVisible(find.text('Reset defaults'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Reset defaults'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Temperature 0.70'), findsOneWidget);

    // Change again and ask: values reach the fake engine.
    await tester.ensureVisible(temperature);
    await tester.pumpAndSettle();
    await tester.drag(temperature, const Offset(80, 0));
    await tester.pumpAndSettle();
    await askQuestion(tester, 'Hello?');
    expect(engine.questions, ['Hello?']);
    expect(engine.plainQuestions, isEmpty);
    expect(engine.sampledOptions, hasLength(1));
    final options = engine.sampledOptions.single;
    expect(options.temperature, isNot(0.7));
    expect(options.topK, 40);
    expect(options.topP, 1.0);
    expect(options.repetitionPenalty, 1.0);
    expect(find.textContaining('Sampled answer.'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('older engine: controls note + plain chat fallback', (
    tester,
  ) async {
    final engine = FakePlainChatEngine();
    await pumpBot(tester, chatEngine: engine);
    await enterChatMode(tester);
    expect(find.textContaining('Needs a newer Rust engine'), findsOneWidget);
    await askQuestion(tester, 'Hello?');
    expect(engine.questions, ['Hello?']);
    expect(find.textContaining('Plain answer.'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  for (final size in [const Size(360, 800), const Size(1280, 800)]) {
    for (final brightness in [Brightness.light, Brightness.dark]) {
      testWidgets(
        'Train+Bot no overflow ${size.width.toInt()}x${size.height.toInt()} '
        '${brightness.name}',
        (tester) async {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.reset);
          tester.platformDispatcher.platformBrightnessTestValue = brightness;
          addTearDown(
            tester.platformDispatcher.clearPlatformBrightnessTestValue,
          );
          final evaluate = FakeEvaluateRunner();
          final engine = FakeSamplingChatEngine();
          await tester.pumpWidget(
            MmApp(
              pickTextFile: ({required extensions}) async =>
                  const PickedTextFile(name: 'heldout.csv', text: heldOutCsv),
              pickBytesFile: ({required extensions}) async =>
                  PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes),
              chatEngine: engine,
              evaluateRunner: evaluate.call,
              // Deterministic theme: storage unavailable keeps
              // ThemeMode.system (the test brightness above).
              libraryStoreLoader: () async =>
                  throw StateError('no storage in test'),
            ),
          );
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 100));
          expect(find.text('Train a model'), findsOneWidget);
          expect(tester.takeException(), isNull);

          // Evaluate section reachable on Train.
          await scrollTrainTo(tester, find.text('Model evaluation'));
          expect(find.text('Held-out CSV (honest estimate)'), findsOneWidget);
          expect(tester.takeException(), isNull);

          // Bot: enter chat, expand controls, composer visible.
          await tester.tap(find.text('Bot').last);
          await tester.pumpAndSettle();
          await enterChatMode(tester);
          await tester.tap(find.text('Reply controls'));
          await tester.pumpAndSettle();
          expect(find.byType(Slider), findsNWidgets(4));
          expect(find.text('Send'), findsOneWidget);
          final sendRect = tester.getRect(find.text('Send'));
          expect(sendRect.bottom, lessThanOrEqualTo(size.height));
          expect(tester.takeException(), isNull);
        },
      );
    }
  }
}
