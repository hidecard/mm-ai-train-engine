/// v1.8 app UI: Bot ensemble prediction + Train explain.
///
/// Unit tests cover the pure encode/parse contract for
/// `mmte_predict_ensemble_json` /
/// `mmte_predict_ensemble_base64_json`, ensemble
/// `mmte_model_info_json`, and `mmte_explain_json`; widget
/// tests drive Train ensemble -> Use in Bot -> feature
/// values -> averaged probabilities, picking a GGUF ensemble
/// bundle, Train CSV -> Explain features -> ranked bars, and
/// the honest no-Rust-engine messages — with injected fakes,
/// no native library.
import 'dart:convert';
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

const ensembleInfo = RustModelInfo(
  kind: 'ensemble',
  name: 'label',
  architecture: 'mmte-ensemble',
  isText: false,
  classes: ['alpha', 'beta'],
  features: ['x1', 'x2'],
  members: 5,
  task: 'classification',
);

class FakeEnsembleEngine implements EnsembleEngine {
  Uint8List? lastModelBytes;
  List<double>? lastFeatures;
  int predictCalls = 0;
  RustModelInfo info = ensembleInfo;
  RustEnsemblePredictResult result = parseRustEnsemblePredictReply(
    jsonEncode({
      'ok': true,
      'kind': 'ensemble',
      'architecture': 'mmte-ensemble',
      'members': 5,
      'task': 'classification',
      'classes': ['alpha', 'beta'],
      'probabilities': [0.25, 0.75],
      'predicted': 'beta',
      'predicted_index': 1,
    }),
  );

  @override
  String get label => 'Fake ensemble engine';

  @override
  bool get canPredictEnsemble => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastModelBytes = modelBytes;
    return info;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustEnsemblePredictResult predictEnsemble(
    Uint8List modelBytes,
    List<double> features,
  ) {
    predictCalls++;
    lastModelBytes = modelBytes;
    lastFeatures = features;
    return result;
  }
}

class FakeEnsembleTrainer {
  final List<String> requests = [];

  Future<RustEnsembleResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    // Like the real engine: GGUF bundle, deliberately no
    // model_json (one member must never pose as the bundle).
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

class FakeExplainRunner {
  final List<String> requests = [];

  Future<RustExplainResult> call(String inputJson) async {
    requests.add(inputJson);
    return parseRustExplainReply(
      jsonEncode({
        'metric': 'accuracy',
        'higher_is_better': true,
        'baseline': 0.9167,
        'rows': 6,
        'repeats': 10,
        'seed': 42,
        'features': [
          {
            'index': 0,
            'name': 'x1',
            'importance': 0.3,
            'std': 0.02,
            'share': 0.75,
          },
          {
            'index': 1,
            'name': 'x2',
            'importance': 0.1,
            'std': 0.01,
            'share': 0.25,
          },
        ],
      }),
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  Size size = const Size(390, 844),
  EnsembleEngine? ensembleEngine,
  EnsembleRunner? ensembleRunner,
  ExplainRunner? explainRunner,
  BytesFilePicker? pickBytesFile,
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
        pickBytesFile: pickBytesFile ?? ({required extensions}) async => null,
        ensembleEngine: ensembleEngine,
        ensembleRunner: ensembleRunner,
        explainRunner: explainRunner,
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

const sampleCsv =
    'x1,x2,label\n'
    '-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta\n-1,0,alpha\n3,3,beta';

void main() {
  group('ensemble predict contract', () {
    test('base64 request shape: model_gguf_base64 + features', () {
      final decoded =
          jsonDecode(
                encodeEnsemblePredictBase64Request(
                  ggufBytes: fakeGgufBytes,
                  features: const [1.2, 3.4],
                ),
              )
              as Map<String, dynamic>;
      expect(
        base64Decode(decoded['model_gguf_base64'] as String),
        fakeGgufBytes,
      );
      expect(decoded['features'], [1.2, 3.4]);
    });

    test('classification reply parses members/classes/probabilities', () {
      final result = parseRustEnsemblePredictReply(
        jsonEncode({
          'ok': true,
          'kind': 'ensemble',
          'members': 5,
          'task': 'classification',
          'classes': ['alpha', 'beta'],
          'probabilities': [0.25, 0.75],
          'predicted': 'beta',
          'predicted_index': 1,
        }),
      );
      expect(result.ok, isTrue);
      expect(result.isClassification, isTrue);
      expect(result.members, 5);
      expect(result.predicted, 'beta');
      expect(result.probabilities, [0.25, 0.75]);
    });

    test('regression reply parses output names/outputs', () {
      final result = parseRustEnsemblePredictReply(
        jsonEncode({
          'ok': true,
          'kind': 'ensemble',
          'members': 3,
          'task': 'regression',
          'output_names': ['price'],
          'outputs': [42.5],
        }),
      );
      expect(result.ok, isTrue);
      expect(result.isClassification, isFalse);
      expect(result.outputNames, ['price']);
      expect(result.outputs, [42.5]);
    });

    test('both error shapes and malformed replies become failures', () {
      expect(
        parseRustEnsemblePredictReply(
          '{"ok":false,"error":"wrong feature count"}',
        ).error,
        contains('wrong feature count'),
      );
      // Raw-bytes entry point: plain {"error": ...}, no ok.
      expect(
        parseRustEnsemblePredictReply('{"error":"not an ensemble"}').error,
        contains('not an ensemble'),
      );
      for (final reply in [
        'not json',
        '{"ok":true,"kind":"mlp","members":5,"task":"classification",'
            '"classes":["a"],"probabilities":[1.0],"predicted":"a",'
            '"predicted_index":0}',
        '{"ok":true,"kind":"ensemble","members":0,'
            '"task":"classification","classes":["a"],'
            '"probabilities":[1.0],"predicted":"a","predicted_index":0}',
        // predicted disagrees with predicted_index.
        '{"ok":true,"kind":"ensemble","members":5,'
            '"task":"classification","classes":["a","b"],'
            '"probabilities":[0.5,0.5],"predicted":"a",'
            '"predicted_index":1}',
        '{"ok":true,"kind":"ensemble","members":5,'
            '"task":"regression","output_names":["y"],"outputs":[]}',
      ]) {
        expect(parseRustEnsemblePredictReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('model info parses ensemble features/classes/members', () {
      final info = parseRustModelInfo(
        jsonEncode({
          'kind': 'ensemble',
          'name': 'label',
          'architecture': 'mmte-ensemble',
          'is_text': false,
          'task': 'classification',
          'features': ['x1', 'x2'],
          'classes': ['alpha', 'beta'],
          'outputs': <String>[],
          'members': 5,
        }),
      );
      expect(info, isNotNull);
      expect(info!.isEnsemble, isTrue);
      expect(info.features, ['x1', 'x2']);
      expect(info.classes, ['alpha', 'beta']);
      expect(info.members, 5);
      expect(info.task, 'classification');
      // Malformed member count rejects the info.
      expect(
        parseRustModelInfo(
          '{"kind":"ensemble","name":"x",'
          '"architecture":"mmte-ensemble","is_text":false,'
          '"members":0}',
        ),
        isNull,
      );
    });
  });

  group('explain contract', () {
    test('request shape: model_json, csv, label, repeats, seed', () {
      final decoded =
          jsonDecode(
                encodeExplainRequest(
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
        'repeats': 10,
        'seed': 42,
      });
    });

    test('reply parses baseline and ranked features', () {
      final result = FakeExplainRunner();
      return result.call('{}').then((parsed) {
        expect(parsed.ok, isTrue);
        expect(parsed.metric, 'accuracy');
        expect(parsed.baseline, closeTo(0.9167, 1e-9));
        expect(parsed.rows, 6);
        expect(parsed.features.map((f) => f.name), ['x1', 'x2']);
        expect(parsed.features.first.share, 0.75);
        expect(parsed.features.first.importance, 0.3);
        expect(parsed.features.first.std, 0.02);
      });
    });

    test('error and malformed replies become failures', () {
      expect(
        parseRustExplainReply('{"ok":false,"error":"label missing"}').error,
        contains('label missing'),
      );
      expect(
        parseRustExplainReply('{"error":"bad csv"}').error,
        contains('bad csv'),
      );
      for (final reply in [
        'not json',
        '{"metric":"accuracy","baseline":0.9,"rows":0,"features":[]}',
        '{"metric":"accuracy","baseline":0.9,"rows":6,"features":'
            '[{"name":"x1","importance":0.3,"std":0.02,"share":1.5}]}',
        '{"metric":"accuracy","baseline":0.9,"rows":6,"features":'
            '[{"name":"","importance":0.3,"std":0.02,"share":0.5}]}',
      ]) {
        expect(parseRustExplainReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('no native library -> explain isolate unavailable', () async {
      RustEngine.resetForTest();
      final result = await explainInIsolate(
        encodeExplainRequest(modelJson: '{}', csv: sampleCsv, label: 'label'),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('unavailable'));
    });
  });

  testWidgets('Train ensemble -> Use in Bot -> feature values -> '
      'averaged probabilities (phone)', (tester) async {
    final engine = FakeEnsembleEngine();
    final trainer = FakeEnsembleTrainer();
    await pumpApp(tester, ensembleEngine: engine, ensembleRunner: trainer.call);
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Ensemble (many models)'));
    await tester.tap(find.text('Ensemble (many models)'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train ensemble'));
    await tester.tap(find.text('Train ensemble'));
    await tester.pumpAndSettle();
    expect(trainer.requests, hasLength(1));

    await scrollTrainTo(tester, find.text('Use in Bot'));
    await tester.tap(find.text('Use in Bot'));
    await tester.pumpAndSettle();

    // Bot ensemble mode with the bundle bytes (not model JSON).
    expect(find.textContaining('5 member models, averaged'), findsOneWidget);
    expect(find.textContaining('Features: x1, x2'), findsWidgets);
    expect(find.text('Feature values (comma-separated)'), findsOneWidget);
    expect(engine.lastModelBytes, fakeGgufBytes);

    // Wrong count: clear message, engine not called.
    await tester.enterText(find.byType(TextField).last, '1.5');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(find.textContaining('needs 2 (x1, x2)'), findsOneWidget);
    expect(engine.predictCalls, 0);

    // Bad token: clear message, engine not called.
    await tester.enterText(find.byType(TextField).last, '1.5, oops');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(find.textContaining('"oops" is not a number'), findsOneWidget);
    expect(engine.predictCalls, 0);

    await tester.enterText(find.byType(TextField).last, '2, -1');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(engine.predictCalls, 1);
    expect(engine.lastFeatures, [2.0, -1.0]);
    expect(
      find.textContaining('Prediction: beta (5 members averaged)'),
      findsOneWidget,
    );
    expect(find.text('0.7500'), findsOneWidget);
    expect(find.byType(LinearProgressIndicator), findsWidgets);
    expect(tester.takeException(), isNull);
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('Bot: pick GGUF ensemble model (${brightness.name}, desktop)', (
      tester,
    ) async {
      final engine = FakeEnsembleEngine();
      await pumpApp(
        tester,
        brightness: brightness,
        size: const Size(1280, 800),
        ensembleEngine: engine,
        pickBytesFile: ({required extensions}) async {
          expect(extensions, ['gguf']);
          return PickedBytesFile(name: 'ens.gguf', bytes: fakeGgufBytes);
        },
      );
      await tester.tap(find.text('Bot').last);
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('Pick GGUF ensemble model'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Pick GGUF ensemble model'));
      await tester.pumpAndSettle();
      expect(find.text('ens.gguf'), findsWidgets);
      expect(find.textContaining('Ensemble prediction'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('Bot ensemble without the Rust engine explains honestly', (
    tester,
  ) async {
    RustEngine.resetForTest();
    await pumpApp(tester);
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF ensemble model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF ensemble model'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('Ensemble prediction with a GGUF bundle'),
      findsOneWidget,
    );
    expect(find.textContaining('Rust engine build လိုပါတယ်'), findsWidgets);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Train CSV -> Explain features -> ranked bars (phone)', (
    tester,
  ) async {
    final explain = FakeExplainRunner();
    await pumpApp(tester, explainRunner: explain.call);
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();
    // The FilledButton, not the bottom-nav 'Train' label.
    final trainButton = find.byIcon(Icons.play_arrow);
    await scrollTrainTo(tester, trainButton);
    await tester.tap(trainButton);
    await tester.pumpAndSettle();

    await scrollTrainTo(tester, find.text('Explain features'));
    await tester.tap(find.text('Explain features'));
    await tester.pumpAndSettle();

    expect(explain.requests, hasLength(1));
    final decoded = jsonDecode(explain.requests.single) as Map<String, dynamic>;
    expect(decoded['label'], 'label');
    expect(decoded['csv'], contains('x1,x2,label'));
    expect(decoded['repeats'], 10);
    final modelJson =
        jsonDecode(decoded['model_json'] as String) as Map<String, dynamic>;
    expect(modelJson['feature_names'], ['x1', 'x2']);

    await scrollTrainTo(tester, find.text('Feature importance (permutation)'));
    expect(find.textContaining('Baseline accuracy: 0.9167'), findsOneWidget);
    expect(find.textContaining('75.0%'), findsOneWidget);
    expect(find.textContaining('25.0%'), findsOneWidget);
    expect(find.byType(LinearProgressIndicator), findsWidgets);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Explain without the Rust engine explains honestly', (
    tester,
  ) async {
    RustEngine.resetForTest();
    await pumpApp(tester);
    await tester.enterText(find.byType(TextField).first, sampleCsv);
    await tester.pumpAndSettle();
    // The FilledButton, not the bottom-nav 'Train' label.
    final trainButton = find.byIcon(Icons.play_arrow);
    await scrollTrainTo(tester, trainButton);
    await tester.tap(trainButton);
    await tester.pumpAndSettle();
    await scrollTrainTo(
      tester,
      find.textContaining('Explain features needs the Rust engine build'),
    );
    expect(
      find.textContaining('Explain features needs the Rust engine build'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });
}
