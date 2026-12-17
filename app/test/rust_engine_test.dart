/// Rust FFI engine: marshalling + fallback behaviour.
///
/// The native library is absent in the test environment, so these
/// tests prove the app keeps working on the pure-Dart engine, and
/// that the JSON marshalling to/from the Rust ABI is correct.
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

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

void main() {
  group('parseRustPrediction', () {
    test('classification probabilities', () {
      final result = parseRustPrediction(
          '{"task": "classification", "classes": ["a","b"], '
          '"probabilities": [0.9, 0.1], "predicted": "a", '
          '"predicted_index": 0, "logits": [2.2, 0.0]}');
      expect(result?.probabilities, [0.9, 0.1]);
    });

    test('regression outputs', () {
      final result = parseRustPrediction(
          '{"task": "regression", "output_names": ["price"], '
          '"outputs": [160.0]}');
      expect(result?.outputs, [160.0]);
    });

    test('error and malformed replies fall back (null)', () {
      expect(parseRustPrediction('{"error": "bad model"}'), isNull);
      expect(parseRustPrediction('not json'), isNull);
      expect(parseRustPrediction('{"task": "classification"}'), isNull);
      expect(
          parseRustPrediction(
              '{"task": "classification", "probabilities": ["x"]}'),
          isNull);
    });

    test('encodeFeatures is a JSON number array', () {
      expect(encodeFeatures([1.5, -2.0]), '[1.5,-2.0]');
    });
  });

  test('native library absent in tests -> tryLoad returns null', () {
    RustEngine.resetForTest();
    // No libmm_ai_train_engine in the test environment: must not throw.
    expect(RustEngine.tryLoad(), isNull);
    // Cached: second call also null, still no throw.
    expect(RustEngine.tryLoad(), isNull);
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets(
        'Bot page shows Dart engine chip and predicts (${brightness.name})',
        (tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(MaterialApp(
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(
              seedColor: Colors.teal, brightness: brightness),
          useMaterial3: true,
        ),
        home: Scaffold(
          body: BotPage(
            model: sampleModel(),
            modelName: 'Sample',
            loadError: null,
            onImportModel: (_, __) {},
          ),
        ),
      ));
      await tester.pump();
      expect(find.text('Dart engine'), findsOneWidget);
      // Answer both features in one comma-separated message.
      await tester.enterText(find.byType(TextField).last, '3, 0');
      await tester.tap(find.text('Send'));
      await tester.pump();
      expect(find.textContaining('Prediction: alpha'), findsOneWidget);
    });
  }
}
