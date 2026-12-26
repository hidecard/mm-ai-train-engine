/// Bot forecast prediction: fake forecast engine + fake
/// forecast training runner injected, so no native library /
/// platform channel is involved. The real FFI prediction is
/// covered by the Rust tests (tests/ffi_audio_forecast.rs);
/// here we prove the encode/parse contract, model-info
/// window/horizon, picking a GGUF forecast model, Train ->
/// Use in Bot, library -> Use in Bot, recent-values validation
/// (engine not called), the horizon list display, and the
/// no-Rust-engine fallback that never fakes Dart forecast math
/// — at phone and desktop sizes, light and dark.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

/// Fake GGUF bytes (magic + filler), as a trained model payload.
final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0, // version 3
  1, 2, 3, 4, 5, 6, 7, 8,
]);

const forecastInfo = RustModelInfo(
  kind: 'forecast',
  name: 'window-MLP forecast model',
  architecture: 'mmte-forecast',
  isText: false,
  window: 4,
  horizon: 3,
);

/// Injectable fake [ForecastEngine] for Bot forecast mode.
class FakeForecastEngine implements ForecastEngine {
  Uint8List? lastModelBytes;
  List<double>? lastValues;
  int predictCalls = 0;
  RustModelInfo info = forecastInfo;
  RustForecastPredictResult result = const RustForecastPredictResult(
    forecast: [31.5, 32.25, 33.0],
    window: 4,
    horizon: 3,
  );

  @override
  String get label => 'Fake forecast engine';

  @override
  bool get canPredictForecast => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastModelBytes = modelBytes;
    return info;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustForecastPredictResult predictForecast(
    Uint8List modelBytes,
    List<double> values,
  ) {
    predictCalls++;
    lastModelBytes = modelBytes;
    lastValues = values;
    return result;
  }
}

/// Records forecast training requests and replies like the
/// native engine.
class FakeForecastTrainer {
  final List<String> requests = [];

  Future<RustForecastTrainResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final horizon = decoded['horizon'] as int;
    return RustForecastTrainResult(
      valMae: 1.25,
      naiveValMae: 3.5,
      forecast: [for (var i = 0; i < horizon; i++) 30.0 + i],
      ggufBytes: fakeGgufBytes,
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  Size size = const Size(390, 844),
  ForecastEngine? forecastEngine,
  ForecastTrainRunner? forecastTrainRunner,
  BytesFilePicker? pickBytesFile,
  LibraryStoreLoader? libraryStoreLoader,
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
        forecastEngine: forecastEngine,
        forecastTrainRunner: forecastTrainRunner,
        libraryStoreLoader: libraryStoreLoader ?? loadDefaultLibraryStore,
      ),
    ),
  );
  await tester.pump();
}

/// Scrolls the Train page list until [finder] is built/visible
/// (same approach as audio_train_test.dart).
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
  group('encodeForecastPredictRequest / parseRustForecastPredictReply', () {
    test('request shape: gguf_b64 + values', () {
      final decoded =
          jsonDecode(
                encodeForecastPredictRequest(
                  ggufBytes: fakeGgufBytes,
                  values: const [12.0, 15.0, 14.0, 18.0],
                ),
              )
              as Map<String, dynamic>;
      expect(base64Decode(decoded['gguf_b64'] as String), fakeGgufBytes);
      expect(decoded['values'], [12.0, 15.0, 14.0, 18.0]);
    });

    test('success reply decodes forecast, window and horizon', () {
      final result = parseRustForecastPredictReply(
        jsonEncode({
          'ok': true,
          'forecast': [31.5, 32.25, 33.0],
          'window': 4,
          'horizon': 3,
        }),
      );
      expect(result.ok, isTrue);
      expect(result.forecast, [31.5, 32.25, 33.0]);
      expect(result.window, 4);
      expect(result.horizon, 3);
    });

    test('error and malformed replies become failures', () {
      final failure = parseRustForecastPredictReply(
        '{"ok":false,"error":"need at least 4 recent values"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, contains('at least 4'));
      for (final reply in [
        'not json',
        '{"ok":true,"forecast":[],"window":4,"horizon":0}',
        // Forecast length must equal the horizon.
        '{"ok":true,"forecast":[1.0,2.0],"window":4,"horizon":3}',
        '{"ok":true,"forecast":[1.0],"window":0,"horizon":1}',
        '{"ok":true,"forecast":["x"],"window":4,"horizon":1}',
      ]) {
        expect(parseRustForecastPredictReply(reply).ok, isFalse, reason: reply);
      }
    });

    test('model info parses forecast window/horizon', () {
      final info = parseRustModelInfo(
        '{"kind":"forecast","name":"window-MLP forecast model",'
        '"architecture":"mmte-forecast","is_text":false,'
        '"window":24,"horizon":6}',
      );
      expect(info, isNotNull);
      expect(info!.isForecast, isTrue);
      expect(info.window, 24);
      expect(info.horizon, 6);
    });
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('Bot: pick GGUF forecast model -> type recent values -> '
        'horizon list (${brightness.name}, phone)', (tester) async {
      final engine = FakeForecastEngine();
      await pumpApp(
        tester,
        brightness: brightness,
        forecastEngine: engine,
        pickBytesFile: ({required extensions}) async {
          expect(extensions, ['gguf']);
          return PickedBytesFile(name: 'sales.gguf', bytes: fakeGgufBytes);
        },
      );
      await tester.tap(find.text('Bot'));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('Pick GGUF forecast model'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Pick GGUF forecast model'));
      await tester.pumpAndSettle();
      expect(find.text('sales.gguf'), findsWidgets);
      expect(find.textContaining('Window 4 past values'), findsOneWidget);
      expect(find.text('Recent values (comma-separated)'), findsOneWidget);
      expect(engine.lastModelBytes, fakeGgufBytes);
      expect(tester.takeException(), isNull);

      // Too few values: clear message, engine not called.
      await tester.enterText(find.byType(TextField).last, '12, 15');
      await tester.tap(find.text('Predict'));
      await tester.pumpAndSettle();
      expect(find.textContaining('needs the last 4 values'), findsOneWidget);
      expect(engine.predictCalls, 0);

      // Bad token: clear message, engine not called.
      await tester.enterText(find.byType(TextField).last, '12, oops, 14, 18');
      await tester.tap(find.text('Predict'));
      await tester.pumpAndSettle();
      expect(find.textContaining('"oops" is not a number'), findsOneWidget);
      expect(engine.predictCalls, 0);

      // Valid recent values: horizon list displayed.
      await tester.enterText(find.byType(TextField).last, '12, 15, 14, 18');
      await tester.tap(find.text('Predict'));
      await tester.pumpAndSettle();
      expect(engine.predictCalls, 1);
      expect(engine.lastValues, [12.0, 15.0, 14.0, 18.0]);
      expect(find.textContaining('Forecast (next 3 values):'), findsOneWidget);
      expect(find.textContaining('1. 31.5000'), findsOneWidget);
      expect(find.textContaining('2. 32.2500'), findsOneWidget);
      expect(find.textContaining('3. 33.0000'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.ensureVisible(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      expect(find.text('Recent values (comma-separated)'), findsNothing);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('Train forecast -> Use in Bot -> predict (desktop)', (
    tester,
  ) async {
    final engine = FakeForecastEngine();
    final trainer = FakeForecastTrainer();
    await pumpApp(
      tester,
      size: const Size(1280, 800),
      forecastEngine: engine,
      forecastTrainRunner: trainer.call,
    );
    await tester.ensureVisible(find.text('Forecast'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Forecast'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Load sample series'));
    await tester.tap(find.text('Load sample series'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train forecast model'));
    await tester.tap(find.text('Train forecast model'));
    await tester.pumpAndSettle();
    expect(trainer.requests, hasLength(1));
    await scrollTrainTo(tester, find.text('Use in Bot'));
    await tester.tap(find.text('Use in Bot'));
    await tester.pumpAndSettle();
    expect(find.text('My forecast model.gguf'), findsWidgets);
    expect(find.text('Recent values (comma-separated)'), findsOneWidget);
    expect(engine.lastModelBytes, fakeGgufBytes);

    await tester.enterText(find.byType(TextField).last, '20, 21, 22, 23');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(engine.lastValues, [20.0, 21.0, 22.0, 23.0]);
    expect(find.textContaining('Forecast (next 3 values):'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Library forecast model -> Use in Bot -> predict', (
    tester,
  ) async {
    final engine = FakeForecastEngine();
    final libraryDir = Directory.systemTemp.createTempSync(
      'mm_forecast_library_test_',
    );
    addTearDown(() => libraryDir.deleteSync(recursive: true));
    final store = ModelLibraryStore(libraryDir);
    store.add(
      name: 'Sales forecast',
      kind: SavedModelKind.forecast,
      format: 'gguf',
      bytes: fakeGgufBytes,
    );
    await pumpApp(
      tester,
      forecastEngine: engine,
      libraryStoreLoader: () async => store,
    );
    await tester.tap(find.byTooltip('Model library'));
    await tester.pumpAndSettle();
    expect(find.text('Sales forecast'), findsOneWidget);
    await tester.tap(find.text('Sales forecast'));
    await tester.pumpAndSettle();
    expect(find.text('Sales forecast.gguf'), findsWidgets);
    expect(find.text('Recent values (comma-separated)'), findsOneWidget);
    await tester.enterText(find.byType(TextField).last, '1, 2, 3, 4');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(engine.predictCalls, 1);
    expect(find.textContaining('Forecast (next 3 values):'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: forecast prediction failure shows the native error', (
    tester,
  ) async {
    final engine = FakeForecastEngine()
      ..result = const RustForecastPredictResult.failure(
        'model produced a non-finite value',
      );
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
    await tester.enterText(find.byType(TextField).last, '12, 15, 14, 18');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Could not forecast'), findsOneWidget);
    expect(find.textContaining('non-finite'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: non-forecast GGUF is rejected with guidance', (
    tester,
  ) async {
    final engine = FakeForecastEngine()
      ..info = const RustModelInfo(
        kind: 'audio',
        name: 'Audio classifier model',
        architecture: 'mmte-audio',
        isText: false,
        classes: ['cat', 'dog'],
      );
    await pumpApp(
      tester,
      forecastEngine: engine,
      pickBytesFile: ({required extensions}) async =>
          PickedBytesFile(name: 'pets.gguf', bytes: fakeGgufBytes),
    );
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('not a forecast model'), findsOneWidget);
    expect(find.textContaining('Pick GGUF audio model'), findsWidgets);
    expect(find.text('Recent values (comma-separated)'), findsNothing);
    expect(engine.predictCalls, 0);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: no forecast engine explains, picker not opened, '
      'no fake Dart forecast', (tester) async {
    RustEngine.resetForTest();
    var pickCalled = false;
    await pumpApp(
      tester,
      pickBytesFile: ({required extensions}) async {
        pickCalled = true;
        return null;
      },
    );
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF forecast model'));
    await tester.pumpAndSettle();
    expect(pickCalled, isFalse);
    expect(
      find.textContaining('Forecast prediction with a GGUF model needs'),
      findsOneWidget,
    );
    expect(find.textContaining('Rust engine build လိုပါတယ်'), findsOneWidget);
    expect(find.text('Recent values (comma-separated)'), findsNothing);
    expect(tester.takeException(), isNull);
  });
}
