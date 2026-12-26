/// Train page Audio + Forecast modes + Bot audio prediction:
/// fake audio/forecast training runners + fake audio engine
/// injected, so no native library / platform channel is
/// involved. The real FFI training/prediction is covered by
/// the Rust tests; here we prove the mode chips, class naming,
/// multi-.wav picking, training result, Save GGUF, Save to
/// library (kind audio), Use in Bot prediction, picking a GGUF
/// audio model, the forecast paste/train/result flow, and the
/// no-Rust-engine fallbacks that leave CSV training working —
/// at phone size, light and dark.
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

/// Fake .wav bytes (RIFF/WAVE header + filler); the fake
/// runner/engine never decode them.
final fakeWavBytes = Uint8List.fromList([
  ...'RIFF'.codeUnits,
  36,
  0,
  0,
  0,
  ...'WAVEfmt '.codeUnits,
  16,
  0,
  0,
  0,
  1,
  0,
  1,
  0,
]);

const audioInfo = RustModelInfo(
  kind: 'audio',
  name: 'Audio classifier model',
  architecture: 'mmte-audio',
  isText: false,
  classes: ['cat', 'dog'],
);

/// Injectable fake [AudioEngine] for Bot audio mode.
class FakeAudioEngine implements AudioEngine {
  Uint8List? lastModelBytes;
  Uint8List? lastWavBytes;
  RustModelInfo info = audioInfo;

  @override
  String get label => 'Fake audio engine';

  @override
  bool get canPredictAudio => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastModelBytes = modelBytes;
    return info;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustAudioPredictResult predictAudio(
    Uint8List modelBytes,
    Uint8List wavBytes,
  ) {
    lastModelBytes = modelBytes;
    lastWavBytes = wavBytes;
    return const RustAudioPredictResult(
      label: 'cat',
      classes: ['cat', 'dog'],
      probabilities: [0.9, 0.1],
    );
  }
}

/// Records audio training requests and replies like the
/// native engine (contract shape: loss/accuracy/classes/
/// gguf_b64).
class FakeAudioTrainer {
  final List<String> requests = [];

  Future<RustAudioTrainResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final classes = decoded['classes'] as List<dynamic>;
    return RustAudioTrainResult(
      loss: 0.01,
      accuracy: 0.95,
      classes: [
        for (final c in classes) (c as Map<String, dynamic>)['name'] as String,
      ],
      ggufBytes: fakeGgufBytes,
    );
  }
}

/// Records forecast training requests and replies like the
/// native engine (contract shape: val_mae/naive_val_mae/
/// forecast/gguf_b64).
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
  AudioTrainRunner? audioTrainRunner,
  AudioEngine? audioEngine,
  AudioFilesPicker? pickAudioFiles,
  ForecastTrainRunner? forecastTrainRunner,
  BytesFilePicker? pickBytesFile,
  BytesFileSaver? saveBytesFile,
  LibraryStoreLoader? libraryStoreLoader,
}) async {
  tester.view.physicalSize = const Size(390, 844);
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
        saveBytesFile:
            saveBytesFile ??
            ({required fileName, required bytes}) async => '/tmp/$fileName',
        audioEngine: audioEngine,
        audioTrainRunner: audioTrainRunner,
        pickAudioFiles: pickAudioFiles ?? () async => null,
        forecastTrainRunner: forecastTrainRunner,
        libraryStoreLoader: libraryStoreLoader ?? loadDefaultLibraryStore,
      ),
    ),
  );
  await tester.pump();
}

/// Scrolls the Train page list until [finder] is built/visible
/// (same approach as image_train_test.dart).
Future<void> scrollTrainTo(WidgetTester tester, Finder finder) async {
  final positions = tester
      .stateList<ScrollableState>(
        find.descendant(
          of: find.byType(TrainPage),
          matching: find.byType(Scrollable),
        ),
      )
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
  group('encodeAudioTrainRequest / parseRustAudioTrainReply', () {
    test('request carries classes with files_b64, epochs, hidden', () {
      final decoded =
          jsonDecode(
                encodeAudioTrainRequest(
                  classes: [
                    AudioClassData(name: 'cat', files: [fakeWavBytes]),
                    AudioClassData(
                      name: 'dog',
                      files: [fakeWavBytes, fakeWavBytes],
                    ),
                  ],
                  epochs: 60,
                  hidden: const [32],
                ),
              )
              as Map<String, dynamic>;
      expect(decoded['epochs'], 60);
      expect(decoded['hidden'], [32]);
      final classes = decoded['classes'] as List<dynamic>;
      expect(classes, hasLength(2));
      final cat = classes[0] as Map<String, dynamic>;
      expect(cat['name'], 'cat');
      expect(
        base64Decode((cat['files_b64'] as List<dynamic>).single as String),
        fakeWavBytes,
      );
      expect(
        ((classes[1] as Map<String, dynamic>)['files_b64'] as List<dynamic>),
        hasLength(2),
      );
    });

    test('success reply decodes loss, accuracy, classes and GGUF', () {
      final result = parseRustAudioTrainReply(
        jsonEncode({
          'ok': true,
          'loss': 0.01,
          'accuracy': 0.95,
          'classes': ['cat', 'dog'],
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      );
      expect(result.ok, isTrue);
      expect(result.loss, 0.01);
      expect(result.accuracy, 0.95);
      expect(result.classes, ['cat', 'dog']);
      expect(result.ggufBytes, fakeGgufBytes);
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustAudioTrainReply(
        '{"ok":false,"error":"need at least 2 classes"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'need at least 2 classes');
      for (final reply in [
        'not json',
        '{"ok":true}', // missing fields
        jsonEncode({
          'ok': true,
          'loss': 0.01,
          'accuracy': 0.95,
          'classes': ['only'],
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
        // Payload that is not GGUF must not reach Save/Use in Bot.
        jsonEncode({
          'ok': true,
          'loss': 0.01,
          'accuracy': 0.95,
          'classes': ['a', 'b'],
          'gguf_b64': base64Encode([1, 2, 3, 4]),
        }),
      ]) {
        final result = parseRustAudioTrainReply(reply);
        expect(result.ok, isFalse, reason: reply);
        expect(result.error, isNotNull, reason: reply);
      }
    });
  });

  group('encodeAudioPredictRequest / parseRustAudioPredictReply', () {
    test('request carries gguf_b64 and wav_b64', () {
      final decoded =
          jsonDecode(
                encodeAudioPredictRequest(
                  ggufBytes: fakeGgufBytes,
                  wavBytes: fakeWavBytes,
                ),
              )
              as Map<String, dynamic>;
      expect(base64Decode(decoded['gguf_b64'] as String), fakeGgufBytes);
      expect(base64Decode(decoded['wav_b64'] as String), fakeWavBytes);
    });

    test('success reply decodes label, classes and probabilities', () {
      final result = parseRustAudioPredictReply(
        '{"ok":true,"label":"cat","classes":["cat","dog"],'
        '"probabilities":[0.9,0.1]}',
      );
      expect(result.ok, isTrue);
      expect(result.label, 'cat');
      expect(result.labelIndex, 0);
      expect(result.probabilities, [0.9, 0.1]);
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustAudioPredictReply(
        '{"ok":false,"error":"cannot decode wav"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'cannot decode wav');
      for (final reply in [
        'not json',
        '{"ok":true}',
        '{"ok":true,"label":"cat","classes":["cat"],'
            '"probabilities":[0.9,0.1]}',
      ]) {
        expect(parseRustAudioPredictReply(reply).ok, isFalse, reason: reply);
      }
    });
  });

  group('encodeForecastTrainRequest / parseRustForecastTrainReply', () {
    test('request carries series, window, horizon, epochs', () {
      final decoded =
          jsonDecode(
                encodeForecastTrainRequest(
                  series: const [1.0, 2.0, 3.0],
                  window: 24,
                  horizon: 6,
                  epochs: 100,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded['series'], [1.0, 2.0, 3.0]);
      expect(decoded['window'], 24);
      expect(decoded['horizon'], 6);
      expect(decoded['epochs'], 100);
    });

    test('success reply decodes MAEs, forecast and GGUF', () {
      final result = parseRustForecastTrainReply(
        jsonEncode({
          'ok': true,
          'val_mae': 1.25,
          'naive_val_mae': 3.5,
          'forecast': [30.0, 31.0],
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      );
      expect(result.ok, isTrue);
      expect(result.valMae, 1.25);
      expect(result.naiveValMae, 3.5);
      expect(result.forecast, [30.0, 31.0]);
      expect(result.ggufBytes, fakeGgufBytes);
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustForecastTrainReply(
        '{"ok":false,"error":"series too short"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'series too short');
      for (final reply in [
        'not json',
        '{"ok":true}',
        jsonEncode({
          'ok': true,
          'val_mae': 1.0,
          'naive_val_mae': 2.0,
          'forecast': <double>[],
          'gguf_b64': base64Encode(fakeGgufBytes),
        }),
      ]) {
        expect(parseRustForecastTrainReply(reply).ok, isFalse, reason: reply);
      }
    });
  });

  test('model info parses audio kind and classes', () {
    final info = parseRustModelInfo(
      '{"kind":"audio","name":"Audio classifier model",'
      '"classes":["cat","dog"],"architecture":"mmte-audio",'
      '"is_text":false}',
    );
    expect(info, isNotNull);
    expect(info!.isAudio, isTrue);
    expect(info.isImage, isFalse);
    expect(info.classes, ['cat', 'dog']);
  });

  test('library kind audio/forecast round-trips storage names', () {
    expect(SavedModelKindLabel.fromStorage('audio'), SavedModelKind.audio);
    expect(
      SavedModelKindLabel.fromStorage('forecast'),
      SavedModelKind.forecast,
    );
    expect(SavedModelKind.audio.label, 'Audio');
    expect(SavedModelKind.forecast.label, 'Forecast');
  });

  test('no native library -> isolate runners report unavailable', () async {
    RustEngine.resetForTest();
    final audio = await trainAudioInIsolate(
      encodeAudioTrainRequest(
        classes: [
          AudioClassData(name: 'a', files: [fakeWavBytes]),
          AudioClassData(name: 'b', files: [fakeWavBytes]),
        ],
      ),
    );
    expect(audio.ok, isFalse);
    expect(audio.error, contains('unavailable'));
    final forecast = await trainForecastInIsolate(
      encodeForecastTrainRequest(series: const [1.0, 2.0, 3.0]),
    );
    expect(forecast.ok, isFalse);
    expect(forecast.error, contains('unavailable'));
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('Audio: name classes -> pick .wav -> train -> save GGUF + '
        'library -> Use in Bot predict (${brightness.name}, phone)', (
      tester,
    ) async {
      final trainer = FakeAudioTrainer();
      final engine = FakeAudioEngine();
      final libraryDir = Directory.systemTemp.createTempSync(
        'mm_audio_library_test_',
      );
      addTearDown(() => libraryDir.deleteSync(recursive: true));
      final store = ModelLibraryStore(libraryDir);
      var pickCall = 0;
      String? savedName;
      Uint8List? savedBytes;
      await pumpApp(
        tester,
        brightness: brightness,
        audioTrainRunner: trainer.call,
        audioEngine: engine,
        libraryStoreLoader: () async => store,
        pickAudioFiles: () async {
          pickCall++;
          final prefix = pickCall == 1 ? 'cat' : 'dog';
          return [
            for (var i = 1; i <= 3; i++)
              PickedBytesFile(name: '$prefix$i.wav', bytes: fakeWavBytes),
          ];
        },
        pickBytesFile: ({required extensions}) async {
          expect(extensions, ['wav', 'flac']);
          return PickedBytesFile(name: 'test-cat.wav', bytes: fakeWavBytes);
        },
        saveBytesFile: ({required fileName, required bytes}) async {
          savedName = fileName;
          savedBytes = bytes;
          return '/tmp/$fileName';
        },
      );
      expect(find.text('Load sample CSV'), findsOneWidget);
      await tester.ensureVisible(find.text('Audio'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Audio'));
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Train an audio model'));
      expect(find.text('Train an audio model'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final nameFields = find.descendant(
        of: find.byType(TrainPage),
        matching: find.byType(TextField),
      );
      await tester.enterText(nameFields.at(0), 'cat');
      await tester.enterText(nameFields.at(1), 'dog');
      await tester.pumpAndSettle();

      await tester.tap(find.text('Add .wav/.flac files').first);
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Add .wav/.flac files').last);
      await tester.tap(find.text('Add .wav/.flac files').last);
      await tester.pumpAndSettle();
      expect(pickCall, 2);
      expect(find.textContaining('3 .wav file(s)'), findsNWidgets(2));
      expect(find.textContaining('6 .wav file(s) total'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('Train audio model'));
      await tester.tap(find.text('Train audio model'));
      await tester.pumpAndSettle();
      expect(trainer.requests, hasLength(1));
      final request =
          jsonDecode(trainer.requests.single) as Map<String, dynamic>;
      expect(request['epochs'], 60);
      expect(request['hidden'], [32]);
      final classes = request['classes'] as List<dynamic>;
      expect([for (final c in classes) (c as Map)['name']], ['cat', 'dog']);
      for (final c in classes) {
        final files = (c as Map)['files_b64'] as List<dynamic>;
        expect(files, hasLength(3));
        expect(base64Decode(files.first as String), fakeWavBytes);
      }

      await scrollTrainTo(tester, find.textContaining('loss 0.0100'));
      expect(find.textContaining('loss 0.0100'), findsOneWidget);
      expect(find.textContaining('train accuracy 95.0%'), findsOneWidget);
      expect(find.textContaining('classes: cat, dog'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('Save to library'));
      await tester.tap(find.text('Save to library'));
      await tester.pumpAndSettle();
      expect(store.list(), hasLength(1));
      expect(store.list().single.kind, SavedModelKind.audio);
      expect(store.list().single.format, 'gguf');
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Save GGUF file'));
      await tester.pumpAndSettle();
      expect(savedName, 'My-audio-model.gguf');
      expect(savedBytes, fakeGgufBytes);
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Use in Bot'));
      await tester.pumpAndSettle();
      expect(find.text('My audio model.gguf'), findsWidgets);
      expect(find.textContaining('Classes: cat, dog'), findsWidgets);
      expect(find.text('Pick .wav/.flac to predict'), findsOneWidget);
      expect(engine.lastModelBytes, fakeGgufBytes);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Pick .wav/.flac to predict'));
      await tester.pumpAndSettle();
      expect(engine.lastWavBytes, fakeWavBytes);
      expect(find.text('test-cat.wav'), findsOneWidget);
      expect(find.text('Prediction: cat'), findsOneWidget);
      expect(find.text('0.9000'), findsOneWidget);
      expect(find.text('0.1000'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.ensureVisible(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      expect(find.text('Pick .wav/.flac to predict'), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('Forecast: sample -> train -> forecast + MAE shown '
        '(${brightness.name}, phone)', (tester) async {
      final trainer = FakeForecastTrainer();
      await pumpApp(
        tester,
        brightness: brightness,
        forecastTrainRunner: trainer.call,
      );
      await tester.ensureVisible(find.text('Forecast'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Forecast'));
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Train a forecast model'));
      expect(find.text('Train a forecast model'), findsOneWidget);
      await tester.tap(find.text('Load sample series'));
      await tester.pumpAndSettle();
      expect(find.textContaining('48 value(s)'), findsOneWidget);
      await scrollTrainTo(tester, find.text('Train forecast model'));
      await tester.tap(find.text('Train forecast model'));
      await tester.pumpAndSettle();
      expect(trainer.requests, hasLength(1));
      final request =
          jsonDecode(trainer.requests.single) as Map<String, dynamic>;
      expect((request['series'] as List<dynamic>), hasLength(48));
      expect(request['window'], 24);
      expect(request['horizon'], 6);
      expect(request['epochs'], 100);
      await scrollTrainTo(tester, find.textContaining('Forecast:'));
      expect(find.textContaining('validation MAE 1.2500'), findsOneWidget);
      expect(find.textContaining('naive MAE 3.5000'), findsOneWidget);
      expect(
        find.textContaining(
          'Forecast: 30.00, 31.00, 32.00, 33.00, 34.00, 35.00',
        ),
        findsOneWidget,
      );
      expect(find.text('Save GGUF file'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets('no Rust engine: audio + forecast fallback messages, '
        'CSV still works (${brightness.name}, phone)', (tester) async {
      RustEngine.resetForTest();
      await pumpApp(tester, brightness: brightness);
      await tester.ensureVisible(find.text('Audio'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Audio'));
      await tester.pumpAndSettle();
      expect(
        find.textContaining('Audio training needs the Rust engine'),
        findsOneWidget,
      );
      expect(find.textContaining('Rust engine build လိုပါတယ်'), findsOneWidget);
      await scrollTrainTo(tester, find.text('Train audio model'));
      final audioButton = tester.widget<FilledButton>(
        find.ancestor(
          of: find.text('Train audio model'),
          matching: find.byWidgetPredicate((w) => w is FilledButton),
        ),
      );
      expect(audioButton.onPressed, isNull, reason: 'no fake Dart audio');

      await scrollTrainTo(tester, find.text('Forecast'));
      await tester.ensureVisible(find.text('Forecast'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Forecast'));
      await tester.pumpAndSettle();
      expect(
        find.textContaining('Forecast training needs the Rust engine'),
        findsOneWidget,
      );
      await scrollTrainTo(tester, find.text('Train forecast model'));
      final forecastButton = tester.widget<FilledButton>(
        find.ancestor(
          of: find.text('Train forecast model'),
          matching: find.byWidgetPredicate((w) => w is FilledButton),
        ),
      );
      expect(forecastButton.onPressed, isNull, reason: 'no fake Dart forecast');
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('CSV'));
      await tester.tap(find.text('CSV'));
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Load sample CSV'));
      expect(find.text('Load sample CSV'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('audio train without files shows validation error, '
      'runner not called', (tester) async {
    final trainer = FakeAudioTrainer();
    await pumpApp(tester, audioTrainRunner: trainer.call);
    await tester.ensureVisible(find.text('Audio'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Audio'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train audio model'));
    await tester.tap(find.text('Train audio model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Add .wav/.flac files for "Class 1"'), findsOneWidget);
    expect(trainer.requests, isEmpty);
    expect(find.text('Use in Bot'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('audio training failure shows the native error', (tester) async {
    await pumpApp(
      tester,
      audioTrainRunner: (inputJson) async =>
          const RustAudioTrainResult.failure('cannot decode wav'),
      pickAudioFiles: () async => [
        PickedBytesFile(name: 'a.wav', bytes: fakeWavBytes),
      ],
    );
    await tester.ensureVisible(find.text('Audio'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Audio'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Add .wav/.flac files').first);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Add .wav/.flac files').last);
    await tester.tap(find.text('Add .wav/.flac files').last);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train audio model'));
    await tester.tap(find.text('Train audio model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Could not train'), findsOneWidget);
    expect(find.textContaining('cannot decode wav'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('forecast validation: bad token and too-short series, '
      'runner not called', (tester) async {
    final trainer = FakeForecastTrainer();
    await pumpApp(tester, forecastTrainRunner: trainer.call);
    await tester.ensureVisible(find.text('Forecast'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Forecast'));
    await tester.pumpAndSettle();
    final seriesField = find.descendant(
      of: find.byType(TrainPage),
      matching: find.byType(TextField),
    );
    await tester.enterText(seriesField.first, '1, 2, oops, 4');
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train forecast model'));
    await tester.tap(find.text('Train forecast model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('"oops" is not a number'), findsOneWidget);
    expect(trainer.requests, isEmpty);

    await scrollTrainTo(tester, seriesField.first);
    await tester.enterText(seriesField.first, '1, 2, 3');
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train forecast model'));
    await tester.tap(find.text('Train forecast model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('is not enough for window'), findsOneWidget);
    expect(trainer.requests, isEmpty);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: pick GGUF audio model enters audio mode', (tester) async {
    final engine = FakeAudioEngine();
    await pumpApp(
      tester,
      audioEngine: engine,
      pickBytesFile: ({required extensions}) async {
        expect(extensions, ['gguf']);
        return PickedBytesFile(name: 'pets.gguf', bytes: fakeGgufBytes);
      },
    );
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF audio model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF audio model'));
    await tester.pumpAndSettle();
    expect(find.text('pets.gguf'), findsWidgets);
    expect(find.text('Pick .wav/.flac to predict'), findsOneWidget);
    expect(engine.lastModelBytes, fakeGgufBytes);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: no audio engine explains instead of picking', (
    tester,
  ) async {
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
    await tester.ensureVisible(find.text('Pick GGUF audio model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF audio model'));
    await tester.pumpAndSettle();
    expect(pickCalled, isFalse);
    expect(
      find.textContaining('Audio prediction with a GGUF model needs'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });
}
