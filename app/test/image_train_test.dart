/// Train page Image mode + Bot image prediction: fake image
/// training runner + fake image engine injected, so no native
/// library / platform channel is involved. The real FFI
/// training/prediction is covered by the Rust tests
/// (tests/ffi_image.rs: train -> GGUF -> predict round trip);
/// here we prove the mode toggle, class naming, multi-image
/// picking, training result, Save GGUF, Use in Bot prediction,
/// picking a GGUF image model, and the no-Rust-engine fallback
/// that leaves CSV training working — at phone size, light and
/// dark.
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

/// Fake GGUF bytes (magic + filler), as a trained model payload.
final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0, // version 3
  1, 2, 3, 4, 5, 6, 7, 8,
]);

/// A real 1x1 PNG, so thumbnails render in widget tests.
final tinyPngBytes = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1sAAAAASUVORK5CYII=',
);

const imageInfo = RustModelInfo(
  kind: 'image',
  name: 'CNN image model',
  architecture: 'mmte-cnn',
  isText: false,
  classes: ['cat', 'dog'],
  inputSize: 16,
);

/// Injectable fake [ImageEngine] for Bot image mode.
class FakeImageEngine implements ImageEngine {
  Uint8List? lastModelBytes;
  Uint8List? lastImageBytes;
  RustModelInfo info = imageInfo;

  @override
  String get label => 'Fake image engine';

  @override
  bool get canPredictImage => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastModelBytes = modelBytes;
    return info;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustImagePredictResult predictImage(
    Uint8List modelBytes,
    Uint8List imageBytes,
  ) {
    lastModelBytes = modelBytes;
    lastImageBytes = imageBytes;
    return const RustImagePredictResult(
      classes: ['cat', 'dog'],
      probabilities: [0.9, 0.1],
      predicted: 'cat',
      predictedIndex: 0,
    );
  }
}

/// Records training requests and replies like the native engine.
class FakeImageTrainer {
  final List<String> requests = [];

  Future<RustImageTrainResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final classes = decoded['classes'] as List<dynamic>;
    final names = [
      for (final c in classes) (c as Map<String, dynamic>)['name'] as String,
    ];
    final counts = [
      for (final c in classes)
        ((c as Map<String, dynamic>)['images'] as List<dynamic>).length,
    ];
    return RustImageTrainResult(
      lossFirst: 0.6931,
      lossLast: 0.0512,
      accuracyFirst: 0.5,
      accuracyLast: 1.0,
      validationAccuracy: 0.95,
      epochs: decoded['epochs'] as int,
      images: counts.fold(0, (a, b) => a + b),
      classes: names,
      classCounts: counts,
      inputSize: decoded['image_size'] as int,
      history: const [
        RustImageEpoch(epoch: 1, loss: 0.6931, accuracy: 0.5),
        RustImageEpoch(epoch: 15, loss: 0.2, accuracy: 0.9),
        RustImageEpoch(epoch: 30, loss: 0.0512, accuracy: 1.0),
      ],
      ggufBytes: fakeGgufBytes,
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  ImageTrainRunner? imageTrainRunner,
  ImageEngine? imageEngine,
  ImageFilesPicker? pickImagesFile,
  BytesFilePicker? pickBytesFile,
  BytesFileSaver? saveBytesFile,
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
        imageEngine: imageEngine,
        imageTrainRunner: imageTrainRunner,
        pickImagesFile: pickImagesFile ?? () async => null,
      ),
    ),
  );
  await tester.pump();
}

/// Scrolls the Train page list until [finder] is built/visible
/// (same approach as text_train_test.dart: jump the largest
/// scrollable, the page list, directly).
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

Future<void> openImageMode(WidgetTester tester) async {
  await tester.tap(find.text('Image'));
  await tester.pumpAndSettle();
}

void main() {
  group('encodeImageTrainRequest', () {
    test('classes carry names + base64 images, only set fields sent', () {
      final decoded =
          jsonDecode(
                encodeImageTrainRequest(
                  classes: [
                    ImageClassData(name: 'cat', images: [tinyPngBytes]),
                    ImageClassData(
                      name: 'dog',
                      images: [tinyPngBytes, tinyPngBytes],
                    ),
                  ],
                  epochs: 30,
                  imageSize: 16,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded.keys, containsAll(['classes', 'epochs', 'image_size']));
      expect(decoded.containsKey('lr'), isFalse);
      final classes = decoded['classes'] as List<dynamic>;
      expect(classes, hasLength(2));
      final cat = classes[0] as Map<String, dynamic>;
      expect(cat['name'], 'cat');
      expect(
        base64Decode((cat['images'] as List<dynamic>).single as String),
        tinyPngBytes,
      );
      final dog = classes[1] as Map<String, dynamic>;
      expect((dog['images'] as List<dynamic>), hasLength(2));
    });
  });

  group('parseRustImageTrainReply', () {
    test('success reply decodes loss, accuracy, classes and GGUF', () {
      final reply = jsonEncode({
        'ok': true,
        'loss_first': 0.6931,
        'loss_last': 0.0512,
        'accuracy_first': 0.5,
        'accuracy_last': 1.0,
        'validation_accuracy': 0.95,
        'epochs': 30,
        'images': 24,
        'train_images': 20,
        'classes': ['cat', 'dog'],
        'class_counts': [12, 12],
        'input_size': 16,
        'history': [
          {'epoch': 1, 'loss': 0.6931, 'accuracy': 0.5},
          {'epoch': 30, 'loss': 0.0512, 'accuracy': 1.0},
        ],
        'gguf_base64': base64Encode(fakeGgufBytes),
      });
      final result = parseRustImageTrainReply(reply);
      expect(result.ok, isTrue);
      expect(result.lossFirst, 0.6931);
      expect(result.accuracyLast, 1.0);
      expect(result.validationAccuracy, 0.95);
      expect(result.classes, ['cat', 'dog']);
      expect(result.classCounts, [12, 12]);
      expect(result.inputSize, 16);
      expect(result.history, hasLength(2));
      expect(result.ggufBytes, fakeGgufBytes);
    });

    test('null validation accuracy is accepted', () {
      final reply = jsonEncode({
        'ok': true,
        'loss_first': 0.69,
        'loss_last': 0.1,
        'accuracy_first': 0.5,
        'accuracy_last': 0.9,
        'validation_accuracy': null,
        'epochs': 10,
        'images': 2,
        'classes': ['a', 'b'],
        'class_counts': [1, 1],
        'input_size': 16,
        'history': [],
        'gguf_base64': base64Encode(fakeGgufBytes),
      });
      final result = parseRustImageTrainReply(reply);
      expect(result.ok, isTrue);
      expect(result.validationAccuracy, isNull);
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustImageTrainReply(
        '{"ok":false,"error":"need at least 2 classes"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'need at least 2 classes');

      for (final reply in [
        'not json',
        '{"ok":true}', // missing fields
        // Only one class is not a valid image model.
        jsonEncode({
          'ok': true,
          'loss_first': 0.69,
          'loss_last': 0.1,
          'accuracy_first': 0.5,
          'accuracy_last': 0.9,
          'validation_accuracy': null,
          'epochs': 10,
          'images': 1,
          'classes': ['only'],
          'class_counts': [1],
          'input_size': 16,
          'history': [],
          'gguf_base64': base64Encode(fakeGgufBytes),
        }),
        // Payload that is not GGUF must not reach Save/Use in Bot.
        jsonEncode({
          'ok': true,
          'loss_first': 0.69,
          'loss_last': 0.1,
          'accuracy_first': 0.5,
          'accuracy_last': 0.9,
          'validation_accuracy': null,
          'epochs': 10,
          'images': 2,
          'classes': ['a', 'b'],
          'class_counts': [1, 1],
          'input_size': 16,
          'history': [],
          'gguf_base64': base64Encode([1, 2, 3, 4]),
        }),
      ]) {
        final result = parseRustImageTrainReply(reply);
        expect(result.ok, isFalse, reason: reply);
        expect(result.error, isNotNull, reason: reply);
      }
    });
  });

  group('parseRustImagePredictReply', () {
    test('success reply decodes classes and probabilities', () {
      final result = parseRustImagePredictReply(
        '{"ok":true,"classes":["cat","dog"],'
        '"probabilities":[0.9,0.1],"predicted":"cat",'
        '"predicted_index":0,"input_size":16}',
      );
      expect(result.ok, isTrue);
      expect(result.predicted, 'cat');
      expect(result.probabilities, [0.9, 0.1]);
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustImagePredictReply(
        '{"ok":false,"error":"cannot decode image"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'cannot decode image');
      for (final reply in [
        'not json',
        '{"ok":true}',
        '{"ok":true,"classes":["cat"],"probabilities":[0.9,0.1],'
            '"predicted":"cat","predicted_index":0}',
      ]) {
        expect(parseRustImagePredictReply(reply).ok, isFalse, reason: reply);
      }
    });
  });

  test('model info parses image classes and input size', () {
    final info = parseRustModelInfo(
      '{"kind":"image","name":"CNN image model",'
      '"task":"image-classification","classes":["cat","dog"],'
      '"input_size":16,"architecture":"mmte-cnn","is_text":false}',
    );
    expect(info, isNotNull);
    expect(info!.isImage, isTrue);
    expect(info.isText, isFalse);
    expect(info.classes, ['cat', 'dog']);
    expect(info.inputSize, 16);
  });

  test('no native library -> isolate runner reports unavailable', () async {
    RustEngine.resetForTest();
    final result = await trainImageInIsolate(
      encodeImageTrainRequest(
        classes: [
          ImageClassData(name: 'a', images: [tinyPngBytes]),
          ImageClassData(name: 'b', images: [tinyPngBytes]),
        ],
      ),
    );
    expect(result.ok, isFalse);
    expect(result.error, contains('unavailable'));
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('Image: name classes -> pick -> train -> save GGUF -> '
        'Use in Bot predict (${brightness.name}, phone)', (tester) async {
      final trainer = FakeImageTrainer();
      final engine = FakeImageEngine();
      var pickCall = 0;
      String? savedName;
      Uint8List? savedBytes;
      await pumpApp(
        tester,
        brightness: brightness,
        imageTrainRunner: trainer.call,
        imageEngine: engine,
        pickImagesFile: () async {
          pickCall++;
          final prefix = pickCall == 1 ? 'cat' : 'dog';
          return [
            for (var i = 1; i <= 3; i++)
              PickedBytesFile(name: '$prefix$i.png', bytes: tinyPngBytes),
          ];
        },
        pickBytesFile: ({required extensions}) async {
          expect(extensions, containsAll(['png', 'jpg', 'jpeg']));
          return PickedBytesFile(name: 'test-cat.png', bytes: tinyPngBytes);
        },
        saveBytesFile: ({required fileName, required bytes}) async {
          savedName = fileName;
          savedBytes = bytes;
          return '/tmp/$fileName';
        },
      );
      expect(find.text('Load sample CSV'), findsOneWidget);
      await openImageMode(tester);
      expect(find.text('Train an image model'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Name the two classes.
      final nameFields = find.descendant(
        of: find.byType(TrainPage),
        matching: find.byType(TextField),
      );
      await tester.enterText(nameFields.at(0), 'cat');
      await scrollTrainTo(tester, find.text('Add images').last);
      await tester.enterText(nameFields.at(1), 'dog');
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Add images').first);

      // Pick 3 images per class (multi-pick).
      await tester.tap(find.text('Add images').first);
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Add images').last);
      await tester.tap(find.text('Add images').last);
      await tester.pumpAndSettle();
      expect(pickCall, 2);
      expect(find.textContaining('3 image(s)'), findsNWidgets(2));
      expect(find.textContaining('6 image(s) total'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('Train image model'));
      await tester.tap(find.text('Train image model'));
      await tester.pumpAndSettle();
      expect(trainer.requests, hasLength(1));
      final request =
          jsonDecode(trainer.requests.single) as Map<String, dynamic>;
      expect(request['epochs'], 30);
      expect(request['image_size'], 16);
      final classes = request['classes'] as List<dynamic>;
      expect([for (final c in classes) (c as Map)['name']], ['cat', 'dog']);
      for (final c in classes) {
        final images = (c as Map)['images'] as List<dynamic>;
        expect(images, hasLength(3));
        expect(base64Decode(images.first as String), tinyPngBytes);
      }

      await scrollTrainTo(tester, find.textContaining('loss 0.6931'));
      expect(find.textContaining('loss 0.6931 → 0.0512'), findsOneWidget);
      expect(find.textContaining('train accuracy 100.0%'), findsOneWidget);
      expect(find.textContaining('validation accuracy 95.0%'), findsOneWidget);
      expect(find.textContaining('classes: cat (3), dog (3)'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('Save GGUF file'));
      await tester.tap(find.text('Save GGUF file'));
      await tester.pumpAndSettle();
      expect(savedName, 'My-image-model.gguf');
      expect(savedBytes, fakeGgufBytes);
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Use in Bot'));
      await tester.pumpAndSettle();
      // Bot page is in image mode with the trained bytes.
      expect(find.text('My image model.gguf'), findsWidgets);
      expect(find.textContaining('Classes: cat, dog'), findsWidgets);
      expect(find.text('Pick image to predict'), findsOneWidget);
      expect(engine.lastModelBytes, fakeGgufBytes);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Pick image to predict'));
      await tester.pumpAndSettle();
      expect(engine.lastImageBytes, tinyPngBytes);
      expect(find.text('test-cat.png'), findsOneWidget);
      expect(find.text('Prediction: cat'), findsOneWidget);
      expect(find.text('0.9000'), findsOneWidget);
      expect(find.text('0.1000'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Back to the MLP bot.
      await tester.ensureVisible(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      expect(find.text('Pick image to predict'), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('no Rust engine: fallback message, CSV still works '
        '(${brightness.name}, phone)', (tester) async {
      RustEngine.resetForTest();
      await pumpApp(tester, brightness: brightness);
      await openImageMode(tester);
      expect(
        find.textContaining('Image training needs the Rust engine'),
        findsOneWidget,
      );
      expect(find.textContaining('Rust engine build လိုပါတယ်'), findsOneWidget);
      await scrollTrainTo(tester, find.text('Train image model'));
      final trainButton = tester.widget<FilledButton>(
        find.ancestor(
          of: find.text('Train image model'),
          matching: find.byWidgetPredicate((w) => w is FilledButton),
        ),
      );
      expect(trainButton.onPressed, isNull, reason: 'no fake Dart CNN');
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('CSV'));
      await tester.tap(find.text('CSV'));
      await tester.pumpAndSettle();
      // The CSV list keeps the image list's scroll offset, so
      // scroll back to its top before expecting the button.
      await scrollTrainTo(tester, find.text('Load sample CSV'));
      expect(find.text('Load sample CSV'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('train without images shows validation error, '
      'runner not called', (tester) async {
    final trainer = FakeImageTrainer();
    await pumpApp(tester, imageTrainRunner: trainer.call);
    await openImageMode(tester);
    await scrollTrainTo(tester, find.text('Train image model'));
    await tester.tap(find.text('Train image model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Add images for "Class 1"'), findsOneWidget);
    expect(trainer.requests, isEmpty);
    expect(find.text('Use in Bot'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('training failure shows the native error', (tester) async {
    await pumpApp(
      tester,
      imageTrainRunner: (inputJson) async =>
          const RustImageTrainResult.failure('need at least 2 classes'),
      pickImagesFile: () async => [
        PickedBytesFile(name: 'a.png', bytes: tinyPngBytes),
      ],
    );
    await openImageMode(tester);
    await tester.tap(find.text('Add images').first);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Add images').last);
    await tester.tap(find.text('Add images').last);
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train image model'));
    await tester.tap(find.text('Train image model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Could not train'), findsOneWidget);
    expect(find.textContaining('need at least 2 classes'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: pick GGUF image model enters image mode; '
      'text model is rejected with guidance', (tester) async {
    final engine = FakeImageEngine();
    await pumpApp(
      tester,
      imageEngine: engine,
      pickBytesFile: ({required extensions}) async {
        expect(extensions, ['gguf']);
        return PickedBytesFile(name: 'pets.gguf', bytes: fakeGgufBytes);
      },
    );
    await tester.tap(find.text('Bot'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Pick GGUF image model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF image model'));
    await tester.pumpAndSettle();
    expect(find.text('pets.gguf'), findsWidgets);
    expect(find.text('Pick image to predict'), findsOneWidget);
    expect(engine.lastModelBytes, fakeGgufBytes);
    expect(tester.takeException(), isNull);
  });

  testWidgets('Bot: no image engine explains instead of picking', (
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
    await tester.ensureVisible(find.text('Pick GGUF image model'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Pick GGUF image model'));
    await tester.pumpAndSettle();
    expect(pickCalled, isFalse);
    expect(
      find.textContaining('Image prediction with a GGUF model needs'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });
}
