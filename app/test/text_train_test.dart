/// Train page Text Q&A mode: fake text-training runner + fake chat
/// engine injected, so no native library / platform channel is
/// involved. The real FFI training is covered by the Rust tests
/// (tests/ffi_train.rs: train -> GGUF -> chat round trip); here we
/// prove the mode toggle, sample/pick, training result, Save GGUF,
/// Use in Bot chat hand-off, and the no-Rust-engine fallback that
/// leaves CSV training working — at phone size, light and dark.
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

const textInfo = RustModelInfo(
  kind: 'text',
  name: 'tiny GPT text model',
  architecture: 'mmte-gpt',
  isText: true,
);

/// Injectable fake [ChatEngine] for the Use in Bot hand-off.
class FakeChatEngine implements ChatEngine {
  final List<String> questions = [];
  Uint8List? lastBytes;

  @override
  String get label => 'Fake chat engine';

  @override
  bool get canChat => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastBytes = modelBytes;
    return textInfo;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustChatResult chat(Uint8List modelBytes, String question) {
    lastBytes = modelBytes;
    questions.add(question);
    return const RustChatResult(answer: 'The capital of Myanmar is Naypyidaw.');
  }
}

/// Records training requests and replies like the native engine.
class FakeTextTrainer {
  final List<String> requests = [];

  Future<RustTextTrainResult> call(String inputJson) async {
    requests.add(inputJson);
    final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
    final data = decoded['data'] as String;
    final pairs = decoded['format'] == 'qa'
        ? data.trim().split('\n').length
        : 0;
    return RustTextTrainResult(
      lossFirst: 5.1234,
      lossLast: 0.4211,
      epochs: decoded['epochs'] as int,
      pairs: pairs,
      documents: decoded['format'] == 'qa' ? pairs : 1,
      ggufBytes: fakeGgufBytes,
      arch: decoded['arch'] as String? ?? 'mmte',
    );
  }
}

Future<void> pumpApp(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  TextTrainRunner? textTrainRunner,
  ChatEngine? chatEngine,
  TextFilePicker? pickTextFile,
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
        pickTextFile: pickTextFile ?? ({required extensions}) async => null,
        saveBytesFile:
            saveBytesFile ??
            ({required fileName, required bytes}) async => '/tmp/$fileName',
        chatEngine: chatEngine,
        textTrainRunner: textTrainRunner,
      ),
    ),
  );
  await tester.pump();
}

/// Scrolls the Train page list until [finder] is built/visible.
/// Jumps the list's scroll position directly: dragUntilVisible's
/// drag starts at the list centre, which the tall Q&A text field
/// captures for its own scrolling once the sample is loaded. The
/// list is the Train page scrollable with the largest viewport
/// (the text fields have their own scrollables, and the loaded
/// sample gives the Q&A field a larger extent than the list).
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
  for (var i = 0; i < 30; i++) {
    if (finder.evaluate().isNotEmpty) {
      await tester.ensureVisible(finder);
      await tester.pumpAndSettle();
      return;
    }
    if (position.pixels >= position.maxScrollExtent) break;
    position.jumpTo((position.pixels + 300).clamp(0, position.maxScrollExtent));
    await tester.pump();
  }
  // Let the expect/tap that follows report the missing widget.
  await tester.pumpAndSettle();
}

Future<void> openTextQaMode(WidgetTester tester) async {
  await tester.tap(find.text('Text Q&A'));
  await tester.pumpAndSettle();
}

void main() {
  group('encodeTextTrainRequest', () {
    test('only set fields are sent', () {
      final decoded =
          jsonDecode(
                encodeTextTrainRequest(
                  data: '{"question": "Hi?", "answer": "Hello!"}',
                  format: 'qa',
                  epochs: 60,
                ),
              )
              as Map<String, dynamic>;
      expect(decoded, {
        'data': '{"question": "Hi?", "answer": "Hello!"}',
        'format': 'qa',
        'epochs': 60,
      });
    });

    test('arch is sent when set', () {
      final decoded =
          jsonDecode(
                encodeTextTrainRequest(
                  data: 'hello',
                  format: 'text',
                  arch: 'llama',
                ),
              )
              as Map<String, dynamic>;
      expect(decoded['arch'], 'llama');
    });
  });

  group('parseRustTextTrainReply', () {
    test('success reply decodes loss, pairs and GGUF bytes', () {
      final reply = jsonEncode({
        'ok': true,
        'loss_first': 5.1,
        'loss_last': 0.42,
        'epochs': 60,
        'pairs': 12,
        'documents': 12,
        'train_tokens': 640,
        'vocab_size': 513,
        'gguf_base64': base64Encode(fakeGgufBytes),
      });
      final result = parseRustTextTrainReply(reply);
      expect(result.ok, isTrue);
      expect(result.lossFirst, 5.1);
      expect(result.lossLast, 0.42);
      expect(result.epochs, 60);
      expect(result.pairs, 12);
      expect(result.ggufBytes, fakeGgufBytes);
      // No arch in the reply (older native build) parses as mmte.
      expect(result.arch, 'mmte');
    });

    test('arch echo is parsed', () {
      final reply = jsonEncode({
        'ok': true,
        'arch': 'llama',
        'loss_first': 5.1,
        'loss_last': 0.42,
        'epochs': 60,
        'pairs': 12,
        'documents': 12,
        'gguf_base64': base64Encode(fakeGgufBytes),
      });
      expect(parseRustTextTrainReply(reply).arch, 'llama');
    });

    test('failure and malformed replies become error results', () {
      final failure = parseRustTextTrainReply(
        '{"ok":false,"error":"data is over the limit"}',
      );
      expect(failure.ok, isFalse);
      expect(failure.error, 'data is over the limit');

      for (final reply in [
        'not json',
        '{"ok":true}', // missing fields
        '{"ok":true,"loss_first":1e999,"loss_last":0.1,"epochs":1,'
            '"pairs":1,"gguf_base64":"${base64Encode(fakeGgufBytes)}"}',
        // Payload that is not GGUF must not reach Save/Use in Bot.
        '{"ok":true,"loss_first":5.0,"loss_last":0.1,"epochs":1,'
            '"pairs":1,"gguf_base64":"${base64Encode([1, 2, 3, 4])}"}',
        '{"ok":true,"loss_first":5.0,"loss_last":0.1,"epochs":1,'
            '"pairs":1,"gguf_base64":"!!!not-base64!!!"}',
      ]) {
        final result = parseRustTextTrainReply(reply);
        expect(result.ok, isFalse, reason: reply);
        expect(result.error, isNotNull, reason: reply);
      }
    });
  });

  test('no native library -> isolate runner reports unavailable', () async {
    RustEngine.resetForTest();
    // No libmm_ai_train_engine in the test environment: the runner
    // must explain, never throw or fake a Dart GPT result.
    final result = await trainTextInIsolate(
      encodeTextTrainRequest(data: 'hello', format: 'text'),
    );
    expect(result.ok, isFalse);
    expect(result.error, contains('unavailable'));
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('Text Q&A: sample -> train -> save GGUF -> Use in Bot '
        '(${brightness.name}, phone)', (tester) async {
      final trainer = FakeTextTrainer();
      final chat = FakeChatEngine();
      String? savedName;
      Uint8List? savedBytes;
      await pumpApp(
        tester,
        brightness: brightness,
        textTrainRunner: trainer.call,
        chatEngine: chat,
        saveBytesFile: ({required fileName, required bytes}) async {
          savedName = fileName;
          savedBytes = bytes;
          return '/tmp/$fileName';
        },
      );
      expect(find.text('Load sample CSV'), findsOneWidget);
      await openTextQaMode(tester);
      expect(find.text('Train a text Q&A model'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Load sample Q&A'));
      await tester.pumpAndSettle();
      final dataField = tester.widget<TextField>(find.byType(TextField).first);
      expect(dataField.controller!.text, contains('capital of Myanmar'));
      expect(dataField.controller!.text, contains('မင်္ဂလာပါ'));

      await scrollTrainTo(tester, find.text('Train text model'));
      await tester.tap(find.text('Train text model'));
      await tester.pumpAndSettle();
      expect(trainer.requests, hasLength(1));
      final request =
          jsonDecode(trainer.requests.single) as Map<String, dynamic>;
      expect(request['format'], 'qa');
      expect(request['epochs'], 60);
      expect(request['data'], contains('capital of Myanmar'));

      await scrollTrainTo(tester, find.textContaining('loss 5.1234'));
      expect(find.textContaining('loss 5.1234 → 0.4211'), findsOneWidget);
      expect(find.textContaining('12 Q&A pair(s)'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await scrollTrainTo(tester, find.text('Save GGUF file'));
      await tester.tap(find.text('Save GGUF file'));
      await tester.pumpAndSettle();
      expect(savedName, 'My-Q-A-model.gguf');
      expect(savedBytes, fakeGgufBytes);
      // Let the "Saved" snackbar time out so it cannot cover
      // the Bot page's Send button later.
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Use in Bot'));
      await tester.pumpAndSettle();
      // Bot page is in text chat mode with the trained bytes.
      expect(find.text('My Q&A model.gguf'), findsWidgets);
      expect(find.textContaining('Ask me a question'), findsOneWidget);
      expect(chat.lastBytes, fakeGgufBytes);
      await tester.enterText(
        find.byType(TextField).last,
        'What is the capital of Myanmar?',
      );
      await tester.tap(find.text('Send'));
      await tester.pumpAndSettle();
      expect(chat.questions, ['What is the capital of Myanmar?']);
      expect(
        find.textContaining('The capital of Myanmar is Naypyidaw.'),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);
    });

    testWidgets('no Rust engine: fallback message, CSV still works '
        '(${brightness.name}, phone)', (tester) async {
      RustEngine.resetForTest();
      await pumpApp(tester, brightness: brightness);
      await openTextQaMode(tester);
      expect(
        find.textContaining('Text Q&A training needs the Rust engine'),
        findsOneWidget,
      );
      expect(find.textContaining('Rust engine build လိုပါတယ်'), findsOneWidget);
      await scrollTrainTo(tester, find.text('Train text model'));
      // FilledButton.icon's runtime type is a private subclass,
      // so match by predicate, not byType.
      final trainButton = tester.widget<FilledButton>(
        find.ancestor(
          of: find.text('Train text model'),
          matching: find.byWidgetPredicate((w) => w is FilledButton),
        ),
      );
      expect(trainButton.onPressed, isNull, reason: 'no fake Dart GPT');
      expect(tester.takeException(), isNull);

      // Back to CSV mode: the Dart trainer UI is untouched.
      await scrollTrainTo(tester, find.text('CSV'));
      await tester.tap(find.text('CSV'));
      await tester.pumpAndSettle();
      expect(find.text('Load sample CSV'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('pick .jsonl file, raise epochs, train sends both', (
    tester,
  ) async {
    final trainer = FakeTextTrainer();
    await pumpApp(
      tester,
      textTrainRunner: trainer.call,
      pickTextFile: ({required extensions}) async {
        expect(extensions, containsAll(['jsonl', 'txt']));
        return const PickedTextFile(
          name: 'my-qa.jsonl',
          text:
              '{"question": "Hello", "answer": "Hello! How are you?"}\n'
              '{"question": "မင်္ဂလာပါ", "answer": "မင်္ဂလာပါ။"}',
        );
      },
    );
    await openTextQaMode(tester);
    await tester.tap(find.text('Pick .jsonl/.txt file'));
    await tester.pumpAndSettle();
    expect(find.text('my-qa.jsonl'), findsOneWidget);

    await scrollTrainTo(tester, find.byType(Slider));
    await tester.drag(find.byType(Slider), const Offset(120, 0));
    await tester.pumpAndSettle();

    await scrollTrainTo(tester, find.text('Train text model'));
    await tester.tap(find.text('Train text model'));
    await tester.pumpAndSettle();
    final request = jsonDecode(trainer.requests.single) as Map<String, dynamic>;
    expect(request['format'], 'qa');
    expect(request['data'], contains('မင်္ဂလာပါ'));
    expect(request['epochs'] as int, greaterThan(60));
    await scrollTrainTo(tester, find.textContaining('2 Q&A pair(s)'));
    expect(find.textContaining('2 Q&A pair(s)'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('pick plain .txt file trains as text format', (tester) async {
    final trainer = FakeTextTrainer();
    await pumpApp(
      tester,
      textTrainRunner: trainer.call,
      pickTextFile: ({required extensions}) async => const PickedTextFile(
        name: 'notes.txt',
        text: 'the cat sat on the mat. the cat sat on the mat.',
      ),
    );
    await openTextQaMode(tester);
    await tester.tap(find.text('Pick .jsonl/.txt file'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train text model'));
    await tester.tap(find.text('Train text model'));
    await tester.pumpAndSettle();
    final request = jsonDecode(trainer.requests.single) as Map<String, dynamic>;
    expect(request['format'], 'text');
    await scrollTrainTo(tester, find.textContaining('0 Q&A pair(s)'));
    expect(find.textContaining('1 document(s)'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('training failure shows the native error', (tester) async {
    await pumpApp(
      tester,
      textTrainRunner: (inputJson) async =>
          const RustTextTrainResult.failure('data is over the limit'),
    );
    await openTextQaMode(tester);
    await tester.tap(find.text('Load sample Q&A'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train text model'));
    await tester.tap(find.text('Train text model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Could not train'), findsOneWidget);
    expect(find.textContaining('data is over the limit'), findsOneWidget);
    expect(find.text('Use in Bot'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('llama arch toggle sends arch and shows it in result', (
    tester,
  ) async {
    final trainer = FakeTextTrainer();
    await pumpApp(tester, textTrainRunner: trainer.call);
    await openTextQaMode(tester);
    await tester.tap(find.text('Load sample Q&A'));
    await tester.pumpAndSettle();
    // Default is MMTE GPT; switch to Llama GGUF.
    await scrollTrainTo(tester, find.text('Llama GGUF'));
    await tester.tap(find.text('Llama GGUF'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('verified in CI in real llama.cpp'),
      findsOneWidget,
    );
    await scrollTrainTo(tester, find.text('Train text model'));
    await tester.tap(find.text('Train text model'));
    await tester.pumpAndSettle();
    final request = jsonDecode(trainer.requests.single) as Map<String, dynamic>;
    expect(request['arch'], 'llama');
    await scrollTrainTo(tester, find.textContaining('arch llama'));
    expect(find.textContaining('arch llama'), findsOneWidget);
    expect(find.text('Use in Bot'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('old engine ignoring arch is an honest error, not a '
      'mislabelled model', (tester) async {
    // Runner that always trains mmte (older native build ignoring
    // the unknown arch field, replying with no arch echo).
    await pumpApp(
      tester,
      textTrainRunner: (inputJson) async => RustTextTrainResult(
        lossFirst: 5.0,
        lossLast: 0.4,
        epochs: 60,
        pairs: 1,
        documents: 1,
        ggufBytes: fakeGgufBytes,
      ),
    );
    await openTextQaMode(tester);
    await tester.tap(find.text('Load sample Q&A'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Llama GGUF'));
    await tester.tap(find.text('Llama GGUF'));
    await tester.pumpAndSettle();
    await scrollTrainTo(tester, find.text('Train text model'));
    await tester.tap(find.text('Train text model'));
    await tester.pumpAndSettle();
    expect(find.textContaining('does not support the "llama"'), findsOneWidget);
    expect(find.text('Use in Bot'), findsNothing);
    expect(tester.takeException(), isNull);
  });
}
