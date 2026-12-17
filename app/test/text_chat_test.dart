/// Text Q&A on the Bot page: fake chat engine + fake GGUF picker
/// injected, so no native library / platform channel is involved.
/// The real FFI chat is covered by the Rust unit tests in
/// src/ffi.rs (tiny trained GGUF text model); here we prove chat
/// mode, the answer bubble, the non-text rejection, and the
/// no-Rust-engine fallback that leaves the MLP bot working.
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

/// Fake GGUF bytes (magic + filler), as a picked .gguf file.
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

/// Injectable fake [ChatEngine]: labels itself honestly, records
/// what it was asked, and answers from a script.
class FakeChatEngine implements ChatEngine {
  FakeChatEngine({
    this.info = textInfo,
    this.infoError,
    List<RustChatResult>? answers,
  }) : answers = answers ?? [const RustChatResult(answer: 'Naypyidaw.')];

  final RustModelInfo? info;
  final String? infoError;
  final List<RustChatResult> answers;
  final List<String> questions = [];
  Uint8List? lastBytes;
  var _next = 0;

  @override
  String get label => 'Fake chat engine';

  @override
  bool get canChat => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastBytes = modelBytes;
    return info;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => infoError;

  @override
  RustChatResult chat(Uint8List modelBytes, String question) {
    lastBytes = modelBytes;
    questions.add(question);
    if (_next >= answers.length) return answers.last;
    return answers[_next++];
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

/// Pumps just the Bot page at phone size (390x844) in the given
/// brightness, with the MLP sample model active.
Future<void> pumpBot(
  WidgetTester tester, {
  Brightness brightness = Brightness.light,
  ChatEngine? chatEngine,
  BytesFilePicker? pickBytesFile,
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
      home: Scaffold(
        body: BotPage(
          model: sampleModel(),
          modelName: 'Sample',
          loadError: null,
          onImportModel: (_, __) {},
          // Deterministic: no native library in tests, and the fake
          // chat engine (when given) is the only chat path.
          tryLoadRustEngine: false,
          chatEngine: chatEngine,
          pickBytesFile:
              pickBytesFile ??
              ({required extensions}) async =>
                  PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes),
        ),
      ),
    ),
  );
  await tester.pump();
}

/// Scrolls the Bot message list until [finder] is built/visible.
Future<void> scrollBotTo(WidgetTester tester, Finder finder) async {
  await tester.scrollUntilVisible(
    finder,
    100,
    scrollable: find
        .descendant(of: find.byType(BotPage), matching: find.byType(Scrollable))
        .first,
  );
  await tester.pumpAndSettle();
}

/// Asks one chat question and lets the thinking delay elapse.
Future<void> askQuestion(WidgetTester tester, String question) async {
  await tester.enterText(find.byType(TextField).last, question);
  await tester.tap(find.text('Send'));
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 150));
  await tester.pumpAndSettle();
}

void main() {
  group('chat FFI marshalling', () {
    test('parseRustChatReply answer / error / malformed', () {
      expect(
        parseRustChatReply('{"answer": "Naypyidaw."}').answer,
        'Naypyidaw.',
      );
      expect(parseRustChatReply('{"answer": ""}').answer, '');
      final error = parseRustChatReply('{"error": "not a text model"}');
      expect(error.ok, isFalse);
      expect(error.error, 'not a text model');
      expect(parseRustChatReply('not json').ok, isFalse);
      expect(parseRustChatReply('{"reply": "x"}').ok, isFalse);
      expect(parseRustChatReply('[1,2]').ok, isFalse);
    });

    test('parseRustModelInfo text / mlp / error / malformed', () {
      final text = parseRustModelInfo(
        '{"kind":"text","name":"tiny GPT text model",'
        '"architecture":"mmte-gpt","is_text":true,"vocab_size":384}',
      );
      expect(text?.kind, 'text');
      expect(text?.isText, isTrue);
      final mlp = parseRustModelInfo(
        '{"kind":"mlp","name":"label","architecture":"mmte-mlp",'
        '"is_text":false}',
      );
      expect(mlp?.isText, isFalse);
      expect(parseRustModelInfo('{"error": "bad gguf"}'), isNull);
      expect(parseRustModelInfo('{"kind":"text"}'), isNull);
      expect(parseRustModelInfo('not json'), isNull);
      expect(parseRustError('{"error": "bad gguf"}'), 'bad gguf');
      expect(parseRustError('{"kind":"text"}'), isNull);
    });
  });

  for (final brightness in [Brightness.light, Brightness.dark]) {
    testWidgets('GGUF text chat answers, then back to MLP bot '
        '(phone, ${brightness.name})', (tester) async {
      final engine = FakeChatEngine();
      List<String>? requested;
      await pumpBot(
        tester,
        brightness: brightness,
        chatEngine: engine,
        pickBytesFile: ({required extensions}) async {
          requested = extensions;
          return PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes);
        },
      );
      expect(find.text('Pick GGUF text model'), findsOneWidget);
      expect(find.text('Fake chat engine'), findsOneWidget);
      expect(find.textContaining('Type a number'), findsOneWidget);

      await tester.tap(find.text('Pick GGUF text model'));
      await tester.pumpAndSettle();

      expect(requested, ['gguf']);
      expect(engine.lastBytes, fakeGgufBytes);
      // Chat mode: header, chip and input all switch over.
      expect(find.text('qa.gguf'), findsWidgets);
      expect(find.textContaining('Text Q&A'), findsOneWidget);
      expect(find.text('Fake chat engine · text chat'), findsOneWidget);
      expect(find.textContaining('Ask a question'), findsOneWidget);
      await scrollBotTo(tester, find.textContaining('Ask me a question'));
      expect(find.textContaining('Ask me a question'), findsOneWidget);

      await askQuestion(tester, 'What is the capital of Myanmar?');
      expect(engine.questions, ['What is the capital of Myanmar?']);
      await scrollBotTo(tester, find.textContaining('Naypyidaw.'));
      expect(find.textContaining('Naypyidaw.'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Back to the MLP bot: feature flow intact.
      await tester.tap(find.text('Back to MLP bot'));
      await tester.pumpAndSettle();
      expect(find.textContaining('Type a number'), findsOneWidget);
      await tester.enterText(find.byType(TextField).last, '3, 0');
      await tester.tap(find.text('Send'));
      await tester.pumpAndSettle();
      await scrollBotTo(tester, find.textContaining('Prediction: alpha'));
      expect(find.textContaining('Prediction: alpha'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('no Rust engine: MY+EN fallback, MLP bot unchanged', (
    tester,
  ) async {
    var pickerCalled = false;
    await pumpBot(
      tester,
      // No chat engine injected and no native library: text Q&A
      // is unavailable in this install.
      pickBytesFile: ({required extensions}) async {
        pickerCalled = true;
        return PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes);
      },
    );
    expect(find.text('Dart engine'), findsOneWidget);

    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();

    expect(pickerCalled, isFalse);
    await scrollBotTo(
      tester,
      find.textContaining('needs the Rust engine build'),
    );
    expect(find.textContaining('needs the Rust engine build'), findsOneWidget);
    expect(find.textContaining('Rust engine မပါသေးလို့'), findsOneWidget);
    expect(
      find.textContaining('The MLP bot below still works'),
      findsOneWidget,
    );
    // Still MLP mode: number input, prediction works.
    expect(find.textContaining('Type a number'), findsOneWidget);
    await tester.enterText(find.byType(TextField).last, '3, 0');
    await tester.tap(find.text('Send'));
    await tester.pumpAndSettle();
    await scrollBotTo(tester, find.textContaining('Prediction: alpha'));
    expect(find.textContaining('Prediction: alpha'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('non-text GGUF is rejected with an explanation', (tester) async {
    final engine = FakeChatEngine(
      info: const RustModelInfo(
        kind: 'mlp',
        name: 'label',
        architecture: 'mmte-mlp',
        isText: false,
      ),
    );
    await pumpBot(tester, chatEngine: engine);
    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();

    await scrollBotTo(tester, find.textContaining('not a text model'));
    expect(find.textContaining('an MLP model (mmte-mlp)'), findsOneWidget);
    expect(engine.questions, isEmpty);
    expect(find.textContaining('Type a number'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('unloadable GGUF shows the native error detail', (tester) async {
    final engine = FakeChatEngine(
      info: null,
      infoError: 'gguf: architecture "llama" is not an Mm model',
    );
    await pumpBot(tester, chatEngine: engine);
    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();

    await scrollBotTo(tester, find.textContaining('Could not load'));
    expect(find.textContaining('architecture "llama"'), findsOneWidget);
    expect(find.textContaining('Type a number'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('non-GGUF file is rejected before the engine', (tester) async {
    final engine = FakeChatEngine();
    await pumpBot(
      tester,
      chatEngine: engine,
      pickBytesFile: ({required extensions}) async => PickedBytesFile(
        name: 'notes.gguf',
        bytes: Uint8List.fromList('hello'.codeUnits),
      ),
    );
    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();

    await scrollBotTo(tester, find.textContaining('is not a GGUF file'));
    expect(find.textContaining('is not a GGUF file'), findsOneWidget);
    expect(engine.lastBytes, isNull);
    expect(tester.takeException(), isNull);
  });

  testWidgets('chat error and empty answer show MY+EN bubbles', (tester) async {
    final engine = FakeChatEngine(
      answers: [
        const RustChatResult.failure('generation failed'),
        const RustChatResult(answer: '   '),
      ],
    );
    await pumpBot(tester, chatEngine: engine);
    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();

    await askQuestion(tester, 'Hello?');
    await scrollBotTo(tester, find.textContaining('Could not get an answer'));
    expect(find.textContaining('generation failed'), findsOneWidget);
    expect(find.textContaining('အဖြေ မရပါ'), findsOneWidget);

    await askQuestion(tester, 'Hello again?');
    await scrollBotTo(tester, find.textContaining('No reply generated'));
    expect(find.textContaining('အဖြေ မထွက်ပါ'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('MmApp plumbing: fake chat engine reaches Bot page', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    final engine = FakeChatEngine();
    await tester.pumpWidget(
      MmApp(
        chatEngine: engine,
        pickBytesFile: ({required extensions}) async =>
            PickedBytesFile(name: 'qa.gguf', bytes: fakeGgufBytes),
      ),
    );
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 100));
    await tester.tap(find.text('Bot').last);
    await tester.pumpAndSettle();
    expect(find.text('Pick GGUF text model'), findsOneWidget);

    await tester.tap(find.text('Pick GGUF text model'));
    await tester.pumpAndSettle();
    await askQuestion(tester, 'What is the capital of Myanmar?');
    await scrollBotTo(tester, find.textContaining('Naypyidaw.'));
    expect(find.textContaining('Naypyidaw.'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
