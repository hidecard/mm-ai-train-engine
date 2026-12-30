/// GGUF save on the Train page: fake exporter + fake byte saver
/// injected, so no native library / platform channel is involved.
/// The real FFI export is covered by the Rust unit tests in
/// src/ffi.rs; here we prove the button, the success path, and the
/// "Rust engine unavailable" message.
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

/// Fake GGUF bytes (magic + filler), as the Rust exporter returns.
final fakeGgufBytes = Uint8List.fromList([
  0x47, 0x47, 0x55, 0x46, // "GGUF"
  3, 0, 0, 0, // version 3
  1, 2, 3, 4, 5, 6, 7, 8,
]);

/// Pumps the app at phone size (360x640 logical) with a fake CSV
/// picker and the given GGUF exporter / byte saver.
Future<void> pumpPhone(
  WidgetTester tester, {
  required GgufExporter exportGguf,
  required BytesFileSaver saveBytesFile,
  Brightness brightness = Brightness.light,
}) async {
  tester.view.physicalSize = const Size(360, 640);
  tester.view.devicePixelRatio = 1.0;
  tester.platformDispatcher.platformBrightnessTestValue = brightness;
  addTearDown(tester.view.reset);
  addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
  final csv = StringBuffer('x1,x2,label\n');
  for (var i = 0; i < 6; i++) {
    csv.writeln('${-2 + i * 0.1},${-2 - i * 0.1},alpha');
    csv.writeln('${2 - i * 0.1},${2 + i * 0.1},beta');
    csv.writeln('${-2 + i * 0.1},${2 - i * 0.1},gamma');
  }
  await tester.pumpWidget(
    MmApp(
      pickTextFile: ({required extensions}) async =>
          PickedTextFile(name: 'train.csv', text: csv.toString()),
      saveBytesFile: saveBytesFile,
      exportGguf: exportGguf,
    ),
  );
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 100));
}

/// Scrolls the Train list until [finder] is hit-testable (dragging
/// from the left padding strip so the CSV TextField does not claim
/// it), same as save_file_test.dart.
Future<void> scrollTrainTo(WidgetTester tester, Finder finder) async {
  for (var i = 0; i < 12 && finder.hitTestable().evaluate().isEmpty; i++) {
    await tester.dragFrom(const Offset(8, 400), const Offset(0, -300));
    await tester.pumpAndSettle();
  }
}

/// Picks the fake CSV and trains, leaving the trained-model card
/// (with the save buttons) on screen.
Future<void> trainSample(WidgetTester tester) async {
  await tester.tap(find.text('Pick CSV file'));
  await tester.pumpAndSettle();
  expect(find.textContaining('rows ×'), findsOneWidget);
  final trainButton = find.byIcon(Icons.play_arrow);
  await scrollTrainTo(tester, trainButton);
  await tester.tap(trainButton);
  await tester.pumpAndSettle();
  await scrollTrainTo(tester, find.text('Save GGUF file'));
  expect(find.text('Save GGUF file'), findsOneWidget);
  expect(find.text('Save model JSON file'), findsOneWidget);
}

void main() {
  test('isGgufBytes checks the magic', () {
    expect(isGgufBytes(fakeGgufBytes), isTrue);
    expect(isGgufBytes(Uint8List.fromList([0x47, 0x47])), isFalse);
    expect(isGgufBytes(Uint8List.fromList('{"format":'.codeUnits)), isFalse);
  });

  testWidgets('GGUF button saves exporter bytes (phone, light)', (
    tester,
  ) async {
    String? exportedJson;
    String? savedName;
    Uint8List? savedBytes;
    await pumpPhone(
      tester,
      exportGguf: (modelJson) {
        exportedJson = modelJson;
        return fakeGgufBytes;
      },
      saveBytesFile: ({required fileName, required bytes}) async {
        savedName = fileName;
        savedBytes = bytes;
        return '/storage/emulated/0/Download/$fileName';
      },
    );
    await trainSample(tester);

    await tester.tap(find.text('Save GGUF file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));

    // Default model name "My model" -> file-safe "My-model.gguf",
    // and the exact bytes from the exporter are saved.
    expect(savedName, 'My-model.gguf');
    expect(savedBytes, fakeGgufBytes);
    // The exporter received the real trained model JSON.
    final model = MmModel.fromJsonString(exportedJson!);
    expect(model.classNames, ['alpha', 'beta', 'gamma']);
    expect(find.textContaining('Saved model GGUF to'), findsOneWidget);
    expect(find.textContaining('My-model.gguf'), findsWidgets);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('GGUF button present and works (phone, dark)', (tester) async {
    var saves = 0;
    await pumpPhone(
      tester,
      brightness: Brightness.dark,
      exportGguf: (_) => fakeGgufBytes,
      saveBytesFile: ({required fileName, required bytes}) async {
        saves++;
        return 'content://downloads/$fileName';
      },
    );
    await trainSample(tester);
    await tester.tap(find.text('Save GGUF file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(saves, 1);
    expect(find.textContaining('Saved model GGUF to'), findsOneWidget);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('unavailable Rust engine explains, JSON still offered', (
    tester,
  ) async {
    var saves = 0;
    await pumpPhone(
      tester,
      // No native library / older build: exporter reports null.
      exportGguf: (_) => null,
      saveBytesFile: ({required fileName, required bytes}) async {
        saves++;
        return '/tmp/$fileName';
      },
    );
    await trainSample(tester);
    await tester.tap(find.text('Save GGUF file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));

    expect(saves, 0);
    expect(find.byType(SnackBar), findsOneWidget);
    expect(
      find.textContaining('GGUF save needs the Rust engine build'),
      findsOneWidget,
    );
    expect(find.textContaining('JSON save still works'), findsOneWidget);
    expect(find.textContaining('GGUF သိမ်းရန်'), findsOneWidget);
    // Both buttons remain usable afterwards.
    expect(find.text('Save GGUF file'), findsOneWidget);
    expect(find.text('Save model JSON file'), findsOneWidget);
    await tester.pump(const Duration(seconds: 7));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('exporter throwing shows the unavailable message', (
    tester,
  ) async {
    await pumpPhone(
      tester,
      exportGguf: (_) => throw StateError('native boom'),
      saveBytesFile: ({required fileName, required bytes}) async => '/tmp/x',
    );
    await trainSample(tester);
    await tester.tap(find.text('Save GGUF file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(
      find.textContaining('GGUF save needs the Rust engine build'),
      findsOneWidget,
    );
    await tester.pump(const Duration(seconds: 7));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('cancelling the GGUF save dialog changes nothing', (
    tester,
  ) async {
    await pumpPhone(
      tester,
      exportGguf: (_) => fakeGgufBytes,
      saveBytesFile: ({required fileName, required bytes}) async => null,
    );
    await trainSample(tester);
    await tester.tap(find.text('Save GGUF file'));
    await tester.pumpAndSettle();
    expect(find.byType(SnackBar), findsNothing);
    expect(find.text('Save GGUF file'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
