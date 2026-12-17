import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/model.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';

/// Pumps the app at phone size (360x640 logical) with fake picker/saver,
/// so no platform channel / real file dialog is involved.
Future<void> pumpPhone(
  WidgetTester tester,
  TextFileSaver saver, {
  Brightness brightness = Brightness.light,
}) async {
  tester.view.physicalSize = const Size(360, 640);
  tester.view.devicePixelRatio = 1.0;
  tester.platformDispatcher.platformBrightnessTestValue = brightness;
  addTearDown(tester.view.reset);
  addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
  // Fake picker returns a small CSV (asset loading via rootBundle is
  // unreliable across widget tests in one file, so don't use the
  // bundled sample here).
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
      saveTextFile: saver,
    ),
  );
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 100));
}

/// Scrolls the Train list until [finder] is hit-testable (dragging from
/// the left padding strip so the CSV TextField does not claim it).
Future<void> scrollTrainTo(WidgetTester tester, Finder finder) async {
  for (var i = 0; i < 12 && finder.hitTestable().evaluate().isEmpty; i++) {
    await tester.dragFrom(const Offset(8, 400), const Offset(0, -300));
    await tester.pumpAndSettle();
  }
}

/// Picks the fake CSV and trains, leaving the trained-model card
/// (with the Save button) on screen.
Future<void> trainSample(WidgetTester tester) async {
  await tester.tap(find.text('Pick CSV file'));
  await tester.pumpAndSettle();
  expect(find.textContaining('rows ×'), findsOneWidget);
  final trainButton = find.byIcon(Icons.play_arrow);
  await scrollTrainTo(tester, trainButton);
  await tester.tap(trainButton);
  await tester.pumpAndSettle();
  await scrollTrainTo(tester, find.text('Save model JSON file'));
  // (The card title may be scrolled off/unbuilt by now; the buttons
  // only exist once a model is trained.)
  expect(find.text('Save model JSON file'), findsOneWidget);
  expect(find.text('Export model JSON'), findsOneWidget);
}

void main() {
  testWidgets('save button saves real model JSON (phone, light)', (
    tester,
  ) async {
    String? savedName;
    String? savedText;
    await pumpPhone(tester, ({required fileName, required text}) async {
      savedName = fileName;
      savedText = text;
      return '/storage/emulated/0/Download/$fileName';
    });
    await trainSample(tester);

    await tester.tap(find.text('Save model JSON file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));

    // Default model name "My model" -> file-safe "My-model.json".
    expect(savedName, 'My-model.json');
    // The saved text is a real, loadable model in the shared format.
    final model = MmModel.fromJsonString(savedText!);
    expect(model.classNames, ['alpha', 'beta', 'gamma']);
    expect(jsonDecode(savedText!), isA<Map<String, dynamic>>());
    expect(find.textContaining('Saved model JSON to'), findsOneWidget);
    expect(find.textContaining('My-model.json'), findsWidgets);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('save button present and works (phone, dark)', (tester) async {
    var saves = 0;
    await pumpPhone(tester, ({required fileName, required text}) async {
      saves++;
      return 'content://downloads/$fileName';
    }, brightness: Brightness.dark);
    await trainSample(tester);
    await tester.tap(find.text('Save model JSON file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(saves, 1);
    expect(find.textContaining('Saved model JSON to'), findsOneWidget);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('cancelling the save dialog changes nothing', (tester) async {
    await pumpPhone(tester, ({required fileName, required text}) async => null);
    await trainSample(tester);
    await tester.tap(find.text('Save model JSON file'));
    await tester.pumpAndSettle();
    expect(find.byType(SnackBar), findsNothing);
    expect(find.text('Save model JSON file'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('save errors show a message, no crash', (tester) async {
    await pumpPhone(
      tester,
      ({required fileName, required text}) async =>
          throw const FormatException('disk exploded'),
    );
    await trainSample(tester);
    await tester.tap(find.text('Save model JSON file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.textContaining('Could not save model file'), findsOneWidget);
    expect(find.textContaining('disk exploded'), findsOneWidget);
    expect(find.text('Save model JSON file'), findsOneWidget);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
