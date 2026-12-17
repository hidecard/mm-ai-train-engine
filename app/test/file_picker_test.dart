import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';
import 'package:mm_ai_train_engine_app/trainer.dart';

/// Pumps the app at phone size (360x640 logical) with a fake picker, so
/// no platform channel / real file dialog is involved.
Future<void> pumpPhone(
  WidgetTester tester,
  TextFilePicker picker, {
  Brightness brightness = Brightness.light,
}) async {
  tester.view.physicalSize = const Size(360, 640);
  tester.view.devicePixelRatio = 1.0;
  tester.platformDispatcher.platformBrightnessTestValue = brightness;
  addTearDown(tester.view.reset);
  addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
  await tester.pumpWidget(MmApp(pickTextFile: picker));
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 100));
}

Future<void> goToBot(WidgetTester tester) async {
  await tester.tap(find.text('Bot').last);
  await tester.pumpAndSettle();
}

void main() {
  testWidgets('pick buttons present on both pages (phone, light)', (
    tester,
  ) async {
    await pumpPhone(tester, ({required extensions}) async => null);
    expect(find.text('Pick CSV file'), findsOneWidget);
    expect(find.text('Load sample CSV'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await goToBot(tester);
    expect(find.text('Pick model JSON'), findsOneWidget);
    expect(find.text('Paste model JSON'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('pick buttons present on both pages (phone, dark)', (
    tester,
  ) async {
    await pumpPhone(
      tester,
      ({required extensions}) async => null,
      brightness: Brightness.dark,
    );
    expect(find.text('Pick CSV file'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await goToBot(tester);
    expect(find.text('Pick model JSON'), findsOneWidget);
    expect(find.text('Paste model JSON'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('picked CSV fills the Train flow and trains', (tester) async {
    List<String>? requested;
    final csv = StringBuffer('x1,x2,label\n');
    for (var i = 0; i < 6; i++) {
      csv.writeln('${-2 + i * 0.1},${-2 - i * 0.1},cat');
      csv.writeln('${2 - i * 0.1},${2 + i * 0.1},dog');
    }
    await pumpPhone(tester, ({required extensions}) async {
      requested = extensions;
      return PickedTextFile(name: 'pets.csv', text: csv.toString());
    });

    await tester.tap(find.text('Pick CSV file'));
    await tester.pumpAndSettle();

    expect(requested, ['csv', 'txt']);
    expect(find.text('pets.csv'), findsOneWidget);
    expect(find.text('12 rows × 3 columns'), findsOneWidget);
    final csvField = tester.widget<TextField>(find.byType(TextField).first);
    expect(csvField.controller!.text, contains('x1,x2,label'));
    expect(tester.takeException(), isNull);

    // Scroll the Train list (dragging from the left padding strip, so
    // the CSV TextField does not claim the gesture) until [finder] is
    // on screen.
    Future<void> scrollTrainTo(Finder finder) async {
      for (var i = 0;
          i < 12 && finder.hitTestable().evaluate().isEmpty;
          i++) {
        await tester.dragFrom(const Offset(8, 400), const Offset(0, -300));
        await tester.pumpAndSettle();
      }
    }

    final trainButton = find.byIcon(Icons.play_arrow);
    await scrollTrainTo(trainButton);
    expect(trainButton.hitTestable(), findsOneWidget);
    await tester.tap(trainButton);
    await tester.pumpAndSettle();

    await scrollTrainTo(find.text('Use in Bot'));
    expect(find.textContaining('Trained:'), findsOneWidget);
    expect(find.text('Use in Bot'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('picked model JSON imports into Bot', (tester) async {
    // A model distinct from the bundled sample (features weight/height,
    // classes cat/dog) so the import is observable in the UI.
    final trainer = Trainer.fromCsv(
      parseCsv(
        'weight,height,label\n'
        '2,20,cat\n3,25,cat\n4,30,cat\n'
        '20,60,dog\n25,65,dog\n30,70,dog\n',
      ),
      const TrainConfig(classification: true, labelColumn: 'label'),
    );
    for (var e = 0; e < 20; e++) {
      trainer.trainEpoch();
    }
    final json = trainer
        .toModel(finalLoss: 0.1, finalAccuracy: 1)
        .toJsonString();

    List<String>? requested;
    await pumpPhone(tester, ({required extensions}) async {
      requested = extensions;
      return PickedTextFile(name: 'pets-model.json', text: json);
    });
    await goToBot(tester);
    expect(find.text('Bundled sample model'), findsOneWidget);

    await tester.tap(find.text('Pick model JSON'));
    await tester.pumpAndSettle();

    expect(requested, ['json']);
    expect(find.text('pets-model.json'), findsOneWidget);
    expect(
      find.textContaining('Imported model (pets-model.json)'),
      findsWidgets,
    );
    expect(find.textContaining('classes: cat, dog'), findsWidgets);
    // The bot now asks for the imported model's first feature (the
    // greeting bubble may push it below the fold at phone height).
    await tester.scrollUntilVisible(
      find.textContaining('weight = ?'),
      100,
      scrollable: find
          .descendant(
            of: find.byType(BotPage),
            matching: find.byType(Scrollable),
          )
          .first,
    );
    expect(find.textContaining('weight = ?'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('cancelling the picker leaves both pages unchanged', (
    tester,
  ) async {
    await pumpPhone(tester, ({required extensions}) async => null);

    await tester.tap(find.text('Pick CSV file'));
    await tester.pumpAndSettle();
    final csvField = tester.widget<TextField>(find.byType(TextField).first);
    expect(csvField.controller!.text, isEmpty);
    expect(find.textContaining('rows ×'), findsNothing);
    expect(find.byType(Chip), findsNothing);

    await goToBot(tester);
    expect(find.text('Bundled sample model'), findsOneWidget);
    await tester.tap(find.text('Pick model JSON'));
    await tester.pumpAndSettle();
    expect(find.text('Bundled sample model'), findsOneWidget);
    expect(find.byType(Chip), findsOneWidget); // engine chip only, no file-name chip
    expect(find.byType(SnackBar), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('picker errors show a message, no crash (both pages)', (
    tester,
  ) async {
    await pumpPhone(
      tester,
      ({required extensions}) async =>
          throw const FormatException('picker exploded'),
    );

    await tester.tap(find.text('Pick CSV file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.textContaining('Could not pick CSV file'), findsOneWidget);
    expect(find.textContaining('picker exploded'), findsOneWidget);
    // Let the snackbar dismiss before triggering the next one.
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();

    await goToBot(tester);
    await tester.tap(find.text('Pick model JSON'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.textContaining('Could not pick model file'), findsOneWidget);
    expect(find.text('Bundled sample model'), findsOneWidget);
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets('picked invalid model JSON shows import failure', (tester) async {
    await pumpPhone(
      tester,
      ({required extensions}) async =>
          const PickedTextFile(name: 'bad.json', text: 'not json'),
    );
    await goToBot(tester);

    await tester.tap(find.text('Pick model JSON'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.textContaining('Import failed'), findsOneWidget);
    // Model and file-name chip unchanged: the bad file was not imported.
    expect(find.text('Bundled sample model'), findsOneWidget);
    expect(find.byType(Chip), findsOneWidget); // engine chip only, no file-name chip
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
