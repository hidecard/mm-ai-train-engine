/// Model library + settings/about tests (phone size, light+dark).
///
/// Storage is a real temp directory injected through
/// `libraryStoreLoader` — no platform channel, no fake data:
/// the MLP entry is the bundled sample model JSON, the text
/// entry is real bytes written to disk by the store.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/pick_file.dart';

ModelLibraryStore tempStore() {
  final dir = Directory.systemTemp.createTempSync('mm_library_test_');
  addTearDown(() {
    if (dir.existsSync()) dir.deleteSync(recursive: true);
  });
  return ModelLibraryStore(dir);
}

Uint8List sampleModelBytes() =>
    File('assets/sample_model.json').readAsBytesSync();

Future<void> pumpPhone(
  WidgetTester tester,
  ModelLibraryStore store, {
  Brightness brightness = Brightness.light,
  TextFileSaver? saveTextFile,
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
      saveTextFile:
          saveTextFile ??
          ({required fileName, required text}) async => '/tmp/$fileName',
      libraryStoreLoader: () async => store,
      engineVersionLabel: 'Rust engine 9.9.9-test',
    ),
  );
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 100));
}

Future<void> openLibrary(WidgetTester tester) async {
  await tester.tap(find.byTooltip('Model library'));
  await tester.pumpAndSettle();
}

Future<void> openSettings(WidgetTester tester) async {
  await tester.tap(find.byTooltip('Settings'));
  await tester.pumpAndSettle();
}

void main() {
  group('ModelLibraryStore', () {
    test('add/list/rename/delete round-trip on disk', () {
      final store = tempStore();
      expect(store.list(), isEmpty);
      final mlp = store.add(
        name: 'Fruit MLP',
        kind: SavedModelKind.mlp,
        format: 'json',
        bytes: sampleModelBytes(),
        now: DateTime(2026, 12, 17, 10, 30),
      );
      final text = store.add(
        name: 'Q&A bot',
        kind: SavedModelKind.text,
        format: 'gguf',
        bytes: Uint8List.fromList(utf8.encode('GGUF-fake-bytes-for-test')),
        now: DateTime(2026, 12, 17, 11, 0),
      );
      // A fresh store over the same directory sees both (persisted).
      final reopened = ModelLibraryStore(store.root);
      final models = reopened.list();
      expect(models.map((m) => m.name), ['Q&A bot', 'Fruit MLP']);
      expect(models.last.kind, SavedModelKind.mlp);
      expect(models.last.sizeBytes, sampleModelBytes().length);
      expect(reopened.readBytes(text), isNotEmpty);

      // Identical bytes again: no duplicate entry.
      final again = store.add(
        name: 'Fruit MLP copy',
        kind: SavedModelKind.mlp,
        format: 'json',
        bytes: sampleModelBytes(),
      );
      expect(again.id, mlp.id);
      expect(store.list(), hasLength(2));

      store.rename(mlp.id, 'Renamed MLP');
      expect(store.list().map((m) => m.name), contains('Renamed MLP'));

      store.delete(text.id);
      expect(store.list().map((m) => m.name), ['Renamed MLP']);
      expect(
        File('${store.root.path}/models/${text.fileName}').existsSync(),
        isFalse,
      );
    });

    test('MLP GGUF keeps a JSON companion for Use in Bot', () {
      final store = tempStore();
      final entry = store.add(
        name: 'GGUF MLP',
        kind: SavedModelKind.mlp,
        format: 'gguf',
        bytes: Uint8List.fromList([1, 2, 3, 4]),
        companionJsonBytes: sampleModelBytes(),
      );
      expect(store.readMlpJsonBytes(entry), sampleModelBytes());
      store.delete(entry.id);
      expect(store.list(), isEmpty);
    });

    test('theme mode persists; corrupt settings fall back to system', () {
      final store = tempStore();
      expect(store.loadThemeMode(), ThemeMode.system);
      store.saveThemeMode(ThemeMode.dark);
      expect(ModelLibraryStore(store.root).loadThemeMode(), ThemeMode.dark);
      File('${store.root.path}/settings.json').writeAsStringSync('not json');
      expect(store.loadThemeMode(), ThemeMode.system);
    });

    test('desktop storage dir fallback per OS', () {
      expect(
        desktopStorageDir(
          env: const {'APPDATA': r'C:\Users\a\AppData\Roaming'},
          isWindows: true,
          isMacOS: false,
          isLinux: false,
        )?.path,
        r'C:\Users\a\AppData\Roaming\MmAiTrainEngine',
      );
      expect(
        desktopStorageDir(
          env: const {'HOME': '/home/a'},
          isWindows: false,
          isMacOS: false,
          isLinux: true,
        )?.path,
        '/home/a/.local/share/mm-ai-train-engine',
      );
      expect(
        desktopStorageDir(
          env: const {'HOME': '/Users/a'},
          isWindows: false,
          isMacOS: true,
          isLinux: false,
        )?.path,
        '/Users/a/Library/Application Support/MmAiTrainEngine',
      );
      expect(
        desktopStorageDir(
          env: const {},
          isWindows: false,
          isMacOS: false,
          isLinux: true,
        ),
        isNull,
      );
    });
  });

  testWidgets('empty library state MY+EN (phone, light)', (tester) async {
    await pumpPhone(tester, tempStore());
    await openLibrary(tester);
    expect(find.textContaining('No saved models yet'), findsOneWidget);
    expect(find.textContaining('သိမ်းထားသော model မရှိသေးပါ'), findsOneWidget);
    expect(find.textContaining('Save to library'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('library list, rename, delete, use in Bot (phone, light)', (
    tester,
  ) async {
    final store = tempStore();
    store.add(
      name: 'Fruit MLP',
      kind: SavedModelKind.mlp,
      format: 'json',
      bytes: sampleModelBytes(),
      now: DateTime(2026, 12, 17, 10, 30),
    );
    store.add(
      name: 'Q&A bot',
      kind: SavedModelKind.text,
      format: 'gguf',
      bytes: Uint8List.fromList(utf8.encode('GGUF-test-bytes')),
      now: DateTime(2026, 12, 17, 11, 0),
    );
    await pumpPhone(tester, store);
    await openLibrary(tester);
    expect(find.text('Fruit MLP'), findsOneWidget);
    expect(find.text('Q&A bot'), findsOneWidget);
    expect(find.textContaining('MLP · JSON'), findsOneWidget);
    expect(find.textContaining('Text Q&A · GGUF'), findsOneWidget);
    expect(find.textContaining('2026-12-17'), findsWidgets);

    // Rename the text model via its menu.
    await tester.tap(find.byTooltip('Model actions').first);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Rename'));
    await tester.pumpAndSettle();
    // v3.2: the library search field is also a TextField, so
    // scope to the rename dialog.
    await tester.enterText(
      find.descendant(
        of: find.byType(AlertDialog),
        matching: find.byType(TextField),
      ),
      'Renamed Q&A',
    );
    await tester.tap(find.widgetWithText(FilledButton, 'Rename'));
    await tester.pumpAndSettle();
    expect(find.text('Renamed Q&A'), findsOneWidget);
    expect(store.list().map((m) => m.name), contains('Renamed Q&A'));

    // Delete it (with confirmation).
    await tester.tap(find.byTooltip('Model actions').first);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Delete'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Delete model?'), findsOneWidget);
    await tester.tap(find.widgetWithText(FilledButton, 'Delete'));
    await tester.pumpAndSettle();
    expect(find.text('Renamed Q&A'), findsNothing);
    expect(store.list(), hasLength(1));
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();

    // Use the MLP model in Bot.
    await tester.tap(find.text('Fruit MLP'));
    await tester.pumpAndSettle();
    expect(find.text('Fruit MLP'), findsOneWidget); // Bot header
    await tester.drag(
      find
          .descendant(of: find.byType(BotPage), matching: find.byType(ListView))
          .last,
      const Offset(0, -300),
    );
    await tester.pumpAndSettle();
    expect(find.textContaining('x1 = ?'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('settings: theme choice persists + About (phone, dark)', (
    tester,
  ) async {
    final store = tempStore();
    await pumpPhone(tester, store, brightness: Brightness.dark);
    await openSettings(tester);
    expect(find.textContaining('Settings'), findsWidgets);
    expect(find.text('1.30.0 (build 34)'), findsOneWidget);
    expect(find.text('Rust engine 9.9.9-test'), findsOneWidget);
    expect(find.textContaining(store.root.path), findsOneWidget);

    await tester.tap(find.text('Light'));
    await tester.pumpAndSettle();
    expect(store.loadThemeMode(), ThemeMode.light);
    final brightness = Theme.of(
      tester.element(find.byType(SettingsPage)),
    ).brightness;
    expect(brightness, Brightness.light);

    await tester.tap(find.text('Dark'));
    await tester.pumpAndSettle();
    expect(store.loadThemeMode(), ThemeMode.dark);
    expect(
      Theme.of(tester.element(find.byType(SettingsPage))).brightness,
      Brightness.dark,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('persisted dark theme loads on startup (phone)', (tester) async {
    final store = tempStore()..saveThemeMode(ThemeMode.dark);
    // Platform is light; the saved choice must win.
    await pumpPhone(tester, store, brightness: Brightness.light);
    await tester.pumpAndSettle();
    expect(
      Theme.of(tester.element(find.byType(HomePage))).brightness,
      Brightness.dark,
    );
    await openSettings(tester);
    final segmented = tester.widget<SegmentedButton<ThemeMode>>(
      find.byType(SegmentedButton<ThemeMode>),
    );
    expect(segmented.selected, {ThemeMode.dark});
    expect(tester.takeException(), isNull);
  });

  testWidgets('Train save-to-library + file save adds to library (phone)', (
    tester,
  ) async {
    final store = tempStore();
    await pumpPhone(tester, store);
    await tester.tap(find.text('Pick CSV file'));
    await tester.pumpAndSettle();
    expect(find.textContaining('rows ×'), findsOneWidget);

    Future<void> scrollTo(Finder finder) async {
      for (var i = 0; i < 12 && finder.hitTestable().evaluate().isEmpty; i++) {
        await tester.dragFrom(const Offset(8, 400), const Offset(0, -300));
        await tester.pumpAndSettle();
      }
    }

    await scrollTo(find.byIcon(Icons.play_arrow));
    await tester.tap(find.byIcon(Icons.play_arrow));
    await tester.pumpAndSettle();
    await scrollTo(find.text('Save to library'));
    expect(find.text('Save to library'), findsOneWidget);

    await tester.tap(find.text('Save to library'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(
      find.textContaining('Saved "My model" to the library'),
      findsOneWidget,
    );
    expect(store.list(), hasLength(1));
    expect(store.list().single.kind, SavedModelKind.mlp);
    expect(store.list().single.format, 'json');
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();

    // Saving the JSON file also adds to the library (deduped:
    // same trained bytes, so still one entry) and says so.
    await scrollTo(find.text('Save model JSON file'));
    await tester.tap(find.text('Save model JSON file'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.textContaining('Saved model JSON to'), findsOneWidget);
    expect(find.textContaining('added to library'), findsOneWidget);
    expect(store.list(), hasLength(1));
    await tester.pump(const Duration(seconds: 5));
    await tester.pumpAndSettle();

    // And it is listed in the library page.
    await openLibrary(tester);
    expect(find.text('My model'), findsOneWidget);
    expect(find.textContaining('MLP · JSON'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
