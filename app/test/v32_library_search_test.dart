/// v3.2 library search/filter/sort: pure filterSavedModels
/// unit tests + LibraryPage widget tests at phone/desktop
/// widths in light/dark. Storage is a real temp directory;
/// entries are real bytes written by the store.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';

SavedModel model(
  String id,
  String name,
  SavedModelKind kind,
  String format,
  int size,
  DateTime savedAt,
) => SavedModel(
  id: id,
  name: name,
  kind: kind,
  format: format,
  sizeBytes: size,
  savedAt: savedAt,
  fileName: '$id.$format',
);

void main() {
  final models = [
    model(
      'a',
      'Fruit MLP',
      SavedModelKind.mlp,
      'json',
      300,
      DateTime(2027, 1, 1),
    ),
    model(
      'b',
      'Weather forecast',
      SavedModelKind.forecast,
      'gguf',
      900,
      DateTime(2027, 1, 3),
    ),
    model(
      'c',
      'Q&A bot',
      SavedModelKind.text,
      'gguf',
      600,
      DateTime(2027, 1, 2),
    ),
  ];

  group('filterSavedModels', () {
    test('empty query returns all, newest first, input unmutated', () {
      final out = filterSavedModels(models);
      expect(out.map((m) => m.id), ['b', 'c', 'a']);
      expect(models.map((m) => m.id), ['a', 'b', 'c']);
    });

    test('query matches name, kind label and format, any case', () {
      expect(filterSavedModels(models, query: ' fruit ').single.id, 'a');
      expect(filterSavedModels(models, query: 'FORECAST').single.id, 'b');
      expect(filterSavedModels(models, query: 'gguf').map((m) => m.id), [
        'b',
        'c',
      ]);
      expect(filterSavedModels(models, query: 'nope'), isEmpty);
    });

    test('kind filter combines with query', () {
      expect(
        filterSavedModels(
          models,
          query: 'gguf',
          kind: SavedModelKind.text,
        ).single.id,
        'c',
      );
      expect(filterSavedModels(models, kind: SavedModelKind.image), isEmpty);
    });

    test('sort by name and by largest, ties by name', () {
      expect(
        filterSavedModels(models, sort: LibrarySort.name).map((m) => m.id),
        ['a', 'c', 'b'],
      );
      expect(
        filterSavedModels(models, sort: LibrarySort.largest).map((m) => m.id),
        ['b', 'c', 'a'],
      );
    });
  });

  Future<ModelLibraryStore> seededStore() async {
    final dir = Directory.systemTemp.createTempSync('mm_library_v32_');
    addTearDown(() {
      if (dir.existsSync()) dir.deleteSync(recursive: true);
    });
    final store = ModelLibraryStore(dir);
    store.add(
      name: 'Fruit MLP',
      kind: SavedModelKind.mlp,
      format: 'json',
      bytes: File('assets/sample_model.json').readAsBytesSync(),
      now: DateTime(2027, 1, 1),
    );
    store.add(
      name: 'Weather forecast',
      kind: SavedModelKind.forecast,
      format: 'gguf',
      bytes: Uint8List.fromList(utf8.encode('GGUF-forecast-test-bytes')),
      now: DateTime(2027, 1, 3),
    );
    store.add(
      name: 'Q&A bot',
      kind: SavedModelKind.text,
      format: 'gguf',
      bytes: Uint8List.fromList(utf8.encode('GGUF-text-test-bytes-1234')),
      now: DateTime(2027, 1, 2),
    );
    return store;
  }

  for (final size in [const Size(360, 640), const Size(1280, 800)]) {
    for (final brightness in [Brightness.light, Brightness.dark]) {
      testWidgets(
        'library search/filter/sort ${size.width}x${size.height} $brightness',
        (tester) async {
          final store = await seededStore();
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.reset);
          await tester.pumpWidget(
            MaterialApp(
              theme: ThemeData(brightness: brightness),
              home: LibraryPage(
                loadStore: () async => store,
                onUseInBot: (_, _) {},
                onUseTextInBot: (_, _) {},
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.text('3 of 3 models'), findsOneWidget);
          expect(find.text('Weather forecast'), findsOneWidget);

          // Search narrows to one, count follows.
          await tester.enterText(find.byType(TextField), 'fruit');
          await tester.pumpAndSettle();
          expect(find.text('1 of 3 models'), findsOneWidget);
          expect(find.text('Fruit MLP'), findsOneWidget);
          expect(find.text('Weather forecast'), findsNothing);

          // No match: honest empty state + clear restores all.
          await tester.enterText(find.byType(TextField), 'zzzz');
          await tester.pumpAndSettle();
          expect(find.textContaining('No models match'), findsOneWidget);
          await tester.tap(find.text('Clear search & filters'));
          await tester.pumpAndSettle();
          expect(find.text('3 of 3 models'), findsOneWidget);

          // Kind chip filters; All restores.
          // Chips scroll horizontally on a phone; bring it in view.
          await tester.ensureVisible(
            find.widgetWithText(ChoiceChip, 'Forecast'),
          );
          await tester.pumpAndSettle();
          await tester.tap(find.widgetWithText(ChoiceChip, 'Forecast'));
          await tester.pumpAndSettle();
          expect(find.text('1 of 3 models'), findsOneWidget);
          expect(find.text('Weather forecast'), findsOneWidget);
          await tester.ensureVisible(find.widgetWithText(ChoiceChip, 'All'));
          await tester.pumpAndSettle();
          await tester.tap(find.widgetWithText(ChoiceChip, 'All'));
          await tester.pumpAndSettle();
          expect(find.text('3 of 3 models'), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );
    }
  }
}
