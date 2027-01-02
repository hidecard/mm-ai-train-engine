import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';

void main() {
  group('duplicate (v3.3)', () {
    late Directory dir;
    late ModelLibraryStore store;
    setUp(() {
      dir = Directory.systemTemp.createTempSync('mmte_dup_');
      store = ModelLibraryStore(dir);
    });
    tearDown(() => dir.deleteSync(recursive: true));

    test('copy is independent and numbered', () {
      final a = store.add(
        name: 'Fruit',
        kind: SavedModelKind.mlp,
        format: 'json',
        bytes: Uint8List.fromList(utf8.encode('{"x":1}')),
      );
      final b = store.duplicate(a.id);
      final c = store.duplicate(a.id);
      expect(b.name, 'Fruit copy');
      expect(c.name, 'Fruit copy 2');
      expect(b.id, isNot(a.id));
      expect(store.list().length, 3);
      store.delete(a.id);
      expect(store.list().length, 2);
      expect(utf8.decode(store.readBytes(b)), '{"x":1}');
    });

    test('companion JSON is copied', () {
      final a = store.add(
        name: 'G',
        kind: SavedModelKind.mlp,
        format: 'gguf',
        bytes: Uint8List.fromList([1, 2, 3]),
        companionJsonBytes: Uint8List.fromList(utf8.encode('{"y":2}')),
      );
      final b = store.duplicate(a.id);
      expect(b.companionFileName, isNotNull);
      expect(b.companionFileName, isNot(a.companionFileName));
      expect(utf8.decode(store.readMlpJsonBytes(b)!), '{"y":2}');
    });

    testWidgets('menu shows Duplicate (phone, dark)', (tester) async {
      tester.view.physicalSize = const Size(360, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      store.add(
        name: 'Fruit',
        kind: SavedModelKind.mlp,
        format: 'json',
        bytes: Uint8List.fromList(utf8.encode('{}')),
      );
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.dark(),
          home: LibraryPage(loadStore: () async => store, onUseInBot: (_, _) {}, onUseTextInBot: (_, _) {}),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Model actions'));
      await tester.pumpAndSettle();
      expect(find.text('Duplicate'), findsOneWidget);
      await tester.tap(find.text('Duplicate'));
      await tester.pumpAndSettle();
      expect(find.text('Fruit copy'), findsOneWidget);
    });
  });
}
