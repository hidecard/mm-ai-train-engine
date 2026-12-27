/// v1.9: library ensemble kind routing + app ensemble explain.
///
/// A library-saved ensemble is kind `ensemble` (detected from the
/// GGUF header even when an older app saved it as `mlp`), routes
/// from the library into Bot ensemble prediction, and the Train
/// page Explain button explains the trained ensemble bundle
/// (`mmte_explain_ensemble_json` request shape) — with injected
/// fakes, no native library.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';
import 'package:mm_ai_train_engine_app/main.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

// ---------------------------------------------------------- GGUF bytes

Uint8List _u32(int v) =>
    (ByteData(4)..setUint32(0, v, Endian.little)).buffer.asUint8List();
Uint8List _u64(int v) =>
    (ByteData(8)..setUint64(0, v, Endian.little)).buffer.asUint8List();
Uint8List _ggufString(String s) {
  final bytes = utf8.encode(s);
  return Uint8List.fromList([..._u64(bytes.length), ...bytes]);
}

/// Minimal GGUF v3 header with the given metadata entries
/// (key, value-type, encoded value) and no tensors.
Uint8List ggufWithMetadata(List<(String, int, List<int>)> entries) {
  final out = BytesBuilder()
    ..add(utf8.encode('GGUF'))
    ..add(_u32(3))
    ..add(_u64(0)) // tensor count
    ..add(_u64(entries.length));
  for (final (key, type, value) in entries) {
    out
      ..add(_ggufString(key))
      ..add(_u32(type))
      ..add(value);
  }
  return out.toBytes();
}

Uint8List ensembleGgufBytes() => ggufWithMetadata([
  ('general.architecture', 8, _ggufString('mmte-ensemble')),
  ('mmte.ensemble_count', 4, _u32(5)),
]);

Uint8List mlpGgufBytes() =>
    ggufWithMetadata([('general.architecture', 8, _ggufString('mmte-mlp'))]);

ModelLibraryStore tempStore() {
  final dir = Directory.systemTemp.createTempSync('mm_ensemble_lib_test_');
  addTearDown(() {
    if (dir.existsSync()) dir.deleteSync(recursive: true);
  });
  return ModelLibraryStore(dir);
}

const sampleCsv =
    'x1,x2,label\n'
    '-2,-2,alpha\n2,-1,beta\n0,2,alpha\n1,1,beta\n-1,0,alpha\n3,3,beta';

const ensembleInfo = RustModelInfo(
  kind: 'ensemble',
  name: 'label',
  architecture: 'mmte-ensemble',
  isText: false,
  classes: ['alpha', 'beta'],
  features: ['x1', 'x2'],
  members: 5,
  task: 'classification',
);

class FakeEnsembleEngine implements EnsembleEngine {
  Uint8List? lastModelBytes;
  List<double>? lastFeatures;
  int predictCalls = 0;

  @override
  String get label => 'Fake ensemble engine';

  @override
  bool get canPredictEnsemble => true;

  @override
  RustModelInfo? modelInfo(Uint8List modelBytes) {
    lastModelBytes = modelBytes;
    return ensembleInfo;
  }

  @override
  String? modelInfoError(Uint8List modelBytes) => null;

  @override
  RustEnsemblePredictResult predictEnsemble(
    Uint8List modelBytes,
    List<double> features,
  ) {
    predictCalls++;
    lastModelBytes = modelBytes;
    lastFeatures = features;
    return parseRustEnsemblePredictReply(
      jsonEncode({
        'ok': true,
        'kind': 'ensemble',
        'architecture': 'mmte-ensemble',
        'members': 5,
        'task': 'classification',
        'classes': ['alpha', 'beta'],
        'probabilities': [0.25, 0.75],
        'predicted': 'beta',
        'predicted_index': 1,
      }),
    );
  }
}

class FakeExplainRunner {
  final List<String> requests = [];

  Future<RustExplainResult> call(String inputJson) async {
    requests.add(inputJson);
    return parseRustExplainReply(
      jsonEncode({
        'ok': true,
        'kind': 'ensemble',
        'architecture': 'mmte-ensemble',
        'members': 5,
        'metric': 'accuracy',
        'higher_is_better': true,
        'baseline': 0.9167,
        'rows': 6,
        'repeats': 10,
        'seed': 42,
        'features': [
          {
            'index': 0,
            'name': 'x1',
            'importance': 0.3,
            'std': 0.02,
            'share': 0.75,
          },
          {
            'index': 1,
            'name': 'x2',
            'importance': 0.1,
            'std': 0.01,
            'share': 0.25,
          },
        ],
      }),
    );
  }
}

Future<void> scrollTrainTo(WidgetTester tester, Finder finder) async {
  final positions = tester
      .stateList<ScrollableState>(
        find.descendant(
          of: find.byType(TrainPage),
          matching: find.byType(Scrollable),
        ),
      )
      .where((state) => state.axisDirection == AxisDirection.down)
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
  group('ggufArchitecture header scan', () {
    test('reads general.architecture, skipping other values', () {
      expect(ggufArchitecture(ensembleGgufBytes()), 'mmte-ensemble');
      expect(isEnsembleGgufBytes(ensembleGgufBytes()), isTrue);
      expect(ggufArchitecture(mlpGgufBytes()), 'mmte-mlp');
      expect(isEnsembleGgufBytes(mlpGgufBytes()), isFalse);
      // Architecture after a u32, a string and a string array.
      final later = ggufWithMetadata([
        ('general.alignment', 4, _u32(32)),
        ('general.name', 8, _ggufString('label')),
        (
          'mmte.feature_names',
          9,
          [..._u32(8), ..._u64(2), ..._ggufString('x1'), ..._ggufString('x2')],
        ),
        ('general.architecture', 8, _ggufString('mmte-ensemble')),
      ]);
      expect(ggufArchitecture(later), 'mmte-ensemble');
    });

    test('malformed / truncated / non-GGUF is null, never a crash', () {
      expect(ggufArchitecture(Uint8List(0)), isNull);
      expect(ggufArchitecture(Uint8List.fromList(utf8.encode('nope'))), isNull);
      final full = ensembleGgufBytes();
      // Cuts inside the architecture entry itself (a cut after it
      // legitimately still reads the architecture).
      for (final cut in [4, 8, 16, 24, 40, 60, 70]) {
        expect(
          ggufArchitecture(Uint8List.sublistView(full, 0, cut)),
          isNull,
          reason: 'cut at $cut',
        );
      }
      // Absurd kv count / string length are rejected by the caps.
      final huge = BytesBuilder()
        ..add(utf8.encode('GGUF'))
        ..add(_u32(3))
        ..add(_u64(0))
        ..add(_u64(0x7fffffffffffffff));
      expect(ggufArchitecture(huge.toBytes()), isNull);
    });
  });

  group('library ensemble kind', () {
    test('kind storage round-trip + label', () {
      expect(SavedModelKind.ensemble.label, 'Ensemble');
      expect(
        SavedModelKindLabel.fromStorage('ensemble'),
        SavedModelKind.ensemble,
      );
      expect(SavedModelKindLabel.fromStorage('bogus'), SavedModelKind.mlp);
    });

    test('add detects ensemble bytes, drops companion, dedups', () {
      final store = tempStore();
      // Older caller shape: kind mlp + companion JSON.
      final entry = store.add(
        name: 'Fruit ensemble',
        kind: SavedModelKind.mlp,
        format: 'gguf',
        bytes: ensembleGgufBytes(),
        companionJsonBytes: Uint8List.fromList(utf8.encode('{}')),
      );
      expect(entry.kind, SavedModelKind.ensemble);
      expect(entry.companionFileName, isNull);
      expect(
        File(
          '${store.root.path}/models/${entry.id}.companion.json',
        ).existsSync(),
        isFalse,
      );
      expect(store.readMlpJsonBytes(entry), isNull);
      expect(
        ModelLibraryStore(store.root).list().single.kind,
        SavedModelKind.ensemble,
      );
      // Same bytes saved again as ensemble: same entry, no duplicate.
      final again = store.add(
        name: 'copy',
        kind: SavedModelKind.ensemble,
        format: 'gguf',
        bytes: ensembleGgufBytes(),
      );
      expect(again.id, entry.id);
      expect(store.list(), hasLength(1));
    });

    test('old mlp-saved ensemble entry surfaces as ensemble', () {
      final store = tempStore();
      // Simulate the pre-v1.9 index: ensemble bytes, kind mlp,
      // with a companion file on disk.
      final modelsDir = Directory('${store.root.path}/models')
        ..createSync(recursive: true);
      File('${modelsDir.path}/old1.gguf').writeAsBytesSync(ensembleGgufBytes());
      File('${modelsDir.path}/old1.companion.json').writeAsStringSync('{}');
      File('${modelsDir.path}/index.json').writeAsStringSync(
        jsonEncode([
          {
            'id': 'old1',
            'name': 'Old ensemble',
            'kind': 'mlp',
            'format': 'gguf',
            'size_bytes': ensembleGgufBytes().length,
            'saved_at': '2026-12-26T10:00:00.000',
            'file_name': 'old1.gguf',
            'companion_file_name': 'old1.companion.json',
            'content_hash': contentHashOf(ensembleGgufBytes()),
          },
        ]),
      );
      final listed = store.list().single;
      expect(listed.kind, SavedModelKind.ensemble);
      expect(store.readMlpJsonBytes(listed), isNull);
      // The corrected kind persists on the next index write.
      store.rename('old1', 'Old ensemble renamed');
      final index =
          jsonDecode(File('${modelsDir.path}/index.json').readAsStringSync())
              as List<dynamic>;
      expect((index.single as Map<String, dynamic>)['kind'], 'ensemble');
      // A real MLP GGUF entry stays mlp.
      final mlp = store.add(
        name: 'Single',
        kind: SavedModelKind.mlp,
        format: 'gguf',
        bytes: mlpGgufBytes(),
      );
      expect(mlp.kind, SavedModelKind.mlp);
    });
  });

  group('ensemble explain contract', () {
    test('request shape: model_gguf_base64, csv, label, repeats, seed', () {
      final decoded =
          jsonDecode(
                encodeEnsembleExplainRequest(
                  ggufBytes: ensembleGgufBytes(),
                  csv: sampleCsv,
                  label: 'label',
                ),
              )
              as Map<String, dynamic>;
      expect(decoded.keys, {
        'model_gguf_base64',
        'csv',
        'label',
        'repeats',
        'seed',
      });
      expect(
        base64Decode(decoded['model_gguf_base64'] as String),
        ensembleGgufBytes(),
      );
      expect(decoded['csv'], sampleCsv);
      expect(decoded['label'], 'label');
    });

    test('reply parses kind/members; malformed kind rejects', () async {
      final result = await FakeExplainRunner().call('{}');
      expect(result.ok, isTrue);
      expect(result.isEnsemble, isTrue);
      expect(result.members, 5);
      // Ensemble kind without a member count is malformed.
      expect(
        parseRustExplainReply(
          '{"ok":true,"kind":"ensemble","metric":"accuracy",'
          '"baseline":0.9,"rows":6,"features":['
          '{"name":"x1","importance":0.3,"std":0.02,"share":1.0}]}',
        ).ok,
        isFalse,
      );
      // Single-model reply still parses, kind mlp, no members.
      final single = parseRustExplainReply(
        '{"ok":true,"kind":"mlp","metric":"accuracy","baseline":0.9,'
        '"rows":6,"features":['
        '{"name":"x1","importance":0.3,"std":0.02,"share":1.0}]}',
      );
      expect(single.ok, isTrue);
      expect(single.isEnsemble, isFalse);
      expect(single.members, isNull);
    });

    test('no native library -> ensemble explain isolate unavailable', () async {
      RustEngine.resetForTest();
      final result = await explainInIsolate(
        encodeEnsembleExplainRequest(
          ggufBytes: ensembleGgufBytes(),
          csv: sampleCsv,
          label: 'label',
        ),
      );
      expect(result.ok, isFalse);
      expect(result.error, contains('ensemble explain is unavailable'));
    });
  });

  testWidgets('library ensemble -> Use in Bot routes the bundle (phone)', (
    tester,
  ) async {
    final store = tempStore();
    store.add(
      name: 'Fruit ensemble',
      kind: SavedModelKind.ensemble,
      format: 'gguf',
      bytes: ensembleGgufBytes(),
    );
    Uint8List? routedBytes;
    String? routedName;
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        home: LibraryPage(
          loadStore: () async => store,
          onUseInBot: (model, name) =>
              fail('ensemble must not route to the MLP bot'),
          onUseTextInBot: (bytes, name) =>
              fail('ensemble must not route to text chat'),
          onUseEnsembleInBot: (bytes, name) {
            routedBytes = bytes;
            routedName = name;
          },
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.textContaining('Ensemble · GGUF'), findsOneWidget);
    await tester.tap(find.text('Fruit ensemble'));
    await tester.pumpAndSettle();
    expect(routedBytes, ensembleGgufBytes());
    expect(routedName, 'Fruit ensemble.gguf');
    expect(tester.takeException(), isNull);
  });

  testWidgets('library ensemble without Bot hand-off explains (phone)', (
    tester,
  ) async {
    final store = tempStore();
    store.add(
      name: 'Fruit ensemble',
      kind: SavedModelKind.ensemble,
      format: 'gguf',
      bytes: ensembleGgufBytes(),
    );
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        home: LibraryPage(
          loadStore: () async => store,
          onUseInBot: (model, name) =>
              fail('ensemble must not route to the MLP bot'),
          onUseTextInBot: (bytes, name) =>
              fail('ensemble must not route to text chat'),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.text('Fruit ensemble'));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('cannot be opened in the Bot here'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('Home: library ensemble -> Bot ensemble predict (phone)', (
    tester,
  ) async {
    final store = tempStore();
    store.add(
      name: 'Fruit ensemble',
      kind: SavedModelKind.ensemble,
      format: 'gguf',
      bytes: ensembleGgufBytes(),
    );
    final engine = FakeEnsembleEngine();
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        home: HomePage(
          pickTextFile: ({required extensions}) async => null,
          pickBytesFile: ({required extensions}) async => null,
          ensembleEngine: engine,
          libraryStoreLoader: () async => store,
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byTooltip('Model library'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Ensemble · GGUF'), findsOneWidget);
    await tester.tap(find.text('Fruit ensemble'));
    await tester.pumpAndSettle();

    // Bot ensemble mode with the library bundle bytes.
    expect(find.textContaining('5 member models, averaged'), findsOneWidget);
    expect(engine.lastModelBytes, ensembleGgufBytes());
    await tester.enterText(find.byType(TextField).last, '2, -1');
    await tester.tap(find.text('Predict'));
    await tester.pumpAndSettle();
    expect(engine.predictCalls, 1);
    expect(
      find.textContaining('Prediction: beta (5 members averaged)'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'Train ensemble -> Save to library (ensemble kind) + Explain (phone)',
    (tester) async {
      final store = tempStore();
      final explain = FakeExplainRunner();
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(
        MaterialApp(
          home: HomePage(
            pickTextFile: ({required extensions}) async => null,
            pickBytesFile: ({required extensions}) async => null,
            ensembleRunner: (inputJson) async {
              final decoded = jsonDecode(inputJson) as Map<String, dynamic>;
              return parseRustEnsembleReply(
                jsonEncode({
                  'ok': true,
                  'kind': 'ensemble',
                  'architecture': 'mmte-ensemble',
                  'members': decoded['members'],
                  'metric': 'accuracy',
                  'val_metric': 0.95,
                  'model_gguf_base64': base64Encode(ensembleGgufBytes()),
                }),
              );
            },
            explainRunner: explain.call,
            libraryStoreLoader: () async => store,
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField).first, sampleCsv);
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Ensemble (many models)'));
      await tester.tap(find.text('Ensemble (many models)'));
      await tester.pumpAndSettle();
      await scrollTrainTo(tester, find.text('Train ensemble'));
      await tester.tap(find.text('Train ensemble'));
      await tester.pumpAndSettle();

      await scrollTrainTo(tester, find.text('Save to library'));
      await tester.tap(find.text('Save to library'));
      await tester.pumpAndSettle();
      final saved = store.list();
      expect(saved, hasLength(1));
      expect(saved.single.kind, SavedModelKind.ensemble);
      expect(saved.single.companionFileName, isNull);

      await scrollTrainTo(tester, find.text('Explain features'));
      await tester.tap(find.text('Explain features'));
      await tester.pumpAndSettle();
      expect(explain.requests, hasLength(1));
      final request =
          jsonDecode(explain.requests.single) as Map<String, dynamic>;
      expect(request.containsKey('model_json'), isFalse);
      expect(
        base64Decode(request['model_gguf_base64'] as String),
        ensembleGgufBytes(),
      );
      expect(request['label'], 'label');
      expect(request['csv'], contains('x1,x2,label'));

      await scrollTrainTo(
        tester,
        find.text('Feature importance (permutation)'),
      );
      expect(
        find.textContaining('Ensemble · 5 members averaged'),
        findsOneWidget,
      );
      expect(find.textContaining('Baseline accuracy: 0.9167'), findsOneWidget);
      expect(find.textContaining('75.0%'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );
}
