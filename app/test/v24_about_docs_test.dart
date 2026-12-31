/// v2.4 About page: app version 1.21.0 (build 23) and the new
/// Docs row (EN+MY guide, 23 chapters) must render without
/// overflow at phone and desktop widths, in light and dark mode.
/// The engine label stays honest: a stub/absent Rust engine is
/// reported as such, never as a version it is not.
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/library.dart';

Future<void> pumpSettings(
  WidgetTester tester, {
  required Size size,
  required Brightness brightness,
  String engineVersionLabel = 'Rust engine 2.4.0',
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData(brightness: brightness),
      home: SettingsPage(
        themeMode: ThemeMode.system,
        onThemeModeChanged: (_) {},
        engineVersionLabel: engineVersionLabel,
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  for (final size in [const Size(360, 640), const Size(1280, 800)]) {
    for (final brightness in [Brightness.light, Brightness.dark]) {
      testWidgets(
        'About v2.4 renders at ${size.width}x${size.height} $brightness',
        (tester) async {
          await pumpSettings(tester, size: size, brightness: brightness);
          expect(find.text('1.21.0 (build 23)'), findsOneWidget);
          expect(find.text('Rust engine 2.4.0'), findsOneWidget);
          // The Docs row is below the fold on a short phone screen;
          // scroll it into view like a user would.
          await tester.scrollUntilVisible(
            find.textContaining('23 chapters'),
            120,
            scrollable: find.byType(Scrollable).first,
          );
          await tester.pumpAndSettle();
          expect(find.textContaining('23 chapters'), findsOneWidget);
          expect(find.textContaining('GitHub Discussions'), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );
    }
  }

  testWidgets('absent engine label is shown verbatim (honest fallback)', (
    tester,
  ) async {
    await pumpSettings(
      tester,
      size: const Size(390, 844),
      brightness: Brightness.light,
      engineVersionLabel:
          'Rust engine not in this install — using the Dart engine.',
    );
    expect(
      find.textContaining('not in this install'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });
}
