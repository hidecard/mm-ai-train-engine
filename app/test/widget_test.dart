import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/main.dart';

void main() {
  testWidgets('both Train and Bot pages exist and navigation works',
      (tester) async {
    // Phone size.
    tester.view.physicalSize = const Size(400, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const MmApp());
    await tester.pump();
    expect(find.text('Train a model'), findsOneWidget);
    expect(find.text('Train'), findsWidgets);
    expect(find.text('Bot'), findsWidgets);
    await tester.tap(find.text('Bot').last);
    await tester.pumpAndSettle();
    expect(find.text('Bundled sample model'), findsOneWidget);
    expect(find.textContaining('x1 = ?'), findsOneWidget);
    await tester.tap(find.text('Train').last);
    await tester.pump();
    expect(find.text('Train a model'), findsOneWidget);
  });

  testWidgets('startup first frame has no exception (phone, dark)',
      (tester) async {
    tester.view.physicalSize = const Size(360, 640);
    tester.view.devicePixelRatio = 2.0;
    tester.platformDispatcher.platformBrightnessTestValue = Brightness.dark;
    addTearDown(tester.view.reset);
    addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
    await tester.pumpWidget(const MmApp());
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 100));
    expect(tester.takeException(), isNull);
    expect(find.text('Train a model'), findsOneWidget);
  });

  testWidgets('desktop width uses navigation rail', (tester) async {
    tester.view.physicalSize = const Size(1200, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(const MmApp());
    await tester.pump();
    expect(find.byType(NavigationRail), findsOneWidget);
    expect(find.text('Train a model'), findsOneWidget);
  });
}
