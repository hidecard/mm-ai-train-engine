/// v2.3 iOS FFI loading: iOS links the Rust engine statically, so
/// Dart must look symbols up in the process image instead of
/// dlopen-ing a `.dylib` file that never exists on iOS. Other
/// platforms keep their file candidates unchanged.
import 'package:flutter_test/flutter_test.dart';
import 'package:mm_ai_train_engine_app/rust_engine.dart';

void main() {
  group('usesProcessLibraryFor', () {
    test('iOS uses the process image', () {
      expect(RustEngine.usesProcessLibraryFor('ios'), isTrue);
    });
    test('other platforms dlopen a file', () {
      for (final platform in ['android', 'linux', 'macos', 'windows']) {
        expect(RustEngine.usesProcessLibraryFor(platform), isFalse,
            reason: platform);
      }
    });
  });

  group('libraryCandidatesFor', () {
    test('iOS has no file candidates (process image instead)', () {
      expect(RustEngine.libraryCandidatesFor('ios', '/app'), isEmpty);
      expect(RustEngine.libraryCandidatesFor('ios', null), isEmpty);
    });
    test('android candidate unchanged', () {
      expect(RustEngine.libraryCandidatesFor('android', '/app'),
          ['libmm_ai_train_engine.so']);
    });
    test('linux resolves relative to the executable first', () {
      expect(RustEngine.libraryCandidatesFor('linux', '/opt/app'), [
        '/opt/app/lib/libmm_ai_train_engine.so',
        '/opt/app/libmm_ai_train_engine.so',
        'libmm_ai_train_engine.so',
      ]);
      expect(RustEngine.libraryCandidatesFor('linux', null),
          ['libmm_ai_train_engine.so']);
    });
    test('macos resolves Frameworks first', () {
      expect(
          RustEngine.libraryCandidatesFor('macos', '/App.app/Contents/MacOS'),
          [
            '/App.app/Contents/MacOS/../Frameworks/libmm_ai_train_engine.dylib',
            '/App.app/Contents/MacOS/libmm_ai_train_engine.dylib',
            'libmm_ai_train_engine.dylib',
          ]);
    });
    test('windows resolves exe dir first', () {
      expect(RustEngine.libraryCandidatesFor('windows', r'C:\app'), [
        r'C:\app\mm_ai_train_engine.dll',
        'mm_ai_train_engine.dll',
      ]);
    });
    test('unknown platform has no candidates', () {
      expect(RustEngine.libraryCandidatesFor('other', '/app'), isEmpty);
    });
  });
}
