#!/usr/bin/env python3
"""FFI symbol parity gate (stdlib only, runs anywhere).

Checks that the three places naming `mmte_*` symbols agree:

1. `src/ffi.rs` — the actual `extern "C"` exports.
2. `app/ios/Runner.xcodeproj/project.pbxproj` — every export has a
   `-Wl,-exported_symbol,_mmte_*` flag in OTHER_LDFLAGS, so the
   symbol lands in the iOS executable's dynamic symbol table where
   Dart `DynamicLibrary.process()` (dlsym) can find it.
   `-force_load` alone pulls the objects in but does not guarantee
   dlsym visibility.
3. `app/lib/rust_engine.dart` — every symbol Dart looks up exists
   in the Rust exports (Dart may look up a subset; today it skips
   `mmte_last_error`).

Exits non-zero with a clear message on any drift. CI runs this in
the `wasm` job (plain Ubuntu, no Mac needed).
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def main():
    exports = set(re.findall(r'extern "C" fn (mmte_[a-z0-9_]+)',
                             read("src/ffi.rs")))
    if not exports:
        print("FAIL: no mmte_* exports found in src/ffi.rs")
        return 1

    pbx = read("app/ios/Runner.xcodeproj/project.pbxproj")
    exported_flags = set(re.findall(r"-Wl,-exported_symbol,_(mmte_[a-z0-9_]+)",
                                    pbx))
    dart_lookups = set(re.findall(r"'(mmte_[a-z0-9_]+)'",
                                  read("app/lib/rust_engine.dart")))

    problems = []
    missing_flags = exports - exported_flags
    if missing_flags:
        problems.append(
            "iOS OTHER_LDFLAGS missing -exported_symbol for: "
            + ", ".join(sorted(missing_flags)))
    stale_flags = exported_flags - exports
    if stale_flags:
        problems.append(
            "iOS OTHER_LDFLAGS has -exported_symbol for non-exports: "
            + ", ".join(sorted(stale_flags)))
    unknown_lookups = dart_lookups - exports
    if unknown_lookups:
        problems.append(
            "Dart looks up symbols Rust does not export: "
            + ", ".join(sorted(unknown_lookups)))
    for required in ("mmte_version", "mmte_predict_json",
                     "mmte_free_string"):
        if required not in exports:
            problems.append(f"required export {required} missing")
        if required not in dart_lookups:
            problems.append(f"Dart no longer looks up {required}")

    if problems:
        for problem in problems:
            print("FAIL:", problem)
        return 1
    print(f"OK: {len(exports)} Rust exports, all exported for iOS "
          f"dlsym, {len(dart_lookups)} Dart lookups all resolve "
          f"(unused by Dart: "
          f"{', '.join(sorted(exports - dart_lookups)) or 'none'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
