#!/usr/bin/env bash
# Build the Rust engine native library for the Flutter app.
#
#   scripts/build-ffi.sh android   # .so per ABI into
#                                  # app/android/app/src/main/jniLibs/<abi>/
#                                  # (needs cargo-ndk + Android NDK:
#                                  #  cargo install cargo-ndk,
#                                  #  ANDROID_NDK_HOME set)
#   scripts/build-ffi.sh desktop   # host .so/.dylib/.dll into
#                                  # app/build/ffi/; on macOS also
#                                  # staged to app/native/macos/,
#                                  # where the Runner Embed phase
#                                  # bundles it (v3.0)
#   scripts/build-ffi.sh verify    # check jniLibs .so files exist and
#                                  # need no libc++_shared.so
#
# The library is pure Rust (std only): its NEEDED entries should be
# only libc/libdl/libm (Android) — never libc++_shared.so. The app
# falls back to its pure-Dart engine if the library is absent, so a
# missing build degrades gracefully instead of crashing.
set -euo pipefail
cd "$(dirname "$0")/.."

JNILIBS="app/android/app/src/main/jniLibs"
LIB="libmm_ai_train_engine.so"

verify_so() {
    local so="$1"
    [ -f "$so" ] || { echo "MISSING: $so" >&2; return 1; }
    echo "OK: $so ($(stat -c%s "$so" 2>/dev/null || stat -f%z "$so") bytes)"
    if command -v readelf >/dev/null 2>&1; then
        echo "  NEEDED:"
        readelf -d "$so" | grep NEEDED | sed 's/^/    /' || true
        if readelf -d "$so" | grep -q 'libc++_shared'; then
            echo "ERROR: $so needs libc++_shared.so (must be pure Rust)" >&2
            return 1
        fi
    fi
}

case "${1:-}" in
    android)
        command -v cargo-ndk >/dev/null 2>&1 || {
            echo "cargo-ndk not found: cargo install cargo-ndk" >&2; exit 1; }
        [ -n "${ANDROID_NDK_HOME:-}" ] || {
            echo "ANDROID_NDK_HOME is not set" >&2; exit 1; }
        cargo ndk \
            -t arm64-v8a -t armeabi-v7a -t x86_64 \
            -o "$JNILIBS" \
            build --release --lib
        for abi in arm64-v8a armeabi-v7a x86_64; do
            verify_so "$JNILIBS/$abi/$LIB"
        done
        ;;
    desktop)
        cargo build --release --lib
        mkdir -p app/build/ffi
        for f in target/release/libmm_ai_train_engine.so \
                 target/release/libmm_ai_train_engine.dylib \
                 target/release/mm_ai_train_engine.dll; do
            if [ -f "$f" ]; then
                cp "$f" app/build/ffi/
                echo "OK: app/build/ffi/$(basename "$f")"
            fi
        done
        # macOS: the Runner "Embed Rust Engine" phase reads
        # app/native/macos/, not app/build/ffi/ — stage there
        # too or a local macOS build silently uses the Dart
        # fallback. Single host arch only; a universal Release
        # build needs a fat dylib and the Embed phase now fails
        # loudly on arch mismatch instead of degrading (v3.0).
        if [ "$(uname -s)" = "Darwin" ] && \
           [ -f target/release/libmm_ai_train_engine.dylib ]; then
            mkdir -p app/native/macos
            cp target/release/libmm_ai_train_engine.dylib \
                app/native/macos/
            echo "OK: app/native/macos/libmm_ai_train_engine.dylib"
            if command -v lipo >/dev/null 2>&1; then
                echo "  archs: $(lipo -archs app/native/macos/libmm_ai_train_engine.dylib)"
            fi
        fi
        ;;
    verify)
        status=0
        for abi in arm64-v8a armeabi-v7a x86_64; do
            verify_so "$JNILIBS/$abi/$LIB" || status=1
        done
        exit "$status"
        ;;
    *)
        echo "usage: $0 android|desktop|verify" >&2
        exit 2
        ;;
esac
