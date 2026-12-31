#!/usr/bin/env bash
# Build the Rust engine static library for iOS (device + simulator).
#
#   scripts/build-ios-ffi.sh            # build + stage (default)
#   scripts/build-ios-ffi.sh verify     # check staged libs + symbols
#   scripts/build-ios-ffi.sh xcframework
#       # build + stage + also create
#       # app/native/ios/MmAiTrainEngine.xcframework (device +
#       # simulator) for embedding in other Xcode projects
#
# Stages (gitignored via /app/native/ in .gitignore):
#   app/native/ios/device/libmm_ai_train_engine.a     aarch64-apple-ios
#   app/native/ios/simulator/libmm_ai_train_engine.a  lipo of
#       aarch64-apple-ios-sim + x86_64-apple-ios-sim
#
# Requires a Mac with Xcode (xcrun/lipo) and the three Rust targets:
#   rustup target add aarch64-apple-ios aarch64-apple-ios-sim \
#                     x86_64-apple-ios-sim
#
# Linking (v2.3): app/ios Runner has a "Stage Rust engine (iOS)"
# script phase that copies the staged slice for the current SDK
# into $(DERIVED_FILE_DIR)/mmte/, and OTHER_LDFLAGS -force_loads
# it, so the mmte_* symbols are in the process image where Dart
# looks them up (DynamicLibrary.process() in
# app/lib/rust_engine.dart). If nothing is staged, the phase
# generates a stub archive instead: the app still builds and uses
# its pure-Dart engine fallback, so a missing library degrades
# gracefully instead of crashing or breaking the build.
#
# NOTE: written and syntax-checked on Linux -- NOT yet run on a
# Mac or an iOS device/simulator, so treat the first real run as
# unverified. CI has an `ios` job (continue-on-error until first
# green) that runs this script, builds the simulator app, and
# checks the mmte_* symbols landed in the Runner binary.
set -euo pipefail
cd "$(dirname "$0")/.."

LIB="libmm_ai_train_engine.a"
STAGE="app/native/ios"
DEVICE_TARGET="aarch64-apple-ios"
SIM_TARGETS=("aarch64-apple-ios-sim" "x86_64-apple-ios-sim")
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-13.0}"

fail() { echo "ERROR: $*" >&2; exit 1; }

check_toolchain() {
    [ "$(uname -s)" = "Darwin" ] || fail \
        "iOS builds need macOS with Xcode (this host is $(uname -s))."
    command -v xcrun >/dev/null 2>&1 || fail \
        "xcrun not found: install Xcode and run 'xcode-select --install'."
    xcrun --find lipo >/dev/null 2>&1 || fail \
        "lipo not found via xcrun: check 'xcode-select -p' points at Xcode."
    command -v cargo >/dev/null 2>&1 || fail \
        "cargo not found: install Rust via https://rustup.rs"
    if command -v rustup >/dev/null 2>&1; then
        local installed target
        installed="$(rustup target list --installed)"
        for target in "$DEVICE_TARGET" "${SIM_TARGETS[@]}"; do
            grep -qx "$target" <<<"$installed" || fail \
                "Rust target $target not installed: rustup target add $target"
        done
    else
        echo "WARNING: rustup not found; cannot check installed targets." >&2
        echo "         If a build fails below, run:" >&2
        echo "         rustup target add $DEVICE_TARGET ${SIM_TARGETS[*]}" >&2
    fi
}

# Symbols Dart looks up first / optionally. If these are missing
# the archive is not the engine (or dead-stripped), and the app
# would silently fall back to pure Dart.
REQUIRED_SYMBOLS=(mmte_version mmte_predict_json mmte_free_string
                  mmte_evaluate_json mmte_chat_with_sampling_json)

verify_lib() {
    local lib="$1" want="$2"
    [ -f "$lib" ] || fail "MISSING: $lib (run scripts/build-ios-ffi.sh first)"
    echo "OK: $lib ($(stat -f%z "$lib") bytes)"
    local archs
    archs="$(xcrun lipo -archs "$lib")"
    echo "  archs: $archs"
    local arch
    for arch in $want; do
        grep -qw "$arch" <<<"$archs" || fail \
            "$lib lacks expected arch $arch (has: $archs)"
    done
    local symbols symbol
    symbols="$(xcrun nm -gU "$lib" 2>/dev/null || true)"
    for symbol in "${REQUIRED_SYMBOLS[@]}"; do
        grep -qw "_$symbol" <<<"$symbols" || fail \
            "$lib is missing required symbol _$symbol"
    done
    echo "  symbols: ${REQUIRED_SYMBOLS[*]} present"
}

verify() {
    check_toolchain
    verify_lib "$STAGE/device/$LIB" "arm64"
    verify_lib "$STAGE/simulator/$LIB" "arm64 x86_64"
}

build() {
    check_toolchain
    local target
    for target in "$DEVICE_TARGET" "${SIM_TARGETS[@]}"; do
        echo "== cargo build --release --lib --target $target"
        cargo build --release --lib --target "$target" || fail \
            "cargo build failed for $target (see output above)"
        [ -f "target/$target/release/$LIB" ] || fail \
            "expected target/$target/release/$LIB after building $target;" \
            "check [lib] crate-type includes \"staticlib\" in Cargo.toml"
    done

    mkdir -p "$STAGE/device" "$STAGE/simulator"
    cp "target/$DEVICE_TARGET/release/$LIB" "$STAGE/device/$LIB"
    xcrun lipo -create \
        "target/${SIM_TARGETS[0]}/release/$LIB" \
        "target/${SIM_TARGETS[1]}/release/$LIB" \
        -output "$STAGE/simulator/$LIB" || fail "lipo failed for simulator"

    verify
    echo "Staged iOS static libraries under $STAGE/ (device + simulator)."
    echo "Next: flutter build ios (the Runner script phase links the"
    echo "staged slice; see header note)."
}

xcframework() {
    build
    local out="$STAGE/MmAiTrainEngine.xcframework"
    rm -rf "$out"
    xcrun xcodebuild -create-xcframework \
        -library "$STAGE/device/$LIB" \
        -library "$STAGE/simulator/$LIB" \
        -output "$out" || fail "xcodebuild -create-xcframework failed"
    echo "Created $out (device + simulator)."
    echo "Note: the Flutter app links the staged .a directly; the"
    echo "XCFramework is for embedding in other Xcode projects."
}

case "${1:-build}" in
    build) build ;;
    verify) verify ;;
    xcframework) xcframework ;;
    *) echo "usage: $0 [build|verify|xcframework]" >&2; exit 2 ;;
esac
