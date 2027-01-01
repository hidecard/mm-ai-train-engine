#!/usr/bin/env bash
# Build the Rust engine static library for iOS (device + simulator).
#
#   bash scripts/build-ios-ffi.sh            # build + stage (default)
#   bash scripts/build-ios-ffi.sh verify     # check staged libs + symbols
#   bash scripts/build-ios-ffi.sh xcframework
#
# Invoke via `bash scripts/...` (v2.7): a bare
# `scripts/build-ios-ffi.sh` is a PATH lookup and fails, and
# `./scripts/...` depends on the executable bit. CI does the same.
#       # build + stage + also create
#       # app/native/ios/MmAiTrainEngine.xcframework (device +
#       # simulator) for embedding in other Xcode projects
#
# Stages (gitignored via /app/native/ in .gitignore):
#   app/native/ios/device/libmm_ai_train_engine.a     aarch64-apple-ios
#   app/native/ios/simulator/libmm_ai_train_engine.a
#       aarch64-apple-ios-sim (arm64 simulator only, v2.6: the
#       x86_64 simulator rust-std target cannot be installed on
#       arm64 runners/Macs, so no Intel simulator slice is built
#       and no lipo fat simulator library is staged)
#
# Requires a Mac with Xcode (xcrun/lipo for verify) and the two
# Rust targets:
#   rustup target add aarch64-apple-ios aarch64-apple-ios-sim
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
# NOTE: written and syntax-checked on Linux -- NOT yet verified
# green on a Mac or an iOS device/simulator (the v2.3 CI `ios`
# run failed; v2.4 hardens the known failure modes). CI has an
# `ios` job (continue-on-error until first green) that runs this
# script, builds the simulator app, and checks every mmte_*
# symbol landed in the Runner binary. See docs/en/23-*.md.
set -euo pipefail
cd "$(dirname "$0")/.."

LIB="libmm_ai_train_engine.a"
STAGE="app/native/ios"
DEVICE_TARGET="aarch64-apple-ios"
SIM_TARGET="aarch64-apple-ios-sim"
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-13.0}"

fail() { echo "ERROR: $*" >&2; exit 1; }

check_toolchain() {
    echo "host: $(uname -s) $(uname -m), deployment target $IPHONEOS_DEPLOYMENT_TARGET"
    cargo --version || true
    rustc --version || true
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
        for target in "$DEVICE_TARGET" "$SIM_TARGET"; do
            grep -qx "$target" <<<"$installed" || fail \
                "Rust target $target not installed: rustup target add $target"
        done
    else
        echo "WARNING: rustup not found; cannot check installed targets." >&2
        echo "         If a build fails below, run:" >&2
        echo "         rustup target add $DEVICE_TARGET $SIM_TARGET" >&2
    fi
}

# Every mmte_* export declared in src/ffi.rs must be in the
# archive; a missing one means the archive is not the engine (or
# was dead-stripped) and the app would silently fall back to pure
# Dart for that feature. Derived from the source so a new export
# is verified automatically (parity with the Xcode exported-symbol
# flags + Dart lookups is gated by scripts/check-ffi-symbols.py).
# (while-read, not mapfile: macOS ships bash 3.2.)
REQUIRED_SYMBOLS=()
while IFS= read -r symbol; do
    REQUIRED_SYMBOLS+=("$symbol")
done <<EOF
$(grep -oE 'extern "C" fn mmte_[a-z0-9_]+' src/ffi.rs | sed 's/.*fn //' | sort -u)
EOF
[ "${#REQUIRED_SYMBOLS[@]}" -gt 0 ] || {
    echo "ERROR: no mmte_* exports found in src/ffi.rs" >&2; exit 1; }

verify_lib() {
    local lib="$1" want="$2"
    [ -f "$lib" ] || fail "MISSING: $lib (run bash scripts/build-ios-ffi.sh first)"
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
    echo "  symbols: all ${#REQUIRED_SYMBOLS[@]} mmte_* exports present"
}

verify() {
    check_toolchain
    verify_lib "$STAGE/device/$LIB" "arm64"
    verify_lib "$STAGE/simulator/$LIB" "arm64"
    # Record the authoritative system link deps for the record:
    # OTHER_LDFLAGS links Security + CoreFoundation + -liconv.
    # If this list ever grows, update the pbxproj + docs ch.23.
    echo "== native-static-libs (aarch64-apple-ios-sim)"
    cargo rustc --locked --release --lib \
        --target aarch64-apple-ios-sim \
        -- --print native-static-libs 2>&1 | grep -i "native-static-libs" \
        || echo "(native-static-libs print unavailable; not fatal)"
}

build() {
    check_toolchain
    local target
    for target in "$DEVICE_TARGET" "$SIM_TARGET"; do
        echo "== cargo build --release --lib --target $target"
        cargo build --locked --release --lib --target "$target" || fail \
            "cargo build failed for $target (see output above)"
        [ -f "target/$target/release/$LIB" ] || fail \
            "expected target/$target/release/$LIB after building $target;" \
            "check [lib] crate-type includes \"staticlib\" in Cargo.toml"
    done

    mkdir -p "$STAGE/device" "$STAGE/simulator"
    cp "target/$DEVICE_TARGET/release/$LIB" "$STAGE/device/$LIB"
    cp "target/$SIM_TARGET/release/$LIB" "$STAGE/simulator/$LIB"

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
