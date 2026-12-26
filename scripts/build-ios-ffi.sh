#!/usr/bin/env bash
# Build the Rust engine static library for iOS (device + simulator).
#
#   scripts/build-ios-ffi.sh          # build + stage (default)
#   scripts/build-ios-ffi.sh verify   # check the staged libraries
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
# NOTE: written and syntax-checked on Linux -- NOT yet run on a Mac,
# so treat the first real run as unverified. Also, staging alone does
# not link the library into the Flutter iOS app: app/ios has no
# build phase / linker flag referencing app/native/ios yet (unlike
# macOS, which bundles its dylib from app/native/macos). Until that
# wiring lands, the app uses its pure-Dart engine fallback, so a
# missing library degrades gracefully instead of crashing.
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
    echo "Reminder: app/ios does not link these yet -- see header note."
}

case "${1:-build}" in
    build) build ;;
    verify) verify ;;
    *) echo "usage: $0 [build|verify]" >&2; exit 2 ;;
esac
