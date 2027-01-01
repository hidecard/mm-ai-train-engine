#!/bin/sh
# Stage the Rust engine static library for linking (v2.3, hardened v2.4).
#
# Run by the Runner "Stage Rust engine (iOS)" script phase.
# scripts/build-ios-ffi.sh stages
#   app/native/ios/{device,simulator}/libmm_ai_train_engine.a
# and this script copies the slice for the current SDK to
# $(DERIVED_FILE_DIR)/mmte/, where OTHER_LDFLAGS -force_load picks
# it up, so the mmte_* symbols are in the process image for Dart
# DynamicLibrary.process() (app/lib/rust_engine.dart).
#
# Absent/empty staged library = a stub archive is generated
# instead. The stub defines every mmte_* export (the literal
# -Wl,-exported_symbol flags require each named symbol to exist,
# so a one-symbol stub cannot link), but mmte_version() returns
# "" and Dart treats an empty version as "no engine", falling
# back to the pure-Dart engine. The other stub symbols are looked
# up but never called once the version is empty. Never commit
# the .a; scripts/check-ffi-symbols.py gates that this stub list
# equals the Rust export set.
set -eu

DEPLOY_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-13.0}"
SRC_DIR="$PROJECT_DIR/../native/ios"
case "$PLATFORM_NAME" in
  iphoneos)
    SRC="$SRC_DIR/device/libmm_ai_train_engine.a"
    MIN_FLAG="-miphoneos-version-min=$DEPLOY_TARGET"
    ;;
  iphonesimulator)
    SRC="$SRC_DIR/simulator/libmm_ai_train_engine.a"
    MIN_FLAG="-mios-simulator-version-min=$DEPLOY_TARGET"
    ;;
  *)
    echo "error: Stage Rust engine: unsupported PLATFORM_NAME=$PLATFORM_NAME" >&2
    exit 1
    ;;
esac

DEST_DIR="$DERIVED_FILE_DIR/mmte"
mkdir -p "$DEST_DIR"
DEST="$DEST_DIR/libmm_ai_train_engine.a"
rm -f "$DEST"

echo "Stage Rust engine: PLATFORM_NAME=$PLATFORM_NAME ARCHS=$ARCHS DEPLOY_TARGET=$DEPLOY_TARGET SRC=$SRC DEST=$DEST"
if [ -s "$SRC" ]; then
  # v2.8: verify the staged archive actually contains every arch
  # Xcode is about to link. The simulator slice is arm64-only
  # (aarch64-apple-ios-sim, no x86_64 slice since v2.6); if an
  # x86_64 simulator slice sneaks back in (missing
  # EXCLUDED_ARCHS), fail HERE with the cause named instead of
  # dying minutes later in ld with missing mmte_* symbols.
  LIB_ARCHS="$(xcrun lipo -archs "$SRC" 2>/dev/null || echo unknown)"
  echo "Staged Rust engine archs: $LIB_ARCHS (linking ARCHS=$ARCHS)"
  for ARCH in $ARCHS; do
    case " $LIB_ARCHS " in
      *" $ARCH "*) ;;
      *)
        echo "error: Stage Rust engine: staged $SRC has archs [$LIB_ARCHS] but Xcode is linking ARCHS=[$ARCHS] for $PLATFORM_NAME; missing $ARCH. Simulator builds are arm64-only: check EXCLUDED_ARCHS[sdk=iphonesimulator*]=x86_64 in project.pbxproj + Podfile post_install." >&2
        exit 1
        ;;
    esac
  done
  cp -f "$SRC" "$DEST"
  echo "Linking Rust engine: $SRC ($(wc -c < "$DEST" | tr -d ' ') bytes, PLATFORM_NAME=$PLATFORM_NAME ARCHS=$ARCHS)"
else
  echo "warning: Rust engine not staged at $SRC; linking stub (pure-Dart fallback). Run bash scripts/build-ios-ffi.sh on a Mac to stage it."
  cat > "$DEST_DIR/stub.c" <<'EOF'
/* Stub Rust engine: every export exists so -exported_symbol
   links; mmte_version() == "" makes Dart fall back cleanly. */
const char *mmte_version(void) { return ""; }
const char *mmte_last_error(void) { return ""; }
void mmte_free_string(char *p) { (void)p; }
void mmte_free_bytes(unsigned char *p, unsigned long n) {
  (void)p; (void)n;
}
void *mmte_chat_json(void) { return 0; }
void *mmte_chat_with_sampling_json(void) { return 0; }
void *mmte_cv_json(void) { return 0; }
void *mmte_evaluate_json(void) { return 0; }
void *mmte_explain_ensemble_json(void) { return 0; }
void *mmte_explain_json(void) { return 0; }
void *mmte_export_gguf(void) { return 0; }
void *mmte_model_info_json(void) { return 0; }
void *mmte_predict_audio_json(void) { return 0; }
void *mmte_predict_ensemble_base64_json(void) { return 0; }
void *mmte_predict_ensemble_json(void) { return 0; }
void *mmte_predict_forecast_json(void) { return 0; }
void *mmte_predict_image_json(void) { return 0; }
void *mmte_predict_json(void) { return 0; }
void *mmte_train_audio_json(void) { return 0; }
void *mmte_train_ensemble_json(void) { return 0; }
void *mmte_train_forecast_json(void) { return 0; }
void *mmte_train_image_json(void) { return 0; }
void *mmte_train_text_json(void) { return 0; }
void *mmte_tune_json(void) { return 0; }
EOF
  STUB_LIBS=""
  for ARCH in $ARCHS; do
    # shellcheck disable=SC2086
    xcrun --sdk "$PLATFORM_NAME" cc -arch "$ARCH" $MIN_FLAG \
      -c "$DEST_DIR/stub.c" -o "$DEST_DIR/stub-$ARCH.o"
    xcrun libtool -static -o "$DEST_DIR/stub-$ARCH.a" \
      "$DEST_DIR/stub-$ARCH.o"
    STUB_LIBS="$STUB_LIBS $DEST_DIR/stub-$ARCH.a"
  done
  # shellcheck disable=SC2086
  xcrun lipo -create $STUB_LIBS -output "$DEST"
fi

test -s "$DEST"
