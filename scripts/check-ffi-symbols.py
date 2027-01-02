#!/usr/bin/env python3
"""FFI / iOS wiring parity gate (stdlib only, runs anywhere).

Checks that every place naming `mmte_*` symbols or the iOS link
wiring agrees, so drift fails on a plain Linux CI job instead of
only on a Mac:

1. `src/ffi.rs` — the actual `extern "C"` exports.
2. `app/ios/Runner.xcodeproj/project.pbxproj` — every export has a
   `-Wl,-exported_symbol,_mmte_*` flag in OTHER_LDFLAGS in all
   three Runner configurations (Debug/Release/Profile), so the
   symbol lands in the iOS executable's dynamic symbol table where
   Dart `DynamicLibrary.process()` (dlsym) can find it.
   `-force_load` alone pulls the objects in but does not guarantee
   dlsym visibility. The "Stage Rust engine (iOS)" script phase
   must declare its output archive (Xcode build-system ordering
   vs the link step) and handle both SDKs + the stub fallback.
3. `app/lib/rust_engine.dart` — every symbol Dart looks up exists
   in the Rust exports (Dart may look up a subset; today it skips
   `mmte_last_error`).
4. `app/ios/Podfile` — committed (v2.4), platform iOS 13.0 to
   match IPHONEOS_DEPLOYMENT_TARGET, Runner + RunnerTests targets.
5. `.github/workflows/ci.yml` — the ios job must not use
   `nm ... | grep -q` (SIGPIPE + pipefail false failure), must
   run this script, and (v2.5) must use the runner's default
   Xcode: no `xcode-select -s/--switch`, no DEVELOPER_DIR
   override, and toolchain diagnostics must be non-fatal —
   a diagnostics step once killed the job ~15s in, before any
   build ran. (v2.6) The rust-std targets must be exactly
   aarch64-apple-ios + aarch64-apple-ios-sim: an x86_64
   simulator target cannot be installed on the arm64 runner
   and killed the toolchain step before any build; the build
   script must stage the arm64 simulator slice only. (v2.7)
   Every workflow (ci.yml + release.yml) must invoke shell
   scripts as `bash scripts/<name>.sh`: a bare
   `scripts/<name>.sh` run line is a PATH lookup and fails
   command-not-found, and a dot-slash form depends on the
   executable bit surviving checkout. The gate forbids both
   forms in workflow code and requires the exact
   `bash scripts/build-ios-ffi.sh` (+ `verify`) run lines.
   (v2.8) The job ran ~4m25 then exit 1 — deep in pod
   install/xcodebuild/link. Gate now also requires:
   EXCLUDED_ARCHS[sdk=iphonesimulator*]=x86_64 + deployment
   target 13.0 in all 9 pbxproj configs and every pod target
   (Podfile post_install), an explicit verbose CocoaPods step
   before the Flutter build with Podfile.lock handling
   (--deployment when a lock exists, generate + upload it
   when not), split named steps, and a failure-summary step.
   The stage script must verify staged archs vs $ARCHS.
   (v2.9) First green was CI run #316, so the job-level
   continue-on-error mask is removed and must not come back:
   the gate forbids a job-level (4-space) continue-on-error in
   ci.yml. The two diagnostics steps keep step-level
   continue-on-error by design (context only; build/nm decide).
   Simulator-verified only — device/signing/App Store are not
   claimed anywhere.
6. `scripts/build-ios-ffi.sh` — same target rule as (5); its
   usage header and error messages use the `bash scripts/...`
   form too.
7. (v3.0) macOS twin + release Apple gaps: `app/macos/Podfile`
   committed (platform 10.15 = MACOSX_DEPLOYMENT_TARGET in all
   3 project configs, file_picker pod, deployment floor in
   post_install), Pods xcconfig includes in
   Flutter-Debug/Release.xcconfig, a `macos` CI job mirroring
   the ios job (explicit pods with Podfile.lock handling,
   staged Rust cdylib, debug build, nm check on the bundled
   dylib) that carried the ONLY job-level continue-on-error
   until its first green (CI run #348; mask removed in v3.1,
   see (8)), and `release.yml` pinning macos-26 instead of
   floating macos-latest.
   Podfile.lock handling prep for BOTH platforms: locks are
   not gitignored (explicit negation), CI generates/prints/
   uploads a missing lock and uses --deployment once one is
   committed, and any committed lock must be a real CocoaPods
   lock (PODS/DEPENDENCIES/SPEC CHECKSUMS/PODFILE CHECKSUM/
   COCOAPODS sections, file_picker present) — never a
   placeholder written without a Mac.
8. (v3.1) Desktop release bundles + macOS mask removal: the
   macos CI job's first green was CI run #348, so NO job in
   ci.yml may carry a job-level continue-on-error any more.
   `release.yml` must build the Flutter desktop app bundles
   (Linux tar.gz, Windows zip, macOS universal zip with a fat
   arm64+x86_64 Rust dylib) beside the 3 CLI archives + APK,
   stage the Rust engine into each bundle (a bundle without
   it silently degrades to the Dart fallback), gate the
   publish job on the exact 7-asset set, and write SHA256SUMS
   covering every asset. v3.0 shipped CLI+APK only; this gate
   is why that cannot recur silently.
9. (v3.1.1) Release listing SIGPIPE: `release.yml` must not
   pipe an archive listing into `head` (`tar -tzf ... | head`,
   `python -m zipfile -l ... | head`). The desktop bundle
   steps run under `set -euo pipefail`; once a bundle listing
   outgrows the pipe buffer, `head` exits after its lines and
   the producer dies with SIGPIPE (tar, exit 141) or
   BrokenPipeError (zipfile, exit 1), failing a release job
   whose archive is actually fine. Listings redirect to a
   temp file first, then `head` reads the file; this gate
   forbids the pipe form and requires both redirect forms.
10. (v3.1.2) Windows desktop runner pin: the `desktop-windows`
   job in `release.yml` must run on `windows-2022`, not float
   on `windows-latest`. The floating image's Visual Studio no
   longer matches the pinned Flutter 3.35.7 Windows/CMake
   build (VS16 failure on the v3.1.1 release run), so the
   bundle job failed before packaging. The check is scoped
   to the desktop-windows job block: the Rust CLI matrix
   entry (and ci.yml) may stay on windows-latest, since no
   Visual Studio/CMake is involved there.

11. (v3.2) Podfile.lock freshness: a committed lock must not
   merely look like a lock — its PODFILE CHECKSUM must equal
   the SHA-1 of the committed Podfile beside it (that is how
   CocoaPods computes it), every SPEC CHECKSUMS value must be
   a 40-hex SHA-1, and COCOAPODS must name a version. A stale
   lock (Podfile edited after the lock was generated) or a
   hand-written one fails here on Linux, before a Mac CI run
   dies in `pod install --deployment`. Locks are still only
   generated on a Mac / in CI and committed from the CI
   artifact (docs ch. 33) — never written by hand.

`--list` prints the sorted export names, one per line (the CI ios
job uses it to nm-check every symbol in the Runner binary).

Exits non-zero with a clear message on any drift. CI runs this in
the `wasm` job (plain Ubuntu, no Mac needed) and the `ios` job.
"""

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def main(argv):
    exports = set(re.findall(r'extern "C" fn (mmte_[a-z0-9_]+)',
                             read("src/ffi.rs")))
    if not exports:
        print("FAIL: no mmte_* exports found in src/ffi.rs")
        return 1
    if "--list" in argv:
        for name in sorted(exports):
            print(name)
        return 0
    if "--nm-file" in argv:
        # CI ios job: nm dump of Runner (+ Runner.debug.dylib if
        # present); every export must be a defined external symbol.
        dump = pathlib.Path(argv[argv.index("--nm-file") + 1]).read_text(
            encoding="utf-8", errors="replace")
        defined = set(re.findall(r"\b[Tt] _(mmte_[a-z0-9_]+)\b", dump))
        missing = exports - defined
        if missing:
            print("FAIL: nm dump missing defined symbols: "
                  + ", ".join(sorted(missing)))
            return 1
        print(f"OK: all {len(exports)} mmte_* symbols defined in nm dump")
        return 0

    pbx = read("app/ios/Runner.xcodeproj/project.pbxproj")
    exported_flags = re.findall(r"-Wl,-exported_symbol,_(mmte_[a-z0-9_]+)",
                                pbx)
    dart_lookups = set(re.findall(r"'(mmte_[a-z0-9_]+)'",
                                  read("app/lib/rust_engine.dart")))

    problems = []
    missing_flags = exports - set(exported_flags)
    if missing_flags:
        problems.append(
            "iOS OTHER_LDFLAGS missing -exported_symbol for: "
            + ", ".join(sorted(missing_flags)))
    stale_flags = set(exported_flags) - exports
    if stale_flags:
        problems.append(
            "iOS OTHER_LDFLAGS has -exported_symbol for non-exports: "
            + ", ".join(sorted(stale_flags)))
    # Debug + Release + Profile each carry the full flag list; a
    # config edited alone is exactly how one build type breaks.
    for name in sorted(exports):
        count = exported_flags.count(name)
        if count != 3:
            problems.append(
                f"-exported_symbol,_{name} appears {count}x in "
                "project.pbxproj, expected 3 (Debug/Release/Profile)")
    if pbx.count('"-force_load",') != 3:
        problems.append(
            f"-force_load flag count is wrong in "
            "project.pbxproj, expected 3 (Debug/Release/Profile)")
    # v2.8: arm64-simulator-only must hold in EVERY config
    # (project + Runner + RunnerTests, Debug/Release/Profile);
    # one config missing it reintroduces the x86_64 slice that
    # cannot link the arm64-only Rust archive.
    excl = pbx.count('"EXCLUDED_ARCHS[sdk=iphonesimulator*]" = x86_64;')
    if excl != 9:
        problems.append(
            f"EXCLUDED_ARCHS simulator x86_64 appears {excl}x in "
            "project.pbxproj, expected 9 (project/Runner/"
            "RunnerTests x Debug/Release/Profile) (v2.8)")
    deploy = pbx.count("IPHONEOS_DEPLOYMENT_TARGET = 13.0;")
    if deploy != 9:
        problems.append(
            f"IPHONEOS_DEPLOYMENT_TARGET = 13.0 appears {deploy}x "
            "in project.pbxproj, expected 9 (all configs, v2.8)")
    if '"$(DERIVED_FILE_DIR)/mmte/libmm_ai_train_engine.a"' not in pbx:
        problems.append("Stage script phase outputPaths missing the "
                        "staged archive path")
    for needle, why in (
            ("stage-rust-engine.sh",
             "script phase must call the committed stage script"),
            ("ENABLE_DEBUG_DYLIB = NO",
             "Runner Debug must not split symbols into a debug dylib"),
            ("IPHONEOS_DEPLOYMENT_TARGET = 13.0",
             "deployment target must stay 13.0 (Podfile + Flutter)")):
        if needle not in pbx:
            problems.append(f"project.pbxproj missing {needle!r}: {why}")
    for value in re.findall(r"SUPPORTED_PLATFORMS = ([^;]+);", pbx):
        if "iphoneos" not in value or "iphonesimulator" not in value:
            problems.append(
                f"SUPPORTED_PLATFORMS = {value} blocks simulator builds")
    stage_path = ROOT / "app/ios/stage-rust-engine.sh"
    if not stage_path.is_file():
        problems.append("app/ios/stage-rust-engine.sh missing")
    else:
        stage = stage_path.read_text(encoding="utf-8")
        for needle, why in (
                ("PLATFORM_NAME", "must branch on SDK"),
                ("iphonesimulator", "must handle simulator SDK"),
                ('mmte_version(void) { return ""; }',
                 "stub version must be empty so Dart falls back"),
                ("lipo -archs",
                 "must verify staged archs vs $ARCHS (v2.8)"),
                ("EXCLUDED_ARCHS[sdk=iphonesimulator*]=x86_64",
                 "arch-mismatch error must name the fix (v2.8)")):
            if needle not in stage:
                problems.append(f"stage-rust-engine.sh missing "
                                f"{needle!r}: {why}")
        stub_defs = set(re.findall(
            r"^(?:const char \*|void \*|void )(mmte_[a-z0-9_]+)\(void\)",
            stage, re.M))
        stub_defs |= set(re.findall(
            r"^void (mmte_free_[a-z]+)\(", stage, re.M))
        if stub_defs != exports:
            problems.append(
                "stub symbol set != Rust exports (missing: "
                + ", ".join(sorted(exports - stub_defs))
                + "; extra: "
                + ", ".join(sorted(stub_defs - exports)) + ")")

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

    podfile_path = ROOT / "app/ios/Podfile"
    if not podfile_path.is_file():
        problems.append("app/ios/Podfile missing (committed in v2.4; "
                        "do not rely on the Flutter tool generating it)")
    else:
        podfile = podfile_path.read_text(encoding="utf-8")
        for needle in ("platform :ios, '13.0'",
                       "Pod::PICKER_MEDIA = false",
                       "Pod::PICKER_AUDIO = false",
                       "flutter_install_all_ios_pods",
                       "flutter_additional_ios_build_settings",
                       "target 'Runner' do",
                       "target 'RunnerTests' do",
                       "config.build_settings['EXCLUDED_ARCHS[sdk=iphonesimulator*]'] = 'i386 x86_64'"):
            if needle not in podfile:
                problems.append(f"app/ios/Podfile missing {needle!r}")

    ci = read(".github/workflows/ci.yml")
    ci_code = "\n".join(line for line in ci.splitlines()
                          if not line.lstrip().startswith("#"))
    if re.search(r"nm[^\n]*\|\s*grep\s+-q", ci_code):
        problems.append("ci.yml uses `nm | grep -q` (SIGPIPE under "
                        "pipefail can false-fail); capture to a file")
    if "check-ffi-symbols.py" not in ci or "--nm-file" not in ci:
        problems.append("ci.yml ios job must nm-check every export "
                        "via check-ffi-symbols.py --nm-file")
    if "Runner.debug.dylib" not in ci:
        problems.append("ci.yml ios job must scan Runner.debug.dylib "
                        "too (Xcode debug-dylib layout)")
    if "runs-on: macos-latest" in ci:
        problems.append("ci.yml ios job must pin the macOS runner, "
                        "not float on macos-latest")
    if re.search(r"xcode-select\s+(-s|--switch)\b", ci_code):
        problems.append("ci.yml must not select an Xcode "
                        "(xcode-select -s); use the runner default "
                        "(v2.5: select step died ~15s in)")
    if re.search(r"^\s*DEVELOPER_DIR\s*[:=]", ci_code, re.M):
        problems.append("ci.yml must not override DEVELOPER_DIR; "
                        "use the runner default Xcode (v2.5)")
    if "targets: aarch64-apple-ios,aarch64-apple-ios-sim" not in ci_code:
        problems.append("ci.yml ios job rust-std targets must be "
                        "exactly aarch64-apple-ios + "
                        "aarch64-apple-ios-sim (v2.6 arm64 "
                        "simulator only)")
    # v2.7: script invocation form in EVERY workflow. Scan code
    # lines only (comments may discuss the forbidden forms).
    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        wf_code = "\n".join(
            line for line in wf.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#"))
        if "./scripts" in wf_code:
            problems.append(
                f"{wf.name} invokes a script via dot-slash "
                "(./scripts/...); use `bash scripts/<name>.sh` "
                "so it does not depend on the executable bit (v2.7)")
        for m in re.finditer(
                r"(?m)^\s*(?:-\s*)?run:\s*(scripts/[\w.-]+\.sh)\b"
                r"|^\s+(scripts/[\w.-]+\.sh)(?:\s|$)",
                wf_code):
            problems.append(
                f"{wf.name} invokes {m.group(1) or m.group(2)} "
                "bare (PATH lookup, command-not-found); use "
                "`bash scripts/<name>.sh` (v2.7)")
    for needle in ("run: bash scripts/build-ios-ffi.sh\n",
                   "run: bash scripts/build-ios-ffi.sh verify\n"):
        if needle not in ci_code:
            problems.append(
                "ci.yml ios job must contain exactly "
                f"{needle.strip()!r} (v2.7 invocation fix)")
    ios_script = read("scripts/build-ios-ffi.sh")
    ios_code = "\n".join(line for line in ios_script.splitlines()
                          if not line.lstrip().startswith("#"))
    for text, where in ((ci_code, "ci.yml"), (ios_code,
                        "build-ios-ffi.sh")):
        if "x86_64-apple-ios" in text:
            problems.append(f"{where} names an x86_64 iOS target; "
                            "v2.6 is arm64 simulator only "
                            "(aarch64-apple-ios-sim)")
    if 'SIM_TARGET="aarch64-apple-ios-sim"' not in ios_code:
        problems.append("build-ios-ffi.sh must set "
                        'SIM_TARGET="aarch64-apple-ios-sim" (v2.6)')
    if "bash scripts/build-ios-ffi.sh" not in ios_script:
        problems.append("build-ios-ffi.sh usage header must show "
                        "the `bash scripts/build-ios-ffi.sh` form (v2.7)")
    if "SIM_TARGETS" in ios_code or "arm64 x86_64" in ios_code:
        problems.append("build-ios-ffi.sh must not build/verify an "
                        "x86_64 simulator slice (v2.6 arm64 only)")
    if "Toolchain diagnostics (non-fatal, default Xcode)" not in ci \
            or "xcodebuild -version ||" not in ci_code \
            or "xcode-select -p ||" not in ci_code:
        problems.append("ci.yml toolchain diagnostics must stay "
                        "non-fatal (continue-on-error + || guards); "
                        "diagnostics never gate the build (v2.5)")
    # v2.8: split named steps, explicit pods before build.
    for needle, why in (
            ("CocoaPods install (explicit, verbose, Podfile.lock handled)",
             "pod install must be its own named step, not implicit "
             "inside flutter build"),
            ("pod install --deployment --verbose",
             "committed Podfile.lock must pin resolution"),
            ("pod install --verbose",
             "missing Podfile.lock must be generated, verbose"),
            ("app/ios/Podfile.lock",
             "generated Podfile.lock must be uploaded as artifact "
             "so it can be committed"),
            ("Flutter pub get (generates Generated.xcconfig for pods)",
             "pub get must precede pods (Podfile needs "
             "Generated.xcconfig)"),
            ("Show resolved iOS build settings (non-fatal)",
             "resolved ARCHS/EXCLUDED_ARCHS must be visible"),
            ("Print iOS failure summary (error lines + log tails)",
             "next red run must name its stage + cause"),
            ("Build iOS simulator app (no codesign, verbose)",
             "build step must stay named + verbose"),
            ("Check all mmte_* symbols linked into Runner (nm)",
             "nm step must stay named"),
            ("Cache CocoaPods (Pods + spec repo, keyed on Podfile/lock)",
             "pod cache keyed on Podfile/lock avoids a fresh "
             "spec-repo clone every run")):
        if needle not in ci:
            problems.append(f"ci.yml missing {needle!r}: {why} (v2.8)")
    # v2.9: first green CI run #316 removed the ios job-level
    # mask. v3.0: the macos job carried the ONLY job-level mask
    # until its first green; that first green was CI run #348,
    # so v3.1 removes it too — NO job may carry one now.
    # Job-level keys sit at 4-space indent.
    job_sections = {}
    current_job = None
    for line in ci_code.splitlines():
        m = re.match(r"^  ([a-z][a-z0-9_-]*):$", line)
        if m:
            current_job = m.group(1)
            job_sections[current_job] = []
        if current_job:
            job_sections[current_job].append(line)
    masked_jobs = [name for name, lines in job_sections.items()
                   if any(re.match(r"^    continue-on-error:", ln)
                          for ln in lines)]
    if masked_jobs != []:
        problems.append(
            "ci.yml must have NO job-level continue-on-error, "
            f"got {masked_jobs} (ios mask removed in v2.9 after "
            "CI run #316; macos mask removed in v3.1 after its "
            "first green, CI run #348) (v3.1)")
    if "CI run #348" not in ci:
        problems.append("ci.yml must record the macOS first "
                        "green (CI run #348) that justified "
                        "removing its continue-on-error (v3.1)")
    if ci_code.count("        continue-on-error: true") != 2:
        problems.append("ci.yml step-level continue-on-error must "
                        "be exactly the 2 diagnostics steps "
                        "(toolchain + build settings) (v2.9)")
    if "CI run #316" not in ci:
        problems.append("ci.yml must record the first green "
                        "(CI run #316) that justified removing "
                        "continue-on-error (v2.9)")
    if "pod install --repo-update" in ci_code:
        problems.append("ci.yml must not pod install --repo-update "
                        "(slow spec-repo clone; v2.8)")
    order = [ci.find(x) for x in (
        "Flutter pub get (generates",
        "CocoaPods install (explicit",
        "Build iOS simulator app (no codesign",
        "Check all mmte_* symbols")]
    if order != sorted(order) or -1 in order:
        problems.append("ci.yml ios steps out of order: pub get -> "
                        "pods -> build -> nm required (v2.8)")
    for name, kind in (("Debug", "debug"), ("Release", "release")):
        xc = read(f"app/ios/Flutter/{name}.xcconfig")
        if f"Pods-Runner.{kind}.xcconfig" not in xc:
            problems.append(f"{name}.xcconfig missing Pods include")
        if 'Generated.xcconfig' not in xc:
            problems.append(f"{name}.xcconfig missing Generated include")
    if "enable-swift-package-manager: false" not in read("app/pubspec.yaml"):
        problems.append("pubspec.yaml must pin CocoaPods "
                        "(enable-swift-package-manager: false)")

    # v3.0: macOS Podfile + xcconfig + deployment target.
    mac_podfile_path = ROOT / "app/macos/Podfile"
    if not mac_podfile_path.is_file():
        problems.append("app/macos/Podfile missing (committed in "
                        "v3.0; do not rely on the Flutter tool "
                        "generating it on first macOS build)")
    else:
        mac_podfile = mac_podfile_path.read_text(encoding="utf-8")
        for needle in ("platform :osx, '10.15'",
                       "flutter_macos_podfile_setup",
                       "flutter_install_all_macos_pods",
                       "flutter_additional_macos_build_settings",
                       "target 'Runner' do",
                       "target 'RunnerTests' do",
                       "config.build_settings['MACOSX_DEPLOYMENT_TARGET'] = '10.15'"):
            if needle not in mac_podfile:
                problems.append(f"app/macos/Podfile missing {needle!r}")
    mac_pbx = read("app/macos/Runner.xcodeproj/project.pbxproj")
    mac_deploy = mac_pbx.count("MACOSX_DEPLOYMENT_TARGET = 10.15;")
    if mac_deploy != 3:
        problems.append(
            f"MACOSX_DEPLOYMENT_TARGET = 10.15 appears "
            f"{mac_deploy}x in macos project.pbxproj, expected 3 "
            "(project Debug/Release/Profile, matching the "
            "Podfile platform) (v3.0)")
    if "native/macos/libmm_ai_train_engine.dylib" not in mac_pbx:
        problems.append("macos project.pbxproj missing the Rust "
                        "cdylib bundle script phase "
                        "(app/native/macos staging) (v3.0)")
    for name, kind in (("Debug", "debug"), ("Release", "release")):
        xc = read(f"app/macos/Flutter/Flutter-{name}.xcconfig")
        if f"Pods-Runner.{kind}.xcconfig" not in xc:
            problems.append(
                f"macos Flutter-{name}.xcconfig missing Pods "
                "include (the Flutter tool injects it when a "
                "Podfile exists; commit it so builds do not "
                "mutate the tree) (v3.0)")
        if "ephemeral/Flutter-Generated.xcconfig" not in xc:
            problems.append(
                f"macos Flutter-{name}.xcconfig missing "
                "Flutter-Generated include (v3.0)")
    # v3.0: macos CI job mirrors ios (pods/lock/build/nm).
    for needle, why in (
            ("macOS app + Rust FFI (debug)",
             "macos CI job must exist (v3.0)"),
            ("CocoaPods install macOS (explicit, verbose, Podfile.lock handled)",
             "macOS pod install must be its own named step"),
            ("app/macos/Podfile.lock",
             "generated macOS Podfile.lock must be uploaded so "
             "it can be committed"),
            ("Cache CocoaPods (macOS Pods + spec repo, keyed on Podfile/lock)",
             "macOS pod cache keyed on Podfile/lock"),
            ("Build macOS app (debug, verbose)",
             "macOS build step must stay named + verbose; "
             "debug only until universal/fat dylib is proven"),
            ("Check Rust dylib bundled + all mmte_* symbols (nm)",
             "bundled-dylib nm step must stay named"),
            ("Print macOS failure summary (error lines + log tails)",
             "next red macOS run must name its stage + cause"),
            ("flutter build macos --debug",
             "macOS CI builds debug (ONLY_ACTIVE_ARCH arm64); "
             "release/universal is unproven with a single-arch "
             "staged dylib")):
        if needle not in ci:
            problems.append(f"ci.yml missing {needle!r}: {why} (v3.0)")
    if "flutter build macos --release" in ci_code:
        problems.append("ci.yml must not build macOS --release yet "
                        "(universal app vs single-arch staged Rust "
                        "dylib; prove debug first, docs ch. 29) (v3.0)")
    mac_order = [ci.find(x) for x in (
        "Flutter pub get (generates Flutter-Generated",
        "CocoaPods install macOS (explicit",
        "Build macOS app (debug",
        "Check Rust dylib bundled")]
    if mac_order != sorted(mac_order) or -1 in mac_order:
        problems.append("ci.yml macos steps out of order: pub get "
                        "-> pods -> build -> nm required (v3.0)")
    # v3.0: release Apple gap — pinned runner, CLI-only honesty.
    release = read(".github/workflows/release.yml")
    release_code = "\n".join(
        line for line in release.splitlines()
        if not line.lstrip().startswith("#"))
    if "macos-latest" in release_code:
        problems.append("release.yml must pin the macOS runner "
                        "(macos-26), not float on macos-latest (v3.0)")
    if "os: macos-26" not in release_code:
        problems.append("release.yml macOS CLI entry must run on "
                        "macos-26 (v3.0)")
    if "mm-ai-train-macos-arm64.tar.gz" not in release:
        problems.append("release.yml must keep the macOS arm64 "
                        "CLI archive name (README/docs promise it)")
    if "lipo -archs" not in mac_pbx or "missing $arch" not in mac_pbx:
        problems.append("macos Embed Rust Engine phase must verify "
                        "staged dylib archs cover $ARCHS via lipo "
                        "and fail loudly on mismatch (universal "
                        "app + single-arch dylib must not silently "
                        "degrade) (v3.0)")
    build_ffi = read("scripts/build-ffi.sh")
    if "app/native/macos" not in build_ffi:
        problems.append("scripts/build-ffi.sh desktop must stage "
                        "the macOS dylib to app/native/macos/ "
                        "(where the Embed phase reads it), not "
                        "only app/build/ffi/ (v3.0)")
    if "macos-latest" in ci_code:
        problems.append("ci.yml must not float on macos-latest "
                        "anywhere (rust matrix pinned macos-26 "
                        "in v3.0)")
    if "timeout-minutes: 60" not in release or \
            "macOS CLI binary is not arm64" not in release:
        problems.append("release.yml must time out its builds "
                        "and assert the macOS CLI binary is "
                        "arm64 as its archive name promises (v3.0)")
    # v3.1: desktop app bundles in every release. v3.0 (and
    # v2.9, audited — bundles were never there, not dropped)
    # shipped only CLI archives + APK. Each desktop job must
    # stage the Rust engine, build --release, verify the
    # bundled library, and upload with if-no-files-found:
    # error; publish needs all of them and gates on the exact
    # asset set before SHA256SUMS covers every asset.
    for needle, why in (
            ("desktop-linux:", "Linux desktop release job"),
            ("desktop-windows:", "Windows desktop release job"),
            ("desktop-macos:", "macOS desktop release job"),
            ("mm-ai-train-app-linux-x64.tar.gz",
             "Linux app bundle asset name (README/docs promise it)"),
            ("mm-ai-train-app-windows-x64.zip",
             "Windows app bundle asset name"),
            ("mm-ai-train-app-macos-universal.zip",
             "macOS universal app bundle asset name"),
            ("flutter build linux --release",
             "Linux bundle must be a release build"),
            ("flutter build windows --release",
             "Windows bundle must be a release build"),
            ("flutter build macos --release",
             "macOS bundle must be a release (universal) build"),
            ("app/native/linux", "Linux Rust engine staging"),
            ("app/native/windows", "Windows Rust engine staging"),
            ("app/native/macos", "macOS Rust engine staging"),
            ("libgtk-3-dev",
             "Linux bundle needs GTK3 dev packages on the runner"),
            ("aarch64-apple-darwin,x86_64-apple-darwin",
             "macOS fat dylib needs both darwin rust targets"),
            ("lipo -create",
             "macOS staged dylib must be fat (arm64 + x86_64) "
             "or the Embed phase fails the universal build"),
            ("ditto -c -k --keepParent",
             "macOS .app must be zipped with ditto (bundle-safe)"),
            ("needs: [build, android, desktop-linux, "
             "desktop-windows, desktop-macos]",
             "publish must need every build job, desktop included"),
            ("Gate — exact release asset set",
             "publish must gate on the exact asset set"),
            ("release asset set mismatch",
             "asset gate must fail loudly on missing/extra"),
            ("SHA256SUMS covers every asset",
             "checksums step must name its coverage"),
            ("fail_on_unmatched_files: true",
             "release upload must fail on unmatched files")):
        if needle not in release:
            problems.append(
                f"release.yml missing {needle!r}: {why} (v3.1)")
    expected_assets = (
        "mm-ai-train-android.apk",
        "mm-ai-train-app-linux-x64.tar.gz",
        "mm-ai-train-app-macos-universal.zip",
        "mm-ai-train-app-windows-x64.zip",
        "mm-ai-train-linux-x64.tar.gz",
        "mm-ai-train-macos-arm64.tar.gz",
        "mm-ai-train-windows-x64.zip")
    for asset in expected_assets:
        # Once in its build job, once in the asset gate, once
        # in the SHA256SUMS command: dropping any one place
        # reopens the v3.0 silent-missing-asset hole.
        if release.count(asset) < 3:
            problems.append(
                f"release.yml names {asset} "
                f"{release.count(asset)}x, expected >=3 (build "
                "job + asset gate + SHA256SUMS) (v3.1)")
    # 5 upload steps: CLI matrix (3 artifacts), APK, and the
    # 3 desktop bundles.
    if release.count("if-no-files-found: error") < 5:
        problems.append(
            "release.yml every upload-artifact must set "
            "if-no-files-found: error (5 upload steps: CLI "
            "matrix + APK + 3 desktop) (v3.1)")
    if "continue-on-error" in release_code:
        problems.append(
            "release.yml must not mask any job/step with "
            "continue-on-error; a failed bundle must fail the "
            "release (v3.1)")
    # v3.1.1: no archive listing piped into head (SIGPIPE /
    # BrokenPipe under pipefail once the listing outgrows the
    # pipe buffer). Redirect to a temp file, then head it.
    if re.search(r"(?:tar\s+-[a-zA-Z]*t|zipfile\s+-l)[^\n]*"
                 r"\|\s*head\b", release_code):
        problems.append(
            "release.yml pipes an archive listing into head "
            "(tar -tzf / zipfile -l | head): SIGPIPE/"
            "BrokenPipe under pipefail can false-fail the "
            "release job; redirect to a temp file, then head "
            "the file (v3.1.1)")
    for needle, why in (
            ("tar -tzf mm-ai-train-app-linux-x64.tar.gz "
             "> /tmp/linux-bundle-listing.txt",
             "Linux bundle listing must redirect to a temp file"),
            ("head -20 /tmp/linux-bundle-listing.txt",
             "Linux bundle listing preview reads the temp file"),
            ("python -m zipfile -l "
             "mm-ai-train-app-windows-x64.zip "
             "> /tmp/windows-bundle-listing.txt",
             "Windows bundle listing must redirect to a temp file"),
            ("head -20 /tmp/windows-bundle-listing.txt",
             "Windows bundle listing preview reads the temp file")):
        if needle not in release_code:
            problems.append(
                f"release.yml missing {needle!r}: {why} (v3.1.1)")
    # v3.1.2: desktop-windows pinned to windows-2022. Scope
    # the check to that job's block (up to desktop-macos) so
    # the Rust CLI matrix entry may keep windows-latest.
    win_start = release_code.find("\n  desktop-windows:")
    win_end = release_code.find("\n  desktop-macos:", win_start)
    win_job = (release_code[win_start:win_end]
               if 0 <= win_start < win_end else "")
    if "runs-on: windows-2022" not in win_job:
        problems.append(
            "release.yml desktop-windows must pin "
            "runs-on: windows-2022 (known-good Visual Studio "
            "for the pinned Flutter Windows build) (v3.1.2)")
    if "windows-latest" in win_job:
        problems.append(
            "release.yml desktop-windows must not float on "
            "windows-latest: its Visual Studio broke the "
            "pinned Flutter Windows/CMake build (VS16 "
            "failure); pin windows-2022 (v3.1.2)")
    gate_order = [release.find(x) for x in (
        "Gate — exact release asset set",
        "Checksums (SHA256SUMS covers every asset)",
        "softprops/action-gh-release")]
    if gate_order != sorted(gate_order) or -1 in gate_order:
        problems.append(
            "release.yml publish order must be asset gate -> "
            "SHA256SUMS -> upload (v3.1)")
    # v3.0: Podfile.lock handling prep, both platforms. A lock
    # may be absent (needs a Mac/CI to generate) but must never
    # be gitignored or faked.
    for platform in ("ios", "macos"):
        gitignore = read(f"app/{platform}/.gitignore")
        if "!Podfile.lock" not in gitignore:
            problems.append(
                f"app/{platform}/.gitignore must explicitly "
                "un-ignore Podfile.lock (!Podfile.lock) so the "
                "CI-generated lock can be committed (v3.0)")
        lock_path = ROOT / f"app/{platform}/Podfile.lock"
        if lock_path.is_file():
            lock = lock_path.read_text(encoding="utf-8")
            for section in ("PODS:", "DEPENDENCIES:",
                            "SPEC CHECKSUMS:", "PODFILE CHECKSUM:",
                            "COCOAPODS:"):
                if section not in lock:
                    problems.append(
                        f"app/{platform}/Podfile.lock missing "
                        f"{section} — not a real CocoaPods lock; "
                        "never hand-write/placeholder a lock, "
                        "commit the CI-generated one (v3.0)")
            if "file_picker" not in lock:
                problems.append(
                    f"app/{platform}/Podfile.lock does not "
                    "resolve file_picker, the only native plugin "
                    "(v3.0)")
            checksum = re.search(
                r"PODFILE CHECKSUM: ([0-9a-f]{40})", lock)
            if not checksum:
                problems.append(
                    f"app/{platform}/Podfile.lock PODFILE "
                    "CHECKSUM is not a 40-hex SHA-1 (v3.0)")
            else:
                # v3.2: CocoaPods sets PODFILE CHECKSUM to the
                # SHA-1 of the Podfile contents. A mismatch
                # means the lock is stale (Podfile changed
                # after generation) or hand-written; either
                # way --deployment would fail on the Mac.
                podfile_sha1 = hashlib.sha1(
                    (ROOT / f"app/{platform}/Podfile")
                    .read_bytes()).hexdigest()
                if checksum.group(1) != podfile_sha1:
                    problems.append(
                        f"app/{platform}/Podfile.lock PODFILE "
                        "CHECKSUM does not match the SHA-1 of "
                        f"app/{platform}/Podfile — stale or "
                        "hand-written lock; regenerate on a "
                        "Mac / commit the CI artifact (v3.2)")
            spec_section = re.search(
                r"SPEC CHECKSUMS:\n((?:  \S.*\n?)+)", lock)
            if spec_section:
                for line in spec_section.group(1).splitlines():
                    if not re.search(r": [0-9a-f]{40}$", line):
                        problems.append(
                            f"app/{platform}/Podfile.lock SPEC "
                            f"CHECKSUMS entry not 40-hex: "
                            f"{line.strip()!r} (v3.2)")
            if not re.search(r"COCOAPODS: \d+\.\d+\.\d+", lock):
                problems.append(
                    f"app/{platform}/Podfile.lock COCOAPODS "
                    "does not name a version (v3.2)")

    if problems:
        for problem in problems:
            print("FAIL:", problem)
        return 1
    print(f"OK: {len(exports)} Rust exports, all exported for iOS "
          f"dlsym in 3 configs, {len(dart_lookups)} Dart lookups all "
          f"resolve (unused by Dart: "
          f"{', '.join(sorted(exports - dart_lookups)) or 'none'}), "
          "iOS+macOS Podfiles + stage/bundle phases + CI "
          "symbol checks wired")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
