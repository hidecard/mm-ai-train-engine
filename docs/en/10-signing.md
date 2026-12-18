# Android release signing

[Docs index](../README.md) · [မြန်မာ](../my/10-signing.md)

Every Android app must be signed with a cryptographic key before it can
be installed. Debug builds use a shared debug key that Android tooling
creates automatically. A **release** build that you publish — on GitHub
Releases, your own website, or Google Play — must be signed with your
own private key, kept in a **keystore** file (`.jks` / `.keystore`).

Signing proves an update really comes from the same author: Android
only installs an update over an existing app if both are signed with
the same key. It also stops anyone else from publishing a modified
copy that installs as an update to your app.

> **The one rule that matters most:** the keystore file and its
> passwords are secrets. Never commit them to git, never share them,
> never paste them into chat, issues, or CI logs. Create the keystore
> yourself, on your own machine, and back it up (see
> [Back up your keystore](#back-up-your-keystore)).

## How this project is set up

The release signing config lives in `app/android/app/build.gradle.kts`
and reads `app/android/key.properties`:

- **`app/android/key.properties` exists** → the release build is signed
  with the keystore named in that file.
- **`app/android/key.properties` does not exist** (fresh clone, CI
  without secrets) → the release build falls back to the **debug**
  signing config, exactly as before this setup existed. Local builds,
  `flutter run --release`, and CI keep working unchanged — but a
  debug-signed APK is for testing only, never publish it as a release.
- **`key.properties` exists but is incomplete**, or its `storeFile`
  does not exist → the build **fails with a clear error** instead of
  silently falling back to debug signing, so you can never publish a
  debug-signed build by accident.

`key.properties`, `*.jks`, and `*.keystore` are gitignored (root
`.gitignore` and `app/android/.gitignore`). The committed template
`app/android/key.properties.example` contains placeholders only.

## 1. Create your keystore (once)

Run this yourself, on your own machine. `keytool` comes with the JDK
(the one bundled with Android Studio works too). Pick strong passwords
and store them in a password manager — you will type them here and
again in `key.properties`, and nobody else should ever see them.

```sh
keytool -genkeypair -v \
  -keystore upload-keystore.jks \
  -keyalg RSA -keysize 2048 -validity 10000 \
  -alias upload
```

- `-validity 10000` is in days (~27 years). The key must outlive the
  app; Google Play requires validity at least until 2033 for new apps.
- `-alias upload` names the key inside the keystore. You can choose
  another alias; whatever you choose goes into `key.properties` as
  `keyAlias`.
- `keytool` asks for a keystore password, your name/organisation
  details (these appear in the signing certificate), and a key
  password. Pressing Enter at the key-password prompt reuses the
  keystore password, which is fine and simpler.
- Keep the resulting `upload-keystore.jks` **outside the repository**
  if you can (for example `~/keystores/`), or in `app/android/` where
  it is gitignored. Outside the repo is safer: it cannot be committed
  by accident.

Do this **once**. Every future release of the app must be signed with
this same keystore and alias.

## 2. Create `app/android/key.properties`

Copy the template and fill in your own values:

```sh
cp app/android/key.properties.example app/android/key.properties
```

```properties
storeFile=/absolute/path/to/upload-keystore.jks
storePassword=YOUR_KEYSTORE_PASSWORD
keyAlias=upload
keyPassword=YOUR_KEY_PASSWORD
```

- `storeFile` is either an absolute path, or a path **relative to
  `app/android/`** (the folder `key.properties` lives in). For example
  `storeFile=upload-keystore.jks` means `app/android/upload-keystore.jks`,
  and `storeFile=../../keystores/upload-keystore.jks` walks up from
  there. On Windows, use forward slashes:
  `storeFile=C:/Users/you/keystores/upload-keystore.jks`.
- `storePassword` is the keystore password, `keyPassword` the key
  password (the same value if you pressed Enter above), `keyAlias`
  the alias from step 1.
- No quotes around values, no spaces around `=`.

This file is gitignored. Double-check before committing anything:

```sh
git status --short          # key.properties / *.jks must NOT appear
git check-ignore app/android/key.properties
```

## 3. Build a signed release

From the repository root:

```sh
cd app
flutter build apk --release        # APK, for GitHub Releases / direct install
flutter build appbundle --release  # AAB, for Google Play
```

Outputs:

- APK: `app/build/app/outputs/flutter-apk/app-release.apk`
- AAB: `app/build/app/outputs/bundle/release/app-release.aab`

If `key.properties` is missing, these commands still succeed but the
result is **debug-signed**. Always verify (next section) before
publishing.

One-time note for existing users: the first release-signed APK cannot
install **over** a debug-signed install (different signature), so
anyone who installed an earlier debug-signed build must uninstall it
first, then install the signed one. After that, updates signed with
your release key install over each other normally. Warn users about
this in the release notes the first time you ship a signed build.

## 4. Verify the signature

`apksigner` is in the Android SDK build-tools
(`$ANDROID_HOME/build-tools/<version>/apksigner`; on Windows,
`apksigner.bat`):

```sh
apksigner verify --verbose --print-certs \
  app/build/app/outputs/flutter-apk/app-release.apk
```

Check the output:

- `Verified using v2 scheme ...: true` (v3 too, on newer tooling).
- The signer certificate shows **your** name/organisation from step 1 —
  not `CN=Android Debug`. If it says Android Debug, `key.properties`
  was not picked up and the build fell back to debug signing; do not
  publish it.
- Note the signer's SHA-256 certificate fingerprint. It must be
  identical for every release you ever ship.

For an AAB, use `jarsigner` (from the JDK) instead:

```sh
jarsigner -verify -verbose -certs \
  app/build/app/outputs/bundle/release/app-release.aab
```

You can also inspect the keystore itself at any time:

```sh
keytool -list -v -keystore /path/to/upload-keystore.jks -alias upload
```

Its SHA-256 fingerprint must match the one `apksigner` prints.

## Back up your keystore

**If you lose the keystore (or its passwords), you can never update
the app again** for anyone who installed a build signed with it.
Android rejects an update signed with a different key, and there is no
recovery, no reset, and nobody who can re-issue your key. The only
way forward would be a brand-new app (new package name), and existing
users would have to uninstall and reinstall, losing app data.

So, immediately after creating it:

- Keep at least two copies in different places (for example your
  computer plus an encrypted USB drive or your password manager's
  file storage). Never a public cloud link, never the git repo.
- Store the passwords in a password manager, separately from the
  keystore backup if you can.
- Test the backup once: copy it back to a temp folder and run
  `keytool -list` on it with the saved passwords.

## Google Play note

- Play accepts **AAB** uploads (`flutter build appbundle --release`),
  not APKs, for new apps.
- Enrol in **Play App Signing** when you create the app in Play
  Console. Your keystore then becomes the **upload key**: you sign
  the AAB with it, and Google re-signs with the app signing key it
  holds. If you ever lose the upload key, Google support can reset it
  — that safety net exists only inside Play, not for APKs you
  distribute yourself (GitHub Releases, direct downloads), where
  losing the key still means losing updates.
- The first AAB you upload fixes the upload key for the app; use the
  same keystore from step 1, not a new one.

## CI note (GitHub Actions)

CI currently builds without `key.properties`, so CI release builds are
debug-signed — that is intentional until signing secrets are wired up.
**This setup does not wire CI signing**; when you decide to add it:

- Store the secrets in GitHub **Actions secrets** (repository
  Settings → Secrets and variables → Actions), never in the repo:
  for example `ANDROID_KEYSTORE_BASE64` (the keystore file,
  base64-encoded), `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`,
  `ANDROID_KEY_PASSWORD`.
- In the workflow, decode the keystore to a temporary file outside
  the workspace checkout, write `app/android/key.properties` from the
  secrets, build, and delete both in a cleanup step that runs even on
  failure. Never `echo` secret values; GitHub masks known secrets in
  logs, but do not rely on that.
- Restrict who can run/modify workflows, and remember that anyone who
  can change the workflow file can exfiltrate the secrets it uses —
  treat workflow changes with the same care as the keystore itself.
- Verify the CI-produced APK with `apksigner` (section 4) before
  attaching it to a release, exactly as for a local build.

## Checklist

1. `keytool` keystore created by you, passwords in a password manager.
2. Keystore backed up in two places, backup tested with `keytool -list`.
3. `app/android/key.properties` created from the template; `git status`
   shows neither it nor any `*.jks` / `*.keystore`.
4. `flutter build apk --release` (and/or `appbundle`) succeeds.
5. `apksigner verify --print-certs` shows your certificate, not
   `CN=Android Debug`, and the SHA-256 fingerprint matches your record.
6. First signed release: release notes warn debug-signed users to
   uninstall before installing.
