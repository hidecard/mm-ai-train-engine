# Security policy

## Supported versions

Only the **latest release** is supported with security fixes.
There is no backport promise for older versions — please upgrade
to the newest engine/app release before reporting, and check
whether the problem still exists there.

## Reporting a vulnerability

Please report privately, never in a public issue or discussion:

1. Go to the repository's **Security** tab →
   **Report a vulnerability** (GitHub private vulnerability
   reporting):
   <https://github.com/hidecard/mm-ai-train-engine/security/advisories/new>
2. If that button is not shown, open an issue titled "Security —
   private channel requested" **with no vulnerability details**,
   and the maintainer will arrange a private channel.

Include, as far as you can:

- Engine version (or commit) and app version, OS and CPU arch.
- Which surface: a file parser (CSV / JSONL / SQLite / PDF /
  PNG / JPEG / WAV / FLAC / GGUF / ONNX), the C FFI, the WASM
  demo, the Flutter app, or a bot/`serve` command.
- A minimal reproduction: the smallest input file or command that
  triggers it. **Never send tokens, keystores, passwords, or
  private training data** — make a synthetic example instead.
- What you think the impact is (crash, memory corruption, data
  exposure, code execution…).

## Known, documented non-issues

- `mm-ai-train serve --host 0.0.0.0` exposes a chat server with
  **no authentication and no TLS**. That is documented behaviour
  for trusted local networks; binding it to an untrusted network
  is the operator's choice. (A way to make this safer is a
  welcome feature request.)
- The Telegram bot command talks to Telegram with a bot token
  *you* supply. Keep the token secret; anyone holding it controls
  the bot.
- Models are data files, not programs, but treat model files from
  strangers like any other untrusted file: a parser bug is
  exactly what this policy is for.

## Process

This is a volunteer project, so there is no response-time SLA.
Reports are acknowledged on a best-effort basis, fixed in the
next release where possible, and disclosed in the changelog
after the fix ships (coordinated disclosure). Credit in the
changelog/advisory is given if you want it — say so in the
report.
