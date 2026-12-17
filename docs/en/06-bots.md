# Bots: terminal, web, Telegram

[Docs index](../README.md) · [မြန်မာ](../my/06-bots.md)

A trained model can be put in front of people three ways. Text (GPT)
models answer questions; tabular (MLP) models predict from feature
values. All three load `.bin`, `.json` or `.gguf` models.

## Terminal bot

```sh
mm-ai-train bot --model my-model.json     # MLP: asks each feature by name
mm-ai-train chat --model qa-model.bin     # GPT: question/answer loop
```

No network, no API. Type `quit`/`exit` (or EOF) to leave. `chat`
accepts `--tokens`, `--temperature`, `--top-k`, `--seed` — see
[Text models](03-text-gpt.md).

## Web chat server

```sh
mm-ai-train serve --model qa-model.gguf --port 8080
# open http://127.0.0.1:8080
```

`serve` is our own HTTP/1.1 server (std `TcpListener`, no web
framework). It serves a self-contained chat page (Myanmar + English,
phone-friendly, light/dark) and a small JSON API:

| Route | Body | For |
|---|---|---|
| `GET /api/info` | — | model kind/name, classes/features/outputs |
| `POST /api/chat` | `{"message": "..."}` | text models |
| `POST /api/predict` | `{"features": [..]}` | MLP models |

Image (CNN) models serve the page and `/api/info`; chat/predict return
a clear error for them. Options: `--host` (default `127.0.0.1`) and
`--port` (default 8080).

**Security:** the default bind is localhost only. `--host 0.0.0.0`
exposes the server on your network with **no auth and no TLS** — put a
reverse proxy in front for any public use.

## Telegram bot

```sh
TELEGRAM_BOT_TOKEN=123:abc mm-ai-train telegram --model qa-model.gguf
```

Create a bot with @BotFather to get a token, then pass it via the
`TELEGRAM_BOT_TOKEN` environment variable (preferred — keeps it out of
shell history) or `--token`. The token is never logged. The bot
long-polls the Telegram Bot API; because std Rust has no TLS client,
HTTPS goes through the system `curl`, so `curl` must be installed.
`/start` and `/help` are supported; text models answer questions, MLP
models predict from comma-separated feature values. `--api-base <URL>`
points at a different Bot API endpoint (mainly for testing).

Note the one network exception in this project: training and
prediction are fully offline, but a Telegram bot by definition talks
to Telegram's servers, and your users' messages pass through them.
