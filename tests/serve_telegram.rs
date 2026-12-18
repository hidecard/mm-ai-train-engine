//! Web server + Telegram bot tests: real HTTP over TcpStream to an
//! ephemeral port, and Telegram fixtures through a fake transport.
//! No network beyond loopback, no curl.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use mm_ai_train_engine::checkpoint::{
    AnyModelFile, ImageModelFile, LlamaModelFile, ModelFile, TextModelFile,
};
use mm_ai_train_engine::cnn::{Cnn, CnnConfig};
use mm_ai_train_engine::error::Result;
use mm_ai_train_engine::formats::qa_prompt;
use mm_ai_train_engine::gpt::{Gpt, GptConfig, MaskedSequence};
use mm_ai_train_engine::llama::{Llama, LlamaConfig};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::serve::{spawn_server, ServeConfig, ServerHandle};
use mm_ai_train_engine::telegram::{
    handle_update_json, poll_once, CurlTransport, TelegramBot, TelegramTransport,
};
use mm_ai_train_engine::tokenizer::{Tokenizer, EOS_ID};

// ------------------------------------------------------------ model fixtures

fn classification_model() -> AnyModelFile {
    let mlp = Mlp::new(&[2, 4, 2], Activation::Tanh, &mut Rng::new(7)).unwrap();
    AnyModelFile::Mlp(ModelFile {
        sizes: vec![2, 4, 2],
        activation: Activation::Tanh,
        classification: true,
        // Myanmar feature name: JSON escaping must keep it intact.
        feature_names: vec!["အလျား".into(), "width".into()],
        label_name: "animal".into(),
        class_names: vec!["cat".into(), "dog".into()],
        output_names: vec![],
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: vec![],
        target_std: vec![],
        final_loss: 0.25,
        final_accuracy: Some(0.9),
        params: mlp.params().to_vec(),
    })
}

fn regression_model() -> AnyModelFile {
    let mlp = Mlp::new(&[1, 1], Activation::Tanh, &mut Rng::new(3)).unwrap();
    AnyModelFile::Mlp(ModelFile {
        sizes: vec![1, 1],
        activation: Activation::Tanh,
        classification: false,
        feature_names: vec!["size".into()],
        label_name: "price".into(),
        class_names: vec![],
        output_names: vec!["price".into()],
        mean: vec![0.0],
        std: vec![1.0],
        target_mean: vec![10.0],
        target_std: vec![2.0],
        final_loss: 0.1,
        final_accuracy: None,
        params: mlp.params().to_vec(),
    })
}

fn text_model() -> AnyModelFile {
    // Byte-level tokenizer (vocab 257), tiny untrained GPT: generation
    // still runs and decodes, which is all the plumbing test needs.
    let config = GptConfig {
        vocab_size: Tokenizer::byte_level().vocab_size(),
        context: 32,
        d_model: 16,
        n_layer: 1,
        n_head: 2,
    };
    let gpt = Gpt::new(config, &mut Rng::new(42)).unwrap();
    AnyModelFile::Text(TextModelFile {
        config,
        merges: vec![],
        final_loss: 1.0,
        train_tokens: 100,
        params: gpt.params().to_vec(),
    })
}

fn llama_model() -> AnyModelFile {
    // Trained tiny llama on two Q&A pairs (masked prompts, like the
    // CLI), so /api/chat and telegram can assert a real answer.
    let pairs = [
        ("What is the capital of Myanmar?", "Naypyidaw."),
        ("Hello", "Hello! How are you?"),
    ];
    let corpus = pairs
        .iter()
        .map(|(q, a)| format!("{}\nAnswer: {a}", qa_prompt(q)))
        .collect::<Vec<_>>()
        .join("\n");
    let tokenizer = Tokenizer::train(&corpus, 384).unwrap();
    let sequences: Vec<MaskedSequence> = pairs
        .iter()
        .cycle()
        .take(8)
        .map(|(q, a)| {
            let prompt = tokenizer.encode(&qa_prompt(q));
            let prompt_len = prompt.len();
            let mut seq = prompt;
            seq.extend(tokenizer.encode(&format!(" {a}")));
            seq.push(EOS_ID);
            MaskedSequence::with_prompt_len(seq, prompt_len).unwrap()
        })
        .collect();
    let config = LlamaConfig::new(tokenizer.vocab_size(), 64, 32, 2, 4);
    let mut llama = Llama::new(config, &mut Rng::new(42)).unwrap();
    let train_tokens: usize = sequences.iter().map(|s| s.tokens.len()).sum();
    let final_loss = llama
        .train_on_masked_sequences(&sequences, 80, 0.005, 42, |_, _| {})
        .unwrap();
    AnyModelFile::Llama(LlamaModelFile {
        config,
        merges: tokenizer.merges().to_vec(),
        final_loss: Some(final_loss),
        train_tokens: Some(train_tokens),
        params: llama.params().to_vec(),
    })
}

fn image_model() -> AnyModelFile {
    let config = CnnConfig {
        input_size: 8,
        channels1: 2,
        channels2: 4,
        num_classes: 2,
    };
    let cnn = Cnn::new(config, &mut Rng::new(5)).unwrap();
    AnyModelFile::Image(ImageModelFile {
        config,
        class_names: vec!["circle".into(), "square".into()],
        final_loss: 0.5,
        final_accuracy: Some(0.75),
        train_images: 20,
        params: cnn.params().to_vec(),
    })
}

// --------------------------------------------------------------- HTTP helper

fn http(addr: SocketAddr, request: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    // Generous: chat/generate responses run a real model on a server
    // thread while sibling tests saturate the CI runner's cores; a
    // tight timeout here flakes on slower x86 runners.
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("no header/body split in response: {raw:?}"));
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("no status in response head: {head:?}"))
        .parse()
        .unwrap();
    (status, head.to_string(), body.to_string())
}

fn get(addr: SocketAddr, path: &str) -> (u16, String, String) {
    http(
        addr,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    )
}

fn post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, String, String) {
    http(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn start(model: AnyModelFile) -> ServerHandle {
    spawn_server(model, "127.0.0.1", 0).unwrap()
}

// ------------------------------------------------------------------- server

#[test]
fn serve_config_defaults() {
    let config = ServeConfig::default();
    assert_eq!(config.host, "127.0.0.1");
    assert_eq!(config.port, 8080);
    assert_eq!(ServeConfig::new("0.0.0.0", 0).port, 0);
}

#[test]
fn mlp_server_page_info_predict_and_errors() {
    let server = start(classification_model());
    let addr = server.addr();
    assert_ne!(addr.port(), 0, "ephemeral port must be assigned");

    // Chat page: self-contained, titled, Myanmar + dark-mode aware.
    let (status, head, body) = get(addr, "/");
    assert_eq!(status, 200);
    assert!(head.contains("text/html"), "head: {head}");
    assert!(body.contains("<title>Mm AI Train Engine — Chat</title>"));
    assert!(body.contains("မင်္ဂလာပါ"), "page should carry Myanmar text");
    assert!(body.contains("prefers-color-scheme: dark"));
    assert!(body.contains("/api/info") && body.contains("/api/predict"));

    // Info: kind/name/features/classes, Myanmar name unescaped UTF-8.
    let (status, _, body) = get(addr, "/api/info");
    assert_eq!(status, 200);
    assert!(body.contains("\"kind\":\"mlp\""), "body: {body}");
    assert!(body.contains("\"name\":\"animal\""), "body: {body}");
    assert!(body.contains("အလျား"), "Myanmar feature name lost: {body}");
    assert!(
        body.contains("\"classes\":[\"cat\",\"dog\"]"),
        "body: {body}"
    );

    // Predict: probabilities sum to ~1, prediction is a known class.
    let (status, _, body) = post_json(addr, "/api/predict", "{\"features\":[0.5,-1.0]}");
    assert_eq!(status, 200, "body: {body}");
    assert!(
        body.contains("\"prediction\":\"cat\"") || body.contains("\"prediction\":\"dog\""),
        "body: {body}"
    );
    let list = body
        .split("\"probability_list\":[")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .unwrap_or_else(|| panic!("no probability_list in {body}"));
    let probs: Vec<f64> = list.split(',').map(|v| v.trim().parse().unwrap()).collect();
    assert_eq!(probs.len(), 2);
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-4,
        "probabilities sum to {sum}: {body}"
    );
    assert!(probs.iter().all(|p| (0.0..=1.0).contains(p)));

    // Wrong kind, malformed JSON, wrong arity, missing field: all 400 JSON.
    for (path, payload) in [
        ("/api/chat", "{\"message\":\"hello\"}"),
        ("/api/predict", "{not json"),
        ("/api/predict", "{\"features\":[1.0]}"),
        ("/api/predict", "{\"features\":[1.0,\"x\"]}"),
        ("/api/predict", "{}"),
        ("/api/chat", "{\"message\":42}"),
    ] {
        let (status, _, body) = post_json(addr, path, payload);
        assert_eq!(status, 400, "{path} {payload} -> {body}");
        assert!(body.contains("\"error\""), "body: {body}");
    }

    // Unknown route 404, wrong method 405.
    assert_eq!(get(addr, "/nope").0, 404);
    assert_eq!(get(addr, "/api/predict").0, 405);
    assert_eq!(post_json(addr, "/api/info", "{}").0, 405);

    // Oversized body is refused from the header alone (413).
    let (status, _, body) = http(
        addr,
        "POST /api/predict HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: 70000\r\n\r\n",
    );
    assert_eq!(status, 413, "body: {body}");
    assert!(body.contains("\"error\""));

    server.shutdown().unwrap();
}

#[test]
fn regression_server_predicts_value() {
    let server = start(regression_model());
    let addr = server.addr();

    let (status, _, body) = get(addr, "/api/info");
    assert_eq!(status, 200);
    assert!(body.contains("\"task\":\"regression\""), "body: {body}");
    assert!(body.contains("\"outputs\":[\"price\"]"), "body: {body}");

    let (status, _, body) = post_json(addr, "/api/predict", "{\"features\":[2.0]}");
    assert_eq!(status, 200, "body: {body}");
    assert!(body.contains("\"outputs\":{\"price\":"), "body: {body}");
    assert!(body.contains("\"prediction\":"), "single output: {body}");

    server.shutdown().unwrap();
}

#[test]
fn text_server_info_chat_and_wrong_kind() {
    let server = start(text_model());
    let addr = server.addr();

    let (status, _, body) = get(addr, "/api/info");
    assert_eq!(status, 200);
    assert!(body.contains("\"kind\":\"text\""), "body: {body}");
    assert!(body.contains("\"vocab_size\":257"), "body: {body}");

    // Myanmar question in, JSON reply out (content is an untrained
    // model's, so only the plumbing is asserted).
    let (status, _, body) = post_json(
        addr,
        "/api/chat",
        "{\"message\":\"မင်္ဂလာပါ\",\"max_tokens\":8,\"temperature\":0}",
    );
    assert_eq!(status, 200, "body: {body}");
    assert!(body.starts_with("{\"reply\":\""), "body: {body}");

    // Escaped quotes / newline in the message parse fine.
    let (status, _, body) = post_json(
        addr,
        "/api/chat",
        "{\"message\":\"say \\\"hi\\\"\\nplease\",\"max_tokens\":4}",
    );
    assert_eq!(status, 200, "body: {body}");

    // Empty message and predict-on-text are clear 400s.
    let (status, _, body) = post_json(addr, "/api/chat", "{\"message\":\"  \"}");
    assert_eq!(status, 400, "body: {body}");
    let (status, _, body) = post_json(addr, "/api/predict", "{\"features\":[1,2]}");
    assert_eq!(status, 400, "body: {body}");
    assert!(body.contains("text"), "body: {body}");

    server.shutdown().unwrap();
}

#[test]
fn llama_server_info_chat_and_telegram_answer() {
    let model = llama_model();

    // Telegram inherits the same runtime: a real answer, not guidance.
    let (chat_id, reply) =
        handle_update_json(&model, &update(1, 99, "What is the capital of Myanmar?")).unwrap();
    assert_eq!(chat_id, 99);
    assert!(reply.contains("Naypyidaw"), "telegram reply: {reply}");

    let server = start(model);
    let addr = server.addr();

    let (status, _, body) = get(addr, "/api/info");
    assert_eq!(status, 200);
    assert!(body.contains("\"kind\":\"text\""), "body: {body}");
    assert!(body.contains("\"architecture\":\"llama\""), "body: {body}");
    assert!(
        body.contains("\"name\":\"tiny llama text model\""),
        "body: {body}"
    );

    let (status, _, body) = post_json(
        addr,
        "/api/chat",
        "{\"message\":\"What is the capital of Myanmar?\",\"temperature\":0}",
    );
    assert_eq!(status, 200, "body: {body}");
    assert!(body.contains("Naypyidaw"), "body: {body}");

    // Predict-on-text still a clear 400 naming both architectures.
    let (status, _, body) = post_json(addr, "/api/predict", "{\"features\":[1,2]}");
    assert_eq!(status, 400, "body: {body}");
    assert!(body.contains("mmte-gpt/llama"), "body: {body}");

    server.shutdown().unwrap();
}

#[test]
fn image_server_info_only() {
    let server = start(image_model());
    let addr = server.addr();

    let (status, _, body) = get(addr, "/");
    assert_eq!(status, 200);
    assert!(body.contains("Mm AI Train Engine"));

    let (status, _, body) = get(addr, "/api/info");
    assert_eq!(status, 200);
    assert!(body.contains("\"kind\":\"image\""), "body: {body}");
    assert!(
        body.contains("\"classes\":[\"circle\",\"square\"]"),
        "body: {body}"
    );
    assert!(body.contains("\"input_size\":8"), "body: {body}");

    for (path, payload) in [
        ("/api/chat", "{\"message\":\"hello\"}"),
        ("/api/predict", "{\"features\":[1,2]}"),
    ] {
        let (status, _, body) = post_json(addr, path, payload);
        assert_eq!(status, 400, "{path} -> {body}");
        assert!(body.contains("predict-image"), "body: {body}");
    }

    server.shutdown().unwrap();
}

// ----------------------------------------------------------------- telegram

fn update(id: i64, chat_id: i64, text: &str) -> String {
    // Fixture text here never contains quotes/backslashes.
    format!(
        "{{\"update_id\":{id},\"message\":{{\"message_id\":1,\
         \"chat\":{{\"id\":{chat_id},\"type\":\"private\"}},\"text\":\"{text}\"}}}}"
    )
}

#[test]
fn telegram_start_help_and_unknown_command() {
    let model = classification_model();
    for text in ["/start", "/help", "/start@MyBot"] {
        let (chat_id, reply) = handle_update_json(&model, &update(1, 42, text)).unwrap();
        assert_eq!(chat_id, 42);
        assert!(reply.contains("မင်္ဂလာပါ"), "reply: {reply}");
        assert!(reply.contains("အလျား"), "features named: {reply}");
    }
    let (_, reply) = handle_update_json(&model, &update(2, 42, "/bogus")).unwrap();
    assert!(reply.contains("Unknown command"), "reply: {reply}");
}

#[test]
fn telegram_mlp_numbers_and_guidance() {
    let model = classification_model();

    for text in ["0.5, -1", "0.5 -1", "0.5,-1"] {
        let (chat_id, reply) = handle_update_json(&model, &update(1, 7, text)).unwrap();
        assert_eq!(chat_id, 7);
        assert!(reply.contains("prediction:"), "{text} -> {reply}");
        assert!(
            reply.contains("cat=") && reply.contains("dog="),
            "{text} -> {reply}"
        );
    }

    // Wrong count and non-numbers get guidance naming the features.
    for text in ["1", "1,2,3", "hello"] {
        let (_, reply) = handle_update_json(&model, &update(1, 7, text)).unwrap();
        assert!(reply.contains("အလျား"), "{text} -> {reply}");
        assert!(!reply.contains("prediction:"), "{text} -> {reply}");
    }
}

#[test]
fn telegram_text_model_answers_and_image_guides() {
    let model = text_model();
    let (chat_id, reply) = handle_update_json(&model, &update(1, 99, "မင်္ဂလာပါ")).unwrap();
    assert_eq!(chat_id, 99);
    assert!(!reply.trim().is_empty(), "reply must not be empty");

    let (_, reply) = handle_update_json(&model, &update(2, 99, "/start")).unwrap();
    assert!(reply.contains("မေးခွန်းမေးပါ"), "reply: {reply}");

    let model = image_model();
    let (_, reply) = handle_update_json(&model, &update(1, 5, "hello")).unwrap();
    assert!(reply.contains("predict-image"), "reply: {reply}");
}

#[test]
fn telegram_ignores_non_text_and_malformed_updates() {
    let model = classification_model();
    // Photo message: no text -> silence.
    let photo = "{\"update_id\":1,\"message\":{\"chat\":{\"id\":42},\
                 \"photo\":[{\"file_id\":\"x\"}]}}";
    assert!(handle_update_json(&model, photo).is_none());
    assert!(handle_update_json(&model, "not json").is_none());
    assert!(handle_update_json(&model, "{\"update_id\":1}").is_none());
    // Negative (group) chat ids survive.
    let (chat_id, _) = handle_update_json(&model, &update(1, -100123, "/start")).unwrap();
    assert_eq!(chat_id, -100123);
}

struct FakeTransport {
    updates_body: String,
    sent: RefCell<Vec<(i64, String)>>,
    seen_offsets: RefCell<Vec<i64>>,
}

impl TelegramTransport for FakeTransport {
    fn get_updates(&self, offset: i64, _timeout_secs: u64) -> Result<String> {
        self.seen_offsets.borrow_mut().push(offset);
        Ok(self.updates_body.clone())
    }

    fn send_message(&self, chat_id: i64, text: &str) -> Result<()> {
        self.sent.borrow_mut().push((chat_id, text.to_string()));
        Ok(())
    }
}

#[test]
fn telegram_poll_once_sends_replies_and_advances_offset() {
    let body = format!(
        "{{\"ok\":true,\"result\":[{},{},{}]}}",
        update(10, 42, "/start"),
        update(11, 42, "0.5, -1"),
        "{\"update_id\":12,\"message\":{\"chat\":{\"id\":42},\"photo\":[]}}"
    );
    let transport = FakeTransport {
        updates_body: body,
        sent: RefCell::new(Vec::new()),
        seen_offsets: RefCell::new(Vec::new()),
    };
    let model = classification_model();
    let bot = TelegramBot::new(model.clone()).unwrap();

    let mut offset = 0;
    let sent = bot.poll_once(&transport, &mut offset).unwrap();
    assert_eq!(sent, 2, "photo update gets no reply");
    assert_eq!(offset, 13, "offset moves past the last update");
    assert_eq!(*transport.seen_offsets.borrow(), vec![0]);
    let sent = transport.sent.borrow();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].0, 42);
    assert!(sent[0].1.contains("မင်္ဂလာပါ"), "sent: {:?}", sent[0]);
    assert!(sent[1].1.contains("prediction:"), "sent: {:?}", sent[1]);
    drop(sent);

    // Free-function form works too, and an empty result is a no-op.
    let empty = FakeTransport {
        updates_body: "{\"ok\":true,\"result\":[]}".into(),
        sent: RefCell::new(Vec::new()),
        seen_offsets: RefCell::new(Vec::new()),
    };
    let mut offset = 13;
    assert_eq!(poll_once(&model, &empty, &mut offset).unwrap(), 0);
    assert_eq!(offset, 13);

    // API-level error body is an Err, not a silent empty poll.
    let failing = FakeTransport {
        updates_body: "{\"ok\":false,\"error_code\":401,\
                       \"description\":\"Unauthorized\"}"
            .into(),
        sent: RefCell::new(Vec::new()),
        seen_offsets: RefCell::new(Vec::new()),
    };
    let mut offset = 0;
    let err = bot.poll_once(&failing, &mut offset).unwrap_err();
    assert!(err.to_string().contains("Unauthorized"), "err: {err}");
}

#[test]
fn curl_transport_validates_and_never_exposes_token() {
    let token = "123456:ABC-DEF_secret";
    let transport = CurlTransport::new(token, "").unwrap();
    assert_eq!(transport.api_base(), "https://api.telegram.org");
    let debug = format!("{transport:?}");
    assert!(!debug.contains(token), "token leaked in Debug: {debug}");
    assert!(debug.contains("***"));

    // Custom api-base (local Bot API server), trailing slash trimmed.
    let local = CurlTransport::new(token, "http://127.0.0.1:8081/").unwrap();
    assert_eq!(local.api_base(), "http://127.0.0.1:8081");

    // Bad tokens / bases are rejected before any curl run, and the
    // error never echoes a token back.
    for (bad_token, base) in [
        ("", ""),
        ("has space", ""),
        ("quote\"inside", ""),
        (token, "ftp://example.com"),
        (token, "https://exa mple.com"),
    ] {
        let err = CurlTransport::new(bad_token, base).unwrap_err();
        assert!(
            !err.to_string().contains(token),
            "token leaked in error: {err}"
        );
    }
}
