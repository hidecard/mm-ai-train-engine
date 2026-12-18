//! `mmte_train_text_json` (app Train page Text Q&A): train a tiny
//! GPT through the C ABI, decode the base64 GGUF it returns, and
//! chat with those exact bytes through `mmte_chat_json` /
//! `mmte_model_info_json` — the full on-device loop the app runs.
//! Bad input must be `{"ok":false,"error":...}`, never a crash.

use std::ffi::{c_char, CStr, CString};

use mm_ai_train_engine::ffi::{
    mmte_chat_json, mmte_free_string, mmte_last_error, mmte_model_info_json, mmte_train_text_json,
};

fn call_train(input_json: &str) -> String {
    let input_c = CString::new(input_json).unwrap();
    let ptr = mmte_train_text_json(input_c.as_ptr());
    assert!(!ptr.is_null(), "train returned null");
    // SAFETY: ptr is a fresh mmte_train_text_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn last_error() -> String {
    // SAFETY: library-owned string, valid until the next call.
    unsafe { CStr::from_ptr(mmte_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

/// Minimal JSON string escaping for building request JSON in tests.
fn json_escape(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Number field out of a flat JSON object reply (test replies are
/// flat except the base64 string, which holds no `:` or `,`).
fn num_field(json: &str, field: &str) -> f64 {
    let needle = format!("\"{field}\":");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("no {field} in {json}"))
        + needle.len();
    let rest = &json[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("bad {field} number in {json}"))
}

fn decode_base64(text: &str) -> Vec<u8> {
    fn value(byte: u8) -> u32 {
        match byte {
            b'A'..=b'Z' => (byte - b'A') as u32,
            b'a'..=b'z' => (byte - b'a' + 26) as u32,
            b'0'..=b'9' => (byte - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("bad base64 byte {byte}"),
        }
    }
    let bytes = text.as_bytes();
    assert_eq!(bytes.len() % 4, 0, "base64 length must be a multiple of 4");
    let mut out = Vec::new();
    for chunk in bytes.chunks(4) {
        let padding = chunk.iter().filter(|&&b| b == b'=').count();
        let mut triple = 0u32;
        for (i, &byte) in chunk.iter().enumerate() {
            if byte != b'=' {
                triple |= value(byte) << (18 - 6 * i);
            }
        }
        out.push((triple >> 16) as u8);
        if padding < 2 {
            out.push((triple >> 8) as u8);
        }
        if padding < 1 {
            out.push(triple as u8);
        }
    }
    out
}

fn gguf_bytes(reply: &str) -> Vec<u8> {
    let needle = "\"gguf_base64\":\"";
    let start = reply.find(needle).expect("gguf_base64 field") + needle.len();
    let end = reply[start..].find('"').expect("closing quote") + start;
    decode_base64(&reply[start..end])
}

fn call_chat(bytes: &[u8], question: &str) -> String {
    let question_c = CString::new(question).unwrap();
    let ptr = mmte_chat_json(bytes.as_ptr(), bytes.len(), question_c.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_chat_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn call_info(bytes: &[u8]) -> String {
    let ptr = mmte_model_info_json(bytes.as_ptr(), bytes.len());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_model_info_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

const QA_DATA: &str = "\
{\"question\": \"What is the capital of Myanmar?\", \"answer\": \"Naypyidaw.\"}
{\"question\": \"What is the biggest city?\", \"answer\": \"Yangon.\"}
{\"question\": \"မင်္ဂလာပါ\", \"answer\": \"မင်္ဂလာပါ။ နေကောင်းပါသလား?\"}
{\"question\": \"Hello\", \"answer\": \"Hello! How are you?\"}
{\"question\": \"What is the capital of Myanmar?\", \"answer\": \"Naypyidaw.\"}
{\"question\": \"What is the biggest city?\", \"answer\": \"Yangon.\"}
{\"question\": \"မင်္ဂလာပါ\", \"answer\": \"မင်္ဂလာပါ။ နေကောင်းပါသလား?\"}
{\"question\": \"Hello\", \"answer\": \"Hello! How are you?\"}";

#[test]
fn train_qa_round_trip_gguf_answers_chat() {
    let request = format!(
        "{{\"data\": {}, \"format\": \"qa\", \"epochs\": 80, \"lr\": 0.005, \
          \"d_model\": 32, \"n_layer\": 2, \"n_head\": 4, \"context\": 64, \
          \"merges\": 128, \"seed\": 42}}",
        json_escape(QA_DATA)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert_eq!(last_error(), "", "success clears the last error");
    let loss_first = num_field(&reply, "loss_first");
    let loss_last = num_field(&reply, "loss_last");
    eprintln!("ffi train qa: loss {loss_first:.4} -> {loss_last:.4}");
    assert!(
        loss_last < loss_first * 0.5,
        "loss {loss_first} -> {loss_last}"
    );
    assert_eq!(num_field(&reply, "epochs"), 80.0);
    assert_eq!(num_field(&reply, "pairs"), 8.0);
    assert_eq!(num_field(&reply, "documents"), 8.0);
    assert!(num_field(&reply, "train_tokens") > 0.0);

    // The base64 payload is a real text GGUF the other FFI entry
    // points accept directly (the app's Use in Bot path).
    let bytes = gguf_bytes(&reply);
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    let info = call_info(&bytes);
    assert!(info.contains("\"kind\":\"text\""), "{info}");
    assert!(info.contains("\"architecture\":\"mmte-gpt\""), "{info}");
    assert!(info.contains("\"is_text\":true"), "{info}");

    let chat = call_chat(&bytes, "What is the capital of Myanmar?");
    assert!(chat.contains("Naypyidaw"), "chat reply: {chat}");
    // Myanmar question round-trips through train + chat.
    let chat = call_chat(&bytes, "မင်္ဂလာပါ");
    assert!(chat.contains("\"answer\""), "chat reply: {chat}");
}

#[test]
fn train_text_format_inferred_and_epochs_clamped() {
    // No format: plain text is inferred. epochs over the 200 cap
    // clamp (and the reply echoes the clamped value); a tiny model
    // keeps 200 epochs on one short document fast.
    let data = "the cat sat on the mat. ".repeat(4);
    let request = format!(
        "{{\"data\": {}, \"epochs\": 999, \"d_model\": 16, \"n_layer\": 1, \
          \"n_head\": 2, \"context\": 32, \"merges\": 0}}",
        json_escape(&data)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert_eq!(num_field(&reply, "epochs"), 200.0, "clamped: {reply}");
    assert_eq!(num_field(&reply, "pairs"), 0.0);
    assert_eq!(num_field(&reply, "documents"), 1.0);
    assert!(num_field(&reply, "loss_last") < num_field(&reply, "loss_first"));
    assert_eq!(&gguf_bytes(&reply)[0..4], b"GGUF");
}

#[test]
fn train_is_deterministic_for_a_seed() {
    let request = format!(
        "{{\"data\": {}, \"format\": \"qa\", \"epochs\": 3, \"d_model\": 16, \
          \"n_layer\": 1, \"n_head\": 2, \"context\": 32, \"merges\": 32, \
          \"seed\": 7}}",
        json_escape(QA_DATA)
    );
    assert_eq!(call_train(&request), call_train(&request));
}

#[test]
fn train_bad_input_returns_ok_false_not_crash() {
    let oversized = "word ".repeat(60_000); // 300 KB > 256 KB cap
    let cases: Vec<String> = vec![
        "not json".into(),
        "[1, 2]".into(),
        "{}".into(),                  // missing data
        "{\"data\": 42}".into(),      // data not a string
        "{\"data\": \"   \"}".into(), // empty data
        "{\"data\": \"hello world\", \"format\": \"csv\"}".into(),
        "{\"data\": \"hello world\", \"epochs\": \"many\"}".into(),
        "{\"data\": \"hello world\", \"epochs\": 1.5}".into(),
        "{\"data\": \"hello world\", \"lr\": \"fast\"}".into(),
        "{\"data\": \"hello world\", \"seed\": -1}".into(),
        // Plain text sent as qa: error must name the JSONL shape.
        "{\"data\": \"just some plain text\", \"format\": \"qa\"}".into(),
        // Q&A record missing its answer.
        "{\"data\": \"{\\\"question\\\": \\\"Hi?\\\"}\", \"format\": \"qa\"}".into(),
        format!(
            "{{\"data\": {}, \"format\": \"text\"}}",
            json_escape(&oversized)
        ),
    ];
    for request in &cases {
        let reply = call_train(request);
        assert!(reply.contains("\"ok\":false"), "{request} -> {reply}");
        assert!(reply.contains("\"error\""), "{request} -> {reply}");
        assert!(!last_error().is_empty(), "{request}");
    }
    // The qa/plain-text mix-up explains the expected shape.
    let reply = call_train("{\"data\": \"just some plain text\", \"format\": \"qa\"}");
    assert!(reply.contains("JSONL"), "{reply}");
    // Oversized data names the limit instead of truncating.
    let reply = call_train(&format!(
        "{{\"data\": {}, \"format\": \"text\"}}",
        json_escape(&oversized)
    ));
    assert!(reply.contains("256 KB"), "{reply}");

    // Null argument and invalid UTF-8 are safe.
    let ptr = mmte_train_text_json(std::ptr::null());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_train_text_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("\"ok\":false"), "{text}");
    assert!(text.contains("null argument"), "{text}");
    mmte_free_string(ptr);
    let bad_utf8: [c_char; 2] = [-1, 0];
    let ptr = mmte_train_text_json(bad_utf8.as_ptr());
    assert!(!ptr.is_null());
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    assert!(text.contains("UTF-8"), "{text}");
    mmte_free_string(ptr);
}

#[test]
fn train_work_budget_rejects_phone_hanging_combination() {
    // Each knob is inside its own cap, but 20 KB x 200 epochs at
    // d_model 128 / 4 layers is far beyond the on-device budget:
    // a clear error, not a training run that looks hung.
    let data = "the quick brown fox jumps over the lazy dog. ".repeat(450);
    let request = format!(
        "{{\"data\": {}, \"format\": \"text\", \"epochs\": 200, \
          \"d_model\": 128, \"n_layer\": 4, \"context\": 128, \"merges\": 0}}",
        json_escape(&data)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("too large for on-device"), "{reply}");
}

#[test]
fn train_llama_arch_round_trip_gguf_answers_chat() {
    let request = format!(
        "{{\"data\": {}, \"format\": \"qa\", \"arch\": \"llama\", \"epochs\": 80, \
          \"lr\": 0.005, \"d_model\": 32, \"n_layer\": 2, \"n_head\": 4, \
          \"context\": 64, \"merges\": 128, \"seed\": 42}}",
        json_escape(QA_DATA)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    // The reply echoes the architecture actually trained (the app
    // refuses a mismatch from an older native build).
    assert!(reply.contains("\"arch\":\"llama\""), "{reply}");
    assert!(
        num_field(&reply, "loss_last") < num_field(&reply, "loss_first") * 0.5,
        "{reply}"
    );

    // The base64 payload is a llama-architecture GGUF.
    let bytes = gguf_bytes(&reply);
    assert_eq!(&bytes[0..4], b"GGUF");
    let parsed = mm_ai_train_engine::gguf::parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        mm_ai_train_engine::gguf::architecture(&parsed),
        Some("llama")
    );

    // Info + chat accept it exactly like an mmte-gpt GGUF, with the
    // architecture named once.
    let info = call_info(&bytes);
    assert!(info.contains("\"kind\":\"text\""), "{info}");
    assert!(info.contains("\"architecture\":\"llama\""), "{info}");
    assert_eq!(info.matches("\"architecture\"").count(), 1, "{info}");
    assert!(info.contains("\"is_text\":true"), "{info}");

    let chat = call_chat(&bytes, "What is the capital of Myanmar?");
    assert!(chat.contains("Naypyidaw"), "chat reply: {chat}");
    let chat = call_chat(&bytes, "မင်္ဂလာပါ");
    assert!(chat.contains("\"answer\""), "chat reply: {chat}");
}

#[test]
fn train_arch_absent_is_mmte_and_bogus_arch_errors() {
    // Absent arch: mmte, echoed as such.
    let request = format!(
        "{{\"data\": {}, \"format\": \"qa\", \"epochs\": 2, \"d_model\": 16, \
          \"n_layer\": 1, \"n_head\": 2, \"context\": 32, \"merges\": 32}}",
        json_escape(QA_DATA)
    );
    let reply = call_train(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(reply.contains("\"arch\":\"mmte\""), "{reply}");
    let parsed = mm_ai_train_engine::gguf::parse_gguf_bytes(&gguf_bytes(&reply)).unwrap();
    assert_eq!(
        mm_ai_train_engine::gguf::architecture(&parsed),
        Some("mmte-gpt")
    );

    for request in [
        "{\"data\": \"hello world\", \"arch\": \"bogus\"}",
        "{\"data\": \"hello world\", \"arch\": 42}",
        // Llama-only fields with mmte arch: never silently ignored.
        "{\"data\": \"hello world\", \"ffn_dim\": 96}",
        "{\"data\": \"hello world\", \"arch\": \"mmte\", \"kv_heads\": 2}",
    ] {
        let reply = call_train(request);
        assert!(reply.contains("\"ok\":false"), "{request} -> {reply}");
        assert!(reply.contains("\"error\""), "{request} -> {reply}");
    }
    let reply = call_train("{\"data\": \"hello world\", \"arch\": \"bogus\"}");
    assert!(reply.contains("mmte") && reply.contains("llama"), "{reply}");
}
