//! Request-body inspection and rewrite for the thinking decision and the
//! system-only compatibility injection (NioChat requirements 1 and 2).
//!
//! Requirement 1: extract the first system message, run the categorizer, and
//! inject `chat_template_kwargs.enable_thinking` into the request body.
//! Requirement 2: when `messages` contains no user message at all, the model
//! chat template raises 'No user query found in messages.' (400); append an
//! empty user turn so the template guard passes (empty content does not
//! match the `<tool_response>` prefix condition).
//!
//! Everything is defensive: the router treats Wasm errors as fatal
//! (fail-closed 500), so this module never panics and always returns an
//! explicit decision.

use serde_json::{json, Value};

use crate::categorizer::{categorize, think_channel};

/// Response header carrying the decision for debugging/integration checks.
pub const DECISION_HEADER: &str = "x-thinking-decision";

/// Request header consulted to skip the system-only injection; request
/// header set on rewritten requests to mark an injected empty user turn.
pub const COMPAT_HEADER: &str = "x-system-only-compat";

#[derive(Debug)]
pub enum Decision {
    /// Rewrite the body and report the decision via header.
    Set {
        body: Vec<u8>,
        header: String,
        /// True when an empty user turn was appended (requirement 2).
        compat_injected: bool,
    },
    /// Body is not a well-formed chat-completions object; leave it untouched
    /// and let vLLM's own validation report errors.
    PassThrough,
    /// Unexpected internal failure; leave the body untouched and mark the
    /// header so the drop is visible.
    Error,
}

/// `compat_disabled` skips the system-only injection (request header
/// `x-system-only-compat: off`); the thinking decision still applies.
pub fn decide(body: &[u8], compat_disabled: bool) -> Decision {
    let mut root: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return Decision::PassThrough,
    };

    // Only well-formed chat-completions objects are ours to rewrite.
    let Some(messages) = root.get("messages").and_then(Value::as_array) else {
        return Decision::PassThrough;
    };

    // First system message wins (decision Q2); content may be a string or a
    // list of parts, of which the text parts are joined (decision Q3).
    let system = messages
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        .and_then(|m| content_text(m.get("content")));

    // Requirement 2: no user message at all (and a non-empty conversation;
    // an empty messages array is left to vLLM's own validation) → the chat
    // template would raise 'No user query found in messages.'.
    let compat_injected = !messages.is_empty()
        && !messages
            .iter()
            .any(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        && !compat_disabled;

    let category = categorize(system.as_deref());
    let route = if think_channel(category) { "on" } else { "off" };

    // A non-object chat_template_kwargs is a malformed request; pass it
    // through untouched so vLLM rejects it rather than us silently fixing it.
    match root.get("chat_template_kwargs") {
        Some(Value::Object(_)) | None => {}
        Some(_) => return Decision::PassThrough,
    }

    // Forced override (decision Q4): the decision is the sole authority.
    // `root` is an object here: the `messages` lookup above only succeeds
    // for objects.
    let root_obj = root
        .as_object_mut()
        .expect("root with a messages key is an object");
    if compat_injected {
        root_obj
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .expect("messages verified as array above")
            .push(json!({"role": "user", "content": ""}));
    }
    let kwargs = root_obj
        .entry("chat_template_kwargs")
        .or_insert_with(|| json!({}));
    kwargs["enable_thinking"] = json!(route == "on");

    match serde_json::to_vec(&root) {
        Ok(body) => Decision::Set {
            body,
            header: format!("{category}|{route}"),
            compat_injected,
        },
        Err(_) => Decision::Error,
    }
}

/// Extract text from a message `content` field: a plain string, or a list of
/// parts whose `type == "text"` entries are joined with newlines.
fn content_text(content: Option<&Value>) -> Option<String> {
    match content? {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        texts.push(t);
                    }
                }
            }
            Some(texts.join("\n"))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body_with(system: Value, extra: Value) -> Vec<u8> {
        json!({
            "model": "test-model",
            "messages": [system, {"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "stream": true,
        })
        .merge_with(extra)
        .to_string()
        .into_bytes()
    }

    // tiny helper so test bodies can carry extra top-level fields
    trait MergeWith {
        fn merge_with(self, extra: Value) -> Value;
    }
    impl MergeWith for Value {
        fn merge_with(self, extra: Value) -> Value {
            match (self, extra) {
                (Value::Object(mut a), Value::Object(b)) => {
                    for (k, v) in b {
                        a.insert(k, v);
                    }
                    Value::Object(a)
                }
                (a, _) => a,
            }
        }
    }

    fn system_msg(content: Value) -> Value {
        json!({"role": "system", "content": content})
    }

    fn enable_thinking_of(body: &[u8]) -> Value {
        let v: Value = serde_json::from_slice(body).unwrap();
        v["chat_template_kwargs"]["enable_thinking"].clone()
    }

    #[test]
    fn thinking_category_injects_true() {
        let body = body_with(
            system_msg(json!("你是相关性筛选器，请判断相关性")),
            json!({}),
        );
        match decide(&body, false) {
            Decision::Set { body, header, .. } => {
                assert_eq!(enable_thinking_of(&body), json!(true));
                assert_eq!(header, "relevance_filter|on");
                // untouched fields survive
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["temperature"], json!(0.7));
                assert_eq!(v["stream"], json!(true));
                assert_eq!(v["messages"].as_array().unwrap().len(), 2);
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn non_thinking_category_injects_false() {
        let body = body_with(system_msg(json!("场景分类器")), json!({}));
        match decide(&body, false) {
            Decision::Set { body, header, .. } => {
                assert_eq!(enable_thinking_of(&body), json!(false));
                assert_eq!(header, "office_scene_router|off");
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn missing_system_routes_to_thinking() {
        // 2026-12-17 algorithm update: no_system is not on the reference's
        // non-thinking list, so it routes to thinking.
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string()
        .into_bytes();
        match decide(&body, false) {
            Decision::Set { body, header, .. } => {
                assert_eq!(enable_thinking_of(&body), json!(true));
                assert_eq!(header, "no_system|on");
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn forces_override_of_client_value() {
        let body = body_with(
            system_msg(json!("Query 改写器")),
            json!({"chat_template_kwargs": {"enable_thinking": true, "other": 1}}),
        );
        match decide(&body, false) {
            Decision::Set { body, .. } => {
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["chat_template_kwargs"]["enable_thinking"], json!(false));
                // sibling keys are preserved
                assert_eq!(v["chat_template_kwargs"]["other"], json!(1));
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn list_content_text_parts_are_joined() {
        // "RAG模式路由" only appears in the second text part.
        let body = body_with(
            system_msg(json!([
                {"type": "text", "text": "前置说明"},
                {"type": "image_url", "image_url": {"url": "http://x"}},
                {"type": "text", "text": "RAG模式路由说明"},
            ])),
            json!({}),
        );
        match decide(&body, false) {
            Decision::Set { header, body, .. } => {
                assert_eq!(header, "rag_mode_router|on");
                assert_eq!(enable_thinking_of(&body), json!(true));
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn kb_source_attribution_routes_to_thinking() {
        // 2026-12-17 algorithm update: kb_source_attribution is not on the
        // reference's non-thinking list, so it routes to thinking.
        let body = body_with(system_msg(json!("你是信息溯源助手")), json!({}));
        match decide(&body, false) {
            Decision::Set { header, body, .. } => {
                assert_eq!(header, "kb_source_attribution|on");
                assert_eq!(enable_thinking_of(&body), json!(true));
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn first_system_message_wins() {
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "代码助手"},
                {"role": "system", "content": "场景分类器"},
            ],
        })
        .to_string()
        .into_bytes();
        match decide(&body, false) {
            Decision::Set { header, body, .. } => {
                assert_eq!(header, "code_assistant|on");
                assert_eq!(enable_thinking_of(&body), json!(true));
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn malformed_json_passes_through() {
        assert!(matches!(decide(b"not json", false), Decision::PassThrough));
        assert!(matches!(decide(b"[]", false), Decision::PassThrough));
        assert!(matches!(decide(b"{\"messages\": 5}", false), Decision::PassThrough));
        assert!(matches!(decide(b"{}", false), Decision::PassThrough));
    }

    #[test]
    fn non_object_chat_template_kwargs_passes_through() {
        let body = body_with(system_msg(json!("代码助手")), json!({"chat_template_kwargs": "oops"}));
        assert!(matches!(decide(&body, false), Decision::PassThrough));
    }

    // ---- requirement 2: system-only compatibility ----

    fn body_messages(system_only: Value) -> Vec<u8> {
        json!({"model": "m", "messages": [system_only]})
            .to_string()
            .into_bytes()
    }

    #[test]
    fn system_only_gets_empty_user_appended() {
        let body = body_messages(system_msg(json!("你是相关性筛选器，请判断相关性。")));
        match decide(&body, false) {
            Decision::Set {
                body,
                header,
                compat_injected,
            } => {
                assert!(compat_injected);
                assert_eq!(header, "relevance_filter|on");
                assert_eq!(enable_thinking_of(&body), json!(true));
                let v: Value = serde_json::from_slice(&body).unwrap();
                let msgs = v["messages"].as_array().unwrap();
                assert_eq!(msgs.len(), 2);
                assert_eq!(msgs[1], json!({"role": "user", "content": ""}));
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn request_with_user_message_is_not_injected() {
        let body = body_with(system_msg(json!("代码助手")), json!({}));
        match decide(&body, false) {
            Decision::Set {
                compat_injected, body, ..
            } => {
                assert!(!compat_injected);
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["messages"].as_array().unwrap().len(), 2);
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn compat_header_off_skips_injection_only() {
        let body = body_messages(system_msg(json!("你是相关性筛选器")));
        match decide(&body, true) {
            Decision::Set {
                body,
                header,
                compat_injected,
            } => {
                assert!(!compat_injected);
                // the thinking decision still applies
                assert_eq!(header, "relevance_filter|on");
                assert_eq!(enable_thinking_of(&body), json!(true));
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["messages"].as_array().unwrap().len(), 1);
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn empty_messages_array_is_left_to_vllm() {
        let body = json!({"model": "m", "messages": []})
            .to_string()
            .into_bytes();
        match decide(&body, false) {
            Decision::Set {
                compat_injected,
                header,
                ..
            } => {
                assert!(!compat_injected);
                assert_eq!(header, "no_system|on");
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }

    #[test]
    fn tool_only_conversation_gets_injected() {
        // Literal rule: any messages array without a user role triggers the
        // injection, including malformed tool conversations.
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": "1", "type": "function",
                                 "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "1", "content": "<tool_response>x</tool_response>"},
            ],
        })
        .to_string()
            .into_bytes();
        match decide(&body, false) {
            Decision::Set {
                compat_injected, body, ..
            } => {
                assert!(compat_injected);
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["messages"].as_array().unwrap().len(), 4);
            }
            other => panic!("expected Set, got {other:?}"),
        }
    }
}
