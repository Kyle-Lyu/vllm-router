//! Wasm OnRequest middleware for vLLM Router: decides per request whether
//! thinking is enabled, based on the system prompt (algorithm reference:
//! `tests/reference/system_category_fast.py`).
//!
//! Behavior (plan §5, decisions §9):
//! - only `/v1/chat/completions` is handled; any other path passes through;
//! - the first system message is categorized; thinking-channel categories
//!   inject `chat_template_kwargs.enable_thinking = true`, everything else
//!   (including a missing system prompt) injects `false` (forced override);
//! - malformed JSON or a missing/invalid `messages` field passes through
//!   untouched so vLLM's own validation reports errors;
//! - the plugin never rejects and never panics: the router fails closed on
//!   Wasm errors, so unexpected situations return a no-op Modify instead.

mod categorizer;
mod rewrite;

pub use categorizer::{categorize, think_channel};
pub use rewrite::{decide, DECISION_HEADER};

// The Wasm component glue only exists for the wasm32 target; host builds
// (cargo test) exercise the pure logic modules above.
#[cfg(target_arch = "wasm32")]
mod component {
    use super::{decide, rewrite::Decision, rewrite::DECISION_HEADER};

    wit_bindgen::generate!({
        path: "../../wit",
        world: "middleware",
    });

    use exports::vllm::router_middleware::on_request::{Guest, Request};
    use vllm::router_middleware::types::{Action, Header, ModifyAction};

    struct Component;

    impl Guest for Component {
        fn handle(req: Request) -> Action {
            // Defensive guard: the middleware is mounted on exactly this
            // route; anything else is none of our business.
            if req.path != "/v1/chat/completions" {
                return Action::Continue;
            }
            match decide(&req.body) {
                Decision::Set { body, header } => Action::Modify(ModifyAction {
                    headers_set: vec![Header {
                        name: DECISION_HEADER.to_string(),
                        value: header.into_bytes(),
                    }],
                    headers_add: Vec::new(),
                    headers_remove: Vec::new(),
                    body_replace: Some(body),
                }),
                Decision::PassThrough => Action::Continue,
                Decision::Error => Action::Modify(ModifyAction {
                    headers_set: vec![Header {
                        name: DECISION_HEADER.to_string(),
                        value: b"error".to_vec(),
                    }],
                    headers_add: Vec::new(),
                    headers_remove: Vec::new(),
                    body_replace: None,
                }),
            }
        }
    }

    export!(Component);
}
