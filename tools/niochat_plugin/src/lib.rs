//! Wasm OnRequest middleware for vLLM Router: NioChat custom decisions per
//! request, loaded via --wasm-middleware on /v1/chat/completions.
//!
//! Requirement 1 (thinking decision): classify the first system message and
//! inject `chat_template_kwargs.enable_thinking` (algorithm reference:
//! `tests/reference/system_category_fast_forfp8.py`).
//! Requirement 2 (system-only compatibility): when `messages` contains no
//! user message at all, the model chat template raises 'No user query found
//! in messages.' (400); append an empty user turn so the guard passes.
//! Skippable per request via `x-system-only-compat: off`; injected requests
//! carry `x-system-only-compat: injected`.
//!
//! Behavior (plan §5, decisions §9):
//! - only `/v1/chat/completions` is handled; any other path passes through;
//! - per the 2026-12-17 algorithm update, only the categories on the
//!   reference's non-thinking list (office_scene_router, query_rewrite_feishu)
//!   inject `enable_thinking = false`; every other category — including a
//!   missing system prompt — injects `true` (forced override);
//! - malformed JSON or a missing/invalid `messages` field passes through
//!   untouched so vLLM's own validation reports errors;
//! - the plugin never rejects and never panics: the router fails closed on
//!   Wasm errors, so unexpected situations return a no-op Modify instead.

mod categorizer;
mod rewrite;

pub use categorizer::{categorize, think_channel};
pub use rewrite::{decide, COMPAT_HEADER, DECISION_HEADER};

// The Wasm component glue only exists for the wasm32 target; host builds
// (cargo test) exercise the pure logic modules above.
#[cfg(target_arch = "wasm32")]
mod component {
    use super::{decide, rewrite::Decision, COMPAT_HEADER, DECISION_HEADER};

    wit_bindgen::generate!({
        path: "../../wit",
        world: "middleware",
    });

    use exports::vllm::router_middleware::on_request::{Guest, Request};
    use vllm::router_middleware::types::{Action, Header, ModifyAction};

    struct Component;

    /// `x-system-only-compat: off` (case-insensitive) skips the injection.
    fn compat_disabled(req: &Request) -> bool {
        req.headers.iter().any(|h| {
            h.name.eq_ignore_ascii_case(COMPAT_HEADER)
                && String::from_utf8_lossy(&h.value)
                    .trim()
                    .eq_ignore_ascii_case("off")
        })
    }

    impl Guest for Component {
        fn handle(req: Request) -> Action {
            // Defensive guard: the middleware is mounted on exactly this
            // route; anything else is none of our business.
            if req.path != "/v1/chat/completions" {
                return Action::Continue;
            }
            match decide(&req.body, compat_disabled(&req)) {
                Decision::Set {
                    body,
                    header,
                    compat_injected,
                } => {
                    let mut headers_set = vec![Header {
                        name: DECISION_HEADER.to_string(),
                        value: header.into_bytes(),
                    }];
                    if compat_injected {
                        headers_set.push(Header {
                            name: COMPAT_HEADER.to_string(),
                            value: b"injected".to_vec(),
                        });
                    }
                    Action::Modify(ModifyAction {
                        headers_set,
                        headers_add: Vec::new(),
                        headers_remove: Vec::new(),
                        body_replace: Some(body),
                    })
                }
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
