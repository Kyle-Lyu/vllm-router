# niochat_plugin — NioChat custom decisions (thinking + system-only compat)

Wasm OnRequest middleware for [vllm-project/router](../../../README.md), loaded via
`--wasm-middleware`. Both features are NioChat team requirements; the router
source needs no changes.

**Requirement 1 — thinking decision**: inspects `/v1/chat/completions` requests,
classifies the system prompt with the algorithm reference
(`tests/reference/system_category_fast_forfp8.py`), and injects
`chat_template_kwargs.enable_thinking` into the request body before it reaches
any vLLM engine.

**Requirement 2 — system-only compatibility**: when `messages` contains no user
message at all, the model chat template raises `No user query found in
messages.` (400). The plugin appends an empty user turn
(`{"role": "user", "content": ""}`) so the template guard passes. An empty
`messages` array is left to vLLM's own validation. Skip per request with the
`x-system-only-compat: off` header; injected requests carry
`x-system-only-compat: injected`.

Decision semantics (plan: vllm notes `dynamic-thinking-router/vllm-router-niochat-plugin.md`):

- first `role=="system"` message wins; `content` may be a string or a list of parts
  (all `type=="text"` parts joined with `\n`);
- per the 2026-12-17 algorithm reference update: categories on the reference's
  non-thinking list (`office_scene_router`, `query_rewrite_feishu`) →
  `enable_thinking: false`; every other category, including a missing system
  prompt → `true` (forced override of any client-supplied value);
- malformed JSON / missing `messages` / non-object `chat_template_kwargs` → request
  passes through untouched (vLLM validation reports errors);
- the plugin never rejects and never panics (the router fails closed on Wasm errors);
- every rewritten request carries an `x-thinking-decision: <category>|<on|off>`
  request header for debugging.

## Build

```bash
./build.sh        # → niochat.component.wasm
```

Requires the `wasm32-wasip2` Rust target. **The toolchain is pinned to 1.95.0**
via `rust-toolchain.toml` in this directory: the router (v0.1.17) embeds
wasmtime-wasi 36 whose p2 world provides `wasi:cli/imports@0.2.6`, and newer
toolchains (e.g. rustc 1.100) emit `@0.2.12` components that fail to
instantiate in the router's linker. Bump the pin only together with a router
wasmtime upgrade.

## Test

```bash
cargo test                                  # host-side unit + golden-vector tests
python3 tests/gen_golden_vectors.py         # regenerate dataset from the reference
python3 tests/crosscheck.py                 # validate dataset against the reference
```

`tests/golden_dataset.rs` asserts the Rust port matches the dataset; `crosscheck.py`
asserts the dataset matches the Python reference (source of truth).

## Deploy

```bash
vllm-router \
  --wasm-middleware /path/niochat.component.wasm \
  --wasm-middleware-routes /v1/chat/completions \
  ...
```

Rollback: restart the router without `--wasm-middleware`.
