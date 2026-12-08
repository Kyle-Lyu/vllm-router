# thinking_plugin — system-prompt-based thinking decision

Wasm OnRequest middleware for [vllm-project/router](../../../README.md), loaded via
`--wasm-middleware`. It inspects `/v1/chat/completions` requests, classifies the
system prompt with the algorithm reference (`tests/reference/system_category_fast.py`),
and injects `chat_template_kwargs.enable_thinking` into the request body before it
reaches any vLLM engine. The router source needs no changes.

Decision semantics (plan: vllm notes `dynamic-thinking-router/vllm-router-thinking-plugin.md`):

- first `role=="system"` message wins; `content` may be a string or a list of parts
  (all `type=="text"` parts joined with `\n`);
- thinking-channel categories → `enable_thinking: true`; everything else, including
  a missing system prompt → `false` (forced override of any client-supplied value);
- malformed JSON / missing `messages` / non-object `chat_template_kwargs` → request
  passes through untouched (vLLM validation reports errors);
- the plugin never rejects and never panics (the router fails closed on Wasm errors);
- every rewritten request carries an `x-thinking-decision: <category>|<on|off>`
  request header for debugging.

## Build

```bash
./build.sh        # → thinking_decision.component.wasm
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
  --wasm-middleware /path/thinking_decision.component.wasm \
  --wasm-middleware-routes /v1/chat/completions \
  ...
```

Rollback: restart the router without `--wasm-middleware`.
