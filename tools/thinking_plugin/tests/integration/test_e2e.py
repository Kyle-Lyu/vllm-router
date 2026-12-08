#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end integration test: vllm-router + thinking_decision wasm plugin.

Boots the mock vLLM backend and the router binary (with --wasm-middleware),
sends chat-completions cases through the router, and asserts on what the
backend actually received (forwarded body + decision header).

Usage:
    python3 tests/integration/test_e2e.py \
        [--router-bin ../../target/release/vllm-router] \
        [--wasm ../thinking_decision.component.wasm]
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))          # tests/integration
PLUGIN_DIR = os.path.dirname(os.path.dirname(HERE))        # tools/thinking_plugin
REPO_ROOT = os.path.dirname(os.path.dirname(PLUGIN_DIR))   # vllm_router

MOCK_PORT = 39081
ROUTER_PORT = 39080
MOCK_LOG = os.path.join(HERE, "mock_requests.jsonl")

# (name, request_body_or_raw_bytes, expected_enable_thinking, expected_header)
# expected_* None for cases that must not reach the backend or need no check.
CASES = [
    (
        "thinking_zh",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": "你是相关性筛选器，请判断查询与文档的相关性。"},
            {"role": "user", "content": "q"}]},
        True, "relevance_filter|on",
    ),
    (
        "non_thinking",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": "代码助手 CodeSight"},
            {"role": "user", "content": "q"}]},
        False, "code_assistant|off",
    ),
    (
        "no_system_forces_off",
        {"model": "mock-model", "messages": [{"role": "user", "content": "q"}]},
        False, "no_system|off",
    ),
    (
        "empty_system_is_freeform_off",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "q"}]},
        False, "freeform_other|off",
    ),
    (
        "forced_override_of_client_value",
        {"model": "mock-model",
         "messages": [
             {"role": "system", "content": "代码助手"},
             {"role": "user", "content": "q"}],
         "chat_template_kwargs": {"enable_thinking": True, "foo": 1}},
        False, "code_assistant|off",
    ),
    (
        "list_content_text_parts_joined",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "前置说明"},
                {"type": "image_url", "image_url": {"url": "http://x"}},
                {"type": "text", "text": "RAG模式路由说明"}]},
            {"role": "user", "content": "q"}]},
        True, "rag_mode_router|on",
    ),
    (
        "kb_source_attribution_off_after_update",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": "你是信息溯源助手"},
            {"role": "user", "content": "q"}]},
        False, "kb_source_attribution|off",
    ),
    (
        "first_system_wins",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": "代码助手"},
            {"role": "system", "content": "你是相关性筛选器"},
            {"role": "user", "content": "q"}]},
        False, "code_assistant|off",
    ),
    (
        "other_fields_preserved",
        {"model": "mock-model", "messages": [
            {"role": "system", "content": "场景分类器"},
            {"role": "user", "content": "q"}],
         "temperature": 0.42, "max_tokens": 77, "stream": False},
        True, "office_scene_router|on",
    ),
]

# Cases that must not 5xx and must not be silently rewritten.
BAD_JSON_RAW = b'{"messages": [{"role":'
NO_MESSAGES_BODY = {"model": "mock-model"}


def wait_port(port, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), 0.5):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def wait_http(url, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.2)
    return False


def post(url, data, raw=False):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router-bin",
                        default=os.path.join(REPO_ROOT, "target/release/vllm-router"))
    parser.add_argument("--wasm",
                        default=os.path.join(PLUGIN_DIR, "thinking_decision.component.wasm"))
    args = parser.parse_args()

    if not os.path.exists(args.router_bin):
        sys.exit(f"router binary not found: {args.router_bin} (run cargo build --release)")
    if not os.path.exists(args.wasm):
        sys.exit(f"wasm component not found: {args.wasm} (run ./build.sh)")

    if os.path.exists(MOCK_LOG):
        os.remove(MOCK_LOG)

    mock_log = open(os.path.join(HERE, "mock.log"), "wb")
    mock = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "mock_vllm_server.py"), "--port", str(MOCK_PORT)],
        env={**os.environ, "MOCK_LOG": MOCK_LOG},
        stdout=mock_log, stderr=subprocess.STDOUT)
    router_log = open(os.path.join(HERE, "router.log"), "wb")
    router = subprocess.Popen(
        [args.router_bin,
         "--host", "127.0.0.1", "--port", str(ROUTER_PORT),
         "--worker-urls", f"http://127.0.0.1:{MOCK_PORT}",
         "--policy", "round_robin",
         # shrink the worker-health retry interval (default 30s) so a failed
         # first probe does not outlast our readiness waits
         "--worker-startup-check-interval", "2",
         "--wasm-middleware", args.wasm,
         "--wasm-middleware-route", "/v1/chat/completions"],
        stdout=router_log, stderr=subprocess.STDOUT)

    failures = []
    try:
        if not wait_http(f"http://127.0.0.1:{MOCK_PORT}/health", timeout=30):
            sys.exit("mock backend never became healthy; see mock.log")
        if not wait_port(MOCK_PORT, timeout=120) or not wait_port(ROUTER_PORT, timeout=120):
            sys.exit("mock/router failed to bind within 120s; see router.log")
        if not wait_http(f"http://127.0.0.1:{ROUTER_PORT}/liveness", timeout=120):
            sys.exit("router /liveness never came up; see router.log")

        url = f"http://127.0.0.1:{ROUTER_PORT}/v1/chat/completions"

        # normal cases
        for name, body, want_thinking, want_header in CASES:
            status, resp = post(url, body)
            if status != 200:
                failures.append(f"{name}: router status {status}: {resp[:200]!r}")
                continue
            try:
                assert json.loads(resp)["id"] == "chatcmpl-mock", "response not proxied"
            except Exception as e:
                failures.append(f"{name}: response proxy check failed: {e}")

        # abnormal cases (must not 5xx; backend expectations differ per case)
        bad_status, bad_resp = post(url, BAD_JSON_RAW)
        if bad_status >= 500:
            failures.append(f"bad_json: router 5xx ({bad_status}) — plugin must never fail closed: {bad_resp[:200]!r}")
        no_msg_status, no_msg_resp = post(url, NO_MESSAGES_BODY)
        if no_msg_status >= 500:
            failures.append(f"no_messages: router 5xx ({no_msg_status}): {no_msg_resp[:200]!r}")

        # verify what the backend actually received, in request order
        time.sleep(0.5)
        with open(MOCK_LOG, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        forwarded = [r for r in records if r["path"] == "/v1/chat/completions"]
        if len(forwarded) < len(CASES):
            failures.append(f"backend saw {len(forwarded)} forwarded chat requests, expected >= {len(CASES)}")

        for (name, _body, want_thinking, want_header), rec in zip(
                [c for c in CASES], forwarded):
            got_body = rec.get("body")
            if not isinstance(got_body, dict):
                failures.append(f"{name}: backend received non-JSON body")
                continue
            kwargs = got_body.get("chat_template_kwargs") or {}
            got_thinking = kwargs.get("enable_thinking")
            if got_thinking != want_thinking:
                failures.append(f"{name}: enable_thinking {got_thinking!r} != {want_thinking!r}")
            got_header = rec["headers"].get("x-thinking-decision")
            if got_header != want_header:
                failures.append(f"{name}: header {got_header!r} != {want_header!r}")
            if name == "forced_override_of_client_value" and kwargs.get("foo") != 1:
                failures.append("forced_override: sibling kwarg 'foo' was dropped")
            if name == "other_fields_preserved":
                if got_body.get("temperature") != 0.42 or got_body.get("max_tokens") != 77:
                    failures.append(f"other_fields: temperature/max_tokens not preserved: {got_body}")

        # bad_json must not have been forwarded as a valid rewritten body
        for rec in forwarded:
            if rec.get("body") is None:
                failures.append("backend received an unparseable body (bad_json leaked through?)")

    finally:
        router.terminate()
        mock.terminate()
        try:
            router.wait(timeout=5)
            mock.wait(timeout=5)
        except subprocess.TimeoutExpired:
            router.kill()
            mock.kill()
        router_log.close()
        mock_log.close()

    if failures:
        print(f"FAIL ({len(failures)}):")
        for f_ in failures:
            print(f"  - {f_}")
        sys.exit(1)
    print(f"PASS: {len(CASES)} decision cases + bad_json + no_messages verified end-to-end")


if __name__ == "__main__":
    main()
