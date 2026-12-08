#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate tests/golden_vectors.json from the Python algorithm reference.

The reference implementation is the source of truth: expected_category and
expected_route are computed by running it, never hand-written. The Rust
integration test (tests/golden_dataset.rs) then asserts the port matches.

Usage:
    python3 tests/gen_golden_vectors.py            # regenerate the dataset
"""

import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "reference", "system_category_fast_forfp8.py")
OUTPUT = os.path.join(HERE, "golden_vectors.json")


def load_reference():
    spec = importlib.util.spec_from_file_location("system_category_fast", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# (note, system_prompt) — system_prompt None means "no system message".
CASES = [
    # one trigger per category
    ("primary_agent", "You are the primary general-purpose NIO Chat agent, help the user."),
    ("lead_orchestrator", "You are the Lead orchestrator of the platform."),
    ("subagent_general", "You are a general-purpose NIO Chat subagent."),
    ("proxy_subagent", "You are a proxy subagent for the remote A2A agent."),
    ("relevance_filter", "你是相关性筛选器，请判断查询与文档的相关性。"),
    ("kb_source_attribution_full", "你是信息溯源助手。"),
    ("kb_source_attribution_pair", "请对内容做溯源，并给出信息来源。"),
    ("retrieval_query_gen_cn", "检索查询生成"),
    ("retrieval_query_gen_en", "normalized_question + search_queries"),
    ("rag_mode_router_nospace", "RAG模式路由"),
    ("rag_mode_router_space", "RAG 模式路由说明"),
    ("rag_mode_router_pair", "在普通RAG 与 Agentic RAG 之间选择"),
    ("query_rewrite_feishu_space", "Query 改写器"),
    ("query_rewrite_feishu_nospace", "Query改写器"),
    ("query_rewrite_feishu_triple", "飞书搜索 改写 JSON"),
    ("tool_selector_1", "文本优化师"),
    ("tool_selector_2", "任务：工具选择"),
    ("tool_selector_3", "工具选择助手"),
    ("office_tool_expert", "办公工具使用专家"),
    ("kb_cs_answer", "知识库智能客服"),
    ("expert_router_role", "企业知识专家角色定义"),
    ("expert_router_priority", "最高优先级规则"),
    ("rag_answer_expert_bg", "你是企业知识专家，请基于背景材料回答。"),
    ("rag_answer_expert_research", "你是企业知识专家，请基于研究材料回答。"),
    ("expert_router_fallback", "你是企业知识专家，为用户提供帮助。"),
    ("kb_qa_assistant", "企业知识问答助手"),
    ("kb_qa_assistant_tools", "工具清单与适用场景"),
    ("canvas_intent_judge", "Canvas 意图识别，输出 CANVAS_EDIT 指令。"),
    ("doc_editor", "文档编辑助手"),
    ("doc_editor_role", "你的角色：文档助手。当前文档内容如下。"),
    ("smart_query_context", "智能问数：以下是工具返回结果。"),
    ("office_scene_router", "场景分类器"),
    ("intent_scenario_classifier", "请判断所属的工作场景，scenarios 如下。"),
    ("office_assistant_toolcall", "办公助手：工具列表如下。"),
    ("meeting_insight", "会议洞察"),
    ("code_assistant", "代码助手 CodeSight"),
    ("compression_summarizer_cn", "请简洁地总结以下对话"),
    ("compression_summarizer_en", "Respond with TEXT ONLY"),
    ("core_instruction_wrapper", "请遵守【核心指令】"),
    ("general_work_assistant", "工作助理"),
    ("freeform", "随便聊聊今天的天气。"),
    ("empty", ""),
    ("no_system", None),
    # first-match-wins shadowing
    ("shadow_relevance_over_office", "相关性筛选器 办公工具使用专家"),
    ("shadow_expert_role_over_rag", "企业知识专家角色定义 背景材料"),
    ("shadow_office_tool_listed_first_but_relevance_branch_wins", "办公工具使用专家 相关性筛选器"),
    ("shadow_work_assistant", "工作助理 AI工作助理"),
    # multi-condition branches: partial conditions must NOT match
    ("partial_canvas_no_intent", "Canvas 编辑功能"),
    ("partial_smart_query_no_result", "智能问数"),
    ("partial_office_assistant_no_tools", "办公助手"),
    ("partial_feishu_no_json", "飞书搜索 改写"),
    ("partial_trace_no_source", "溯源"),
    ("partial_trace_source_only", "信息来源"),
    ("partial_rag_no_agentic", "普通RAG"),
    # 5000-char prefix boundary (chars, not bytes)
    ("boundary_trigger_cut_at_5000", "中" * 4998 + "相关性筛选器"),
    ("boundary_trigger_inside_5000", "中" * 4990 + "相关性筛选器" + "尾" * 500),
    ("boundary_trigger_beyond_5000", "x" * 6000 + "相关性筛选器"),
    ("boundary_multibyte_char_slice", "中" * 4500 + "相关性筛选器" + "尾" * 2000),
]


def main():
    ref = load_reference()
    cases = []
    for note, system_prompt in CASES:
        cases.append(
            {
                "note": note,
                "system_prompt": system_prompt,
                "expected_category": ref.prompt_categorizer(system_prompt),
                "expected_route": ref.system_prompt_route(system_prompt),
            }
        )
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
    thinking = sum(1 for c in cases if c["expected_route"] == "思考")
    print(f"wrote {len(cases)} cases to {OUTPUT} ({thinking} thinking, {len(cases) - thinking} non-thinking)")


if __name__ == "__main__":
    main()
