#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Classify a system prompt into a single category using literal matches."""

from functools import lru_cache
from typing import Optional


THINK_CHANNELS = frozenset({
    'rag_answer_expert',
    'relevance_filter',
    'rag_mode_router',
    'office_scene_router',
})


def e3_route(channel: str) -> str:
    """Return '思考' for configured categories, otherwise '非思考'."""
    return '思考' if channel in THINK_CHANNELS else '非思考'


def system_prompt_route(system_prompt: Optional[str]) -> str:
    """Classify a system prompt and return '思考' or '非思考'."""
    return e3_route(prompt_categorizer(system_prompt))


def prompt_categorizer(system_prompt: Optional[str]) -> str:
    """Return the category for a system prompt, or 'no_system' for None."""
    if system_prompt is None:
        return 'no_system'
    return _categorize_prefix(system_prompt[:5000])


@lru_cache(maxsize=4096)
def _categorize_prefix(h: str) -> str:
    if 'You are the primary general-purpose NIO Chat agent' in h:
        return 'primary_agent'
    if 'You are the Lead orchestrator' in h:
        return 'lead_orchestrator'
    if 'You are a general-purpose NIO Chat subagent' in h:
        return 'subagent_general'
    if 'You are a proxy subagent for the remote A2A agent' in h:
        return 'proxy_subagent'
    if '相关性筛选器' in h:
        return 'relevance_filter'
    if '信息溯源助手' in h or ('溯源' in h and '信息来源' in h):
        return 'kb_source_attribution'
    if '检索查询生成' in h or 'normalized_question + search_queries' in h:
        return 'retrieval_query_gen'
    if 'RAG模式路由' in h or 'RAG 模式路由' in h or ('普通RAG' in h and 'Agentic RAG' in h):
        return 'rag_mode_router'
    if 'Query 改写器' in h or 'Query改写器' in h or ('飞书搜索' in h and '改写' in h and 'JSON' in h):
        return 'query_rewrite_feishu'
    if '文本优化师' in h or '任务：工具选择' in h or '工具选择助手' in h:
        return 'tool_selector'
    if '办公工具使用专家' in h:
        return 'office_tool_expert'
    if '知识库智能客服' in h or '知识库客服' in h:
        return 'kb_cs_answer'
    if '企业知识专家角色定义' in h or '最高优先级规则' in h:
        return 'expert_router'
    if '企业知识专家' in h:
        if '背景材料' in h or '研究材料' in h:
            return 'rag_answer_expert'
        return 'expert_router'
    if '企业知识问答助手' in h or '知识问答助手' in h or '工具清单与适用场景' in h:
        return 'kb_qa_assistant'
    if 'Canvas' in h and ('意图' in h or 'CANVAS_EDIT' in h):
        return 'canvas_intent_judge'
    if '文档编辑助手' in h or ('你的角色' in h and '当前文档内容' in h):
        return 'doc_editor'
    if '智能问数' in h and ('返回结果' in h or '工具返回' in h or '工具结果' in h):
        return 'smart_query_context'
    if '场景分类器' in h:
        return 'office_scene_router'
    if '工作场景' in h and ('scenarios' in h or '所属的工作场景' in h or '场景名称' in h or '判断其所属' in h):
        return 'intent_scenario_classifier'
    if '办公助手' in h and ('工具列表' in h or '工具清单' in h or '选择合适的工具' in h):
        return 'office_assistant_toolcall'
    if '会议洞察' in h:
        return 'meeting_insight'
    if '代码助手' in h or 'CodeSight' in h:
        return 'code_assistant'
    if '请简洁地总结以下对话' in h or 'Respond with TEXT ONLY' in h or 'SESSION INTENT' in h:
        return 'compression_summarizer'
    if '请遵守【核心指令】' in h:
        return 'core_instruction_wrapper'
    if '工作助理' in h or 'AI工作助理' in h:
        return 'general_work_assistant'
    return 'freeform_other'
