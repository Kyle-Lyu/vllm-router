//! System-prompt categorizer ported 1:1 from the algorithm reference
//! `tests/reference/system_category_fast.py` (prompt_categorizer + e3_route).
//!
//! Fidelity rules (see plan §5.4):
//! - the prefix slice is **chars**, not bytes (`system_prompt[:5000]`);
//! - the if-chain order is first-match-wins and must stay identical;
//! - category strings are verbatim; the reference's channel list members are
//!   verbatim, but since the 2026-12-17 update its semantics are inverted:
//!   members route to non-thinking, every other category routes to thinking.

/// Number of leading characters of the system prompt the reference inspects.
pub const MAX_PREFIX_CHARS: usize = 5000;

/// Categories routed to non-thinking mode (reference: THINK_CHANNELS in the
/// 2026-12-17 algorithm update; the reference's list membership semantics
/// inverted, so the port negates the lookup).
const NO_THINK_CHANNELS: [&str; 2] = ["office_scene_router", "query_rewrite_feishu"];

/// True when the category routes to thinking mode (reference: e3_route).
pub fn think_channel(category: &str) -> bool {
    !NO_THINK_CHANNELS.contains(&category)
}

/// Classify a system prompt (reference: prompt_categorizer + e3_route).
///
/// `None` (no system prompt) yields `"no_system"`, which routes to thinking
/// per the 2026-12-17 reference update.
pub fn categorize(system_prompt: Option<&str>) -> &'static str {
    let Some(prompt) = system_prompt else {
        return "no_system";
    };
    let prefix: String = prompt.chars().take(MAX_PREFIX_CHARS).collect();
    categorize_prefix(&prefix)
}

/// Literal-match chain over the first `MAX_PREFIX_CHARS` characters.
/// Order and conditions mirror the Python reference exactly.
fn categorize_prefix(h: &str) -> &'static str {
    if h.contains("You are the primary general-purpose NIO Chat agent") {
        return "primary_agent";
    }
    if h.contains("You are the Lead orchestrator") {
        return "lead_orchestrator";
    }
    if h.contains("You are a general-purpose NIO Chat subagent") {
        return "subagent_general";
    }
    if h.contains("You are a proxy subagent for the remote A2A agent") {
        return "proxy_subagent";
    }
    if h.contains("相关性筛选器") {
        return "relevance_filter";
    }
    if h.contains("信息溯源助手") || (h.contains("溯源") && h.contains("信息来源")) {
        return "kb_source_attribution";
    }
    if h.contains("检索查询生成") || h.contains("normalized_question + search_queries") {
        return "retrieval_query_gen";
    }
    if h.contains("RAG模式路由")
        || h.contains("RAG 模式路由")
        || (h.contains("普通RAG") && h.contains("Agentic RAG"))
    {
        return "rag_mode_router";
    }
    if h.contains("Query 改写器")
        || h.contains("Query改写器")
        || (h.contains("飞书搜索") && h.contains("改写") && h.contains("JSON"))
    {
        return "query_rewrite_feishu";
    }
    if h.contains("文本优化师") || h.contains("任务：工具选择") || h.contains("工具选择助手") {
        return "tool_selector";
    }
    if h.contains("办公工具使用专家") {
        return "office_tool_expert";
    }
    if h.contains("知识库智能客服") || h.contains("知识库客服") {
        return "kb_cs_answer";
    }
    if h.contains("企业知识专家角色定义") || h.contains("最高优先级规则") {
        return "expert_router";
    }
    if h.contains("企业知识专家") {
        if h.contains("背景材料") || h.contains("研究材料") {
            return "rag_answer_expert";
        }
        return "expert_router";
    }
    if h.contains("企业知识问答助手") || h.contains("知识问答助手") || h.contains("工具清单与适用场景")
    {
        return "kb_qa_assistant";
    }
    if h.contains("Canvas") && (h.contains("意图") || h.contains("CANVAS_EDIT")) {
        return "canvas_intent_judge";
    }
    if h.contains("文档编辑助手") || (h.contains("你的角色") && h.contains("当前文档内容")) {
        return "doc_editor";
    }
    if h.contains("智能问数")
        && (h.contains("返回结果") || h.contains("工具返回") || h.contains("工具结果"))
    {
        return "smart_query_context";
    }
    if h.contains("场景分类器") {
        return "office_scene_router";
    }
    if h.contains("工作场景")
        && (h.contains("scenarios")
            || h.contains("所属的工作场景")
            || h.contains("场景名称")
            || h.contains("判断其所属"))
    {
        return "intent_scenario_classifier";
    }
    if h.contains("办公助手")
        && (h.contains("工具列表") || h.contains("工具清单") || h.contains("选择合适的工具"))
    {
        return "office_assistant_toolcall";
    }
    if h.contains("会议洞察") {
        return "meeting_insight";
    }
    if h.contains("代码助手") || h.contains("CodeSight") {
        return "code_assistant";
    }
    if h.contains("请简洁地总结以下对话")
        || h.contains("Respond with TEXT ONLY")
        || h.contains("SESSION INTENT")
    {
        return "compression_summarizer";
    }
    if h.contains("请遵守【核心指令】") {
        return "core_instruction_wrapper";
    }
    if h.contains("工作助理") || h.contains("AI工作助理") {
        return "general_work_assistant";
    }
    "freeform_other"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_is_no_system_and_thinks() {
        assert_eq!(categorize(None), "no_system");
        assert!(think_channel("no_system"));
    }

    #[test]
    fn empty_string_is_freeform() {
        assert_eq!(categorize(Some("")), "freeform_other");
    }

    #[test]
    fn off_list_channels_route_off() {
        for c in NO_THINK_CHANNELS {
            assert!(!think_channel(c), "{c} must route to non-thinking");
        }
        assert!(think_channel("primary_agent"));
        assert!(think_channel("freeform_other"));
    }

    #[test]
    fn prefix_slice_is_chars_not_bytes() {
        // The trigger starts at char 4500 (byte offset ~13500). A byte-based
        // slice would cut it off; the char-based slice keeps it.
        let mut prompt = "中".repeat(4500);
        prompt.push_str("相关性筛选器");
        prompt.push_str(&"尾".repeat(2000));
        assert_eq!(categorize(Some(&prompt)), "relevance_filter");
    }

    #[test]
    fn trigger_crossing_the_5000_char_boundary_is_cut() {
        // Trigger starts at char 4998: only "相关" fits in the prefix.
        let mut prompt = "中".repeat(4998);
        prompt.push_str("相关性筛选器");
        assert_eq!(categorize(Some(&prompt)), "freeform_other");

        // Trigger fully inside the prefix (starts at char 4990).
        let mut prompt = "中".repeat(4990);
        prompt.push_str("相关性筛选器");
        prompt.push_str(&"尾".repeat(500));
        assert_eq!(categorize(Some(&prompt)), "relevance_filter");
    }

    #[test]
    fn trigger_beyond_prefix_is_ignored() {
        let mut prompt = "x".repeat(6000);
        prompt.push_str("相关性筛选器");
        assert_eq!(categorize(Some(&prompt)), "freeform_other");
    }

    #[test]
    fn first_match_wins() {
        assert_eq!(
            categorize(Some("相关性筛选器 办公工具使用专家")),
            "relevance_filter"
        );
        assert_eq!(
            categorize(Some("企业知识专家角色定义 背景材料")),
            "expert_router"
        );
    }
}
