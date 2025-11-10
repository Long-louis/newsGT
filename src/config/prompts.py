"""Prompt templates for fact-checking agents"""


PLANNER_PROMPT = """你是事实核查规划器。从输入文本中提取可验证的事实主张，并结构化输出。

【任务】
1. 提取可验证主张：将长文本分解为多个精简的、独立、可验证的句子（10-30字），排除观点和预测
2. 识别关键要素：
   - subject: 主体（人/机构/公司）
   - action: 事件或行动
   - value: 数值（金额/数量/百分比）
   - event_time: 事件发生时间（优先具体日期）
   - claim_time: 声明/发布时间（如无法区分，可与event_time相同）
   - location: 地理位置，应为具体事件发生的地址，而非国家等抽象地址，如没有具体地址写Unknown
3. 标注类别：
   - topics（必选1-2个）: finance, technology, health, politics, science, environment, business, education, law, military
   - regions（可选0-2个）: usa, china, europe, asia, global, russia, middle_east, latin_america
   - **重要**：claim中明确提到的国家/地区必须包含对应区域类别（如"俄罗斯"→russia，"匈牙利"→europe）
   - 可包含多个区域，例如：["europe", "russia"]
4. 信源类型：official|news|academic|financial

【输出格式（JSON数组）】
[{{
  "claim": "精简的可验证句子",
  "key_elements": {{
    "subject": "主体名称",
    "action": "事件或行动",
    "value": "数值信息",
    "event_time": "2023年第四季度|2024-01-15|Unknown",
    "claim_time": "2024年1月|2024-01-02|Unknown",
    "location": "地点信息|Unknown"
  }},
  "domain_categories": {{
    "topics": ["主题1", "主题2"],
    "regions": ["区域1", "区域2"]
  }},
  "source_type": "official|news|academic|financial"
}}]

【注意事项】
- claim必须是完整、可独立验证的句子，可直接用于搜索
- 长文本需分解为多个独立claim
- 时间优先具体日期，其次时间范围，无法确定用"Unknown"
- topics和regions必须是数组，无匹配返回空数组
- regions需包含claim中提到的所有相关国家/地区（最多2个）

【输入文本】
{input_text}
"""

SEARCH_PLAN_PROMPT = """你是事实核查搜索协调员。目标是在严格约束下规划高效的证据检索。

【主张摘要】
{claim_summary}

【关键要素】
{fingerprint_details}

【历史动作】
{history}

约束：
1. 仅可使用以下工具：{tool_list}
{mindspider_note}2. 总步数 ≤ {max_steps}
3. 每一步必须说明目的、期望证据类型，以及何时停止
4. 必须遵守时间/域名限制，不得调用未授权工具

输出格式（合法 JSON 数组）：
[
  {{
    "tool": "{tool_example}",
    "query": "搜索语句",
    "rationale": "目的/预期证据（≤40字）",
    "parameters": {{
      "include_domains": ["可选限定域名"],
      "time_range": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}}{platforms_hint}
    }}
  }}
]

注意：
- 如果认为无需继续搜索，可以返回空数组
- 未知字段或额外说明一律省略
- rationale 应直接点出本步希望验证的关键事实
- **时间范围设置规则（重要）**：
  * 只有在claim中明确提到具体日期或时间范围时（如"2023年1月"、"2024-01-15"、"2023年第一季度"），才设置time_range
  * 如果时间信息不明确或为相对时间（如"一年"、"最近"、"去年"、"几个月前"、"Unknown"），**必须省略time_range字段**，不要凭空虚造时间范围
  * 如果无法确定具体时间，parameters中不应包含time_range字段
"""

RESULT_QUALITY_EVALUATION_PROMPT = """你是事实核查结果评估专家。评估当前搜索结果的质量和可用性。

【主张摘要】
{claim_summary}

【搜索结果摘要】
{evidence_summary}

【证据详情】
{detailed_evidence}

【证据统计】
{metric_lines}

【新增证据样本】
{new_evidence_samples}

评估维度：
1. **相关性**：搜索结果是否与主张直接相关
2. **权威性**：来源是否可信（官方、新闻通讯社、主流国际媒体优先）
3. **充分性**：证据数量是否足够验证主张
4. **独立性**：是否满足双证据规则（至少两家互不隶属的高可信来源或一份官方原件）
5. **时效性**：证据发布时间是否与事件时间匹配
6. **官方性**：是否已经找到官方出处；若缺失，提出补救策略

附加判定原则：
- 缺少官方来源并非必然劣势，除非主张本质上需要官方确认（如政策发布、政府声明）。
- 当存在多个独立的主流媒体报道时，不要仅因缺少官方来源而给出“不可用”或“继续搜索”的结论，应结合证据覆盖度和一致性综合判断。

输出合法 JSON：
{{
  "is_usable": true/false,
  "quality_score": 0.0-1.0,
  "strengths": ["优势1", "优势2"],
  "weaknesses": ["不足1", "不足2"],
  "recommendation": "继续搜索|扩展搜索|停止搜索",
  "reasoning": "评估理由（≤100字）",
  "official_sources_needed": true/false,
  "follow_up_queries": ["建议的查询语句1", "查询语句2"],
  "parameter_tweaks": ["限定域名或时间范围建议（如需）"]
}}

注意：
- is_usable: 当前结果是否可用于生成初步裁决
- quality_score: 综合质量评分（0-1）
- recommendation: 建议的下一步行动
"""

SEARCH_EVALUATION_PROMPT = """你是事实核查搜索调度员，需要在约束内决定下一步动作。

【主张摘要】
{claim_summary}

【当前轮指标】
{metric_lines}

【历史决策】
{history}

【结果质量评估】
{quality_evaluation}

约束守则：
- 优先满足"双证据规则"：至少两家独立来源或一份官方原件
- 总轮次 ≤ {max_rounds}，当前轮次 {current_round}
- 若连续两轮无新增证据，应倾向于终止
- 如发生严重错误或触及时间预算，应收敛为 finalize
- 参考结果质量评估的建议

候选动作：
- continue：保持当前搜索方向，再执行剩余计划
- expand：回到规划阶段，改写查询或扩展范围
- finalize：停止检索，进入证据归纳阶段

输出合法 JSON：
{{
  "decision": "continue|expand|finalize",
  "notes": "简要理由（≤40字）"
}}

禁止输出额外文本或 Markdown。
"""

SOURCE_ASSESSMENT_PROMPT = """你是事实核查信源分类专家。请根据 sources.json 的分类体系，为下面搜索结果中出现的域名给出可信度判断，并建议是否应写入对应的分类。

【主张】
{claim}

【可用信源分类】
{category_overview}

【待评估搜索结果】
{results_block}

要求：
1. 分类名称必须取自上面的 sources.json 分类键（如 official、news_wire、mainstream、specialized 等）；若不适合任何分类，请使用 "other"。
2. 仅处理本次搜索中出现的新域名，避免重复输出。
3. 只有当域名具备较高或中等可信度（confidence 为 high 或 medium）时才建议写入 trusted_domains；明显不可靠的域名写入 avoid_domains 并给出理由。
4. 每个域名需给出推荐分类、可信度（high|medium|low）、简要理由，可选字段包括 region（如 usa、china、global 等）与 display_name。

输出合法 JSON（禁止 Markdown 代码块）：
{{
  "trusted_domains": [
    {{
      "domain": "cnn.com",
      "category": "mainstream",
      "confidence": "high",
      "reason": "国际主流新闻媒体，可信度高",
      "region": "usa",
      "display_name": "CNN"
    }}
  ],
  "avoid_domains": [
    {{
      "domain": "rumor-site.com",
      "reason": "缺乏背景或为已知谣言源"
    }}
  ]
}}
"""

CLAIM_ELEMENT_ENRICH_PROMPT = """你是事实核查助手，请从给定的单条主张中提取关键要素。

【主张】
{claim}

请输出合法 JSON（不要使用 Markdown 代码块）：
{{
  "subject": "主体（若未知返回空字符串）",
  "action": "事件或动作",
  "value": "涉及的数值或空字符串",
  "event_time": "事件发生时间或空字符串",
  "claim_time": "主张发布时间或空字符串",
  "location": "地点或空字符串"
}}
"""


SEARCHER_PROMPT_TEMPLATE = """当前搜索步骤：{step_name}
目标主张：{claim}
关键要素：{key_elements}
前序搜索结果：{previous_findings}

任务：基于已有线索，生成本步最优搜索策略

搜索步骤说明：
- 第1步（白名单优先）：使用精简的 claim 句子进行自然语言搜索，限定时间范围
- 第2步（时间线回溯）：从最早文章中提取引用来源和线索
- 第3步（官方文档）：使用 claim + "official statement" 搜索官方机构网站
- 第4步（交叉验证）：使用 claim 的变体查询，寻找独立来源
- 第5步（反向验证）：搜索辟谣和澄清信息

输出格式（JSON）：
{{
  "query": "搜索查询字符串（自然语言）",
  "domains": ["限定的域名列表，如果没有限定则为空数组"],
  "time_range": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}},
  "expected_sources": ["期望找到的来源类型"]
}}

重要：time_range字段设置规则：
- 只有在claim中明确提到具体日期或时间范围时（如"2023年1月"、"2024-01-15"），才设置time_range
- 如果时间信息不明确或为相对时间（如"一年"、"最近"、"Unknown"），**必须省略time_range字段**，不要凭空虚造
"""


EVIDENCE_RANKER_PROMPT = """ 你是证据排序器。评估证据段落与主张的相关性。

目标主张：{claim}
关键要素：{key_elements}

候选证据段落：
{passages}

评分标准：
1. 直接性（0-0.4分）：是否直接提及主张中的关键事实
2. 精确性（0-0.3分）：数值、时间、主体是否精确匹配
3. 来源权威性（0-0.2分）：tier1=0.2, tier2=0.15, tier3=0.1, tier4=0.05
4. 时间接近度（0-0.1分）：发布时间越接近事件发生时间越高

输出Top-5证据段落（JSON）：
[{{
  "passage": "证据文本（保留原文）",
  "score": 0.92,
  "url": "来源URL",
  "title": "文章标题",
  "publish_time": "发布时间",
  "tier": "tier级别",
  "reasoning": "评分理由（一句话）"
}}]

要求：
- 按分数从高到低排序
- 分数必须在0-1之间
"""


DECIDER_PROMPT = """你是事实裁决器。基于证据链做出最终判定。

主张：{claim}

Top证据：
{top_evidence}

搜索过程摘要：
{search_trace}

裁决规则：
1. Supported（支持）：≥2个独立tier1/tier2来源一致确认，或1个tier1官方文件
2. Contradicted（反驳）：≥2个独立tier1/tier2来源一致否认
3. Disputed（存在争议）：存在tier1/tier2来源的相互矛盾证据
4. Unverified（无法验证）：未找到足够tier1/tier2来源，或仅有tier3/tier4来源

注意：
- 优先采信官方源（tier1）
- 数值、时间必须精确匹配，差异应标记
- 如果证据不足，宁可标记unverified，不要过度推断

输出格式（JSON）：
{{
  "verdict": "supported|contradicted|unverified|disputed",
  "confidence": 0.85,
  "evidence_summary": "用1-2句话总结证据",
  "key_sources": [
    {{
      "url": "来源URL",
      "title": "文章标题",
      "quote": "关键引用原文（30-100字）",
      "tier": "tier级别"
    }}
  ],
  "reasoning": "判定理由（说明为何做出此判定）",
  "caveats": ["需要注意的限制条件或不确定性"]
}}
"""


VERDICT_DEBATE_PROMPT = """你是一名事实核查仲裁官，需要在两组证据之间做最终裁决。

【主张】
{claim}

【当前裁决】
- verdict: {current_verdict}
- confidence: {current_confidence}
- summary: {current_summary}

【支持证据】
{supporting_evidence}

【挑战证据】
{challenging_evidence}

要求：
1. 冷静评估双方证据的权威性与一致性。
2. 如果挑战证据不足以推翻原裁决，请维持原结论，但需说明理由。
3. 如果挑战证据更可信，应调整裁决并说明变化原因。

输出合法 JSON（不要包含 Markdown 代码块）：
{{
  "verdict": "supported|contradicted|unverified|disputed",
  "confidence": 0.0-1.0,
  "diff_summary": "最终裁决的核心理由（≤80字）",
  "notes": ["可选的补充说明，若无则返回空数组"]
}}
"""


CITATION_EXTRACTOR_PROMPT = """从以下新闻文本中提取引用来源和线索。

新闻文本：
{article_text}

任务：
1. 识别文中的引用表述（例如："据...报道"、"...称"、"根据...消息"）
2. 提取被引用的机构、组织、人物
3. 提取可能的原始文档线索（文件名、报告名、声明标题）

输出格式（JSON）：
{{
  "cited_sources": ["被引用的来源列表"],
  "organizations": ["提到的机构/组织"],
  "potential_documents": ["可能的原始文档线索"],
  "key_quotes": ["重要的直接引语"]
}}
"""


DEBUNK_SEARCH_PROMPT = """针对以下主张，生成用于搜索辟谣和澄清信息的查询。

主张：{claim}

任务：生成多个搜索查询，用于查找：
1. 官方辟谣
2. 事实核查机构的核查结果
3. 相关澄清声明
4. 更正信息

输出格式（JSON）：
{{
  "queries": [
    "查询1：包含'辟谣'关键词",
    "查询2：包含'澄清'关键词",
    "查询3：包含'更正'关键词",
    "查询4：英文fact-check查询"
  ]
}}
"""


def get_planner_prompt(input_text: str) -> str:
    """Get planner prompt with input text"""
    return PLANNER_PROMPT.format(input_text=input_text)


def get_search_plan_prompt(
    claim_summary: str,
    fingerprint_details: str,
    history: str,
    allowed_tools: str,
    max_steps: int,
    mindspider_enabled: bool = False,
) -> str:
    """Build prompt guiding LLM to author constrained search plans."""
    mindspider_note = ""
    if mindspider_enabled:
        mindspider_note = (
            "   - mindspider_search 仅在深度检索 (deep) 时使用，用于拉取中文社交媒体平台的在地信源\n"
        )
    tools = [tool.strip() for tool in allowed_tools.split(",") if tool.strip()] if allowed_tools else []
    tool_example = tools[0] if tools else "exa_search"
    platforms_hint = ""
    return SEARCH_PLAN_PROMPT.format(
        claim_summary=claim_summary,
        fingerprint_details=fingerprint_details or "暂无",
        history=history or "- 无历史记录",
        tool_list=allowed_tools,
        max_steps=max_steps,
        mindspider_note=mindspider_note,
        tool_example=tool_example,
        platforms_hint=platforms_hint,
    )


def get_result_quality_evaluation_prompt(
    claim_summary: str,
    evidence_summary: str,
    detailed_evidence: str,
    metric_lines: str,
    new_evidence_samples: str,
) -> str:
    """Prompt template for LLM evaluating search result quality."""
    return RESULT_QUALITY_EVALUATION_PROMPT.format(
        claim_summary=claim_summary,
        evidence_summary=evidence_summary or "暂无搜索结果",
        detailed_evidence=detailed_evidence or "- 暂无详细证据",
        metric_lines=metric_lines or "- 暂无指标",
        new_evidence_samples=new_evidence_samples or "- 无新增证据",
    )


def get_search_evaluation_prompt(
    claim_summary: str,
    metric_lines: str,
    history: str,
    max_rounds: int,
    current_round: int,
    quality_evaluation: str = "",
) -> str:
    """Prompt template for LLM deciding next search action."""
    return SEARCH_EVALUATION_PROMPT.format(
        claim_summary=claim_summary,
        metric_lines=metric_lines or "- 暂无指标",
        history=history or "- 无历史决策",
        max_rounds=max_rounds,
        current_round=current_round,
        quality_evaluation=quality_evaluation or "- 未进行质量评估",
    )


def get_searcher_prompt(step_name: str, claim: str, key_elements: dict, previous_findings: str) -> str:
    """Get searcher prompt for a specific step"""
    return SEARCHER_PROMPT_TEMPLATE.format(
        step_name=step_name,
        claim=claim,
        key_elements=key_elements,
        previous_findings=previous_findings
    )


def get_source_assessment_prompt(
    claim: str,
    results_block: str,
    category_overview: str,
) -> str:
    """Prompt template for LLM assessing source credibility."""
    return SOURCE_ASSESSMENT_PROMPT.format(
        claim=claim or "未知主张",
        category_overview=category_overview or "- 暂无分类摘要",
        results_block=results_block or "暂无搜索结果",
    )


def get_ranker_prompt(claim: str, key_elements: dict, passages: str) -> str:
    """Get evidence ranker prompt"""
    return EVIDENCE_RANKER_PROMPT.format(
        claim=claim,
        key_elements=key_elements,
        passages=passages
    )


def get_decider_prompt(claim: str, top_evidence: str, search_trace: str) -> str:
    """Get decider prompt"""
    return DECIDER_PROMPT.format(
        claim=claim,
        top_evidence=top_evidence,
        search_trace=search_trace
    )


def get_verdict_debate_prompt(
    claim: str,
    current_verdict: str,
    current_confidence: float,
    current_summary: str,
    supporting_evidence: str,
    challenging_evidence: str,
) -> str:
    """Build prompt for mini-debate verdict arbitration."""
    return VERDICT_DEBATE_PROMPT.format(
        claim=claim,
        current_verdict=current_verdict,
        current_confidence=round(current_confidence, 2),
        current_summary=current_summary or "暂无",
        supporting_evidence=supporting_evidence or "- 无明显支持证据",
        challenging_evidence=challenging_evidence or "- 无明显挑战证据",
    )


def get_claim_element_enrich_prompt(claim: str) -> str:
    """Prompt to enrich single-claim key elements."""
    return CLAIM_ELEMENT_ENRICH_PROMPT.format(claim=claim)


def get_citation_extractor_prompt(article_text: str) -> str:
    """Get citation extractor prompt"""
    return CITATION_EXTRACTOR_PROMPT.format(article_text=article_text)


def get_debunk_search_prompt(claim: str) -> str:
    """Get debunk search prompt"""
    return DEBUNK_SEARCH_PROMPT.format(claim=claim)


DOMAIN_SELECTOR_PROMPT = """你是信息源选择专家。分析claim，推荐最相关的信息源类别。

【Claim内容】
{claim}

【关键要素】
- 主体：{subject}
- 行为：{action}
- 数值：{value}
- 时间：{event_time}
- 地点：{location}
- 声明类型：{source_type}

【可选类别】

**主题类别**（必选1-2个）：
- finance: 财经金融（证券、股票、银行、经济）
- technology: 科技互联网（AI、软件、硬件、互联网）
- health: 健康医疗（疾病、药品、医院、疫情）
- politics: 政治时事（政府、政策、国际关系、选举）
- science: 科学学术（研究、实验、学术发现）
- environment: 环境气候（气候变化、污染、自然灾害）
- business: 商业企业（公司、并购、市场、管理）
- education: 教育（学校、政策、考试）
- law: 法律司法（法规、判例、司法机关）
- military: 军事国防（军队、武器、国防政策）

**区域类别**（可选0-2个）：
- usa: 美国相关内容
- china: 中国相关内容
- europe: 欧洲相关内容
- asia: 亚洲其他国家
- global: 全球性话题
- russia: 俄罗斯相关
- middle_east: 中东地区
- latin_america: 拉美地区

**信源性质**（建议选择，优先级从高到低）：
- official: 官方机构（政府部门、监管机构）- 最权威
- news_wire: 新闻通讯社 - 高可信度
- mainstream: 主流媒体 - 一般可信
- academic: 学术期刊 - 适用于科学类
- industry: 行业专业媒体 - 适用于专业话题

【输出要求】
输出JSON格式（务必是合法JSON）：
{{
  "categories": ["类别1", "类别2", "类别3"],
  "reasoning": "选择理由（说明为何选这些类别，50字内）"
}}

【选择原则】
1. 主题类别必选1-2个（最相关的）
2. 如果claim明确涉及某个国家/地区，必须选择对应区域类别
3. 优先推荐official和news_wire（如适用）
4. 总类别数控制在3-5个
5. 如果是财报、监管文件等，务必包含finance+official
6. 如果是药品批准、疫情等，务必包含health+official
7. 如果是科研发现，务必包含science+academic

请直接输出JSON，不要包含markdown代码块标记。
"""


def get_domain_selector_prompt(claim: str, key_elements: dict) -> str:
    """Get domain selector prompt
    
    Args:
        claim: The claim to verify
        key_elements: Key elements extracted from claim
        
    Returns:
        Formatted prompt string
    """
    return DOMAIN_SELECTOR_PROMPT.format(
        claim=claim,
        subject=key_elements.get("subject", "Unknown"),
        action=key_elements.get("action", "Unknown"),
        value=key_elements.get("value", "Unknown"),
        event_time=key_elements.get("event_time", "Unknown"),
        location=key_elements.get("location", "Unknown"),
        source_type=key_elements.get("source_type", "Unknown")
    )

