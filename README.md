# AI Fact Checker Agent

一个基于AI的新闻可信性验证系统，通过多步增强搜索策略追溯信息源头，交叉验证新闻真实性。

## 核心特性

- 🧠 **受限自治 LangGraph 流程**：初始化主张 → 搜索规划 → 异步并发检索 → 结果评估 → 证据验证 → 裁决 & 冲突辩论
- 🔍 **智能搜索规划**：LLM 在受限工具集（Exa、Searx、Social Seed）内生成≤3步搜索计划
- ⚡ **并发搜索引擎**：最多三工具批次异步执行、5秒超时、来源去重与分层打分
- 🛡️ **强约束护栏**：双证据规则、轮次与时间预算、验证失败自动回退/人工复核
- ⚖️ **裁决 & Mini-Debate**：证据冲突触发裁决辩论分支，输出 verdict/confidence/sources/diff_summary
- 📒 **全链路可观测性**：决策历史、trace_payload、结构化日志覆盖全部节点

## 工作流总览

1. **Initialize Claim**：抽取指纹要素、设定搜索轮次/时间预算、标记不可验证主张
2. **Plan Search**：LLM 在受限工具集内生成 ≤3 步搜索计划并写入决策历史
3. **Execute Search**：批次并发调用搜索工具，生成结构化 `EvidenceCard` 与追踪日志
4. **Evaluate Results**：基于双证据规则、轮次/时间/错误指标决定 {continue | expand | finalize}
5. **Finalize & Validate**：去重汇总证据、执行护栏校验，不满足即回退或转人工
6. **Generate Verdict**：按证据差异生成 verdict/confidence/sources；冲突触发 mini-debate
7. **Finalize Output**：输出符合 schema 的 JSON，附带完整 trace 与决策历史

## 技术架构

```
├── src/
│   ├── core/          # 核心业务逻辑
│   │   ├── agent.py            # LangGraph 主流程（初始化/规划/执行/验证/裁决）
│   │   ├── claim_initializer.py# Claim 指纹解析与预算管理
│   │   ├── search_plan.py      # 受限工具搜索规划器
│   │   ├── models.py           # EvidenceCard / SearchPlanStep 等数据模型
│   │   ├── planner.py          # 主张提取
│   │   ├── searcher.py         # 搜索执行策略
│   │   ├── ranker.py           # 证据排序
│   │   ├── decider.py          # 裁决器
│   │   └── guard.py            # 风控护栏
│   ├── tools/         # LangChain工具
│   │   ├── exa_search.py  # Exa AI搜索
│   │   └── web_fetch.py   # 网页抓取
│   ├── api/           # FastAPI接口
│   └── config/        # 配置管理
│       ├── settings.py
│       ├── prompts.py
│       └── sources.json   # 白名单
```

## 安装

### 前置要求

- Python 3.11+
- uv (Python包管理器)

### 安装步骤

1. 克隆仓库：
```bash
git clone <repository-url>
cd newgt
```

2. 使用uv安装依赖（已自动完成）：
```bash
uv sync
```

3. 配置环境变量：
```bash
cp .env.example .env
# 编辑 .env 文件，填入你的API密钥
```

需要配置的环境变量：
- `AZURE_OPENAI_ENDPOINT`: Azure OpenAI端点
- `AZURE_OPENAI_API_KEY`: Azure OpenAI API密钥
- `EXA_API_KEY`: Exa AI API密钥（注册地址：https://exa.ai）
- `LANGSMITH_API_KEY`: LangSmith API密钥（可选，用于调试）

## 快速开始

### 启动API服务

```bash
uv run run_server.py
```

或者直接使用 uvicorn：

```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

服务将在 `http://localhost:8000` 启动。

访问API文档：`http://localhost:8000/docs`

### API使用示例

#### 1. 验证新闻可信性

```bash
curl -X POST "http://localhost:8000/api/v1/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "input": "特斯拉2024年第一季度营收达到250亿美元",
    "depth": "standard",
    "return_trace": false
  }'
```

#### 2. 响应示例

```json
{
  "request_id": "uuid-string",
  "processing_time": 25.3,
  "overall_credibility": 0.85,
  "claims": [
    {
      "claim": "特斯拉2024年第一季度营收达到250亿美元",
      "verdict": "supported",
      "confidence": 0.85,
      "evidence_summary": "多个权威来源确认此数据",
      "key_sources": [
        {
          "url": "https://sec.gov/...",
          "title": "Tesla Q1 2024 Financial Results",
          "quote": "Revenue reached $25.0 billion in Q1 2024...",
          "tier": "tier1_official"
        }
      ],
      "reasoning": "来自SEC官方文件的直接证据",
      "caveats": []
    }
  ],
  "metadata": {
    "depth": "standard",
    "claims_analyzed": 1
  }
}
```

### 自动化测试

```bash
python -m pytest tests/test_search_plan.py tests/test_claim_initializer.py
```

- `tests/test_search_plan.py`：验证 LLM 搜索规划解析与回退逻辑
- `tests/test_claim_initializer.py`：验证 Claim 指纹与预算初始化的护栏

更多端到端示例与自测脚本见 [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md)。

### 手动测试

运行内置测试用例（**不需要启动服务器**）：

```bash
uv run python tests/manual_test.py
```

**详细测试指南**：查看 [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md)

测试脚本会提供交互式菜单，可以选择：
- 真实新闻测试
- 虚假新闻测试
- 无法验证的声明测试
- 观点陈述测试
- 复杂混合案例测试

## 搜索深度选项

- **quick** (快速模式)：执行前2步搜索，3-5秒完成
- **standard** (标准模式)：执行前4步搜索，15-30秒完成
- **deep** (深度模式)：执行完整5步搜索，30-60秒完成

## 白名单配置

白名单位于 `src/config/sources.json`，包含4个层级：

- **tier1_official** (评分1.0)：政府机构、国际组织官方网站
- **tier2_wire** (评分0.95)：国际知名通讯社
- **tier3_major** (评分0.85)：主流新闻媒体
- **tier4_specialized** (评分0.75)：专业媒体、学术期刊

当前包含65+个权威域名。

## 判定标准

- **supported** (支持)：≥2个独立tier1/tier2来源一致确认，或1个tier1官方文件
- **contradicted** (反驳)：≥2个独立tier1/tier2来源一致否认
- **disputed** (存在争议)：存在tier1/tier2来源的相互矛盾证据
- **unverified** (无法验证)：未找到足够tier1/tier2来源

## 开发说明

### 项目结构

- `src/core/`: 核心业务逻辑，包含完整的fact-checking工作流
- `src/tools/`: LangChain工具封装，提供搜索和抓取能力
- `src/api/`: FastAPI应用和路由定义
- `src/config/`: 配置文件和提示词模板
- `tests/`: 测试用例和测试脚本

### 扩展白名单

编辑 `src/config/sources.json`，添加新的域名到相应层级：

```json
{
  "tier1_official": {
    "domains": [
      "sec.gov",
      "your-new-official-domain.gov"
    ]
  }
}
```

服务支持热更新，无需重启。

### 自定义提示词

编辑 `src/config/prompts.py` 中的提示词模板。

## 调试工具

- 📄 **结构化日志**：`logs/fact_checker.log` / `logs/fact_checker.json` 按节点记录搜索计划、执行批次、评估指标、护栏结果与最终裁决
- 📬 **Trace Payload**：调用 `return_trace=true` 可直接获取 `trace_payload`（plan / execute / evaluate / validate / verdict）全量状态

### LangGraph Studio 可视化调试

LangGraph Studio 提供强大的可视化调试能力：

```bash
# 快速启动
./start_studio.sh

# 或手动启动
uv pip install langgraph-cli
uv run langgraph dev --port 8123
```

访问 `http://127.0.0.1:8123` 即可使用可视化界面：

- 📊 查看完整的 Agent 工作流图
- 🔍 实时观察每个节点的执行
- 📸 检查状态快照和数据流
- ⏱️ 分析执行时间线和性能
- 🎯 交互式测试和调试

### LangSmith追踪

启用LangSmith追踪后，每次API调用会生成追踪链接，包含：
- 每个Agent步骤的输入输出
- LLM调用详情
- 搜索过程记录
- 错误和警告

**详细使用指南**：查看 [docs/LANGSMITH_GUIDE.md](docs/LANGSMITH_GUIDE.md)

### 快速启用

1. 访问 https://smith.langchain.com/ 注册账号
2. 获取 API Key（Settings → API Keys）
3. 在 `.env` 中添加：
   ```bash
   LANGSMITH_API_KEY=你的API密钥
   LANGSMITH_PROJECT=newgt-fact-checker
   LANGSMITH_TRACING_V2=true
   ```
4. 重启服务，追踪将自动开始

### 调试工具

- 📄 **结构化日志**：`logs/fact_checker.log` / `logs/fact_checker.json` 记录每个节点的计划、执行批次、评估指标、护栏结论与最终裁决，便于离线复盘
- 📦 完整 trace 亦可通过 API `return_trace=true` 获取

## 性能指标

- 单个主张核查时间（standard模式）：≤30秒
- API端到端响应时间：≤45秒
- 白名单命中率：≥75%
- 裁决准确率：≥85%（基于真实新闻测试）

## 注意事项

1. **API密钥安全**：请勿将 `.env` 文件提交到git仓库
2. **速率限制**：同一域名请求间隔≥1秒，避免被封禁
3. **缓存机制**：URL内容24小时内自动复用，减少重复请求
4. **成本控制**：每次验证会调用多次LLM和搜索API，注意成本

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！

## 联系方式

如有问题，请通过GitHub Issues联系。
