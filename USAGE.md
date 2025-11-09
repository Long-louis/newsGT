# 使用指南

## 快速开始

### 1. 环境配置

首先，复制环境变量模板并配置你的API密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入以下必需的配置：

```bash
# Azure OpenAI（必需）
AZURE_OPENAI_ENDPOINT=https://gpt.yunstorm.com/
AZURE_OPENAI_API_KEY=你的密钥
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Exa AI（必需）
EXA_API_KEY=你的Exa密钥

# LangSmith（可选，用于调试）
LANGSMITH_API_KEY=你的LangSmith密钥
LANGSMITH_PROJECT=newgt-fact-checker
LANGSMITH_TRACING_V2=true
```

#### 获取API密钥

1. **Azure OpenAI**: 已提供端点，联系管理员获取密钥
2. **Exa AI**: 访问 https://exa.ai 注册账号并获取API密钥
3. **LangSmith**: 访问 https://smith.langchain.com 注册（可选）

### 2. 启动API服务

```bash
python run_server.py
```

服务启动后，你会看到：

```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

访问 http://localhost:8000/docs 查看交互式API文档。

### 3. 第一次API调用

使用curl测试：

```bash
curl -X POST "http://localhost:8000/api/v1/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "input": "世界卫生组织总部位于瑞士日内瓦",
    "depth": "quick"
  }'
```

或使用Python：

```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/verify",
    json={
        "input": "世界卫生组织总部位于瑞士日内瓦",
        "depth": "quick"
    }
)

result = response.json()
print(f"可信度: {result['overall_credibility']}")
```

## API端点

### POST /api/v1/verify

验证输入文本中的事实主张。

**请求参数：**

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| input | string | 是 | 要验证的新闻文本 |
| language | string | 否 | 语言代码（zh/en/auto），默认auto |
| depth | string | 否 | 搜索深度（quick/standard/deep），默认standard |
| return_trace | boolean | 否 | 是否返回完整追踪（plan/execute/evaluate/validate/verdict），默认false |

**响应字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| request_id | string | 请求唯一标识 |
| processing_time | float | 处理时间（秒） |
| overall_credibility | float | 整体可信度（0-1） |
| claims | array | 主张列表及判定结果 |

**判定结果（verdict）：**

- `supported`: 有充分证据支持
- `contradicted`: 有充分证据反驳
- `unverified`: 无法找到足够证据
- `disputed`: 存在相互矛盾的证据

### GET /api/v1/sources

查看白名单配置。

### GET /health

健康检查端点。

## 使用场景

### 场景1：新闻真实性验证

验证一条新闻的真实性：

```python
from src.core.agent import create_agent

agent = create_agent()

news_text = """
特斯拉公司宣布其2023年第四季度汽车交付量达到484,507辆，
创下单季度交付量新高。
"""

result = agent.verify(
    input_text=news_text,
    depth="standard"
)

for claim in result['claims']:
    print(f"主张: {claim['claim']}")
    print(f"判定: {claim['verdict']}")
    print(f"置信度: {claim['confidence']:.2%}")
    print(f"依据: {claim['reasoning']}\n")
```

### 场景2：批量验证

对多条新闻进行批量验证：

```python
import requests

news_list = [
    "美联储宣布维持利率不变",
    "某公司将投资1000亿美元建设新工厂",
    "研究表明每天喝8杯水有益健康"
]

results = []
for news in news_list:
    response = requests.post(
        "http://localhost:8000/api/v1/verify",
        json={"input": news, "depth": "quick"}
    )
    results.append(response.json())

# 分析结果
for i, result in enumerate(results):
    print(f"{news_list[i]}: 可信度 {result['overall_credibility']:.2f}")
```

### 场景3：深度调查

对重要新闻进行深度验证，包含完整追踪：

```python
result = agent.verify(
    input_text="重要新闻内容",
    depth="deep",  # 使用深度模式
    return_trace=True  # 返回完整追踪
)

# 查看搜索过程（plan / execute / evaluate / validate / verdict）
for entry in result['claims'][0]['search_trace']['steps']:
    print(entry)

# 查看护栏与裁决验证
print(result['claims'][0]['search_trace']['evidence_validation'])
print(result['claims'][0]['search_trace']['verdict_validation'])
```

## 最佳实践

### 1. 选择合适的搜索深度

- **quick** (快速)：适用于简单事实、初步筛选
  - 时间：3-5秒
  - 成本：低
  - 准确率：中等

- **standard** (标准)：适用于大多数场景
  - 时间：15-30秒
  - 成本：中等
  - 准确率：高

- **deep** (深度)：适用于重要新闻、需要全面验证
  - 时间：30-60秒
  - 成本：高
  - 准确率：最高

### 2. 理解置信度

- **0.8-1.0**：高度可信，有强有力的多源证据
- **0.6-0.8**：较为可信，有一定证据支持
- **0.4-0.6**：存在疑点，证据不足或质量一般
- **0.0-0.4**：不可信，缺乏证据或有相互矛盾的证据

### 3. 处理不同类型的输入

**适合验证的内容：**
- 具体的事实陈述（时间、地点、人物、数字）
- 公司公告、财务数据
- 政府政策、官方声明
- 科学研究结果

**不适合验证的内容：**
- 纯粹的观点和评论
- 未来的预测和推测
- 无法公开验证的私人信息
- 主观感受和情感表达

### 4. 性能优化建议

```python
# 1. 批量处理时使用quick模式初筛
initial_results = [
    verify(text, depth="quick") 
    for text in news_list
]

# 2. 对可疑内容使用standard/deep进一步验证
suspicious = [
    r for r in initial_results 
    if r['overall_credibility'] < 0.6
]

detailed_results = [
    verify(r['input'], depth="deep")
    for r in suspicious
]

# 3. 利用缓存，避免重复验证相同内容
```

## 自动化测试

```bash
python -m pytest tests/test_search_plan.py tests/test_claim_initializer.py
```

- `test_search_plan.py` 验证搜索规划解析与回退逻辑
- `test_claim_initializer.py` 覆盖 Claim 指纹与护栏初始化

更多测试说明见 [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md)。

## 日志与追踪

- **结构化日志**：`logs/fact_checker.log` 与 `logs/fact_checker.json` 会按节点记录搜索计划、执行批次、评估指标、护栏结论、mini-debate 结果
- **Trace Payload**：`return_trace=true` 时，响应中的 `search_trace`/`trace_payload` 将包含 plan/evaluate/validate/verdict 全链路状态
- **决策历史**：`decision_history` 字段显示每次计划、执行、评估、验证、辩论的关键决策

## 故障排查

### 问题：服务启动失败

检查清单：
1. 是否已配置 `.env` 文件？
2. API密钥是否正确？
3. 依赖是否完整安装？（运行 `uv sync`）

### 问题：验证速度慢

可能原因：
1. 使用了deep模式（改用standard或quick）
2. 网络连接慢
3. 目标网站响应慢

### 问题：返回"unverified"

可能原因：
1. 输入内容过于模糊或主观
2. 没有可靠来源报道此事件
3. 事件过于近期，尚无权威报道
4. 白名单未覆盖相关领域

解决方案：
- 尝试更具体的描述
- 扩展白名单配置
- 使用deep模式进行更全面搜索

### 问题：判定与预期不符

调试步骤：
1. 启用 `return_trace=True` 查看详细过程
2. 检查找到的证据源是否相关
3. 查看LangSmith追踪（如已配置）
4. 考虑主张的时效性和表述方式

#### 使用 LangGraph Studio 可视化调试

LangGraph Studio 是一个强大的可视化调试工具，让你能够实时观察 Agent 的执行流程。

**快速启动（推荐）：**

```bash
./start_studio.sh
```

**手动启动：**

1. 安装 CLI（一次即可）：
   ```bash
   uv pip install langgraph-cli
   ```

2. 确保 `.env` 中的配置已填写完毕：
   - `AZURE_OPENAI_ENDPOINT`
   - `AZURE_OPENAI_API_KEY`
   - `EXA_API_KEY`
   - `LANGSMITH_API_KEY`（可选）

3. 启动调试服务：
   ```bash
   uv run langgraph dev --port 8123
   ```

4. 浏览器访问 `http://127.0.0.1:8123`

**Studio 功能特性：**

- 📊 **可视化图结构**：查看完整的 Agent 工作流图
- 🔍 **节点级调试**：实时查看每个节点的输入输出
- 📸 **状态快照**：检查任意时刻的状态变化
- ⏱️ **执行时间线**：分析性能瓶颈
- 🔄 **实时重载**：代码修改后自动更新
- 🎯 **交互式测试**：在 UI 中直接输入测试数据

**配置文件说明：**

项目中的 `langgraph.json` 定义了 Studio 的配置：

```json
{
  "dependencies": ["."],
  "graphs": {
    "fact_checker": "./src/api/studio.py:graph"
  },
  "env": ".env",
  "python_version": "3.11"
}
```

**调试工作流：**

1. 在 Studio UI 中输入测试文本
2. 观察 Agent 的执行路径
3. 检查每个节点的决策逻辑
4. 查看搜索步骤和证据收集过程
5. 分析最终判决的生成过程

**与 LangSmith 集成：**

- LangGraph Studio 可以与 LangSmith Trace 配合使用
- Studio 提供实时可视化，LangSmith 保存历史追踪
- 在 Studio 中运行的任务会自动记录到 LangSmith（如已配置）

**常见问题：**

Q: Studio 启动失败？
A: 检查 `.env` 文件配置，确保所有必需的 API 密钥已填写

Q: 看不到节点详情？
A: 确保点击了执行按钮，并等待执行完成

Q: 如何调试特定节点？
A: 在 Studio 中点击节点，查看输入/输出状态

## 进阶用法

### 自定义白名单

编辑 `src/config/sources.json`：

```json
{
  "tier1_official": {
    "domains": [
      "your-trusted-domain.gov"
    ]
  }
}
```

### 调整提示词

编辑 `src/config/prompts.py` 中的提示词模板以优化特定领域的表现。

### 集成到现有系统

```python
# 作为库使用
from src.core.agent import create_agent

class YourNewsSystem:
    def __init__(self):
        self.fact_checker = create_agent()
    
    def process_news(self, news_item):
        # 先进行事实核查
        verification = self.fact_checker.verify(
            input_text=news_item['content'],
            depth="quick"
        )
        
        # 根据可信度决定处理方式
        if verification['overall_credibility'] > 0.7:
            self.publish(news_item)
        else:
            self.flag_for_review(news_item, verification)
```

## 核心流程概览

1. **Initialize Claim**：解析主张指纹，确认可验证性并设置搜索轮次/时间预算
2. **Plan Search**：LLM 在受限工具集内生成 ≤3 步搜索计划并写入决策历史
3. **Execute Search**：异步并发执行批次搜索，将结果归一化为 `EvidenceCard`
4. **Evaluate Results**：依据双证据、时间、错误指标选择 {continue | expand | finalize}
5. **Finalize Search & Validate**：去重合并证据、执行护栏校验，不满足则回退或转人工
6. **Generate Verdict**：输出 verdict/confidence/sources/diff_summary，冲突触发 mini-debate
7. **Finalize Output**：返回符合 JSON schema 的裁决结果与完整 trace

## 限制与注意事项

1. **成本**：每次验证会调用多次LLM API和搜索API
2. **速率限制**：同一域名请求间隔≥1秒
3. **语言**：主要针对中文和英文优化
4. **时效性**：依赖搜索引擎索引，最新事件可能无法及时验证
5. **覆盖范围**：白名单未覆盖的领域可能返回unverified

## 获取帮助

- 查看详细文档：README.md
- 运行示例代码：`python examples/simple_usage.py`
- 运行测试：`python tests/manual_test.py`
- 查看API文档：http://localhost:8000/docs

## 反馈与贡献

欢迎通过GitHub Issues提交问题和建议！

