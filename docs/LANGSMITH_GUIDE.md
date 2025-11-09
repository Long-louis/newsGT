# LangSmith 使用指南

LangSmith 是 LangChain 团队提供的可观测性和调试平台，可以帮助你追踪、调试和优化 LLM 应用。

## 一、注册和获取 API Key

### 1. 注册账号

访问 https://smith.langchain.com/ 注册账号（免费版即可使用）

### 2. 获取 API Key

1. 登录后，点击右上角头像 → **Settings**
2. 在 **API Keys** 部分，点击 **Create API Key**
3. 复制生成的 API Key（格式类似：`lsv2_pt_...`）

### 3. 配置到项目

编辑 `.env` 文件，添加：

```bash
LANGSMITH_API_KEY=你的API密钥
LANGSMITH_PROJECT=newgt-fact-checker
LANGSMITH_TRACING_V2=true
```

## 二、LangSmith 自动追踪

配置完成后，LangSmith 会自动追踪以下内容：

### 自动追踪的内容

1. **LLM 调用**
   - 每次调用 Azure OpenAI 的请求和响应
   - Token 使用量
   - 延迟时间
   - 模型参数

2. **Agent 步骤**
   - Planner（主张提取）
   - Searcher（搜索策略）
   - Ranker（证据排序）
   - Decider（裁决判定）

3. **工具调用**
   - Exa 搜索查询和结果
   - 网页抓取请求
   - 时间解析结果

4. **错误和警告**
   - 所有异常和错误信息
   - 性能警告

## 三、查看追踪数据

### 1. 访问 LangSmith Dashboard

启动服务后，访问 https://smith.langchain.com/

### 2. 查看项目追踪

- 在左侧选择项目：`newgt-fact-checker`
- 你会看到所有 API 调用的追踪记录

### 3. 追踪详情

点击任意追踪记录，可以看到：

```
📋 Trace Overview
├── 输入：用户请求的文本
├── 输出：最终验证结果
└── 执行时间：总耗时

🔍 Steps（步骤详情）
├── Step 1: Planner - 主张提取
│   ├── LLM 调用详情
│   ├── 输入提示词
│   └── 输出结果（提取的主张）
│
├── Step 2: Searcher - 搜索证据
│   ├── Exa 搜索工具调用
│   ├── 搜索查询
│   └── 搜索结果
│
├── Step 3: Ranker - 证据排序
│   └── LLM 排序结果
│
└── Step 4: Decider - 最终判定
    └── LLM 判定结果
```

## 四、调试技巧

### 1. 查看 LLM 输入输出

在追踪详情中，点击任意 LLM 步骤：
- **Input**: 查看发送给模型的完整提示词
- **Output**: 查看模型的原始响应
- **Tokens**: 查看 Token 使用量（输入/输出）

### 2. 检查工具调用

查看工具调用步骤：
- 确认搜索查询是否正确
- 检查返回的结果数量
- 验证 URL 是否可访问

### 3. 性能分析

在 Trace Overview 中：
- **Latency**: 查看每个步骤的耗时
- **Token Usage**: 查看总 Token 消耗
- **Cost**: 估算 API 调用成本

### 4. 错误排查

如果验证失败：
1. 查看错误步骤的详细信息
2. 检查 LLM 返回的 JSON 是否格式正确
3. 查看工具调用是否成功
4. 检查网络请求是否超时

## 五、实际使用示例

### 示例 1：查看一次完整的验证流程

```python
from src.core.agent import create_agent

agent = create_agent()

# 执行验证
result = agent.verify(
    input_text="特斯拉2024年Q1营收达250亿美元",
    depth="standard"
)

# LangSmith 会自动记录这次调用
# 访问 https://smith.langchain.com/ 查看追踪
```

在 LangSmith Dashboard 中，你会看到：

1. **Trace 列表**：显示所有验证请求
2. **点击进入详情**：查看完整的执行流程
3. **每个步骤**：可以展开查看输入输出

### 示例 2：调试特定问题

假设某个主张的判定结果不符合预期：

1. **找到对应的 Trace**
   - 在 LangSmith 中搜索该主张文本
   - 或按时间筛选找到最近的调用

2. **检查 Planner 步骤**
   - 查看是否正确提取了主张
   - 检查关键要素（时间、数值、主体）是否正确识别

3. **检查 Searcher 步骤**
   - 查看搜索查询是否合理
   - 检查是否找到了相关证据
   - 验证白名单域名是否正确应用

4. **检查 Ranker 步骤**
   - 查看证据排序是否合理
   - 检查评分逻辑是否正确

5. **检查 Decider 步骤**
   - 查看最终判定的推理过程
   - 检查置信度是否合理

### 示例 3：优化提示词

通过 LangSmith 可以看到：
- 哪些提示词产生了好的结果
- 哪些提示词需要改进
- Token 使用量是否合理

修改 `src/config/prompts.py` 中的提示词后，在 LangSmith 中对比新旧版本的追踪结果。

## 六、高级功能

### 1. 创建数据集

在 LangSmith 中可以创建测试数据集：
- 上传测试用例（真实新闻、虚假新闻）
- 标注期望的判定结果
- 批量运行验证并对比结果

### 2. 评估和评分

- 对比不同提示词版本的效果
- 评估准确率、召回率等指标
- 识别需要改进的场景

### 3. 监控和告警

- 设置 Token 使用量告警
- 监控错误率
- 跟踪性能指标

## 七、常见问题

### Q: 为什么看不到追踪数据？

**A:** 检查以下几点：
1. `.env` 文件中是否配置了 `LANGSMITH_API_KEY`
2. `LANGSMITH_TRACING_V2=true` 是否设置
3. API Key 是否有效（在 LangSmith 网站验证）
4. 网络连接是否正常

### Q: 追踪数据会保存多久？

**A:** 
- 免费版：保存 7 天
- 付费版：可自定义保存时间

### Q: 如何禁用 LangSmith 追踪？

**A:** 
- 删除 `.env` 中的 `LANGSMITH_API_KEY`
- 或设置 `LANGSMITH_TRACING_V2=false`

### Q: 追踪会影响性能吗？

**A:** 
- 影响很小（<5% 延迟）
- 追踪是异步进行的
- 如果担心性能，可以在生产环境选择性启用

## 八、最佳实践

### 1. 项目命名

使用有意义的项目名称：
```bash
LANGSMITH_PROJECT=newgt-fact-checker-dev  # 开发环境
LANGSMITH_PROJECT=newgt-fact-checker-prod  # 生产环境
```

### 2. 定期检查

- 每天查看一次追踪数据
- 关注错误率和异常情况
- 优化高 Token 消耗的提示词

### 3. 版本对比

- 修改提示词后，在 LangSmith 中对比新旧版本
- 记录改进效果
- 建立最佳实践文档

## 九、快速开始检查清单

- [ ] 注册 LangSmith 账号
- [ ] 获取 API Key
- [ ] 配置到 `.env` 文件
- [ ] 启动服务：`uv run run_server.py`
- [ ] 执行一次 API 调用
- [ ] 访问 https://smith.langchain.com/ 查看追踪
- [ ] 探索追踪详情，熟悉界面

## 十、参考资源

- LangSmith 官方文档：https://docs.smith.langchain.com/
- LangSmith Dashboard：https://smith.langchain.com/
- LangChain 文档：https://python.langchain.com/

---

**提示**：LangSmith 是调试和优化 LLM 应用的强大工具，强烈建议在开发阶段启用它！

