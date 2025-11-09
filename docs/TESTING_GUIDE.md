# 测试文件使用指南

## 文件说明

### 1. `test_cases.py` - 测试用例定义文件

这是一个**数据文件**，包含各种类型的测试用例：
- ✅ 真实新闻（TRUE_NEWS_CASES）
- ❌ 虚假新闻（FALSE_NEWS_CASES）
- ❓ 无法验证的声明（UNVERIFIABLE_CASES）
- 💭 观点陈述（OPINION_CASES）
- 🔀 复杂混合案例（COMPLEX_CASES）

**作用**：提供测试数据，不直接执行

### 2. `manual_test.py` - 手动测试脚本

这是一个**可执行的测试脚本**，用于：
- 直接调用 Agent 核心功能（**不需要启动服务器**）
- 运行 `test_cases.py` 中定义的测试用例
- 交互式选择测试类别
- 显示详细的测试结果

## 使用方法

### 方式一：运行手动测试脚本（推荐）

**不需要启动服务器！** 直接运行：

```bash
uv run python tests/manual_test.py
```

**交互式菜单**：
```
Available test categories:
  1. True news (verifiable facts)
  2. False news (fabricated claims)
  3. Unverifiable claims
  4. Opinion statements
  5. Complex mixed claims
  6. All test cases

Select category (1-6) or press Enter for quick test:
```

**快速测试**：直接按 Enter，会运行第一个测试用例

**选择类别**：输入 1-6 选择对应的测试类别

### 方式二：在代码中使用测试用例

```python
from tests.test_cases import (
    ALL_TEST_CASES,
    TRUE_NEWS_CASES,
    get_test_case_by_id,
    get_test_cases_by_type
)

# 获取所有测试用例
all_cases = ALL_TEST_CASES

# 获取特定类型的用例
true_cases = get_test_cases_by_type("true")

# 根据ID获取用例
case = get_test_case_by_id("true_001")
print(case["text"])
```

### 方式三：通过 API 测试（需要启动服务器）

如果需要通过 API 测试：

1. **启动服务器**：
   ```bash
   uv run run_server.py
   ```

2. **使用 curl 测试**：
   ```bash
   curl -X POST "http://localhost:8000/api/v1/verify" \
     -H "Content-Type: application/json" \
     -d '{
       "input": "2024年1月，特斯拉宣布其第四季度交付量达到48.45万辆电动汽车",
       "depth": "quick"
     }'
   ```

3. **使用 Python 测试**：
   ```python
   import requests
   from tests.test_cases import TRUE_NEWS_CASES
   
   # 使用测试用例
   test_case = TRUE_NEWS_CASES[0]
   
   response = requests.post(
       "http://localhost:8000/api/v1/verify",
       json={"input": test_case["text"], "depth": "quick"}
   )
   
   result = response.json()
   print(f"Verdict: {result['claims'][0]['verdict']}")
   ```

## 对比：手动测试 vs API 测试

| 特性 | manual_test.py | API 测试 |
|------|----------------|----------|
| 需要启动服务器 | ❌ 不需要 | ✅ 需要 |
| 执行速度 | 更快（直接调用） | 稍慢（HTTP开销） |
| 调试方便性 | ✅ 更直观 | 需要查看日志 |
| 适合场景 | 开发调试 | 集成测试、生产环境 |
| LangSmith追踪 | ✅ 支持 | ✅ 支持 |

## 实际使用示例

### 示例 1：快速测试单个用例

```bash
# 运行脚本，直接按 Enter
uv run python tests/manual_test.py
# 选择: (直接按Enter)
```

### 示例 2：测试所有真实新闻

```bash
uv run python tests/manual_test.py
# 选择: 1
```

### 示例 3：测试所有用例

```bash
uv run python tests/manual_test.py
# 选择: 6
```

### 示例 4：自定义测试脚本

创建 `tests/my_test.py`：

```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.agent import create_agent
from tests.test_cases import get_test_case_by_id

# 初始化 Agent
agent = create_agent()

# 测试特定用例
test_case = get_test_case_by_id("true_001")

result = agent.verify(
    input_text=test_case["text"],
    depth="standard"
)

print(f"Verdict: {result['claims'][0]['verdict']}")
print(f"Confidence: {result['claims'][0]['confidence']}")
```

运行：
```bash
uv run python tests/my_test.py
```

## 测试输出说明

运行 `manual_test.py` 会显示：

```
================================================================================
Test Case: true_001
Description: Verifiable company announcement with specific numbers
================================================================================

Input Text:
2024年1月，特斯拉宣布其第四季度交付量达到48.45万辆电动汽车

Expected Verdict: supported

────────────────────────────────────────────────────────────────────────────────

✓ Processing completed in 12.34s
  Overall Credibility: 0.85
  Claims Found: 1

  Claim 1:
    Text: 2024年1月，特斯拉宣布其第四季度交付量达到48.45万辆电动汽车...
    Verdict: supported
    Confidence: 0.85
    Evidence: 3 sources
    Top Source: Tesla Q4 2023 Delivery Report
```

## 常见问题

### Q: 为什么 manual_test.py 不需要启动服务器？

**A:** 因为它直接导入并调用 `create_agent()`，绕过了 FastAPI 层，直接使用 Agent 核心功能。这样更快，更适合开发和调试。

### Q: 什么时候用 manual_test.py，什么时候用 API？

**A:**
- **开发阶段**：用 `manual_test.py`，快速迭代和调试
- **集成测试**：用 API，测试完整流程
- **生产环境**：用 API，通过 HTTP 调用

### Q: 如何添加新的测试用例？

**A:** 编辑 `tests/test_cases.py`，在对应的列表中添加：

```python
TRUE_NEWS_CASES = [
    {
        "id": "true_004",  # 新的ID
        "text": "你的测试文本",
        "expected_verdict": "supported",
        "description": "测试描述"
    },
    # ... 其他用例
]
```

### Q: 测试用例中的 expected_verdict 有什么用？

**A:** 目前主要用于文档说明，你可以：
1. 手动对比实际结果和期望结果
2. 未来可以扩展为自动化断言测试

## 总结

- ✅ **`test_cases.py`**：测试数据定义文件
- ✅ **`manual_test.py`**：直接测试脚本，**不需要启动服务器**
- ✅ **API 测试**：需要启动服务器，适合集成测试

**推荐工作流**：
1. 开发时用 `manual_test.py` 快速测试
2. 功能稳定后用 API 进行集成测试
3. 生产环境通过 API 提供服务

