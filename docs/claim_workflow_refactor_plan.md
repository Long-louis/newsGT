**概述**
- 将 `FactCheckAgent` 精简为核心 LangGraph 流程：`initialize_claim → execute_search → (deep 时 cluster+reputation) → validate_evidence → finalize_verdict`。只运行单轮搜索，但保留动态域名白名单与声誉更新。
- 暂停 ranker/decider/guard 依赖，并以静态规则校验代替 guard；保证日志覆盖检索、聚类、校验、裁决各阶段，便于深度调试。
- 在保持 LangGraph 框架与对外 API 基本形态的前提下，确认前端依赖字段并适度调整输出结构。

**需求清单**
- 必须：`ClaimVerificationState` 含 claim、depth、return_trace、fingerprint、evidence_cards、trace_payload、dynamic_trusted_domains、evidence_validation、cluster结果、final_verdict 等核心字段；移除多轮搜索/决策历史等冗余状态。
- 搜索：单轮执行，继续支持动态域名评估、trace 记录、详细日志。
- deep 模式：执行证据聚类和源站声誉更新；普通模式跳过。
- 验证：实现静态规则（如证据数量、来源独立性、发布时间、URL 完整性等），不允许默认通过；出错必须记录在 state 与日志中。
- 外部接口：`verify` 返回结构可微调，但需先确认前端使用的字段，必要时提供兼容层。
- 日志：关键节点使用结构化日志（成功/失败、统计指标、异常详情）；trace payload 继续包含搜索与验证细节。
- 不保留未来扩展钩子；暂不考虑多轮恢复逻辑。

**实施步骤**
- **字段整理**：梳理 `ClaimVerificationState` 的真实使用，列出保留字段与待删除字段；更新 state.py 并同步所有引用。
- **重建图结构**：在 graph_builder.py 注册最小节点集，并通过条件边实现 deep 模式的聚类/声誉分支；删除未使用节点及路由。
- **精简节点实现**：
  - `SearchNodesMixin`：去除计划/扩展逻辑，集中到 `_execute_search_node` 完成单轮搜索、动态域名合并、trace 填写与日志。
  - `ValidationNodesMixin`：实现静态校验规则（最小证据、独立来源、URL/时间合法性等），将失败原因写入 `validation_issues` 与日志；移除 guard 调用。
  - `VerdictNodesMixin`：直接依赖证据与聚类结果生成 verdict；保留声誉更新调用，删除辩论/排名逻辑。
  - `cluster_evidence`、`update_source_reputation`：仅在 deep 分支执行，确保依赖的数据结构（例如 evidence_cards）在单轮搜索后可用。
- **整理 orchestrator**：调整 `FactCheckAgent` 依赖注入，移除 ranker/decider/guard；更新 `_create_node_handlers` 与 `verify`、`_run_claim_graph`，确保深度判断和 trace 聚合按新流程运行。
- **API 与前端联动**：扫描 front-end 资源确认依赖字段；若输出字段变动（如移除 `decision_history`），同步前端调用或提供兼容字段。
- **日志与 trace**：统一日志格式（阶段 emoji/标签、核心指标、错误详情）；trace payload 至少包含搜索步骤、静态验证结果、聚类摘要（deep 时）。
- **测试与文档**：更新/新增测试覆盖单轮搜索、静态校验失败路径、deep 模式聚类与声誉更新；运行 `pytest`、示例脚本；更新相关文档描述新流程与日志策略。

**测试建议**
- `pytest`：重点覆盖 test_search_plan.py（如需调整）、test_claim_initializer.py、新增验证规则和 deep 模式聚类测试。
- 手动脚本：运行 simple_usage.py、`echo_chamber_usage.py` 验证输出字段、trace、日志。
- 深度日志检查：针对成功/失败案例观察 Loguru 日志，确认静态校验的错误明细、动态域名和声誉更新日志完整。
- 前端：若 API 字段有调整，运行前端测试或手动验证页面。
