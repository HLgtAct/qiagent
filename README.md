QiAgent

QiAgent 是一个 Python 异步多 Agent 运行时，包含通用执行循环、主从多 Agent 编排、Durable 会话层、取消与算力回收、共享黑板、Skill / 流程记忆、全链路 Tracing 与评测闭环。

核心运行时不依赖第三方库；`observability` 追踪层使用 `pydantic`，`mcp_tools` 服务需要可选的 `mcp` SDK。

## 主要能力

- **通用执行内核**：`AgentHarness` 负责 LLM / 工具回合编排、工具并行或串行执行、steering / follow-up 队列与 Hook 扩展点。
- **主从多 Agent**：子 Agent 作为工具派发，支持隔离上下文、深度/超时/预算/权限约束、结构化结果信封、嵌套派发与工作流引擎。
- **Durable 会话运行时**：Session / Thread / Turn 状态机，租约 + fencing epoch 管理执行权，检查点与工具意图 WAL 支持崩溃恢复，事件游标与快照支持断线重放。
- **取消与算力回收**：跨进程取消由 watcher 转成本地任务中断，LLM 与工具派发前设检查点，`cancel_event` 透传到工具，租约丢失自取消。
- **共享黑板与记忆**：Redis 共享黑板（含内存/Fake 与降级实现）、引用水合、事件折叠；Skill 装配与流程记忆检索骨架。
- **观测与评测**：基于 `contextvars` 的 Trace/Span 追踪，以及指标聚合、失败归因、判官 Kappa 准入、统计检验、用户仿真与线上回流闭环。

## 目录结构

```text
muti_agent/
  core/               LLMProvider 协议、模型、配置、权限、工具契约、事件总线
  harness/            通用 AgentHarness 循环、Hook、工具适配、压缩桥接
  runtime/            主从直接编排、子 Agent 派发、后台运行、工作区只读工具
  orchestration/      WorkflowEngine 与工作流规格
  session/            Durable 会话层：Turn 状态机、租约、Intent WAL、重放、取消回收
  blackboard/         Redis 共享黑板、引用水合、轨迹
  skills/             Skill 加载与工具面装配
  procedural_memory/  流程记忆提取、检索、升格
  agents/             Agent 定义加载、注册、启动校验
agents/               内置 Agent 定义（scout / researcher / reviewer / worker / oracle）
skills/               Skill 资产
mcp_tools/            只读 MCP 工具 Server
observability/        tracing 与 evals
agent_memory/         记忆压缩、提取、召回与探针
old/                  早期参考骨架
qiagentDocs/          设计博客与学习笔记
tests/                unittest 测试
```

## 快速开始

要求 Python 3.11+（当前在 Python 3.14 验证）。

```bash
# 全量测试
python -m unittest discover -s tests -p "test_*.py"

# 会话层：断线重放、意图 WAL、人工对账恢复
python -m muti_agent.session.demo

# 多 Agent：主 Agent 并行派发子 Agent 并汇总
python -m muti_agent.runtime.demo

# 共享黑板（进程内 FakeRedis）
python -m muti_agent.blackboard.demo

# 评测闭环
cd observability && python -m evals.advanced_demo
```

接入真实模型只需实现 `LLMProvider.complete(...)` 并返回 `LLMResponse`（含 `content`、`tool_calls`、`usage`）；仓库自带 `ScriptedLLM` 用于确定性演示与测试。

参考声明

本项目的部分机制设计参考了 **pi-mono（pimono）** 与 **pi-subagents-main（pi-subagents）** 的开源实现与公开资料，特此致谢。
