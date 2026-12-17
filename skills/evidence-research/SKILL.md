---
name: evidence-research
description: >
  先广搜再精读，产出带出处的事实简报，区分原文、推断与不确定。
  【何时调用】需要从文档、规范或历史记录查证事实与口径时。
  【何时不调用】问题不依赖文档，或需要实时指标与代码结构时。
version: 0.1.0
allowed-tools: search_text, read_lines
triggers: 查证, 文档, 口径, 依据, research, docs
---

1. 用 `search_text` 对 2~3 组同义关键词广搜，记录全部命中文件。
2. 对命中最多或最权威的片段用 `read_lines` 精读，摘录原文与行号。
3. 简报结构：结论 → 证据（文件:行号 + 原文）→ 推断 → 不确定与缺失项。
