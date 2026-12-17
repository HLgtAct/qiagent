---
name: code-review
description: >
  按正确性、测试、复杂度、可观测性四个维度做只读评审，输出 P0/P1/P2 分级问题。
  【何时调用】需要独立审查代码差异、方案或结论时。
  【何时不调用】需要修改文件或只要一份总结时。
version: 0.1.0
allowed-tools: read_lines, search_text, query_spans
triggers: 评审, 审查, review, 代码审查
---

1. 用 `read_lines` 读改动文件与其调用方，用 `search_text` 找全部引用点。
2. 逐维度检查：正确性（边界、错误处理、并发、资源释放）→ 测试（断言能否失败）→ 复杂度 → 可观测性。
3. 涉及运行行为时用 `query_spans` 查实际 trace，作为证据而非猜测。
4. 每条问题给：级别、证据（路径:行号）、影响、建议；最后一句给是否阻塞。
