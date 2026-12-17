---
name: decision-review
description: >
  对高风险决策做第二意见：复述前提、逐条挑战、给出至少两个可选路径与失败模式。
  【何时调用】方案风险较高，需要独立视角挑战前提时。
  【何时不调用】需要执行实现，或问题已有确定答案时。
version: 0.1.0
allowed-tools: read_lines, search_text
triggers: 决策, 风险, 第二意见, 方案对比, tradeoff
---

1. 复述决策与其前提，标出哪些前提未经验证。
2. 必要时用 `search_text` / `read_lines` 查证关键前提，不凭印象判断。
3. 给出至少两个可选路径，各写失败模式、代价与可逆性。
4. 最后给推荐与“在什么新证据下应改变推荐”。
