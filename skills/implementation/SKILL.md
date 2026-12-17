---
name: implementation
description: >
  在已确认的改动边界内落地代码并回报证据。
  【何时调用】需要少量、明确的代码修改并附带验证结果时。
  【何时不调用】只需要分析、评审或检索，或改动范围尚未确认时。
version: 0.1.0
allowed-tools: read_lines, search_text, apply_patch, run_skill_script
triggers: 实现, 修改, 修复, patch, refactor
---

1. 先用 `read_lines` 确认目标文件与调用方，再用 `search_text` 找齐引用。
2. 只做任务要求的最小改动，不扩大范围。
3. 改动后运行 `scripts/summarize_patch.py` 汇总变更文件与验证命令。
4. 最终结论必须包含：改了哪些文件、关键 diff、运行过的校验与结果。

脚本通过 `run_skill_script(skill="implementation", script="scripts/summarize_patch.py")` 调用。
