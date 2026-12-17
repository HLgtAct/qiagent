---
name: codebase-recon
description: >
  用最少读取还原代码结构、入口与调用链，结论附路径与行号。
  【何时调用】需要定位入口、梳理调用链或评估改动影响面时。
  【何时不调用】需要修改文件，或事实已在上下文中给出时。
version: 0.1.0
allowed-tools: list_dir, list_symbols, read_lines, search_text
triggers: 入口, 调用链, 影响面, 侦察, recon, entrypoint
---

1. 先用 `list_dir` 看目录结构，再用 `list_symbols` 列出候选文件的符号。
2. 用 `search_text` 找关键名字的定义与引用，确定入口。
3. 只对入口与关键接口用 `read_lines` 精读，沿调用链逐层推进。
4. 结论分“已确认（附路径:行号）”与“未确认”两栏；找不到就写找不到。
