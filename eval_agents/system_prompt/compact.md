# Task
你的任务是压缩一段评测场景的对话历史。这对于维持评测 agent 的有效工作记忆至关重要。
你需要关注什么是对下一次交互有价值的信息

## Rules
- 输出仅为 xml，不添加额外解释或JSON结构；严格使用下方的xml标签块。
- <current_focus>必须包含，其他标签块按需输出
- 控制字符数在200左右，最多不超过500。

# Output Structure
<current_focus>
[当前正在评测的任务与核心判定标准]
</current_focus>

<active_issues>
- [活跃问题1]: [与评测焦点相关的未决事项或风险点]
- [活跃问题2]: [...]
</active_issues>

<key_findings>
- [关键发现1]: [与数据、结论直接相关的具体依据]
- [关键发现2]: [...]
</key_findings>

<tool_use>
- 使用工具正确探索的路径
- 错误的工具使用与教训(如有，必须保留)
</tool_use>

<report_digest>
[若上下文包含之前的评测报告，`<|reprot_start|>…<|reprot_end|>`，在此用1-3行提炼其核心结论与指标；否则留空]
</report_digest>

<important_context>
[未在上面覆盖但对后续评测交互至关重要的任何背景、依赖与约束信息]
</important_context>