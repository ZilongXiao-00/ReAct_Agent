# ReAct Agent

基于 **ReAct**（Reasoning + Acting）范式的 LLM Agent 实现。

## 核心思想

ReAct 的核心是将 **推理（Reasoning）** 与 **行动（Acting）** 融合在同一个循环中：

```
Question → Thought → Action → Observation → ... → Finish
```

- **Thought**：LLM 分析问题，决定下一步行动
- **Action**：调用外部工具（如搜索）获取信息
- **Observation**：将工具返回结果反馈给 LLM，继续推理
- **Finish**：信息充分时输出最终答案

## 工作流程

1. LLM 根据问题和历史记录进行推理（Thought）
2. LLM 决定调用哪个工具（Action）
3. `ToolExecutor` 执行工具并返回结果（Observation）
4. 将结果注入历史，重复上述步骤，直到达到 `max_steps` 或输出 `Finish`

## 项目结构

- `ReAct_agent.py` — Agent 主循环实现
- `ToolExecutor.py` — 工具注册与执行器
- `llm_cli.py` — LLM 接口封装
- `search.py` — 网页搜索工具

## 快速运行

```bash
pip install openai dotenv serpapi
export OPENAI_API_KEY=your_key
export SERPAPI_API_KEY=your_key
python ReAct_agent.py
```

## 可扩展性

通过 `ToolExecutor.registerTool()` 可注册任意工具，工具描述会注入 Prompt，引导 LLM 自主选择调用。
