# LangChain 核心组件参考

> 本文档已整合至 `modules/00-overview.md`（八大组件总览）和各专题模块。
> 此处保留为快速索引。

## 学习路径

```
00-overview.md      ← 总览：八大组件一览
01-lcel.md          ← LCEL 管道组合
02-model-io.md      ← Model / Prompt / OutputParser
03-rag.md           ← RAG 检索增强生成
04-agent.md         ← Agent 智能体
05-memory-callbacks.md  ← 记忆与回调
06-advanced-tools.md    ← LangSmith / Serve / Graph
07-vector-db-comparison.md  ← 向量库选型
```

## 完整示例

`langchain_agent_example.py` 覆盖全部八大组件，包含 6 个测试场景 + LCEL 演示。

## 快速安装

```bash
pip install langchain langchain-openai langchain-community chromadb
```

## 关键概念速记

| 概念 | 一句话 |
|------|--------|
| LCEL | `|` 管道符组合 Runnable，取代旧式 Chain |
| ChatModel | 对话模型，推荐优先使用 |
| AgentExecutor | Agent 执行循环引擎，管理思考-行动-观察 |
| RAG | 检索 + 生成，让 LLM 访问私有知识库 |
| Memory | 保存对话历史，维持多轮上下文 |
| Tool | Agent 可调用的外部功能（@tool 装饰器） |
| Callback | 在各执行阶段插入自定义逻辑 |
