# Agent — LangChain 中的智能体实现

## 概念

你已经自己写过 Agent 了，所以你的理解框架是：**Agent = LLM + 工具 + 循环控制**。

在 LangChain 中，Agent 的核心组件：

```
Tool（工具定义）← LLM 决定调哪个
  ↓
AgentExecutor（循环引擎）— 控制调用次数、停止条件
  ↓
Memory（可选）— 保持多轮上下文
```

LangChain 提供了几种 Agent 架构：

| 类型 | 原理 | 适合场景 |
|------|------|----------|
| `openai-tools` | 原生 Function Calling | 通用，推荐 |
| `structured-chat` | ReAct + 结构化输出 | 需要多工具的复杂任务 |
| `react` | ReAct (Reason+Act) 循环 | 简单场景，兼容非 OpenAI 模型 |
| `xml` | XML 格式输出指令 | LLM 对 XML 更敏感的场合 |

---

## 学习内容

### 1. 定义 Tool（最基础的构建块）

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from typing import Optional

# 方法一：@tool 装饰器（推荐）
@tool
def get_weather(city: str) -> str:
    """获取指定城市当前天气"""
    import requests
    # 假数据示意
    return f"{city} 气温 26°C，晴"

@tool
def calculate(expression: str) -> str:
    """计算数学表达式，传入表达式字符串如 '2 + 3 * 4'"""
    return str(eval(expression))

# 方法二：BaseTool 子类（更灵活）
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="搜索关键词")

class SearchTool(BaseTool):
    name: str = "web_search"
    description: str = "搜索互联网信息"
    args_schema: type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        return f"【{query}的搜索结果】找到 10 条相关内容..."

tools = [get_weather, calculate]
```

### 2. Agent + AgentExecutor（基础 Agent）

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个助手，可以使用工具回答问题。"),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,           # 防止死循环
    verbose=True,                # 打印中间步骤
    handle_parsing_errors=True,  # LLM 输出格式错误时自动重试
)

result = agent_executor.invoke({"input": "北京天气怎么样？顺便算一下 25 * 4 + 10"})
print(result["output"])
```

### 3. 带记忆的 Agent

```python
from langchain.memory import ConversationBufferMemory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
)

agent_executor_with_memory = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    max_iterations=5,
    verbose=True,
)

# 第一轮
agent_executor_with_memory.invoke({"input": "我叫张三"})
# 第二轮 — Agent 知道你的名字
agent_executor_with_memory.invoke({"input": "我叫什么名字？"})
```

### 4. 对比：你手写的 Agent vs LangChain Agent

```python
# === 你的手写版本（伪代码）===
def my_agent(question, tools, llm):
    messages = [{"role": "user", "content": question}]
    for _ in range(5):  # 手动循环
        response = llm.invoke(messages)
        if response.tool_calls:
            for tc in response.tool_calls:
                result = call_tool(tc)  # 手动调用工具
                messages.append(tool_message)
        else:
            return response.content
    return "达到最大次数"

# === LangChain 版本 ===
# 以上所有手动工作被封装在 AgentExecutor 中
# 差别：
# - AgentExecutor 自己管理 agent_scratchpad（思考步骤记录）
# - 自动处理 parsing errors 重试
# - 集成了 callback 用于 tracing
# - 支持流式输出中间思考步骤
```

### 5. OpenAI Tools Agent（最推荐）

```python
# create_tool_calling_agent 内部使用了 bind_tools
# 这是目前最稳定高效的 agent 类型

# 查看中间步骤流式输出
for step in agent_executor.stream({"input": "北京现在几度？"}):
    if "actions" in step:
        for action in step["actions"]:
            print(f"调用工具: {action.tool}，参数: {action.tool_input}")
    elif "steps" in step:
        for s in step["steps"]:
            print(f"工具返回: {s.observation}")
    elif "output" in step:
        print(f"最终答案: {step['output']}")
```

### 6. 自定义 Agent（当你需要完全控制）

```python
from langchain.agents import AgentExecutor
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# LCEL 方式构建自定义 agent
llm_with_tools = llm.bind_tools(tools)

agent_chain = (
    RunnablePassthrough.assign(
        agent_scratchpad=lambda x: format_to_openai_function_messages(x["intermediate_steps"])
    )
    | ChatPromptTemplate.from_messages([
        ("system", "你是助手"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    | llm_with_tools
    | OpenAIFunctionsAgentOutputParser()
)

custom_executor = AgentExecutor(
    agent=agent_chain,
    tools=tools,
    max_iterations=5,
    verbose=True,
)
```

### 7. 多 Agent 协作

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor

# Agent A：研究员
research_tools = [search_tool, fetch_webpage_tool]
research_agent = create_tool_calling_agent(llm, research_tools, prompt)
research_executor = AgentExecutor(agent=research_agent, tools=research_tools)

# Agent B：写手
writer_tools = []  # 不需要工具
writer_agent = create_tool_calling_agent(llm, writer_tools, prompt)
writer_executor = AgentExecutor(agent=writer_agent, tools=writer_tools, max_iterations=1)

# 手动编排
def research_and_write(topic: str):
    research = research_executor.invoke({"input": f"调研：{topic}"})
    article = writer_executor.invoke({
        "input": f"根据以下调研写一篇500字文章：\n{research['output']}"
    })
    return article["output"]
```

---

## 关键要点

1. **你手写 Agent 的核心原理和 LangChain 一样**：循环 → 调用 LLM → 执行工具 → 继续循环
2. **LangChain 帮你处理了边缘情况**：格式解析失败重试、无限循环截停、trace 记录
3. **推荐用 openai-tools agent**（`create_tool_calling_agent`），它最稳定
4. **max_iterations 必须设置**，否则一个坏 prompt 可能导致模型一直循环调用工具
5. **调试用 verbose=True**，线上用 LangSmith trace

## 理解检查

- AgentExecutor 的 max_iterations 和 early_stopping 分别控制什么？
- 为什么 agent_scratchpad 里的消息格式很重要？
- 对比你之前手写的 Agent，LangChain 版本多了哪些自动化处理？
- 如果你要给 Agent 加一个"连续提问 3 次未回答就结束"的策略，怎么做？
