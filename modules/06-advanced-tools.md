# 高级工具链 — LangSmith / LangServe / LangGraph

## 概览

这三个工具分别解决 LLM 应用开发的不同阶段问题：

```
LangSmith  ← 调试、测试、监控（开发+生产）
LangServe  ← 部署 API（将 Chain/Agent 变成 REST 接口）
LangGraph  ← 复杂状态机 Agent（超越线性 Chain）
```

---

# LangSmith — 可观测性与调试

## 概念

LangSmith 是 LangChain 的调试平台，记录每次 Chain/Agent 执行的完整调用链——包括 Prompt、LLM 输出、Tool 调用、Token 消耗、耗时。

```
每次 invoke → 生成一个 Run Tree
  ├── LLM 调用（prompt + response + token 数）
  ├── Tool 调用（输入 + 输出）
  └── Chain 步骤（嵌套的子调用）
```

## 学习内容

### 1. 配置 LangSmith

```python
import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "ls_..."  # 从 langsmith.com 获取
os.environ["LANGSMITH_PROJECT"] = "my-project"

# 配置后，所有 LangChain 调用自动追踪！
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")
llm.invoke("你好")  # 这条记录会自动上传到 LangSmith
```

### 2. 手动添加元数据

```python
from langchain_core.callbacks import configure

chain.invoke(
    {"question": "北京天气"},
    config={
        "run_name": "weather-query",           # 自定义名称
        "metadata": {
            "user_id": "user_123",
            "session_id": "sess_456",
            "version": "v1.0.0",
        },
        "tags": ["production", "weather"],
    }
)
```

### 3. 数据集与评估

```python
# LangSmith 支持创建测试数据集并评估
# 这是生产级 RAG 必不可少的一环

# 1. 在 LangSmith UI 上创建数据集（question, answer 对）
# 2. 运行评估

from langsmith import Client
from langchain.smith import RunEvalConfig, run_on_dataset

client = Client()

eval_config = RunEvalConfig(
    evaluators=[
        "qa",            # 基于 LLM 的答案正确性评估
        "criteria",      # 基于预设标准评估
    ],
)

# 运行评估
results = run_on_dataset(
    client=client,
    dataset_name="my-rag-dataset",
    llm_or_chain_factory=rag_chain,
    evaluation=eval_config,
)
```

---

# LangServe — 部署 Chain/Agent

## 概念

LangServe 把你的 Chain/Agent 包装成 REST API，自动生成：
- `/invoke` — 同步调用
- `/stream` — 流式输出
- `/batch` — 批量调用
- `/stream_log` — 流式输出+中间步骤（Agent 调试用）
- 自动 OpenAPI/Swagger 文档

## 学习内容

### 1. 最简单的 LangServe 服务

```python
# serve.py
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langserve import add_routes

app = FastAPI(title="我的 LLM API")

chain = ChatPromptTemplate.from_template("讲个{topic}的笑话") | ChatOpenAI(model="gpt-4o-mini")

add_routes(app, chain, path="/joke")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

```bash
# 启动
python serve.py

# 请求
curl -X POST http://localhost:8000/joke/invoke \
  -H "Content-Type: application/json" \
  -d '{"input": {"topic": "程序员"}}'

# 查看文档
open http://localhost:8000/joke/playground/
```

### 2. 部署带记忆的 Chain

```python
# 注意：LangServe 中的 Memory 需要持久化后端
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import RedisChatMessageHistory

# 使用 Redis 存储会话历史
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    return RedisChatMessageHistory(
        session_id=session_id,
        url="redis://localhost:6379/0",
    )

# 使用 RunnableWithMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

chain_with_history = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

add_routes(app, chain_with_history, path="/chat")
```

### 3. 部署 Agent

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langserve import add_routes

agent_executor = AgentExecutor(agent=agent, tools=tools)

add_routes(
    app,
    agent_executor,
    path="/agent",
    enabled_endpoints=["invoke", "stream", "stream_log"],
)

# stream_log 可以拿到中间步骤（Agent 的思考过程）
```

---

# LangGraph — 状态机 Agent

## 概念

LangGraph 是 LangChain 的下一代 Agent 框架。与 AgentExecutor 的"死循环"不同，LangGraph 用**有向图（DAG）**定义 Agent 的行为流程，支持：

- **条件分支**：根据 LLM 输出决定下一步
- **循环**：可控的循环（工具调用循环）
- **并行**：多个节点同时执行
- **状态管理**：全局状态在节点间共享

```
什么时候用 LangGraph？
- AgentExecutor 能满足 80% 场景
- 当你需要：多步验证、人工审批、子 Agent 协作、复杂状态管理时 → 用 LangGraph
```

## 学习内容

### 1. 基础概念

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import State as LangGraphState

# 定义状态
class AgentState(TypedDict):
    messages: list        # 对话历史
    next: str             # 下一个节点
    intermediate_steps: list  # 工具调用记录
```

### 2. 简单 LangGraph Agent

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator

class State(TypedDict):
    messages: Annotated[Sequence, operator.add]
    next: str

llm = ChatOpenAI(model="gpt-4o-mini")

# 定义节点
def call_model(state: State) -> State:
    response = llm.invoke(state["messages"])
    return {"messages": [response], "next": "end" if not response.tool_calls else "tools"}

def call_tool(state: State) -> State:
    last_msg = state["messages"][-1]
    for tc in last_msg.tool_calls:
        # 执行工具
        result = f"执行了 {tc['name']}，参数 {tc['args']}"
        state["messages"].append(ToolMessage(content=result, tool_call_id=tc["id"]))
    return {"messages": state["messages"], "next": "agent"}

# 条件路由
def should_continue(state: State) -> str:
    if state.get("next") == "tools":
        return "tools"
    return "end"

# 构建图
graph = StateGraph(State)
graph.add_node("agent", call_model)
graph.add_node("tools", call_tool)
graph.add_edge("tools", "agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "end": END}
)
graph.set_entry_point("agent")
app = graph.compile()

# 运行
result = app.invoke({
    "messages": [HumanMessage(content="北京天气怎么样？")],
    "next": "agent"
})
print(result["messages"][-1].content)
```

### 3. LangGraph 高级模式

```python
# 人工审批节点
def human_approval(state: State) -> State:
    """在调用工具前等待人工确认"""
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        print(f"需要确认：{last_msg.tool_calls}")
        confirm = input("确认执行？(y/n): ")
        if confirm.lower() != "y":
            return {"messages": state["messages"], "next": "end"}
    return state

# 子图（Agent 内嵌 Agent）
# LangGraph 支持嵌套图，一个节点可以是一个完整的子图

# 并行执行
# 使用 Send API 并行分发到多个节点
```

### 4. AgentExecutor vs LangGraph 对比

```python
# AgentExecutor 方式（简单、够用）
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)

# LangGraph 方式（灵活、可控）
# 当需要以下能力时升级到 LangGraph：
# 1. 人工介入审批
# 2. 多 Agent 协作
# 3. 动态创建/销毁 Agent
# 4. 复杂的条件分支逻辑
```

---

## 关键要点

1. **LangSmith 优先配**：开发阶段就配好，调试效率翻倍
2. **LangServe 用不上就别用**：简单的 FastAPI 自己写如果更省事，不一定非要 LangServe
3. **LangGraph 是未来**：但先别急着学，先把 AgentExecutor 用熟。LangGraph 思维方式是"状态图"而非"循环"
4. **三者的关系**：
   - LangSmith 帮你看清发生了什么（调试）
   - LangServe 帮你把东西放出去（部署）
   - LangGraph 帮你把复杂逻辑写清楚（架构）

## 理解检查

- 为什么 LangSmith 对生产环境有价值？开发阶段用 verbose=True 不就行了吗？
- LangServe 的 /stream_log 端点对 Agent 部署有什么特别价值？
- 什么时候应该从 AgentExecutor 升级到 LangGraph？
