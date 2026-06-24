# LangChain 八大核心组件总览

本文从全局视角梳理 LangChain 的整体架构，作为深入学习各主题模块的入口。

---

## LangChain 的顶层设计逻辑

LangChain 的核心思想是 **组件化**——把 LLM 应用拆解成可组合的标准模块：

```
用户输入 → Prompt → Model（LLM） → OutputParser → 输出
              ↑                         ↑
           Memory                     Tools
              ↑                         ↑
          历史上下文               Agent 决策循环
```

每个模块都实现了 `Runnable` 接口，可以通过 LCEL（`|` 管道符）自由组合。

---

## 一、Models 模型层

LLM 应用的基础——与大模型交互的接口。

| 类型 | 说明 | 适用场景 |
|------|------|----------|
| **LLM** | 纯文本补全模型 | 简单文本生成，gpt-3.5-turbo-instruct 等 |
| **ChatModel** | 对话模型，区分 System/Human/AI 角色 | **主流推荐**，Agent 和 RAG 都用这个 |
| **Embeddings** | 文本向量化模型 | RAG 检索、语义相似度、聚类 |

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

**要点**：ChatModel 是首选。Embeddings 模型选中文专用效果更好。

---

## 二、Prompt Templates 提示词模板

把用户输入和系统指令组装成模型能理解的格式。

| 类型 | 说明 |
|------|------|
| **PromptTemplate** | 普通单轮提示模板 |
| **ChatPromptTemplate** | **结构化对话模板**，Agent 专用 |
| **MessagesPlaceholder** | 动态占位符，用于注入历史和 Agent 思考过程 |
| **FewShotPromptTemplate** | 少样本提示，用示例约束输出格式 |

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}，请用中文回答"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])
```

**要点**：Agent 的 prompt 必须有 `agent_scratchpad` 占位符，记忆用 `chat_history`。

---

## 三、Memory 记忆组件

让 LLM 应用保持多轮对话上下文。

| 类型 | 行为 | Token 消耗 |
|------|------|-----------|
| **ConversationBufferMemory** | 完整保存全部对话 | 随轮数线性增长，**可持续性差** |
| **ConversationBufferWindowMemory** | 只保留最近 N 轮 | 可控，推荐大多数场景 |
| **ConversationSummaryMemory** | 自动总结历史 | 节约 Token，但有信息损失 |
| **VectorStoreRetrieverMemory** | 向量检索相关历史 | 适合超长对话 |

```python
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    k=5,
    return_messages=True,
)
```

**要点**：生产环境优先用 WindowMemory 或 SummaryMemory。

---

## 四、Tools 工具集

赋予 Agent 调用外部世界的能力。

> **🔑 理解要点**：Tools 不是独立于 Function Calling 的另一套机制。
> `@tool` 装饰器本质上是帮你自动生成 JSON schema（name + description + parameters），
> 最终通过 `bind_tools()` 以 LLM 原生 Function Calling 的方式传给模型。
> 所以 Tools = Function Calling 的上层抽象封装，底层走的同一条路。

**内置工具**：Calculator（计算器）、SQLDatabase（数据库）、Shell（命令行）等

**自定义工具**两种方式：

```python
# 方式一：@tool 装饰器（推荐）
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取指定城市天气"""
    return f"{city} 26°C，晴"

# 方式二：BaseTool 子类
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    city: str = Field(description="城市名称")

class WeatherTool(BaseTool):
    name = "get_weather"
    description = "获取城市天气"
    args_schema = WeatherInput
    def _run(self, city: str) -> str:
        return f"{city} 26°C，晴"
```

**要点**：`@tool` 装饰器会自动从函数签名和 docstring 提取 schema，最省事。

---

## 五、Document Loader 文档处理

RAG 配套组件，负责把各种格式的知识库加载进来。

| 加载器 | 格式 | 安装 |
|--------|------|------|
| TextLoader | .txt | 内置 |
| PyPDFLoader | PDF | pip install pypdf |
| CSVLoader | CSV | 内置 |
| WebBaseLoader | HTML | pip install beautifulsoup4 |
| GitLoader | Git 仓库 | pip install langchain-community |

**Text Splitters（文本切分）**：

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", "。", " ", ""],
)
```

**要点**：chunk_size 和 chunk_overlap 是 RAG 效果的关键超参数，500-1000 起步。

---

## 六、Vector Stores 向量数据库

存储文本 Embedding 向量，支持相似度检索。

| 向量库 | 部署方式 | 规模上限 | 推荐场景 |
|--------|----------|----------|----------|
| **Chroma** | 本地嵌入式 | ≤100 万 | 开发调试，小型本地知识库 |
| **FAISS** | 内存/文件 | 千万级 | 离线检索，底层算法 |
| **Milvus** | 分布式集群 | 十亿级 | 企业生产，私有化部署 |
| **Pinecone** | 云托管 SaaS | 亿级 | 零运维，快速上线 |

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_db",
)
```

**要点**：开发用 Chroma，生产用 Milvus（私有化）或 Pinecone（云）。

---

## 七、Chains 链路组件

串联多个组件完成标准化任务。

| 链类型 | 作用 | 状态 |
|--------|------|------|
| **LLMChain** | 模型+提示词基础链路 | **旧式，推荐用 LCEL 替代** |
| **RetrievalQA** | RAG 检索问答链路 | 仍常用 |
| **SequentialChain** | 多链路串行执行 | **已过时，LCEL 替代** |

```python
# LCEL 方式（推荐，替代旧式 Chain）
chain = prompt | model | output_parser

# RetrievalQA（RAG 专用）
from langchain.chains import RetrievalQA
rag_chain = RetrievalQA.from_chain_type(
    llm=chat_llm,
    chain_type="stuff",
    retriever=retriever,
)
```

**要点**：除了 RetrievalQA，其他旧式 Chain 已被 LCEL 取代。

---

## 八、Agent & AgentExecutor 智能体核心

LangChain 最核心的部分——让 LLM 自主决策、调用工具、循环执行。

```
Agent（决策模块）：
  LLM 判断：是否需要调工具？调哪个？参数是什么？什么时候结束？

AgentExecutor（执行引擎）：
  循环：思考 → 行动 → 观察 → 再思考 → ... → 最终回答
  控制：max_iterations、early_stopping、handle_parsing_errors
  记忆：注入历史对话，保持上下文
```

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    max_iterations=10,
    verbose=True,
)
```

**要点**：`create_tool_calling_agent`（openai-tools）最稳定，推荐首选。

---

## 八大组件协作关系图

```
用户输入
    │
    ▼
┌─────────────────────────────────────┐
│  AgentExecutor                      │
│  ┌───────────────────────────────┐  │
│  │  Agent（LLM 决策）            │  │
│  │  ┌─────────┐  ┌───────────┐  │  │
│  │  │ Prompt  │→│ ChatModel │  │  │
│  │  │ Template│  │ (LLM)    │  │  │
│  │  └─────────┘  └────┬──────┘  │  │
│  │                     │         │  │
│  │              ┌──────▼──────┐  │  │
│  │              │ OutputParser│  │  │
│  │              └──────┬──────┘  │  │
│  │                     │         │  │
│  │        ┌────────────▼────┐   │  │
│  │        │ 调工具？结束？  │   │  │
│  │        └────────┬────────┘   │  │
│  │                 │            │  │
│  │    ┌────────────▼────────┐  │  │
│  │    │ Tools 🔧            │  │  │
│  │    │ (Calculator/API/DB) │  │  │
│  │    └────────────┬────────┘  │  │
│  │                 │            │  │
│  │    ┌────────────▼────────┐  │  │
│  │    │ Memory 🧠           │  │  │
│  │    │ (历史上下文)        │  │  │
│  │    └─────────────────────┘  │  │
│  └───────────────────────────────┘  │
│                                      │
│  ┌───────────────────────────────┐  │
│  │  RAG 链路（可选）            │  │
│  │  Loader → Splitter → Vector │  │
│  │  → Retriever → LLM 生成     │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
    │
    ▼
  最终回答
```

---

## 各模块内容索引

| 模块文件 | 对应核心组件 | 深入学习 |
|----------|-------------|----------|
| `00-overview.md` | 全部 8 个（本文） | 全局概览 |
| `01-lcel.md` | Chains 的现代实现方式 | LCEL 管道组合 |
| `02-model-io.md` | Models + Prompt + OutputParser | 模型 I/O 详细 |
| `03-rag.md` | Loader/Splitter + VectorStore + RetrievalQA | RAG 完整流程 |
| `04-agent.md` | Agent + AgentExecutor + Tools | Agent 详细实现 |
| `05-memory-callbacks.md` | Memory | 记忆与回调 |
| `06-advanced-tools.md` | 高级工具链 | LangSmith/Serve/Graph |
| `07-vector-db-comparison.md` | Vector Stores | 向量库选型对比 |

建议顺序：先看本文总览 → 按需学习各模块 → 运行 example 中的完整示例。
