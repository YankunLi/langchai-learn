"""
LangChain 完整综合示例
======================

覆盖知识点：
- 八大核心组件全部调用：Models, Prompts, Memory, Tools, Document Loader,
  Text Splitter, Vector Store, Agent + AgentExecutor
- 两种 Agent 模式：openai-tools（推荐） + ReAct（兼容）
- RAG 检索 + Agent 工具调用混合
- 多轮对话记忆 + 自定义回调 + 结构化输出

运行前：pip install langchain langchain-openai langchain-community chromadb
"""

import os
import json
import datetime
import math
from typing import Optional

# ============================================================
# 第一部分：Models 模型层
# ============================================================
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage

# 对话模型（Agent 决策引擎）
chat_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
# 向量化模型（RAG 用）
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ============================================================
# 第二部分：Prompt Templates 提示词模板
# ============================================================
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Agent 专用模板（含记忆和思考过程占位符）
agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个全能助手。可以查知识库、计算数学、查天气。"
               "有知识库信息优先使用，复杂计算调用计算器工具，不要心算。"),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# ============================================================
# 第三部分：Memory 记忆组件
# ============================================================
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    k=5,
    return_messages=True,
)


# ============================================================
# 第四部分：Tools 工具集
# ============================================================
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取指定城市的当前天气"""
    weather_data = {
        "北京": "晴，25°C，空气质量优",
        "上海": "多云，28°C，湿度 65%",
        "广州": "阵雨，30°C",
        "深圳": "多云转阴，29°C",
    }
    return weather_data.get(city, f"{city}：暂无数据")

@tool
def calculate(expression: str) -> str:
    """计算数学表达式，如 '2 + 3 * 4' 或 'sqrt(16)'"""
    allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("__")}
    allowed["__builtins__"] = {}
    try:
        result = eval(expression, allowed)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算失败：{e}"

@tool
def get_current_time() -> str:
    """获取当前日期和时间"""
    now = datetime.datetime.now()
    return f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S %A')}"

tools = [get_weather, calculate, get_current_time]


# ============================================================
# 第五部分：Document Loader / Text Splitter / Vector Store — RAG
# ============================================================
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

def setup_rag():
    """构建本地知识库 RAG 检索链"""
    # 模拟知识库文件
    kb_path = "/tmp/knowledge.txt"
    with open(kb_path, "w", encoding="utf-8") as f:
        f.write(
            "LangChain 核心组件：模型、提示词、记忆、工具、向量库、链、Agent。\n"
            "LangChain 用于构建智能 Agent 与 RAG 检索增强问答系统。\n"
            "LCEL 是 LangChain Expression Language，用 | 管道符串联组件。\n"
            "AgentExecutor 管理 Agent 的执行循环，支持 max_iterations 控制。"
        )

    loader = TextLoader(kb_path, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_documents(docs)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="/tmp/chroma_db",
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 2})

    rag_chain = RetrievalQA.from_chain_type(
        llm=chat_llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return rag_chain


# ============================================================
# 第六部分：Callbacks 回调系统
# ============================================================
from langchain_core.callbacks import BaseCallbackHandler

class LoggingCallback(BaseCallbackHandler):
    """在 Agent 推理各阶段打印日志"""

    def on_llm_start(self, serialized, prompts, **kwargs):
        print("  🧠 LLM 开始推理...")

    def on_llm_end(self, response, **kwargs):
        if hasattr(response, 'generations') and response.generations:
            text = response.generations[0][0].text[:60]
            print(f"  ✅ LLM 输出: {text}...")

    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"  🔧 执行工具: {serialized.get('name')}，输入: {input_str[:50]}")

    def on_tool_end(self, output, **kwargs):
        print(f"  📤 工具返回: {str(output)[:60]}")

    def on_chain_start(self, serialized, inputs, **kwargs):
        inp = str(inputs.get('input', ''))[:50]
        print(f"\n{'='*50}\n🤖 用户: {inp}")

    def on_chain_end(self, outputs, **kwargs):
        out = str(outputs.get('output', ''))[:80]
        print(f"📝 助手: {out}\n{'='*50}")


# ============================================================
# 第七部分：Agent + AgentExecutor — 两种模式
# ============================================================
from langchain.agents import create_tool_calling_agent, create_react_agent, AgentExecutor

def build_agent(mode="openai-tools"):
    """
    构建 Agent，支持两种模式：
    - openai-tools：推荐，基于 Function Calling，最稳定
    - react：兼容非 OpenAI 模型，更通用
    """
    if mode == "openai-tools":
        agent = create_tool_calling_agent(chat_llm, tools, agent_prompt)
    else:
        # ReAct 模式（兼容 Ollama 等非 OpenAI 模型）
        agent = create_react_agent(chat_llm, tools, agent_prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        max_iterations=10,
        handle_parsing_errors=True,
    )
    executor.callbacks = [LoggingCallback()]
    return executor


# ============================================================
# 第八部分：运行测试
# ============================================================

def run_all():
    print("★" * 50)
    print("  LangChain 八大核心组件综合示例")
    print("★" * 50)

    # 1. 构建 Agent
    agent_executor = build_agent(mode="openai-tools")

    # 2. 构建 RAG 链
    rag_chain = setup_rag()

    # ── 测试 1：工具调用 · 数学计算 ──
    print("\n\n【测试 1】数学计算 — 自动调用 Calculator 工具")
    print("-" * 40)
    res = agent_executor.invoke({"input": "1256 * 34 + 987 等于多少？"})
    print(f"答案：{res['output']}")

    # ── 测试 2：工具调用 · 天气 + 时间 ──
    print("\n\n【测试 2】天气 + 时间 — 多工具调用")
    print("-" * 40)
    res = agent_executor.invoke({"input": "北京今天天气怎么样？现在几点？"})
    print(f"答案：{res['output']}")

    # ── 测试 3：多轮对话记忆 ──
    print("\n\n【测试 3】多轮对话 — Memory 保持上下文")
    print("-" * 40)
    res = agent_executor.invoke({"input": "我叫张三"})
    print(f"答案：{res['output']}")

    res = agent_executor.invoke({"input": "刚才说的北京天气，你觉得适合出门吗？"})
    print(f"答案：{res['output']}")

    res = agent_executor.invoke({"input": "我叫什么名字？我们刚才聊了什么？"})
    print(f"答案：{res['output']}")

    # ── 测试 4：RAG 知识库检索 ──
    print("\n\n【测试 4】RAG 检索 — 本地知识库问答")
    print("-" * 40)
    rag_res = rag_chain.invoke({"query": "LangChain 有哪些核心组件？"})
    print(f"RAG 答案：{rag_res['result']}")

    # ── 测试 5：Agent + RAG 混合 ──
    print("\n\n【测试 5】Agent + RAG 混合 — 知识库+计算")
    print("-" * 40)
    res = agent_executor.invoke({
        "input": "根据知识库，LangChain 有哪些核心组件？然后帮我算一下组件数量乘以 2 是多少？"
    })
    print(f"答案：{res['output']}")

    # ── 测试 6：显式查看记忆内容 ──
    print("\n\n【调试】当前记忆内容")
    print("-" * 40)
    mem_vars = memory.load_memory_variables({})
    for msg in mem_vars.get("chat_history", []):
        role = "🧑 用户" if isinstance(msg, HumanMessage) else "🤖 助手"
        print(f"  {role}: {msg.content[:80]}")


# ============================================================
# 独立 LCEL 演示（Runnable 管道组合）
# ============================================================

def lcel_demo():
    print("\n\n★" * 50)
    print("  附：LCEL 管道组合演示")
    print("★" * 50)

    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    prompt = ChatPromptTemplate.from_template(
        "用{language}写一首关于{topic}的短诗"
    )

    # LCEL 管道：prompt | model | parser
    chain = prompt | chat_llm | StrOutputParser()

    result = chain.invoke({"language": "中文", "topic": "编程"})
    print(f"\nLCEL 链输出：\n{result}")

    # RunnableParallel 并行
    from langchain_core.runnables import RunnableParallel

    chain_poem = ChatPromptTemplate.from_template(
        "写一句关于{topic}的诗") | chat_llm | StrOutputParser()
    chain_joke = ChatPromptTemplate.from_template(
        "讲一个关于{topic}的笑话") | chat_llm | StrOutputParser()

    parallel = RunnableParallel(poem=chain_poem, joke=chain_joke)
    result = parallel.invoke({"topic": "程序员"})
    print(f"\nRunnableParallel 并行结果：")
    print(f"  诗：{result['poem']}")
    print(f"  笑话：{result['joke']}")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    print("""
注意事项：
1. 需要设置 OPENAI_API_KEY 环境变量
2. 首次运行会自动创建 /tmp/knowledge.txt 和 /tmp/chroma_db
3. 运行前安装依赖：
   pip install langchain langchain-openai langchain-community chromadb
""")
    run_all()
    lcel_demo()
