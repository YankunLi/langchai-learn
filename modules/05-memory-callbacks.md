# Memory & Callbacks — 记忆与回调

## 概念

### Memory（记忆）
Memory 让 LLM 应用"记住"之前的对话，维持多轮上下文。

```
用户: 我叫张三
  AI: 你好张三！
用户: 我叫什么？    ← 没有 Memory 就会忘记
  AI: 我不知道     ← 有 Memory 就能记住
  AI: 你叫张三
```

### Callbacks（回调）
Callbacks 让你在链/Agent 执行的各个阶段插入自定义逻辑——打日志、计费、流式推送、追踪耗时。

---

## 学习内容

### 1. Memory 类型一览

```python
from langchain.memory import (
    ConversationBufferMemory,       # 完整历史（token 消耗大）
    ConversationBufferWindowMemory, # 只保留最近 N 轮
    ConversationSummaryMemory,      # 压缩总结历史
    ConversationTokenBufferMemory,  # 按 token 数量截断
    VectorStoreRetrieverMemory,     # 用向量库检索相关历史
)

# BufferMemory — 记住全部
buffer_memory = ConversationBufferMemory(return_messages=True)

# WindowMemory — 只记住最近 3 轮
window_memory = ConversationBufferWindowMemory(k=3, return_messages=True)

# SummaryMemory — LLM 自己总结历史
summary_memory = ConversationSummaryMemory(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    return_messages=True,
)
```

### 2. Memory 与 Chain 结合

```python
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

# ConversationChain 是最简单的带记忆 chain
conversation = ConversationChain(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    memory=ConversationBufferMemory(),
    verbose=True,
)

conversation.predict(input="你好！我叫张三")
conversation.predict(input="我刚从北京来")
conversation.predict(input="我叫什么名字？从哪里来？")
# 能正确回答：你叫张三，从北京来
```

### 3. Memory 与 LCEL 结合

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.memory import ConversationBufferMemory

# LCEL 中使用 MessagesPlaceholder 实现记忆
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个助手"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | ChatOpenAI(model="gpt-4o-mini")

# 手动管理历史（简单直接）
history = ChatMessageHistory()
history.add_user_message("你好")
history.add_ai_message("你好！有什么可以帮你？")

result = chain.invoke({"history": history.messages, "input": "我刚才说了什么？"})
print(result.content)
```

### 4. 自定义 ChatMessageHistory

```python
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
import json
import os

class FileChatHistory(BaseChatMessageHistory):
    """把对话存到本地 JSON 文件"""
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.messages = []
        self._load()

    def _load(self):
        if os.path.exists(self.file_path):
            with open(self.file_path) as f:
                data = json.load(f)
                for item in data:
                    if item["type"] == "human":
                        self.messages.append(HumanMessage(content=item["content"]))
                    elif item["type"] == "ai":
                        self.messages.append(AIMessage(content=item["content"]))

    def add_message(self, message):
        self.messages.append(message)
        self._save()

    def _save(self):
        data = [
            {"type": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in self.messages
        ]
        with open(self.file_path, "w") as f:
            json.dump(data, f, ensure_ascii=False)

    def clear(self):
        self.messages = []
        if os.path.exists(self.file_path):
            os.remove(self.file_path)

# 使用自定义 history
history = FileChatHistory("/tmp/chat_history.json")
history.add_user_message("我的项目需要优化性能")
history.add_ai_message("建议先做性能分析，找出瓶颈")
print(history.messages)  # 重启后也能读取
```

### 5. Callbacks — 回调系统

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

class MyCallback(BaseCallbackHandler):
    """自定义回调：打日志 + 计时"""

    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"🤖 LLM 开始调用，prompts: {prompts}")

    def on_llm_end(self, response, **kwargs):
        print(f"✅ LLM 调用完成，token 数: {response.llm_output}")

    def on_llm_error(self, error, **kwargs):
        print(f"❌ LLM 错误: {error}")

    def on_chain_start(self, serialized, inputs, **kwargs):
        print(f"🔗 Chain 开始，输入: {inputs}")

    def on_chain_end(self, outputs, **kwargs):
        print(f"🔚 Chain 结束，输出: {outputs}")

    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"🛠️ 工具调用: {serialized.get('name')}，输入: {input_str}")

    def on_tool_end(self, output, **kwargs):
        print(f"✅ 工具返回: {output[:50]}...")

# 使用 callback
chain = ChatPromptTemplate.from_template("讲个笑话：{topic}") | ChatOpenAI(model="gpt-4o-mini")

result = chain.invoke(
    {"topic": "程序员"},
    config={"callbacks": [MyCallback()]}
)
```

### 6. 实用的 Callback 模式

```python
import time
from collections import defaultdict

class TokenCounter(BaseCallbackHandler):
    """统计 token 消耗和耗时"""
    def __init__(self):
        self.token_counts = defaultdict(int)
        self.start_time = None

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.time()

    def on_llm_end(self, response, **kwargs):
        if hasattr(response, 'llm_output') and response.llm_output:
            usage = response.llm_output.get('token_usage', {})
            self.token_counts['prompt'] += usage.get('prompt_tokens', 0)
            self.token_counts['completion'] += usage.get('completion_tokens', 0)
        elapsed = time.time() - self.start_time
        print(f"⏱️ 耗时: {elapsed:.2f}s, token: {dict(self.token_counts)}")

class StreamHandler(BaseCallbackHandler):
    """流式输出到前端"""
    def __init__(self, websocket=None):
        self.ws = websocket

    def on_llm_new_token(self, token: str, **kwargs):
        if self.ws:
            self.ws.send(token)  # 实时推送到前端
```

### 7. 多 Memory 组合

```python
from langchain.memory import CombinedMemory

# 同时使用短期记忆和长期记忆
short_term = ConversationBufferWindowMemory(k=5, memory_key="short_term")
long_term = ConversationSummaryMemory(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    memory_key="long_term",
)

combined = CombinedMemory(memories=[short_term, long_term])

# 在 prompt 中同时注入两个记忆
prompt = ChatPromptTemplate.from_messages([
    ("system", "短期记忆：{short_term}\n长期记忆：{long_term}"),
    ("human", "{input}"),
])
```

---

## 关键要点

1. **BufferMemory 最简单但最贵**：每轮对话 token 量线性增长。生产环境慎用
2. **WindowMemory 是实用折中**：只保留最近 N 轮，适合大多数场景
3. **SummaryMemory 适合长对话**：用 LLM 自己压缩历史，但有信息损失
4. **Callbacks 是调试利器**：on_llm_start/end 能看到每次 LLM 调用的耗时和 token
5. **Callback 和 Memory 可以联动**：比如用 Callback 在每次 LLM 调用后自动存历史

## 理解检查

- 为什么长对话中 BufferMemory 不可持续？有什么替代方案？
- 如果你要在用户的每个提问中注入最近 5 轮对话 + 用户画像摘要，Memory 怎么组合？
- Callback 的 on_llm_new_token 可以用来做什么？
