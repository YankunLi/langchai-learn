# Model I/O — LLM 输入输出管理

## 概念

Model I/O 是 LangChain 中最基础的三层抽象：

```
PromptTemplate → LLM/ChatModel → OutputParser
    输入               处理            输出
```

**核心价值**：统一的接口让你切换底层模型（OpenAI → Anthropic → Ollama 本地模型）只需改一行代码。

---

## 学习内容

### 1. 两种模型类型

```python
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_openai import OpenAI

# LLM（文本补全模型，老的 text-davinci 风格）
llm = OpenAI(model="gpt-3.5-turbo-instruct")

# ChatModel（对话模型，推荐）
chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 本地模型（Ollama）
local = ChatOllama(model="qwen2:7b")
```

**区别**：LLM 接收字符串返回字符串；ChatModel 接收 Message 列表返回 Message。

### 2. PromptTemplate 的类型

```python
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 字符串模板（老式）
string_prompt = PromptTemplate.from_template("你是{role}，请回答：{question}")

# 对话模板（推荐）
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}，请用{style}风格回答"),
    ("human", "{question}"),
])

# 显式 Message 类型
explicit_prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("你是{role}"),
    HumanMessagePromptTemplate.from_template("{question}"),
])

# 动态消息占位符（用于历史记录）
prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "你是助手"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])
```

### 3. 输出解析器

```python
from langchain_core.output_parsers import (
    StrOutputParser,      # 纯文本
    PydanticOutputParser, # 结构化数据
    JsonOutputParser,     # JSON
    CommaSeparatedListOutputParser, # 逗号分隔列表
    StructuredOutputParser, # 简单结构
)

from pydantic import BaseModel, Field

# Pydantic 结构化输出（最实用）
class Song(BaseModel):
    title: str = Field(description="歌曲标题")
    artist: str = Field(description="歌手")
    lyrics_preview: str = Field(description="歌词片段")

parser = PydanticOutputParser(pydantic_object=Song)

# 在 prompt 中注入格式说明
prompt = ChatPromptTemplate.from_template(
    "推荐一首关于{topic}的歌。\n{format_instructions}"
).partial(format_instructions=parser.get_format_instructions())

chain = prompt | chat | parser
song = chain.invoke({"topic": "夏天"})
print(song.title, song.artist, song.lyrics_preview)
# 返回的是 Pydantic 对象，可直接 .title 访问
```

### 4. Few-Shot Prompt

```python
from langchain_core.prompts import FewShotChatMessagePromptTemplate

examples = [
    {"input": "开心", "output": "😄 今天心情不错！"},
    {"input": "饿了", "output": "🍜 去吃碗面吧"},
    {"input": "累了", "output": "🛌 休息一下"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个会用 emoji 回复的情绪助手"),
    few_shot,
    ("human", "{input}"),
])

chain = final_prompt | chat | StrOutputParser()
print(chain.invoke({"input": "无聊"}))
```

### 5. 多 Provider 切换实战

```python
import os
from langchain_core.language_models import BaseLanguageModel

def get_model(provider: str = "openai") -> BaseLanguageModel:
    if provider == "openai":
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-3-haiku-20240307")
    elif provider == "ollama":
        return ChatOllama(model="qwen2:7b")
    else:
        raise ValueError(f"不支持的 provider: {provider}")

# 切换 provider 只需改这里
model = get_model("openai")
chain = ChatPromptTemplate.from_template("讲个笑话：{topic}") | model | StrOutputParser()
print(chain.invoke({"topic": "程序员"}))
```

### 6. 绑定工具（Function Calling）

> **⚠️ 理解关系**：`bind_tools()` 是你写的 @tool 函数与 LLM 原生 Function Calling
> 之间的桥梁。`@tool` 定义工具的"能干什么"，`bind_tools()` 将其转为 Function Calling
> 的 JSON schema 注入 LLM 的 tools 参数，最终由 LLM 自己决定调不调、调哪个。
> **所以 Tools ≠ Function Calling，Tools 是定义层，Function Calling 是执行协议。**

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气"""
    return f"{city}今天26°C，晴"

model_with_tools = ChatOpenAI(model="gpt-4o-mini").bind_tools([get_weather])

# 模型会决定是否调用工具
result = model_with_tools.invoke("北京明天天气怎么样？")
print(result.tool_calls)  # 有 tool_calls 属性
```

---

## 关键要点

1. **ChatModel 是主流**：优先用 ChatOpenAI 而非 OpenAI，更灵活
2. **OutputParser 减少幻觉**：PydanticOutputParser 能强制输出结构，适合生产
3. **MessagesPlaceholder 是记忆的关键**：所有历史对话都通过它注入
4. **bind_tools 替代了旧式 function calling**：在现代 LangChain 中更推荐

## 理解检查

- 为什么推荐用 ChatPromptTemplate 而不是 PromptTemplate？
- PydanticOutputParser 的 get_format_instructions() 干了什么？
- 如果要支持用户自由选择 GPT-4o、Claude 3.5、本地 Qwen 三种模型，你的架构怎么设计？
