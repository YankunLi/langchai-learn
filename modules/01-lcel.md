# LCEL — LangChain Expression Language

## 概念

LCEL 是 LangChain 的核心组合范式，用 `|` 管道符把各个组件（Prompt、Model、Parser 等）串联成一条 **Runnable 链**。每个组件都实现了 `Runnable` 接口，保证了一致的调用方式。

**核心思想**：数据从左到右流经每个组件，前一个组件的输出自动成为下一个组件的输入。

**所有 Runnable 的统一接口**：

| 方法 | 作用 | 适用场景 |
|------|------|----------|
| `invoke(input)` | 单次执行 | 同步调用 |
| `ainvoke(input)` | 异步单次执行 | async/await |
| `batch(inputs)` | 批量执行 | 多条输入并行 |
| `stream(input)` | 流式输出 | 逐 token 输出 |
| `astream(input)` | 异步流式输出 | 异步流式 |

---

## 学习内容

### 1. 基础管道

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("用{language}写一首关于{topic}的诗")
model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"language": "中文", "topic": "代码"})
print(result)
```

### 2. RunnableParallel — 并行处理

```python
from langchain_core.runnables import RunnableParallel

# 同时做两件事
chain_a = ChatPromptTemplate.from_template("翻译成英文：{text}") | model | parser
chain_b = ChatPromptTemplate.from_template("总结这段文字：{text}") | model | parser

parallel = RunnableParallel(translation=chain_a, summary=chain_b)
result = parallel.invoke({"text": "机器学习正在改变世界"})
print(result["translation"])
print(result["summary"])
```

### 3. RunnablePassthrough — 透传数据

```python
from langchain_core.runnables import RunnablePassthrough

# 保留原始输入，同时附加处理结果
chain = (
    RunnablePassthrough.assign(
        translated=lambda x: chain_a.invoke(x["text"]),
        language="英语"
    )
    | ChatPromptTemplate.from_template("检查以下翻译是否准确：{translated}")
    | model
    | parser
)
```

### 4. RunnableLambda — 自定义函数

```python
from langchain_core.runnables import RunnableLambda

def reverse_text(text: str) -> str:
    return text[::-1]

chain = (
    ChatPromptTemplate.from_template("说一句话关于{topic}")
    | model
    | parser
    | RunnableLambda(reverse_text)  # 把输出反转
)
```

### 5. 条件分支与路由

```python
from langchain_core.runnables import RunnableBranch

# 根据主题类型走不同 prompt
tech_chain = ChatPromptTemplate.from_template("用通俗语言解释{question}") | model | parser
daily_chain = ChatPromptTemplate.from_template("回答日常生活问题：{question}") | model | parser

def route_by_topic(input_dict):
    topic = input_dict.get("topic", "")
    if "技术" in topic or "编程" in topic:
        return tech_chain
    return daily_chain

chain = RunnableLambda(route_by_topic)
```

### 6. 流式输出

```python
for chunk in chain.stream({"language": "中文", "topic": "大海"}):
    print(chunk, end="", flush=True)
```

---

## 关键要点

1. **LCEL 是声明式的**：你描述"做什么"，而不是"怎么做"
2. **类型安全**：每个 Runnable 的输入输出类型由前一个组件决定
3. **自动并行**：RunnableParallel 中的分支自动并发执行
4. **延迟执行**：链构建时不会执行，invoke/batch/stream 时才触发
5. **可组合**：任何 Runnable 都可以嵌套组合，形成更复杂的 DAG

## 理解检查

- 你能用 LCEL 写一个链：接收文本 → 翻译成英文 → 总结 → 输出 JSON 格式吗？
- RunnableParallel 和 RunnablePassthrough.assign 的区别是什么？
- stream() 返回的是什么类型的数据？
