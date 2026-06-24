# RAG — Retrieval Augmented Generation

## 概念

RAG（检索增强生成）是目前最实用的 LLM 应用模式。核心流程：

```
用户问题 → 检索相关文档 → 拼入 Prompt → LLM 生成回答
```

**为什么需要 RAG？**
- LLM 的知识有截止日期（模型训练后的事件不知道）
- LLM 不知道你的私有数据（公司文档、代码库、个人笔记）
- RAG 比微调成本低、更新快、可解释性强

---

## 学习内容

### 1. 完整 RAG 流程（最简版）

```python
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. 加载文档
loader = TextLoader("example.txt")
docs = loader.load()

# 2. 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. 向量化 + 存入向量库
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)

# 4. 构建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 5. 构建 RAG 链
template = """根据以下上下文回答问题：
{context}

问题：{question}

请用中文回答，如果上下文中没有相关信息，请说不知道。"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)

print(rag_chain.invoke("文档里提到了什么？"))
```

### 2. Document Loaders（文档加载器）

```python
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    JSONLoader,
    GitLoader,
    WebBaseLoader,
    SeleniumURLLoader,
    WikipediaLoader,
)

# PDF
loader = PyPDFLoader("report.pdf")

# Web 页面
loader = WebBaseLoader("https://docs.python.org/3/")
docs = loader.load()  # 自动抓取并提取文本

# Git 仓库
loader = GitLoader(repo_path="/path/to/repo", branch="main")
```

### 3. Text Splitters（文本切分策略）

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,  # 通用，按字符递归切
    CharacterTextSplitter,           # 按固定长度硬切
    MarkdownHeaderTextSplitter,      # 按 Markdown 标题层次切
    PythonCodeTextSplitter,          # 按 Python 函数/类切
    TokenTextSplitter,               # 按 token 数切（最准确）
)

# Recursive（推荐默认）
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # 每块目标大小（字符数）
    chunk_overlap=200,    # 块间重叠，避免上下文断裂
    separators=["\n\n", "\n", "。", "！", "？", " ", ""],  # 切分优先级
)

# Markdown 智能切分
md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
)

# 按 token 数切（LLM 上下文窗口感知）
token_splitter = TokenTextSplitter(chunk_size=500, chunk_overlap=50)
```

### 4. Embeddings 模型

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import (
    HuggingFaceEmbeddings,  # 本地 embedding
    OllamaEmbeddings,       # Ollama 本地
)

# OpenAI（推荐起步，效果好）
openai_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 本地模型（免费、数据不出网）
local_embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese"
)
```

### 5. Vector Stores

```python
from langchain_community.vectorstores import (
    Chroma,       # 本地轻量，适合原型
    FAISS,        # Facebook 向量库，高效
)
from langchain_postgres import PGVector  # PostgreSQL 生产环境

# Chroma（推荐开发用）
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=openai_embeddings,
    persist_directory="./chroma_db",  # 持久化到磁盘
)

# 相似度搜索
results = vectorstore.similarity_search("Python 是什么?", k=3)

# MMR 搜索（最大边际相关性，结果更多样）
results = vectorstore.max_marginal_relevance_search("Python", k=3, fetch_k=10)
```

### 6. 检索策略进阶

```python
# MultiQueryRetriever — 生成多个相似问题去检索，提高召回
from langchain.retrievers import MultiQueryRetriever

base_retriever = vectorstore.as_retriever()
retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=ChatOpenAI(model="gpt-4o-mini"),
)

# ParentDocumentRetriever — 检索小块，返回完整父文档
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)
store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

# EnsembleRetriever — 混合检索（关键字 + 向量）
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import BM25Retriever

keyword_retriever = BM25Retriever.from_documents(chunks)
vector_retriever = vectorstore.as_retriever()

ensemble = EnsembleRetriever(
    retrievers=[keyword_retriever, vector_retriever],
    weights=[0.3, 0.7],
)
```

### 7. RAG 增强技巧

```python
# 带来源引用的 RAG 链
from langchain_core.prompts import PromptTemplate

rag_prompt = PromptTemplate.from_template("""
上下文：
{context}

用户问题：{question}

要求：
1. 基于上下文回答
2. 在答案末尾标注引用来源（文档名、页码）
3. 如果上下文中没有相关信息，请说"未找到相关信息"

答案：""")

# 带对话历史的 RAG
from langchain_core.messages import HumanMessage, AIMessage

rag_with_history = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["question"])),
    )
    | rag_prompt
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)
```

---

## 关键要点

1. **Chunk 策略影响巨大**：块太小上下文不足，块太大检索精度下降。普通文档 500-1000 字符起步
2. **重叠是必须的**：没有 overlap，跨块的内容检索时会丢失
3. **Embedding 模型选中文专用**：中文场景建议用 `text2vec-base-chinese` 或 `text-embedding-3-small`
4. **检索数量 k=3~5**：太少可能漏信息，太多会冲淡 prompt 中的有效信号
5. **先测检索质量**：RAG 的瓶颈通常在检索而不是生成——先检查召回结果是否相关

## 理解检查

- 为什么需要 chunk_overlap？
- MultiQueryRetriever 解决了什么核心问题？
- 如果你的知识库既有中文又有英文，Embedding 模型怎么选择？
- EnsembleRetriever 中的 BM25 和向量检索各自有什么优缺点？
