# MCP — Model Context Protocol

## 目录

1. [什么是 MCP](#1-什么是-mcp)
2. [用途与解决的问题](#2-用途与解决的问题)
3. [MCP vs Function Call / Tool](#3-mcp-vs-function-call--tool)
4. [核心架构](#4-核心架构)
5. [代码实例](#5-代码实例)
6. [适用场景](#6-适用场景)

---

## 1. 什么是 MCP

**MCP（Model Context Protocol）** 是 Anthropic 在 2024 年底提出的开放协议，全称 **Model Context Protocol**。它定义了一套**标准化接口**，让 LLM 应用（Host）能够统一地接入外部工具、数据源和服务。

简单说：**MCP 是 LLM 世界的 USB-C 接口**——以前每个外设（数据库、文件系统、API）都要自己的驱动程序，现在大家插同一个口就能用。

```
┌──────────────────┐      MCP 协议       ┌──────────────────┐
│  LLM 应用 (Host) │ ◄──────────────►   │  MCP Server      │
│  ──────────────  │     JSON-RPC 2.0    │  ──────────────  │
│  Claude Desktop  │                     │  文件系统工具     │
│  VS Code 插件    │                     │  数据库工具       │
│  自定义 Agent    │                     │  GitHub API 工具   │
│  IDE 等          │                     │  自定义业务工具   │
└──────────────────┘                     └──────────────────┘
```

关键技术特征：

- 基于 **JSON-RPC 2.0** 协议传输
- 传输层支持 **stdio**（本地子进程）和 **SSE**（远程服务）
- 服务端可暴露三类能力：**Tools**、**Resources**、**Prompts**

---

## 2. 用途与解决的问题

### 解决了什么痛点？

在没有 MCP 之前，让 LLM 接入一个工具需要：

```
为每个工具写适配代码 → 适配每个模型 API 格式 → 自行处理工具发现
→ 自己管理认证 → 自己处理错误 → 每种 LLM 应用重复一遍
```

**MCP 之后：**

| 问题 | MCP 方案 |
|------|----------|
| 工具发现 | Server 通过 `list_tools` 主动暴露所有工具 |
| 调用格式 | 统一 JSON-RPC 2.0，不管背后是什么 |
| 认证 | 协议层支持 OAuth/API Key 等认证方式 |
| 复用性 | 一个 MCP Server 可被任意 MCP Host 使用 |
| 热插拔 | Host 可以动态加载/卸载 Server |

### 典型用途

1. **IDE 增强** — Claude Code、Cursor 等用 MCP 接入文件系统、git、shell
2. **数据查询** — LLM 通过 MCP 查数据库、读日志、获取监控指标
3. **自动化运维** — 让 LLM 通过 MCP 操作云平台、部署服务
4. **知识库检索** — 通过 MCP Resource 暴露内部文档
5. **业务系统集成** — 让 LLM 操作 CRM、工单系统、审批流

---

## 3. MCP vs Function Call / Tool

这是最容易混淆的地方，先看一张对照表：

| 维度 | Function Calling（OpenAI） | Tool（LangChain） | MCP |
|------|---------------------------|-------------------|-----|
| **本质** | 模型 API 的固有特性 | 框架层面的抽象 | 跨应用的通信协议 |
| **范围** | 单次 LLM 调用 | 单应用内 | 进程间/机器间 |
| **工具定义** | JSON Schema | Python 函数/BaseTool | 协议定义的 Tool 标准 |
| **工具发现** | 手动传入 tools 参数 | 手动注册到 Agent | 自动 discovery |
| **复用性** | 仅 OpenAI 模型 | 仅当前项目 | 任意 Host + 任意 Server |
| **传输** | HTTP API 参数 | 内存函数调用 | stdio / SSE |
| **资源访问** | 不支持 | 框架自行实现 | 原生 Resource 概念 |
| **认证** | API Key | 代码层处理 | 协议层支持 |

### 详细区别

**Function Calling 是"飞机上的安全带"**——它是模型本身的能力，决定了模型能不能理解"你有一个函数可以调用"。它只负责让模型输出结构化的 tool call 请求，不负责后续的调度和执行。

**Tool 是"工具箱"**——LangChain 等框架帮你把函数封装成模型可理解的格式，管理工具注册、调用循环、结果回传。但它只是一个项目内的抽象层。

**MCP 是"万能插座"**——它不关心模型是什么，也不关心框架是什么。它定义的是：

```
LLM 应用（Host）↔ MCP Server 之间的通信契约
```

一个形象的比喻：

```
Function Calling = 能听懂"螺丝刀"这个词
Tool           = 一个装好螺丝刀、扳手、锤子的工具箱
MCP            = 工具箱和工人之间的标准接口协议
                 ——无论工人是中国人还是美国人，
                 ——无论工具箱里装的是什么牌子的工具，
                 ——都能即插即用
```

### 什么时候用什么？

- 你的 Agent 只是**单次调用一个简单工具** → Function Calling 就够了
- 你的 Agent 要**管理多个工具、有循环逻辑** → 加一层 Tool 抽象（LangChain）
- 你要**让多个 LLM 应用共享同一套工具** → MCP
- 你的工具是**外部服务/远程 API** → MCP（SSE 传输）
- 你的工具是**本地文件/数据库** → MCP（stdio 传输）

---

## 4. 核心架构

### 协议层

MCP 使用 JSON-RPC 2.0 作为通信协议。每个消息都有：

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "read_file",
    "arguments": {
      "path": "/tmp/test.txt"
    }
  }
}
```

### 三类核心能力

```
MCP Server
├── Tools（工具）—— 可执行的函数
│   ├── name: string
│   ├── description: string
│   ├── inputSchema: JSON Schema
│   └── 调用后返回结果
│
├── Resources（资源）—— 可读取的数据
│   ├── uri: string (如 file:/// 或 db:///)
│   ├── mimeType: string
│   └── 类似 REST 的 GET 请求
│
└── Prompts（提示模板）—— 可复用的对话模板
    ├── name: string
    ├── arguments: [...]
    └── 返回 Prompt 消息模板
```

### 传输层

| 传输方式 | 说明 | 适合场景 |
|----------|------|----------|
| **stdio** | Host 启动 Server 子进程，通过 stdin/stdout 通信 | 本地工具（文件系统、shell、数据库） |
| **SSE** | Server 作为 HTTP 服务，Host 通过 SSE 连接 | 远程服务（云端 API、共享工具） |

### Host 的工作流

```
1. Host 启动 → 拉起 MCP Server（子进程或连 SSE）
2. Host 发送 initialize 请求协商版本
3. Host 调用 list_tools/resources/prompts 发现能力
4. Host 根据 LLM 的请求调用 tools/read_resource
5. LLM 循环执行：思考 → 调用工具 → 观察结果 → 继续
6. Host 关闭 → 发送 shutdown 结束会话
```

---

## 5. 代码实例

下面展示一个完整的 MCP Server + Client 示例。

> 注意：MCP 需要 Python >= 3.10。以下代码基于 `mcp` 库（`pip install mcp`）。

### 5.1 MCP Server — 天气查询 + 文件读取

```python
# weather_server.py
"""
一个 MCP Server，提供天气查询和文件读取工具。
启动方式：可作为子进程（stdio）或 HTTP 服务（SSE）。
"""

from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import mcp.types as types
import json, os
from typing import Any

# 创建 Server 实例
server = Server("weather-tool")

# ── Tool 1: 天气查询 ──
@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="get_weather",
            description="获取指定城市的当前天气",
            inputSchema={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如 北京、上海",
                    }
                },
                "required": ["city"],
            },
        ),
        types.Tool(
            name="read_local_file",
            description="读取本地文件内容",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径",
                    }
                },
                "required": ["path"],
            },
        ),
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict | None
) -> list[types.TextContent]:
    if name == "get_weather":
        city = arguments.get("city", "北京")
        # 实际项目中这里调用真实天气 API
        weather_data = {
            "北京": "26°C，晴，空气质量 良",
            "上海": "28°C，多云，空气质量 优",
            "广州": "32°C，阵雨，空气质量 良",
            "深圳": "30°C，阴，空气质量 优",
        }
        result = weather_data.get(city, f"{city}：暂无数据")
        return [types.TextContent(type="text", text=result)]

    elif name == "read_local_file":
        path = arguments.get("path", "")
        try:
            if not os.path.exists(path):
                return [types.TextContent(type="text", text=f"文件不存在: {path}")]
            with open(path, "r", encoding="utf-8") as f:
                content = f.read(2000)  # 限制 2000 字符
            return [types.TextContent(type="text", text=content)]
        except Exception as e:
            return [types.TextContent(type="text", text=f"读取失败: {str(e)}")]

    raise ValueError(f"未知工具: {name}")

# ── Resource: 暴露系统信息 ──
@server.list_resources()
async def handle_list_resources() -> list[types.Resource]:
    return [
        types.Resource(
            uri="system://info",
            name="System Info",
            description="当前系统基本信息",
            mimeType="application/json",
        )
    ]

@server.read_resource()
async def handle_read_resource(uri: str) -> str:
    if uri == "system://info":
        import platform
        info = {
            "system": platform.system(),
            "node": platform.node(),
            "release": platform.release(),
            "python": platform.python_version(),
        }
        return json.dumps(info, ensure_ascii=False)
    raise ValueError(f"未知资源: {uri}")

# ── 主入口 ──
async def main():
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="weather-tool",
                server_version="0.1.0",
            ),
        )

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
```

### 5.2 MCP Client（Host）— 使用 Server 的工具

```python
# mcp_client.py
"""
MCP Client，连接 MCP Server，调用其工具。
"""

from mcp.client.stdio import stdio_client
from mcp.client.session import ClientSession
from mcp.client.params import StdioServerParameters
import asyncio


async def main():
    # 1. 启动 Server 子进程
    server_params = StdioServerParameters(
        command="python3",
        args=["weather_server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        # 2. 建立会话
        async with ClientSession(read_stream, write_stream) as session:
            # 3. 初始化（协商协议版本）
            await session.initialize()

            # 4. 列出工具
            tools = await session.list_tools()
            print("=== 可用工具 ===")
            for tool in tools:
                print(f"  - {tool.name}: {tool.description}")

            # 5. 调用天气工具
            print("\n=== 查询天气 ===")
            result = await session.call_tool("get_weather", {"city": "深圳"})
            for content in result.content:
                print(f"  {content.text}")

            # 6. 读取文件
            print("\n=== 读取文件 ===")
            result = await session.call_tool("read_local_file", {"path": "/tmp/test.txt"})
            for content in result.content:
                print(f"  {content.text}")

            # 7. 读取资源
            print("\n=== 系统信息 ===")
            resource = await session.read_resource("system://info")
            print(f"  {resource}")


if __name__ == "__main__":
    asyncio.run(main())
```

### 5.3 在 LangChain 中使用 MCP

```python
# langchain_mcp.py
# LangChain 通过 MCP 获取工具

from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool


@tool
def mcp_get_weather(city: str) -> str:
    """通过 MCP Server 获取天气（实际这里封装 MCP Client 调用）"""
    import subprocess, json
    # 实际项目中这里通过 MCP Client 调用 Server
    # 这里简化为直接返回
    return f"{city} 26°C，晴"


# LangChain Agent + MCP 工具
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个助手，可以使用工具获取天气信息。"),
    ("human", "{input}"),
])

agent = create_tool_calling_agent(llm, [mcp_get_weather], prompt)
agent_executor = AgentExecutor(agent=agent, tools=[mcp_get_weather])

result = agent_executor.invoke({"input": "北京和深圳哪个更热？"})
print(result["output"])
```

### 5.4 运行方式

```bash
# 方式一：stdio 模式（Client 启动 Server 子进程）
python3 mcp_client.py

# 方式二：SSE 模式（Server 独立运行）
# Terminal 1: 启动 SSE Server
python3 weather_server.py --transport sse

# Terminal 2: 连接 SSE Server
python3 mcp_client.py --server http://localhost:8000
```

---

## 6. 适用场景

### 推荐用 MCP

| 场景 | 原因 |
|------|------|
| 你的工具需要被多个应用使用 | 一次开发，到处连接 |
| 你的工具是第三方服务 | 通过 MCP 标准暴露，谁都能接 |
| 你在开发 IDE 插件/Agent 框架 | MCP 是行业趋势，生态越来越丰富 |
| 你的团队有多个 Agent 项目 | 统一工具治理，避免重复开发 |
| 需要热插拔工具 | MCP Server 可动态加载/卸载 |

### 不适合 MCP 的场景

| 场景 | 原因 |
|------|------|
| 只是一个简单的单次函数调用 | Function Calling 直接搞定 |
| 项目内临时使用 | 引入 MCP 增加了复杂度 |
| 对延迟极度敏感 | MCP 的 JSON-RPC 序列化/反序列化有开销 |
| 还没确定用什么 LLM | 可以先从 Function Calling 开始 |

---

## 总结

```
Function Calling = LLM 的理解能力（听懂函数调用）
Tool            = 代码组织方式（封装函数）
MCP             = 通信协议（跨应用复用工具）

关系：
  LLM → Function Calling 理解意图
       → Tool 执行具体操作
       → MCP 让 Tool 可以被任何 LLM 应用发现和调用
```

MCP 是 LLM 生态走向标准化的一个重要步骤。它不替代 Function Calling 或 Tool 抽象，而是在它们的**上层**，解决了跨应用复用的问题。对于你做过 Agent 开发的经验来说，MCP 最有价值的点在于：**你写的每一个 Tool，通过 MCP 可以一次开发、到处使用**，不再需要在不同的项目里反复写适配代码。
