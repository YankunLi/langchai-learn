"""MCP 代码实例汇总

本文件包含 MCP 的完整代码示例，包括：

1. MCP Server（weather_server.py）— 工具 + 资源
2. MCP Client（mcp_client.py）— 连接 Server 并调用
3. LangChain 集成示例

注意：MCP 需要 Python >= 3.10，当前环境为 Python 3.9.6。
请使用 Python 3.10+ 环境运行以下代码。

安装：pip install mcp langchain-openai
"""

# ════════════════════════════════════════════
# 1. MCP Server — 提供天气查询 + 文件读取 + 系统信息
# ════════════════════════════════════════════
# 保存为 weather_server.py

MCP_SERVER_CODE = '''
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import mcp.types as types
import json, os
from typing import Any

server = Server("weather-tool")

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
                content = f.read(2000)
            return [types.TextContent(type="text", text=content)]
        except Exception as e:
            return [types.TextContent(type="text", text=f"读取失败: {str(e)}")]

    raise ValueError(f"未知工具: {name}")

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
'''

# ════════════════════════════════════════════
# 2. MCP Client — 连接 Server 并调用工具
# ════════════════════════════════════════════
# 保存为 mcp_client.py

MCP_CLIENT_CODE = '''
from mcp.client.stdio import stdio_client
from mcp.client.session import ClientSession
from mcp.client.params import StdioServerParameters
import asyncio

async def main():
    server_params = StdioServerParameters(
        command="python3",
        args=["weather_server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 列出可用工具
            tools = await session.list_tools()
            print("=== 可用工具 ===")
            for tool in tools:
                print(f"  - {tool.name}: {tool.description}")

            # 调用天气工具
            print("\\n=== 查询天气 ===")
            result = await session.call_tool("get_weather", {"city": "深圳"})
            for content in result.content:
                print(f"  {content.text}")

            # 读取系统信息 (Resource)
            print("\\n=== 系统信息 ===")
            resource = await session.read_resource("system://info")
            print(f"  {resource}")

if __name__ == "__main__":
    asyncio.run(main())
'''

# ════════════════════════════════════════════
# 3. LangChain + MCP 集成
# ════════════════════════════════════════════
# 保存为 langchain_mcp_example.py

LANGCHAIN_MCP_CODE = '''
# LangChain 通过 MCP 工具实现 Agent
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取指定城市当前天气（通过 MCP Server）"""
    # 实际项目中，这里调用 MCP Client 的 session.call_tool("get_weather", ...)
    # 如下示例：
    #   result = await mcp_session.call_tool("get_weather", {"city": city})
    #   return result.content[0].text
    weather_data = {
        "北京": "26°C，晴",
        "上海": "28°C，多云",
        "广州": "32°C，阵雨",
        "深圳": "30°C，阴",
    }
    return weather_data.get(city, f"{city}：暂无数据")

@tool
def calculate(expression: str) -> str:
    """计算数学表达式，如 '2 + 3 * 4'"""
    return str(eval(expression))

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [get_weather, calculate]

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个助手，可以使用工具获取天气和计算数学题。"),
    ("human", "{input}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,
    verbose=True,
)

result = executor.invoke({"input": "北京天气怎么样？顺便算一下今天温度乘以2是多少？"})
print(f"\\n答案: {result['output']}")
'''

if __name__ == "__main__":
    print("MCP 代码实例汇总")
    print("=" * 50)
    print("""
本文件包含三个可运行的程序：

1. weather_server.py — MCP Server
   运行: python3 weather_server.py

2. mcp_client.py — MCP Client
   运行: python3 mcp_client.py
   （需要先有 weather_server.py 在同一目录）

3. langchain_mcp_example.py — LangChain + MCP Agent
   运行: python3 langchain_mcp_example.py
   （需要设置 OPENAI_API_KEY）

注意：MCP 需要 Python >= 3.10
当前环境: Python 3.9.6 — 请使用 Python 3.10+ 运行
    """)
