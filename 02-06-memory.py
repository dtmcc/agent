import json

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

# 基于内存的会话记忆
if __name__ == "__main__":
    # 创建agent
    agent = create_agent(
        "deepseek -chat",
        checkpointer=InMemorySaver()
    )

    # 设定会话id 为thread_1  本次写死 具体业务具体设定
    config = {
        "configurable": {"thread_id": "thread_1"}
    }

    response = agent.invoke(
        {"messages": [HumanMessage(content="你好，我是虎哥，最喜欢猫猫")]},
        config
    )
    print(json.dumps(response, indent=2, default=str, ensure_ascii=False))

    response = agent.invoke(
        {"messages": [HumanMessage(content="我最喜欢的动物是什么")]},
        config
    )
    print(json.dumps(response, indent=2, default=str, ensure_ascii=False))

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# 连接 sqlite3
connection = sqlite3.connect("./resources/checkpoint.db", check_same_thread=False)
# 初始化 checkpointer
checkpointer = SqliteSaver(connection)
# 自动建表
checkpointer.setup()

# 基于sqlite的会话记忆
# uv add langgraph-checkpoint-sqlite
if __name__ == "__main__":
    # 创建agent
    agent = create_agent(
        "deepseek-chat",
        checkpointer=checkpointer
    )

    # 设定会话id 为thread_2  本次写死 具体业务具体设定
    config = {
        "configurable": {"thread_id": "thread_2"}
    }

    response = agent.invoke(
        {"messages": [HumanMessage(content="你好，我是虎哥，最喜欢猫猫")]},
        config
    )
    print(json.dumps(response, indent=2, default=str, ensure_ascii=False))

    response = agent.invoke(
        {"messages": [HumanMessage(content="我最喜欢的动物是什么")]},
        config
    )
    print(json.dumps(response, indent=2, default=str, ensure_ascii=False))
