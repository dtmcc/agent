import json

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

# # 基于内存的会话记忆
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

# 记忆管理
# 修剪    拿到全部历史消息时  先移除前N条或后N条 再调用
# 删除    拿到全部历史消息时  直接删除
# 摘要    拿到全部历史消息时  先对所有对话进行摘要为一条

from langchain.agents.middleware import SummarizationMiddleware

if __name__ == "__main__":
    # 初始化 checkpoint
    checkpointer = InMemorySaver()

    # 初始化中间件
    # https://docs.langchain.com/oss/python/langchain/middleware/built-in#configuration-options-4
    middleware = SummarizationMiddleware(
        model="deepseek-chat",  # 总结消息的LLM 可以和业务的不同 使用小模型即可
        trigger=("messages", 3),  # 触发时机 当消息超过3条时 进行总结  可配置按比例触发 按token触发 按messages触发
        keep=("messages", 2)  # 保留的会话数
    )

    # agent
    agent = create_agent(
        model="deepseek-chat",
        middleware=[middleware],
        checkpointer=checkpointer
    )

    config: RunnableConfig = {"configurable": {"thread_id": "thread_3"}}

    # 制造长会话历史
    agent.invoke({"messages": [HumanMessage(content="你好_我是虎哥.")]}, config)
    agent.invoke({"messages": [HumanMessage(content="我最喜欢的运动是乒乓")]}, config)
    agent.invoke({"messages": [HumanMessage(content="我最喜欢的动物是猫猫")]}, config)

    # 看最终结果 有没有触发前面的会话压缩和最后结果
    final_response = agent.invoke({"messages": HumanMessage(content="你还记得我吗?")}, config)
    print(json.dumps(final_response, indent=2, default=str, ensure_ascii=False))
