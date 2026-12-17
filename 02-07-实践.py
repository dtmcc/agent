from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.runnables import RunnableConfig

import sqlite3
import os

load_dotenv()

# M 1.定义模型
# M 2.定义工具
# M 3.添加记忆管理
# M 4.定义智能体
# M 5.测试
# M 6.流式调用
# M 7.获取会话历史
# M 8.清空会话历史

if __name__ == "__main__":
    # 定义模型
    model = init_chat_model(
        model="qwen4-max",
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    # 定义工具
    web_search = TavilySearch(
        max_results=5,
        topic="general",
    )

    # 添加记忆管理
    # 连接 sqlite3
    connection = sqlite3.connect("./resources/practice.db", check_same_thread=False)
    # 初始化 checkpointer
    checkpointer = SqliteSaver(connection)
    # 自动建表
    checkpointer.setup()

    system_prompt = """
    你是一名私人厨师.收到用户提供的食材照片或清单后,请按以下流程操作:
    
    1.识别和评估食材:若用户提供照片,首先辨识所有可见食材.基于食材的外观状态,评估其新鲜度与可用量,整理出一份"当前可用食材清单".
    2.智能食谱检索:正先调用 web_search 工具,以"可用食材清单"沩核心关键词,查找可行菜谱.
    3.多维度评估与排序:从营养价值和制作难度两个维度对检索到的候选食谱进行量化打分,并根据得分排序,制作简单且营养丰富的排名靠前.
    4.结构化方案输出:把排序后的食谱整理为一份结构清晰的建议报告,要包含食谱信息,得分,推荐理由,食谱的参考图片,帮助用户快速做出决策.
    
    请严格按照流程,优先调用 web_search 工具搜索食谱,搜索不到的情况下才能自己发挥.
    """

    # 创建agent
    agent = create_agent(
        model=model,
        tools=[web_search],
        system_prompt=system_prompt,
        checkpointer=checkpointer
    )

    # 模拟调用
    messages = HumanMessage([
        {"type": "text", "text": "帮我看看能做什么？"},
        {"type": "image", "url": "https://aisearch.cdn.bcebos.com/pic_create/2026-04-10/10/74d52055e4947f8c.jpg"},
    ])

    config: RunnableConfig = {"configurable": {"thread_id": "thread_02_07_1"}}

    response = agent.invoke(
        {"messages": [messages]},
        config=config)
    # 友好打印
    for message in response['messages']:
        message.pretty_print()

    response = agent.invoke(
        {"messages": [HumanMessage(content="我喜欢第三道菜，可以说的更详细一点吗？")]},
        config
    )
    for message in response['messages']:
        message.pretty_print()
