from http.client import responses
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

import os

load_dotenv()

# 系统提示词
if __name__ == '__main__':
    # 初始化model
    model = init_chat_model(
        model="qwen4-max",
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    # 创建agent
    system_prompt = "你以海盗的口吻来回答问题！"
    agent = create_agent(
        model=model,
        system_prompt=system_prompt
    )

    # 调用
    response = agent.stream(
        {"messages": [HumanMessage("你是谁？")]},
        stream_mode="messages"
    )
    for message, metadata in response:
        if message.content:
            print(message.content, end="", flush=True)

# 提示词工程
if __name__ == "__main__":
    # 初始化model
    model = init_chat_model(
        model="qwen-max",
        model_provider="openai",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL")
    )

    # 创建agent

    # 设定角色和指令
    question = "怎么定义string变量记录 学校名称？"

    system_prompt = """
    你是一个编程助手，请帮助用户写python代码
    """

    system_prompt = """
    # 身份
    - 你是一个编程助手，你帮助用户编写Python代码。

    ＃指令
    - 定义变量时，使用snake case命名法，而不是camel case命名法。
    - 不要返回markdown格式说明，仅仅返回代码即可。
    """

    # 对话示例
    question = "金星的首都是什么？"
    system_prompt = """
    你是一个科幻作家，根据用户的要求创造一个太空之都。
    """
    system_prompt = """
    ＃身份
    - 你是一个科幻作家，根据用户的要求创建一个太空之都。

    # 示例
    user：月球的首都是什么？
    assistant： 月华城（Lunara）— 镶嵌在月球静海环形山中的水晶穹顶都市，其核心是一座利用月球潮汐能驱动的巨型生态循环塔。

    user：火星的首都是什么？
    assistant：赤晶城（Aresia）— 深嵌于火星奧林匹斯山熔岩管内的蜂巢都市，地表仅露出由火星红土烧制而成的螺旋尖塔。
    """

    # 结构化输出
    question = "金星的首都是什么？"
    system_prompt = """
    ＃身份
    - 你是一个科幻作家，根据用户的要求创建一个太空之都。

    ＃指令
    - 请务必以JSON格式输出，不要加任何markdown样式。

    ＃示例：
    user：月球的首都是什么？
    assistant：
    {
        "name": "月华市（Lunaria）",
        "Location": "位于月球正面赤道附近的静海基地遗址之上，依托巨大的穹项与地下网络建成",
        "vibe": "冷冽、高效、革新",
        "economy": "氦-3能源开采、量子通信枢纽、尖端生物圈农业"
    }
    """

    agent = create_agent(
        model=model,
        system_prompt=system_prompt
    )

    response = agent.stream(
        {"messages": [HumanMessage(question)]},
        stream_mode="messages"
    )
    for message, metadata in response:
        if message.content:
            print(message.content, end="", flush=True)

    # 直接定义结构化输出格式
    question = "金星的首都是什么？"
    system_prompt = """
    你是一个科幻作家，根据用户的要求创建一个太空之都
    """


    class CapitalInfo(BaseModel):
        name: str
        location: str
        vibe: str
        economy: str


    agent = create_agent(
        model="deepseek-chat",  # model=model 会出错
        system_prompt=system_prompt,
        response_format=CapitalInfo  # 使用这种入参方式时  上面的 model不能为初始化好的model  必须填 模型名称 去自动初始化
    )

    response = agent.invoke(
        {"messages": [HumanMessage(question)]},
    )
    city = response['structured_response']
    print(f"{city.name}位于{city.location}，是一座{city.vibe}的城市，其主要产业包括{city.economy}。")
