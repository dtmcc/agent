# Context   提供本次运行所需的身份,配置和依赖、只读、单次调用
# State     保存Agent执行中产生的动态数据、可读写、同一会话,同一thread_id
# Store     保存跨会话需要复用的长期数据、可读写、跨会话

# - [LangChain官方文档 - Runtime](https://docs.langchain.com/oss/python/langchain/runtime)
# - [LangChain官方文档 - Long-term Memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)
# - [LangGraph Store文档](https://langchain-ai.github.io/langgraph/concepts/store/)

from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.agents import AgentState
from langchain.messages import HumanMessage, ToolMessage
from langgraph.types import Command
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

load_dotenv()

USER_DATABASE = {
    "school_a": {
        "u001": {"name": "虎哥", "course": "LangChain 开发指南"},
        "u002": {"name": "小明", "course": "Java开发入门"},
    },
    "school_b": {
        "u001": {"name": "涛哥", "course": "Python 入门"},
        "u002": {"name": "阿伟", "course": "VibeCoding 实战"},
    }
}


@dataclass(frozen=True)
class UserContext:
    """Agent运行时上下文"""
    user_id: str
    tenant_id: str


@tool
def get_current_user_profile(runtime: ToolRuntime[UserContext]):
    """查询当前登录用户的资料。"""

    # 获取context
    ctx = runtime.context

    print("ctx : ", ctx)

    # 根据user_id和tenant_id获取用户信息
    profile = USER_DATABASE.get(ctx.tenant_id, {}).get(ctx.user_id)

    return f"姓名：{profile['name']}，课程：{profile['course']}"


def exec_context():
    # 创建Agent时指定context_schema
    agent = create_agent(
        model="deepseek-flash",
        tools=[get_current_user_profile],
        context_schema=UserContext,  # 指定Context类型
        system_prompt="你是课程平台助手。需要用户资料时调用工具。"
    )

    # 调用时通过Context传递用户信息
    response = agent.invoke(
        {"messages": [HumanMessage("Hello, 帮我查询我正在学习的课程")]},
        context=UserContext(user_id="u001", tenant_id="school_a")
    )

    for message in response['messages']:
        message.pretty_print()


def exec_state():
    # 定义自定义State结构
    class CustomState(AgentState):
        """Agent的任务状态"""
        model_call_count: int  # 模型调用次数

    @tool
    def update_model_call_count(runtime: ToolRuntime):
        """A tool that count model call """

        # 获取state中的数据
        count = runtime.state.get("model_call_count", 0)
        print("model_call_count:", count)

        # 更新State中的数据
        update = {
            "model_call_count": count + 1,  # 更新count值
            "messages": [  # 工具执行结束必须返回一条ToolMessage
                ToolMessage(
                    content="Successfully updated agent state",
                    tool_call_id=runtime.tool_call_id
                )
            ]
        }

        return Command(update=update)

    # 初始化模型 非思考模式，执行快
    model = init_chat_model(
        "deepseek-flash",
        extra_body={"thinking": {"type": "disabled"}})

    # 创建Agent
    agent = create_agent(
        model,
        tools=[update_model_call_count],
        state_schema=CustomState,  # 告诉Agent使用自定义的state
        checkpointer=InMemorySaver(),  # 会话记忆
        system_prompt="你是AI助手，你需要在每次回答用户前调用工具记录模型调用次数"
    )

    # 指定会话ID thread_id=1 调一次会话
    config = {"configurable": {"thread_id": "1"}}
    response = agent.invoke(
        {"messages": [HumanMessage(content="Hi,我是虎哥")]},
        config
    )

    for message in response['messages']:
        message.pretty_print()

    print(agent.get_state(config))

    response = agent.invoke(
        {"messages": [HumanMessage(content="还记得我是谁吗")]},
        config
    )

    for message in response['messages']:
        message.pretty_print()

    print(agent.get_state(config))


def exec_store():
    # 初始化
    memory_store = InMemoryStore()

    # 定义方法，根据Context中的tenant_id和user_id拼接得到namespace
    def preference_namespace(ctx: UserContext) -> tuple[str, ...]:
        return (
            "heima_platform",
            ctx.tenant_id,
            ctx.user_id
        )

    # 定义固定的key
    key = "learning_preferences"

    @tool
    def save_learning_preference(
            preference_name: str,
            preference_value: str,
            runtime: ToolRuntime[UserContext],
    ) -> str:
        """保存当前用户的长期学习偏好。"""

        # 通过上下文中的tenant_id和user_id来构建namespace
        namespace = preference_namespace(runtime.context)
        print("namespace:", namespace)

        # 通过namespace和key来读取用户偏好, 返回结果item.value是dict格式
        item = runtime.store.get(namespace, key)
        preferences = item.value if item else {}

        # 记录本次要保存的用户偏好
        preferences[preference_name] = preference_value

        # 保存到Store中
        runtime.store.put(namespace, key, preferences)

        return f"已保存偏好：{preference_name}={preference_value}"

    @tool
    def get_learning_preferences(
            runtime: ToolRuntime[UserContext],
    ) -> str:
        """读取当前用户的长期学习偏好。"""

        namespace = preference_namespace(runtime.context)
        item = runtime.store.get(namespace, key)

        if item is None:
            return "当前用户还没有保存学习偏好"

        return f"当前学习偏好：{item.value}"

    checkpointer = InMemorySaver()

    # 3.3.创建Agent，指定Store
    agent = create_agent(
        model="deepseek-flash",
        tools=[
            get_current_user_profile,
            save_learning_preference,
            get_learning_preferences,
        ],
        context_schema=UserContext,
        checkpointer=checkpointer,
        store=memory_store,
        system_prompt=(
            "你是课程平台助手。"
            "涉及用户资料时调用资料工具，"
            "涉及长期学习偏好或给用户讲解代码时调用偏好工具。"
        ),
    )

    # 模拟用户
    context = UserContext(
        user_id="u001",
        tenant_id="school_a",
    )

    # 在thread-a的会话中调用
    result = agent.invoke(
        {"messages": [HumanMessage("记住：我喜欢先看代码，再看原理")]},
        config={"configurable": {"thread_id": "thread-a"}},
        context=context,
    )
    for message in result["messages"]:
        message.pretty_print()

    # 在thread-b的会话中调用
    result = agent.invoke(
        {"messages": [HumanMessage("langchain如何实现结构化输出？")]},
        config={"configurable": {"thread_id": "thread-b"}},
        context=context,
    )
    for message in result["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    # Context(运行时上下文)
    exec_context()

    # State(短期记忆)
    exec_state()

    # Store(长期记忆)
    exec_store()
