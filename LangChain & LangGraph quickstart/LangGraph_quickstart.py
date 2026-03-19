from typing import Annotated
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import os

# 1. 定义状态 (State)
# 这里我们只需要保存消息列表，add_message 会自动处理追加而不是覆盖
class State(TypedDict): # 状态机，继承自 TypedDict，即状态机的内存是一个字典型数据结构
    message: Annotated[list, add_messages] # 该字典包含一个 key，为 message
    # Annotated 是一个标准库中的标签，for LangGraph 在 StateGraph.compile() 时提示新状态与旧状态的处理逻辑
    # list: 表明 state["message"] 是一个列表，参数 1 for 类型检查
    # add_messages: 当返回新状态时，LangGraph 执行 add_message 函数，将列表合并 (记忆)
    # 参数 2 for LangGraph，是一个 Reducer 函数 (规约函数)

graph_builder = StateGraph(State) # 初始化图的蓝图，定义图中节点的数据结构如 State 所定义
# StateGraph() 是一个类，其中 schema 参数被设置为 State 数据类型，表明图中节点数据结构定义

# 2. 定义节点 (Nodes)
model = ChatOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-flash",
)

def chatbot(state: State): # 冒号表明 state 形参所含是一个 State 数据结构
    # 输入是当前状态，输出是状态的更新
    # 输入：当图运行至 chatbot 节点时，会将当前的完整状态词典传入 state 参数
    # 在下面传入的就是 [("user", "你好，我是新手")]
    return {"message": [model.invoke(state["message"])]}
    # 输出：返回更新，也符合 {"message":[new_msg]} 的数据结构，也即 state: State，则执行 add_messages

# 3. 构建图
graph_builder.add_node("chatbot", chatbot) # 添加节点
graph_builder.add_edge(START, "chatbot") # 入口
graph_builder.add_edge("chatbot", END) # 出口 (如果是 Agent，这里通常会循环)

# 4. 编译图 (Compile) -> 这一步把它变成了可执行对象
graph = graph_builder.compile()

# 5. 调用
response = graph.invoke({"message": [("user", "你好，我是新手")]}) # invoke() 传入初始状态
# 语法糖 (Auto-Casting Syntactic Suger):
# ("user", "你好) <-> HumanMessage(content="你好")
# ("assistant", "你好) <-> AIMessage(content="你好")
# ("system", "你是猫") <-> SystemMessage(content="你是猫")
print(response["message"][-1].content) # 等价于 parser