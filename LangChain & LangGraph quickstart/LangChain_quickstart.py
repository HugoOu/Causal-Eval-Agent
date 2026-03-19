import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# 1. 定义模型
model = ChatOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url ="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-flash",
)

# 2. 定义 Prompt
prompt = ChatPromptTemplate.from_template("请用一句话给{topic}写个笑话。")

# 3. 定义解析器（直接把 LLM 的 Message 对象转为字符串）
parser = StrOutputParser()

# 4. 组装链（The Magic Pipe）
chain = prompt | model | parser

# 5. 调用
try:
    print("调用 Qwen-Flash 模型...")
    result = chain.invoke({"topic": "程序员"})
    print(model.model_name + ": ")
    print(result)
except Exception as e:
    print(f"调用失败：{e}")
