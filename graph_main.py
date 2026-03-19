import os
import dspy
from typing import TypedDict, Annotated, Sequence
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI

from tools import Causal_Test_Tool, Retrieve_Report_Tool
from dspy_core import AgentReasoningCore, lm

load_dotenv()
dspy.settings.configure(lm=lm)

# 1. 定义图状态 (State)
# State 包含了对话历史以及工具提取出的关键信息
class AgentState(TypedDict):