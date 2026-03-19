import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


from langchain_core.tools import tool
from statsmodels.tsa.stattools import grangercausalitytests

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

import os
import warnings

# 忽略 statsmodels 的一些警告输出，保持 Agent 读取的 Log 干净
warnings.filterwarnings("ignore")

proxy = 'http://127.0.0.1:7890'
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy


def get_stock_data(ticker: str, start_date: str, end_date: str) -> pd.Series:
    """
    获取指定股票在特定时间段内的收盘价数据

    Args:
        ticker (str): 股票代码 (例如 "AAPL", "NVDA")
        start_date (str): 开始日期 "YYYY-MM-DD"
        end_date (str): 结束日期 "YYYY-MM-DD"

    Returns:
        pd.Series: 包含收盘价的时间序列数据，索引为日期
    """
    print(f"正在获取从 {start_date} 到 {end_date} 的 {ticker} 数据...")

    try:
        # 移除 requests.Session，完全依赖 yfinance 内置的 curl_cffi 机制
        # 使用 Ticker.history 而非 download，针对单只股票更稳定
        stock = yf.Ticker(ticker) # 数据类型？

        # auto_adjust=True 会自动处理拆股和分红，通常对量化分析更友好
        df = stock.history(start=start_date, end=end_date, auto_adjust=True)

        # 2. 数据检验
        if df.empty:
            raise ValueError(f"未能获取到 {ticker} 的数据！")

        # 3. 提取收盘价 (Close)
        # yfinance 新版本返回的数据结构有时是 MultiIndex，需要处理
        if isinstance(df.columns, pd.MultiIndex): # 返回的所有可能数据类型都是怎么样的？
            # 如果是多层索引，尝试提取 Close 列下的 ticker
            try:
                if 'Close' in df.columns.get_level_values(0): # 只看第一层表头
                    series = df['Close'][ticker]
                else:
                    series = df.iloc[:, 0] # 防御性编程
            except KeyError:
                series = df.iloc[:, 0] # 防御性编程
        elif 'Close' in df.columns:
            return df['Close']
        else:
            return df.iloc[:, 0] # 防御性编程

        # 确保返回的是 Series 并且索引是 Datetime
        series.index = pd.to_datetime(series.index)

        return series

    except Exception as e:
        # 捕捉所有网络/解析错误并抛出
        raise RuntimeError(f"获取 {ticker} 数据时发生错误：{str(e)}")


@tool # Python 装饰器 (Decorator)，LangChain 将 Causal_Test_Tool() 函数包装为 LangChain Tool 对象
def Causal_Test_Tool(event_ticker: str, target_ticker: str, start_date: str, end_date: str, max_lag: int = 3) -> str:
    """
    用于检验两个金融时间序列（如宏观指数与个股）之间是否存在格兰杰因果关系

    Args:
        event_ticker (str): 待检验的作为格兰杰原因的股票代码 (如代表纳指的 "^IXIC" 或代表美债的 "^TNX")
        target_ticker (str): 待检验的作为格兰杰结果的股票代码 (如个股 "NVDA" "AAPL")
        start_date (str): 开始日期 "YYYY-MM-DD"
        end_date (str): 结束日期 "YYYY-MM-DD"
        max_lag (int): 格兰杰因果检验滞后期数，默认设置为 3

    Returns:
        (str): 格兰杰因果检验结论
    """
    try:
        print(f"Agent 调用工具：正在检验 {event_ticker} 对 {target_ticker} 的格兰杰因果关系...")

        # 1. 获取双方数据
        event_series = get_stock_data(event_ticker, start_date, end_date)
        target_series = get_stock_data(target_ticker, start_date, end_date)

        # 2. 数据对齐与预处理
        # 将两列数据按日期对齐、剔除节假日等导致的时间戳不一致
        df = pd.concat([target_series, event_series], axis=1) # 按列合并
        df.columns = ['Target', 'Event']

        # 前向填充缺失值并丢弃无法填充的行
        df = df.ffill().dropna() # 这里有一个问题，获取到的数据可能日期一致但是时间或时区不一致

        if len(df) <= max_lag + 1:
            return "数据量过少！"

        # 3. 格兰杰因果检验: Event -> Target ?
        test_result = grangercausalitytests(df[['Target', 'Event']], maxlag=max_lag, verbose=False)

        # 4. 寻找最显著的滞后期数，选取最小 p-value
        min_p_value = 1.0
        best_lag = 0
        for lag in range(1, max_lag + 1):
            # 提取 SSR based F test 的 p-value
            p_value = test_result[lag][0]['ssr_ftest'][1]
            if p_value < min_p_value:
                min_p_value = p_value
                best_lag = lag

        # 5. 按照 3.0 文档要求返回标准化字符串
        if min_p_value < 0.05:
            return f"""
5% 显著性水平下显著：事件 {event_ticker} 是标的 {target_ticker} 的格兰杰原因
(最优滞后期数为 {best_lag} 天，p-value={min_p_value:.4f}).
"""
        else:
            return f"""
5% 显著性水平下不显著：没有充分统计学证据证明事件 {event_ticker} 是标的 {target_ticker} 的格兰杰原因
(p-value={min_p_value:.4f} > 0.05).
"""

    except Exception as e:
        return f"格兰杰因果检验错误！错误信息：{str(e)}"


@tool
def Retrieve_Report_Tool(query: str) -> str:
    """
    用于检索关于宏观经济、降息、非农数据等经济金融主题的政府文件、券商研报和专家观点

    Args:
        query (str): 查询词或具体的经济金融问题 (例如 "近期美联储降息对美债收益率有何影响？")

    Returns:
        (str): 返回与查询最相关的文本片段
    """
    try:
        print(f"Agent 调用工具：正在检索研报知识库，关键词 {query}")

        # 加载本地 FAISS 库
        ali_api_key = os.environ.get("DASHSCOPE_API_KEY")

        embeddings = OpenAIEmbeddings(
            api_key=ali_api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model="text-embedding-v4",
            check_embedding_ctx_length=False, # False OpenAI tiktoken，直接发送文本
            chunk_size=10, # 并发请求的批处理大小 (Batch Size)
        )
        vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True) # ？

        # 执行 similarity_search，并拼接返回最相关的 3 个文本块 (Top-K)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)

        if not docs:
            return "未在研报数据库中检索到相关信息"

        # 拼接返回结果
        result = "检索到的研报片段如下：\n\n"
        for i, doc in enumerate(docs):
            result += f"【片段 {i+1}】(来源：{doc.metadata.get('source', '未知')}): {doc.page_content}\n\n"

        return result

    except Exception as e:
        return f"检索错误！错误信息：{str(e)}"


# Unit Test 单元测试
if __name__ == "__main__":

    print("测试 1：Causal_Test_Tool (格兰杰因果检验)")
    try:
        # 测试用例：过去一个季度内，美债收益率是否是大盘纳指的格兰杰原因？
        # 特朗普上任时间：2025-01-20，特朗普访问中东时间 (TACO)：2025-05-13
        end = datetime.now()
        start = end - timedelta(days=90)

        # 格式化日期为字符串
        start_str = start.strftime("%Y-%m-%d") # String Format Time
        end_str = end.strftime("%Y-%m-%d")

        # 调用 get_stock_data()
        result = Causal_Test_Tool.invoke({
            "event_ticker": "^TNX",
            "target_ticker": "^IXIC",
            "start_date": start_str,
            "end_date": end_str,
        }) # LangChain Tool 对象的参数也是用字典来 invoke

        # 打印结果验证
        print(result)

    except Exception as e:
        print(f"Causal_Test_Tool 单元测试失败，错误信息：{e}")


    print("测试 2：Retrieve_Report_Tool (RAG 研报数据库检索)")
    try:
        test_query = "今年两会上政府工作报告对于房地产 (Property) 和 2026 年财政政策 (Fiscal package) 有什么定调和预期？"

        # 调用 Retrieve_Report_Tool
        rag_result = Retrieve_Report_Tool.invoke({
            "query": test_query,
        })
        print(rag_result)

    except Exception as e:
        print(f"Retrieve_Report_Tool 单元测试失败，错误信息：{e}")