这是一个为你量身定制的**14天“特种兵”实战手册**。

我们将采用**“LangGraph 为骨（工程架构），DSPy 为魂（算法优化），因果推断为核（统计优势）”**的混合策略。

------

### **项目代号：Causal-Eval-Agent**

**核心目标：** 构建一个能够自动检索金融数据、进行统计学因果检验、并自动优化推理逻辑的智能体。

**技术栈：** Python, LangGraph, DSPy, Yahoo Finance (yfinance), Statsmodels.

------

### **阶段一：基建与工具链 (Day 1 - Day 3)**

**目标：** 跑通数据获取和核心统计工具。不要急着接大模型，先确保你的“手”和“眼睛”好用。

#### **Day 1: 环境配置与数据获取**

1. **安装依赖：**

   Bash

   ```
   pip install langgraph dspy-ai yfinance statsmodels pandas openai
   ```

2. **申请 API Key：**

   - 建议使用 **DeepSeek-V3** (性价比高，且适合做推理) 或 **OpenAI GPT-4o-mini**。
   - 在代码中配置好 `os.environ["OPENAI_API_KEY"]`。

3. **编写数据获取工具 (Tool):**

   - 创建一个 `tools.py`。
   - 写一个函数 `get_stock_data(ticker, start_date, end_date)`，使用 `yfinance` 获取收盘价。
   - **测试：** 确保运行代码能打印出 Apple (AAPL) 上个月的股价数据。

#### **Day 2: 核心武器——因果检验工具**

这是你简历上最大的亮点。

1. **编写统计函数：**
   - 在 `tools.py` 中增加 `run_granger_test(event_data, stock_data, max_lag=3)`。
   - 使用 `statsmodels.tsa.stattools.grangercausalitytests`。
   - **逻辑：** 如果 p-value < 0.05，返回 `True` (统计显著)；否则 `False`。
2. **封装成 Tool：**
   - 写一个上层函数 `check_causality(event_ticker, target_ticker)`。
   - *简化策略：* 为了演示，可以用“纳斯达克指数 (^IXIC)”代表“市场/宏观事件”，用个股代表“标的”。

#### **Day 3: 单元测试**

- 写一个 `test_tools.py`。
- 输入：`check_causality('^IXIC', 'AAPL')`（大盘对苹果的影响）。
- 输出：必须返回一个清晰的 JSON 或 String，例如 `{"is_causal": true, "p_value": 0.012, "lag": 1}`。
- **里程碑：** 你的 Agent 现在具备了“数学直觉”，这是普通开发写不出来的。

------

### **阶段二：DSPy 核心算法实现 (Day 4 - Day 8)**

**目标：** 用算法替代手写 Prompt。这是你应对“算法岗”面试的核心谈资。

#### **Day 4: 定义 DSPy 签名 (Signature)**

不要写一大段 Prompt，定义输入输出结构。

Python

```
import dspy

class FinancialAnalysis(dspy.Signature):
    """
    Given market data and causality test results, analyze the investment risk.
    """
    context = dspy.InputField(desc="Recent news and stock price trends")
    causal_result = dspy.InputField(desc="Statistical causality test result (p-value)")
    question = dspy.InputField()
    analysis = dspy.OutputField(desc="Detailed reasoning with risk assessment")
    decision = dspy.OutputField(desc="Buy, Sell, or Hold")
```

#### **Day 5: 构建模块与思维链 (CoT)**

Python

```
class AnalystModule(dspy.Module):
    def __init__(self):
        super().__init__()
        # 使用思维链 (ChainOfThought) 替代普通预测
        self.prog = dspy.ChainOfThought(FinancialAnalysis)
    
    def forward(self, context, causal_result, question):
        return self.prog(context=context, causal_result=causal_result, question=question)
```

#### **Day 6: 构建数据集 (The Golden Dataset)**

这是最枯燥但最重要的一步。

- 创建 10-20 条高质量数据（手动写或找 GPT-4 生成）。
- 格式：`dspy.Example(context="...", causal_result="...", question="...", analysis="...", decision="...")`。
- 把这些数据分为 `trainset` (5条) 和 `devset` (15条)。

#### **Day 7: 自动优化 Prompt (Compile)**

**高光时刻：** 使用 DSPy 的优化器自动寻找最佳 Prompt。

Python

```
from dspy.teleprompt import BootstrapFewShot

# 定义度量标准 (Metric)：比如检查输出是否包含数字、逻辑是否自洽
def validate_analysis(example, pred, trace=None):
    return len(pred.analysis) > 50 and pred.decision in ["Buy", "Sell", "Hold"]

# 编译 (Compile)
optimizer = BootstrapFewShot(metric=validate_analysis, max_bootstrapped_demos=3)
compiled_analyst = optimizer.compile(AnalystModule(), trainset=trainset)

# 保存优化后的模型
compiled_analyst.save("optimized_analyst.json")
```

- **简历写法：** “使用 BootstrapFewShot 算法自动优化 Few-Shot 示例，无需人工调试 Prompt。”

#### **Day 8: 对比实验**

- 运行未优化的 `AnalystModule` vs 优化后的 `compiled_analyst`。
- 记录结果差异（例如：优化后的回答更符合金融逻辑）。

------

### **阶段三：LangGraph 架构集成 (Day 9 - Day 11)**

**目标：** 用 LangGraph 把上面的零件组装起来，符合工业界标准。

#### **Day 9: 定义状态 (State)**

Python

```
from typing import TypedDict, Annotated

class AgentState(TypedDict):
    ticker: str
    news: str
    price_data: str
    causal_flag: bool
    final_report: str
```

#### **Day 10: 构建节点 (Nodes)**

- **Node 1 (DataFetcher):** 调用 Day 1 的 `get_stock_data`，更新 `AgentState`。
- **Node 2 (Statistician):** 调用 Day 2 的 `check_causality`，更新 `causal_flag`。
- **Node 3 (Analyst):** **关键点！** 这里加载 Day 7 保存的 `optimized_analyst.json` (DSPy Module) 来生成报告。
  - *话术：* “在 LangGraph 的分析节点中，集成了 DSPy 编译后的策略网络。”

#### **Day 11: 编排图 (Graph)**

Python

```
from langgraph.graph import StateGraph, END

workflow = StateGraph(AgentState)
workflow.add_node("fetch_data", fetch_data_node)
workflow.add_node("check_stats", check_stats_node)
workflow.add_node("analyze", analyze_node) # 内部调用 DSPy

workflow.set_entry_point("fetch_data")
workflow.add_edge("fetch_data", "check_stats")
workflow.add_edge("check_stats", "analyze")
workflow.add_edge("analyze", END)

app = workflow.compile()
```

- **生成架构图：** LangGraph 可以自动生成流程图，**截图放到你的 GitHub README 里！**

------

### **阶段四：包装与模拟面试 (Day 12 - Day 14)**

**目标：** 把代码变成 Offer。

#### **Day 12: 编写 README.md**

不要只放代码。结构如下：

1. **Project Title:** Causal-Eval-Agent.
2. **Introduction:** 一个结合了**统计学因果推断**与 **DSPy 自动提示优化**的金融分析智能体。
3. **Architecture:** 放 LangGraph 的流程图。
4. **Core Algorithm (亮点):**
   - Inference: Granger Causality Test (Statsmodels).
   - Optimization: DSPy BootstrapFewShot (metric-driven).
5. **Performance:** 放一张柱状图，对比 "Base Prompt" vs "DSPy Optimized" 的准确率。

#### **Day 13: 准备面试话术 (Q&A)**

- **Q:** 为什么用 DSPy？
  - **A:** “手动写 Prompt 是不可控的，我希望像训练神经网络一样‘训练’我的 Prompt。DSPy 允许我定义 Metric，通过梯度（或类梯度）方法自动搜索最佳的 Few-Shot 组合。”
- **Q:** 你的因果推断怎么做的？
  - **A:** “我没有盲目相信 LLM 的推理，而是挂载了一个 Python 工具运行格兰杰因果检验。只有当统计显著时 (p<0.05)，Agent 才会采信该因果关系。”

#### **Day 14: 投递与复盘**

- 检查代码注释。
- 上传 GitHub。
- 在简历上更新项目经历。

------

### **给你的特别叮嘱**

1. **别纠结 UI：** 不需要写 Streamlit 前端，控制台输出（CLI）就足够了。算法岗看的是逻辑，不是界面。
2. **别纠结数据质量：** 如果 Yahoo Finance 不好用，就用死数据（Mock Data）跑通流程。面试官看的是代码逻辑，不是你爬虫写得好不好。
3. **如果卡住了：** 问 ChatGPT/DeepSeek：“How to integrate DSPy module into a LangChain tool function?” 现在的 AI 都能写这个代码。

**现在，你的任务是完成 Day 1 的环境配置。Good luck!**