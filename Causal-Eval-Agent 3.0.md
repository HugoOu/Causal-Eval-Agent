这份**“Causal-Eval-Agent 3.0”项目实战说明书**将按照模块化的逻辑为你拆解。我们的核心思路是：自底向上（Bottom-up）构建，先准备好工具（手眼），再塑造思维链（大脑），最后用流程图（神经）将它们串联起来。

以下是详细的按步骤实施指南：

------

### 第一步：环境配置与基建 (Infrastructure)

这是所有工作的前提，确保你的开发环境具备所需的全部火力。

1. **创建虚拟环境与安装核心依赖：**

   - 新建一个 Python 项目文件夹 `causal_agent_project`。

   - 执行以下命令安装依赖：

     Bash

     ```
     pip install langgraph langchain langchain-openai dspy-ai yfinance statsmodels pandas faiss-cpu tiktoken
     ```

2. **配置 API 密钥：**

   - 在项目根目录新建 `.env` 文件，填入你的大模型 API 密钥（推荐使用 OpenAI 或接入 DeepSeek 的 API）。
   - 在代码入口处使用 `dotenv` 加载环境变量。

------

### 第二步：构建双轨感知系统 (The Tools: Quant & Qual)

在这一步，你需要为 Agent 打造两把“利器”：一把用于看懂宏观数据的因果（量化），一把用于查阅专家的观点（质性）。

#### 2.1 构建“量化”感知：格兰杰因果检验工具

这一步将发挥你的统计学核心优势。

1. **编写数据获取模块：** 使用 `yfinance` 编写函数，能够根据输入的股票代码（如 `AAPL`）或宏观指数代码（如 `^TNX` 代表美债收益率），获取指定时间段的历史收盘价。
2. **编写因果检验模块：** * 导入 `statsmodels.tsa.stattools.grangercausalitytests`。
   - 编写一个 Python 函数 `check_causality(event_series, target_series, max_lag)`。
   - **核心逻辑：** 提取检验结果的 p-value。如果 `p-value < 0.05`，则函数返回字符串：“统计显著：事件 A 对标的 B 具有格兰杰因果关系”；否则返回：“噪音：无显著统计学因果关系”。
3. **封装为工具：** 使用 LangChain 的 `@tool` 装饰器，将上述逻辑封装为一个名为 `Causal_Test_Tool` 的工具，并写清楚工具的 `description`（这对 Agent 正确调用至关重要）。

#### 2.2 构建“质性”感知：轻量级 RAG 检索工具

1. **准备语料：** 去网上下载 5-10 份关于近期宏观经济（如降息、非农数据）的权威券商 PDF 研报，放入 `data/reports/` 文件夹。
2. **构建向量库：**
   - 编写一个独立脚本 `build_vector_db.py`。
   - 使用 LangChain 的 `PyPDFLoader` 读取研报，使用 `RecursiveCharacterTextSplitter` 进行文本切块（Chunking）。
   - 使用 `OpenAIEmbeddings` 将文本块向量化，并存入本地的 `FAISS` 向量数据库中，保存至本地路径。
3. **封装为工具：** 编写一个 `@tool` 名为 `Retrieve_Report_Tool`。它的逻辑是：接收查询词（Query），加载本地 FAISS 库，执行 `similarity_search`，并拼接返回最相关的 3 个文本块（Top-K）。

------

### 第三步：构建自优化大脑 (DSPy Reasoning Core)

这一步是算法岗的精髓。我们不手写容易崩溃的 Prompt，而是定义 DSPy 结构，让它自己学会思考。

1. **定义签名 (Signature)：**
   - 明确输入与输出。输入包含：`context` (来自 RAG 的研报片段)、`causal_result` (来自检验工具的结果)、`question` (用户的原始问题)。
   - 输出包含：`reasoning` (思维链推理过程)、`action` (下一步行动或最终结论)。
2. **构建 CoT 模块：**
   - 继承 `dspy.Module` 创建 `AgentReasoningCore` 类。
   - 在初始化中声明使用 `dspy.ChainOfThought(YourSignature)`。
3. **编写评测指标 (Metric)：** * 写一个 Python 函数 `evaluate_logic(example, pred, trace=None)`。
   - 逻辑示例：检查 `pred.reasoning` 长度是否达标；检查如果 `causal_result` 显示“无显著因果”，Agent 的 `pred.action` 是否忠实地表达了“依据不足”而不是胡编乱造（幻觉惩罚）。
4. **执行自动优化 (Compile)：**
   - 手动撰写 10 条高质量的问答对作为 `trainset`（黄金数据集）。
   - 使用 `BootstrapFewShot` 优化器，以你写的 Metric 为指导，自动生成并筛选最佳的 Few-Shot 示例，保存为 `optimized_core.json`。

------

### 第四步：构建动态路由神经 (LangGraph ReAct)

现在，把工具（第二步）和大脑（第三步）用图结构（Graph）缝合起来，赋予它自主决定走向的能力。

1. **定义图状态 (State)：**
   - 使用 `TypedDict` 定义 `AgentState`。里面需要包含：`messages` (对话历史)、`current_observation` (工具返回的结果)。
2. **构建节点 (Nodes)：**
   - **Agent Node (思考节点):** 这个节点接收当前状态，调用第三步保存的 `optimized_core.json`（DSPy 大脑）。如果大脑决定调用工具，就输出工具名和参数；如果大脑认为信息已经充足，就输出最终答案。
   - **Tool Node (执行节点):** 使用 LangGraph 的 `ToolNode`，将第一步做好的 `Causal_Test_Tool` 和 `Retrieve_Report_Tool` 绑定进去。
3. **编排边与条件路由 (Edges & Conditional Routing)：**
   - 将 `START` 连接到 `Agent Node`。
   - 在 `Agent Node` 后面设置**条件边 (Conditional Edge)**：
     - 如果 Agent 输出需要调用工具 $\to$ 走向 `Tool Node`。
     - 如果 Agent 输出了最终答案 $\to$ 走向 `END`。
   - **形成闭环：** 必须将 `Tool Node` 的输出直接连回 `Agent Node`，以便 Agent 看到工具的结果后继续思考（这就是 ReAct 循环的核心）。
4. **编译与运行：** 调用 `app = workflow.compile()`，你的智能体就彻底活了。

------

### 第五步：测试与数据对比 (Evaluation & Metrics)

这是向面试官证明你“不是一般开发，而是算法工程师”的关键步骤。

1. **准备测试集：** 另外准备 20 个复杂的金融宏观问题（不在训练集内的）。
2. **跑 Baseline：** 用未经过 DSPy 优化的纯基座模型（Base Model）跑这 20 个问题，记录它的表现（比如经常出现因果倒置、或者不调用工具直接瞎猜）。
3. **跑 Causal-Eval-Agent：** 用你最终编译好的系统跑这 20 个问题。
4. **统计提升度：** 重点统计“工具调用成功率”、“逻辑自洽率”（可以使用另一个大模型作为裁判 LLM-as-a-Judge 来打分）。画出一张对比柱状图。

------

### 第六步：开源展示与简历包装 (Showcase)

1. **GitHub 仓库整理：** * 结构清晰：`tools/`, `dspy_core/`, `graph/`, `eval/`。
   - 添加 `README.md`。
2. **README 撰写要点：**
   - 开头放上 LangGraph 自动生成的**流程图**。
   - 放上第五步生成的**对比柱状图**。
   - 截取一段精彩的 **Console Log**：展示 Agent 是如何先调用 RAG 查阅研报，发现存在歧义后，主动调用格兰杰因果检验，最终基于 p-value 得出严谨结论的全过程。