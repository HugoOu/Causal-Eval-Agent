import dspy
from dspy.teleprompt import BootstrapFewShot
import os
from dotenv import load_dotenv

# 加载环境变量中的 API Key
load_dotenv()
# 配置 DSPy 使用的底层语言模型
lm = dspy.LM(
    model="openai/qwen3-max",
    api_key=os.environ.get("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
dspy.settings.configure(lm=lm) # 将该模型设置为默认值

class AgentSignature(dspy.Signature): # DSPy 签名 (Signature)
    """
    你是一个经验丰富、科学严谨的宏微观经济金融分析师。请结合检索到的研报片段和统计学格兰杰因果检验结果，回答用户的经济金融问题
    """
    # 输入字段，InputField() 声明输入变量
    context = dspy.InputField(desc="来自 RAG 研报数据库的权威政府报告、券商研报、专家知识") # description: Prompt
    causal_result = dspy.InputField(desc="来自统计学工具的格兰杰因果检验结果")
    question = dspy.InputField(desc="用户提出的宏微观经济或金融投资问题")

    # 输出字段
    reasoning = dspy.OutputField(desc="详细的思维连推理过程，必须综合考量 context 和 causal_result，不要胡编乱造")
    action = dspy.OutputField(desc="最终结论或下一步建议 (例如：建议买入/官网/依据不足等)")


class AgentReasoningCore(dspy.Module):
    def __init__(self):
        super().__init__() # 调用父类 dspy.Module 的初始化方法
        # 声明使用带思维链的 Signature
        self.prog = dspy.ChainOfThought(AgentSignature) # 在 action 之前先 reasoning

    def forward(self, context, causal_result, question):
        # 执行推理并返回结果
        return self.prog(context=context, causal_result=causal_result, question=question)


def evaluate_logic(example, pred, trace=None): # Deterministic Evaluation: example 是 trainset，pred 是生成的回答
    """
    评估 Agent 输出质量的 Metric 函数
    """
    score = 0.0

    # 1. 基础逻辑：推理过程长度需达标
    if len(pred.reasoning) > 50: # pred 是 Prediction 对象，这里的 reasoning 就是上面签字部分定义的
        score += 0.5

    # 2. 幻觉惩罚与忠实度检查
    if '不显著' in example.causal_result or '没有充分' in example.causal_result:
        if '依据不足' in pred.action or '观望' in pred.action or '无显著' in pred.reasoning:
            score += 0.5

    else:
        # 若格兰杰因果检验显著
        score += 0.5

    return score >= 1.0 # 返回布尔值，BootstrapFewShot 根据布尔值筛选


def compile_agent():
    print("构建高质量参考数据并训练...")

    # 人工高质量训练数据
    trainset = [
        # 场景 1：双重确认 - 宏观流动性与科技股 (买入)
        dspy.Example(
            context="美联储宣布降息50个基点，市场流动性预期大幅增加，多家券商认为这将系统性提升成长股估值。",
            causal_result="5% 显著性水平下显著：事件 ^TNX (美债收益率) 是标的 ^IXIC (纳指) 的格兰杰原因 (p-value=0.0120).",
            question="近期美联储降息和美债收益率下行，对纳斯达克指数有明确的拉动作用吗？我应该如何操作？",
            reasoning="检索到的研报明确指出降息增加了市场的流动性预期，利好成长股。同时，量化工具的结果确认了美债收益率(^TNX)对纳指(^IXIC)存在统计学上高度显著的格兰杰因果关系 (p=0.0120 < 0.05)。定性与定量双重验证了宏观流动性变化正在实质性地驱动科技股估值。",
            action="明确利好，建议逢低买入并超配纳指相关资产。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 2：研报看好，但统计不显著 - 房地产政策与地产股 (观望/依据不足)
        dspy.Example(
            context="本周出台了多项房地产刺激政策，包括降低首付比例和贷款利率，专家普遍认为楼市将迎来金九银十的复苏。",
            causal_result="5% 显著性水平下不显著：没有充分统计学证据证明事件 Policy_Index 是标的 Vanke (万科) 的格兰杰原因 (p-value=0.3500 > 0.05).",
            question="出台了这么多房地产利好政策，我现在是不是应该满仓抄底地产股？",
            reasoning="虽然研报和专家观点对近期的房地产刺激政策持乐观态度，但量化工具的格兰杰因果检验显示 p-value 高达 0.35，远大于 0.05 的显著性水平。这意味着在当前的统计样本下，政策发布并未对该标的股价形成实质性的因果驱动。盲目听从消息面存在极大的追高风险。",
            action="依据不足，无法确认实质性利好，建议保持观望，不要盲目抄底。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 3：双重确认 - 通胀与避险资产 (买入)
        dspy.Example(
            context="最新公布的 CPI 数据超预期，通胀粘性依然很强，地缘政治冲突频发，机构建议增配避险资产。",
            causal_result="5% 显著性水平下显著：事件 CPI_Index 是标的 GLD (黄金ETF) 的格兰杰原因 (p-value=0.0080).",
            question="通胀一直下不来，加上中东局势紧张，这真的会推高黄金价格吗？",
            reasoning="研报指出当前宏观环境处于“高通胀+地缘风险”的叠加期，逻辑上利好避险资产。格兰杰因果检验证明，CPI 指数的变化对黄金ETF(GLD)具有极强的统计学因果关系 (p=0.0080 < 0.05)。这说明通胀数据确实是驱动金价上涨的核心原因之一。",
            action="因果关系明确，建议买入并配置黄金资产以对冲宏观风险。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 4：研报看空，但统计不显著 - 消费降级与特定个股 (观望/依据不足)
        dspy.Example(
            context="宏观数据显示居民储蓄率上升，消费意愿下降，多家机构发布了关于“消费降级”的悲观研报，看空可选消费板块。",
            causal_result="5% 显著性水平下不显著：没有充分统计学证据证明事件 Consumer_Confidence 是标的 TSLA (特斯拉) 的格兰杰原因 (p-value=0.4200 > 0.05).",
            question="大家都说消费降级了，那特斯拉的股价是不是马上要暴跌？我需要清仓吗？",
            reasoning="尽管研报指出了宏观层面消费意愿下降的趋势，但基于格兰杰检验的结果，消费者信心指数对特斯拉(TSLA)股价的影响在统计学上是不显著的 (p-value高达0.42)。个股可能受到产品创新周期、出海逻辑等其他更强因素主导。盲目根据宏观情绪恐慌清仓缺乏统计支撑。",
            action="依据不足，无法确认系统性下跌风险，建议观望，无需过度悲观。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 5：跨资产传导确认 - 美元走强与新兴市场 (卖出/减仓)
        dspy.Example(
            context="美国经济数据持续超预期强劲，美联储鹰派言论频出，美元指数突破关键阻力位，对新兴市场资产构成压力。",
            causal_result="5% 显著性水平下显著：事件 DXY (美元指数) 是标的 EEM (新兴市场ETF) 的格兰杰原因 (p-value=0.0150).",
            question="美元最近涨得很猛，听说会导致新兴市场资本外流，我该不该卖掉新兴市场的基金？",
            reasoning="研报和宏观逻辑明确指出了强美元对新兴市场资本外流的抽水效应。量化模型显示，美元指数(DXY)对新兴市场ETF(EEM)有着极其显著的格兰杰因果关系 (p=0.0150 < 0.05)。这意味着不仅有宏观故事，而且从统计上美元走强直接压制了新兴市场资产表现。",
            action="明确风险，建议卖出或大幅减仓新兴市场资产。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 6：短期炒作与基本面脱钩 - AI/半导体 (观望/依据不足)
        dspy.Example(
            context="某分析师在推特爆料一家AI初创公司即将在周五发布全新大模型产品，相关概念股的炒作热度升温。",
            causal_result="5% 显著性水平下不显著：没有充分统计学证据证明事件 AI_Rumor_Index 是标的 SMH (半导体ETF) 的格兰杰原因 (p-value=0.6800 > 0.05).",
            question="听说这个周末要发布革命性的AI产品，我是不是应该赶紧抢跑半导体ETF(SMH)？",
            reasoning="虽然市场传言（context）带来了短期的热度，但我们通过格兰杰因果检验发现，所谓的“AI大新闻/传闻指数”在统计学上并没有实质性地驱动半导体ETF(SMH)的走势 (p-value=0.68，属于明显的噪音区间)。这种炒作很可能是一波流，随时面临调整风险。",
            action="依据不足，该消息为短期市场噪音，建议观望，切勿追高。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 7：周期轮动确认 - 防御板块 (买入)
        dspy.Example(
            context="近期制造业PMI不及预期，多项前瞻指标预示经济衰退风险升温，建议防御性轮动到公用事业等高股息板块。",
            causal_result="5% 显著性水平下显著：事件 PMI_Index 是标的 XLU (公用事业ETF) 的格兰杰原因 (p-value=0.0330).",
            question="PMI数据这么差，经济是不是要衰退了？我买公用事业板块能避险吗？",
            reasoning="研报基于前瞻性指标发出了衰退预警并建议防御。数据层面，PMI指数的下行对公用事业ETF(XLU)确实具有显著的格兰杰因果传导作用 (p=0.0330 < 0.05)，这证明资金确实在基本面恶化时持续流向了高股息防御板块。逻辑与数据高度吻合。",
            action="明确避险逻辑，建议买入并超配公用事业等高股息防御性资产。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 8：伪相关陷阱 - 能源与航空股 (观望/依据不足)
        dspy.Example(
            context="OPEC+宣布意外减产，原油期货价格跳涨，多份券商报告警告高油价将大幅压缩航空公司的利润空间。",
            causal_result="5% 显著性水平下不显著：没有充分统计学证据证明事件 USO (原油ETF) 是标的 JETS (航空ETF) 的格兰杰原因 (p-value=0.1800 > 0.05).",
            question="油价大涨肯定会导致航空公司成本失控，我是不是必须今天清仓航空股？",
            reasoning="按照常规的宏观分析逻辑（即研报观点），油价上涨必然挤压航空利润。然而，格兰杰因果检验揭示了“油价(USO)”近期并未对“航空股(JETS)”构成显著的因果压力 (p=0.18 > 0.05)。这可能是因为航司进行了燃油套期保值，或者客座率复苏对冲了成本。既然统计不支持，就不能盲目恐慌杀跌。",
            action="依据不足，无法确认直接冲击，建议观望并等待季报确认。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 9：风格切换确认 - 大盘价值 vs 纳指成长 (买入价值ETF)
        dspy.Example(
            context="全球资金从昂贵的科技龙头撤出，转向估值更为合理的传统价值型企业，市场风格正在发生明显的‘高切低’切换。",
            causal_result="5% 显著性水平下显著：事件 ^TNX (美债收益率) 是标的 VTV (价值股ETF) 的格兰杰原因 (p-value=0.0410).",
            question="美债收益率最近还在高位震荡，这真的有利于大盘价值股的表现吗？",
            reasoning="研报指出了全球资金的高低切换趋势。统计检验进一步验证了处于高位的美债收益率(^TNX)对价值股ETF(VTV)形成了显著的格兰杰因果驱动 (p=0.0410 < 0.05)。长端利率的高企压制了远期成长股估值，使得资金在因果链条上系统性地流向了具备更强即期现金流的大盘价值股。",
            action="风格切换明确，建议增配大盘价值型资产(VTV)。"
        ).with_inputs('context', 'causal_result', 'question'),

        # 场景 10：政策定调与预期差 - 两会财政定调 (观望/依据不足)
        dspy.Example(
            context="今年两会上政府工作报告对于房地产和财政政策的定调较为温和，没有推出超预期的‘强刺激’财政包。",
            causal_result="5% 显著性水平下不显著：没有充分统计学证据证明事件 Policy_Stance 是标的 A50_Futures 的格兰杰原因 (p-value=0.5500 > 0.05).",
            question="没有出台大规模的强刺激财政包，外资是不是对中国资产极度失望要砸盘了？",
            reasoning="研报指出了两会政策定调温和且缺乏超预期刺激的事实。但在数据检验层面，这种‘温和定调(Policy_Stance)’并没有对代表核心蓝筹的富时A50期货(A50_Futures)构成显著的格兰杰因果冲击 (p=0.55)。这说明市场资金可能早已消化了“强刺激落空”的预期，当前并未发生恐慌性的因果连锁抛售。",
            action="依据不足，市场并未发生系统性恐慌，建议观望，切忌情绪化交易。"
        ).with_inputs('context', 'causal_result', 'question')
    ]

    # 配置优化器
    optimizer = BootstrapFewShot(
        metric=evaluate_logic,
        max_bootstrapped_demos=3, # 每个 Prompt 中最多包含几个 Few-Shot 示例，大模型自己回答并通过 evaluation 的个数
        max_labeled_demos=10 # 直接把原始例子作为示例的个数（最多）
    )

    # 执行编译 (Complie)
    print("正在进行自动 Prompt 优化...")
    compiled_core = optimizer.compile(AgentReasoningCore(), trainset=trainset)
    # compile(需要被训练的模块对象，trainset)

    # 保存优化后的模型网络
    compiled_core.save("optimized_core.json") # JSON Prompt after optimization
    print("模型 Prompt 优化完毕，已保存至 'optimized_core.json'")

if __name__ == "__main__":
    compile_agent()