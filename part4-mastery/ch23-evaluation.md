# 第二十三章：评估框架

[← 目录](../README.md) | [← 上一章](ch22-multi-agent.md) | [下一章 →](ch24-deployment.md)

---

## 开篇引言

你能让一个 LangChain 应用"跑起来"很容易，但你怎么知道它"跑得好不好"？准确率是多少？会不会一本正经地胡说八道？回答是否真的有用？

没有评估，你只是在**猜测**。每次修改提示词、换模型、调检索参数，你都需要一个量化的指标来回答："这次比上次更好，还是更差？"

这一章，我们将学习 LLM 应用的评估方法论，重点掌握两大主流工具：

- **RAGAS**：专为 RAG 系统设计的无参考评估框架
- **LangSmith**：LangChain 官方的实验管理与评估平台

学完本章，你将能够：
- 理解 LLM 评估的核心维度与常用指标
- 使用 RAGAS 对 RAG 系统做自动化评估
- 使用 LangSmith 管理数据集并运行评估实验
- 编写自定义评估函数，构建完整的评估流水线
- 评估 RAG 系统和 Agent 两类典型应用

**前置知识**：第十一章的 RAG 系统、第六章的 Agent、第十五章的 LangSmith 追踪。

---

## 23.1 LLM 评估概述

### 为什么需要评估

```
没有评估的开发循环：
  改提示词 → 凭感觉"好像好一点" → 再改 → 凭感觉"好像更差了"
  ❌ 无法量化、无法回归、无法协作

有评估的开发循环：
  改提示词 → 跑评估 → 忠实度 0.72→0.85，相关性 0.80→0.83
  ✅ 可量化、可回归、可对比、可决策
```

评估的价值体现在四个层面：

| 层面 | 说明 |
|------|------|
| **回归防护** | 一次改动不能悄悄拉低整体质量 |
| **方案对比** | A/B 两个提示词/模型，用数据说话 |
| **问题定位** | 是检索错了，还是生成错了？指标能拆分 |
| **业务对齐** | 把"用户体验"翻译成可追踪的数字 |

### 评估的维度

一个 LLM 应用的好坏，通常从以下维度衡量：

- **忠实度（Faithfulness）**：答案是否只基于给定的上下文，没有编造（幻觉检测）。
- **相关性（Relevancy）**：答案是否真正回应了用户的问题。
- **上下文精度/召回（Context Precision/Recall）**：检索到的上下文是否既准确又完整。
- **正确性（Correctness）**：答案与标准答案相比是否正确。
- **有用性 / 安全性**：答案是否对用户有帮助、是否安全合规。

> **核心思想**：评估必须**可分解**。端到端分数高但检索分数低，说明问题出在检索；反之说明问题出在生成。

---

## 23.2 评估指标

不同的指标各有适用场景。下表对比了四种最常用的评估方式。

| 指标 | 类型 | 自动化 | 成本 | 适用场景 | 缺点 |
|------|------|--------|------|----------|------|
| **精确匹配 (Exact Match)** | 规则 | ✅ 完全自动 | 免费 | 固定答案、分类、抽取 | 无法容忍表述差异 |
| **语义相似度 (Semantic Similarity)** | 向量 | ✅ 完全自动 | 低（仅 embedding） | 答案语义是否一致 | 不判断事实对错 |
| **LLM-as-Judge** | 模型 | ✅ 完全自动 | 中（需调用 LLM） | 开放式生成、忠实度 | 有偏差、可能自相矛盾 |
| **人工评估** | 人工 | ❌ 需人工 | 高 | 黄金标准、上线前终审 | 慢、贵、难规模化 |

### 精确匹配（Exact Match）

最简单但也最严格的指标：要求答案与标准答案**逐字符一致**。

```python
def exact_match(answer: str, expected: str) -> float:
    """精确匹配：完全一致得 1 分，否则得 0 分。"""
    return 1.0 if answer.strip() == expected.strip() else 0.0

# 示例：分类任务
print(exact_match("Positive", "Positive"))  # 1.0
print(exact_match("positive", "Positive"))  # 0.0（大小写敏感）
```

> ⚠️ 精确匹配对生成任务太苛刻——"北京是中国的首都"和"中国的首都是北京"语义相同却匹配失败。生成任务慎用。

### 语义相似度（Semantic Similarity）

用 embedding 把两段文本向量化，计算余弦相似度，衡量**语义**是否接近。

```python
import numpy as np
from langchain_openai import OpenAIEmbeddings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算两个向量的余弦相似度。"""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def semantic_similarity(
    answer: str, expected: str, embeddings: OpenAIEmbeddings
) -> float:
    """语义相似度：基于 embedding 的余弦相似度。"""
    a_vec, e_vec = embeddings.embed_documents([answer, expected])
    return cosine_similarity(a_vec[0], e_vec[0])


# 使用
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
score = semantic_similarity("北京是中国的首都", "中国的首都是北京", embeddings)
print(f"语义相似度: {score:.3f}")  # 接近 1.0
```

### LLM-as-Judge（GPT 评估）

让一个强大的 LLM 充当"裁判"，对另一个模型的输出打分。这是开放式生成任务最实用的自动化指标。

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# 注意：作为裁判的模型通常比被评估的模型更强
judge_model = ChatOpenAI(model="gpt-4o", temperature=0)

judge_prompt = ChatPromptTemplate.from_template("""
你是一个严格的评估专家。请判断【回答】是否准确回应了【问题】。

问题：{question}
标准答案：{reference}
模型回答：{answer}

请只输出一个 JSON，格式如下：
{{"score": <0到1之间的小数>, "reason": "<简短理由>"}}

评分标准：
- 1.0：完全正确且完整
- 0.5：部分正确或有明显遗漏
- 0.0：错误或未回答问题
""")

judge_chain = judge_prompt | judge_model | StrOutputParser()


def llm_as_judge(question: str, answer: str, reference: str) -> dict:
    """LLM 作为裁判，返回分数与理由。"""
    import json

    raw = judge_chain.invoke(
        {"question": question, "answer": answer, "reference": reference}
    )
    # 实际项目中应做更稳健的解析（如提取第一个 JSON 块）
    return json.loads(raw)


# 使用
result = llm_as_judge(
    question=" LangChain 是什么？",
    answer="LangChain 是一个用于构建 LLM 应用的框架。",
    reference="LangChain 是用于开发大语言模型应用的框架。",
)
print(result)  # {'score': 0.9, 'reason': '...'}
```

> **LLM-as-Judge 的已知偏差**
> - **位置偏差**：倾向于给第一个出现的选项更高分。
> - **自我偏好**：倾向于给"自己模型"生成的答案更高分。
> - **长度偏差**：倾向于给更长的答案更高分。
>
> 缓解方法：随机化选项顺序、用更强的模型做裁判、对"分数+理由"一起评估。

### 人工评估

尽管成本高，人工评估仍是**黄金标准**，尤其用于：
- 上线前的最终质量把关
- 校准自动化指标（验证 LLM-Judge 是否可靠）
- 评估"有用性""语气""安全性"等难以自动化的维度

建议做法：抽取 100 条样本做人工标注，与自动化指标做相关性分析，确认自动化指标"可信"后再大规模依赖它。

---

## 23.3 RAGAS 评估框架

[RAGAS](https://github.com/explodinggradients/ragas)（Retrieval Augmented Generation Assessment）是专为 RAG 系统设计的开源评估框架。它的核心优势是**无需人工标注标准答案即可评估**（基于 LLM 自动判断）。

### 核心指标

| 指标 | 衡量什么 | 所需字段 |
|------|----------|----------|
| **Faithfulness（忠实度）** | 答案是否完全基于检索到的上下文（检测幻觉） | question, answer, contexts |
| **Answer Relevancy（答案相关性）** | 答案是否回应了问题 | question, answer |
| **Context Precision（上下文精度）** | 检索到的相关上下文是否排在前面 | question, contexts, ground_truth |
| **Context Recall（上下文召回）** | 标准答案所需的信息是否都被检索到 | question, contexts, ground_truth |

### 评估流程

```
准备数据（question / answer / contexts / ground_truth）
        │
        ▼
┌─────────────────────┐
│  构建 HuggingFace    │  Dataset
│  / EvaluationDataset │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  选择指标（metrics）  │  faithfulness, answer_relevancy ...
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  evaluate() 运行评估  │  内部用 LLM + Embeddings 自动打分
└─────────┬───────────┘
          ▼
    指标分数（0~1）
```

### RAGAS 评估示例

```python
import os
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

# 1. 准备评估数据（实际项目中来自你的 RAG 系统输出）
data = {
    "question": [
        "LangChain 支持哪些模型？",
        "如何在 LangChain 中使用记忆？",
    ],
    "answer": [
        "LangChain 支持 OpenAI、Anthropic、Google 等多种模型。",
        "可以通过 Memory 模块或检查点机制为对话添加记忆。",
    ],
    "contexts": [
        [
            "LangChain 通过 init_chat_model 支持 OpenAI、Anthropic、Google 等主流模型。",
            "社区还维护了大量第三方集成包。",
        ],
        [
            "LangChain 提供短期记忆与长期持久化两种记忆方式。",
            "检查点机制可在多轮对话中保存状态。",
        ],
    ],
    "ground_truth": [
        "LangChain 支持 OpenAI、Anthropic、Google 等模型。",
        "使用记忆模块或检查点机制实现多轮记忆。",
    ],
}

dataset = Dataset.from_dict(data)

# 2. 将 LangChain 的模型与嵌入传给 RAGAS
llm = ChatOpenAI(model="gpt-4o", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# 3. 运行评估
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=llm,
    embeddings=embeddings,
)

print(result)
print(result["faithfulness"], result["answer_relevancy"])
```

> **提示**：`evaluate` 返回的对象支持按指标名取分。首次运行时 RAGAS 会用 LLM 对每条样本自动生成"中间判断"（如 extractive statements），因此需要 API Key 与网络。

### 与 LangChain 集成

RAGAS 可以直接消费 LangChain 链的输出。最干净的做法是把 RAG 链封装成函数，再用 RAGAS 的 `EvaluationDataset` 批量评估：

```python
from ragas import EvaluationDataset

# 假设 rag_chain 是你第十一章构建的 RAG 链
def run_rag(question: str) -> dict:
    """运行 RAG 链并返回答案与上下文。"""
    response = rag_chain.invoke(question)
    # 取决于你的链实现，通常可从回调或 retriever 拿到 contexts
    return {"answer": response, "contexts": retrieve_contexts(question)}


# 构造评估样本
samples = [
    {
        "user_input": "LangChain 支持哪些模型？",
        "response": run_rag("LangChain 支持哪些模型？")["answer"],
        "retrieved_contexts": run_rag("LangChain 支持哪些模型？")["contexts"],
        "reference": "LangChain 支持 OpenAI、Anthropic、Google 等模型。",
    },
]

evaluation_dataset = EvaluationDataset.from_list(samples)
```

---

## 23.4 LangSmith 评估

[LangSmith](https://docs.smith.langchain.com/) 是 LangChain 官方的实验平台，可以管理**数据集**、运行**评估实验**、对比不同版本的产物，并支持**在线/离线**两类评估。

### 数据集管理

用 `Client` 创建数据集并写入样本（examples）。样本包含 `inputs`（模型输入）与 `outputs`（标准答案/参考）。

```python
from langsmith import Client

client = Client()  # 读取环境变量 LANGSMITH_API_KEY / LANGSMITH_PROJECT

# 创建数据集（已存在则获取）
dataset = client.create_dataset(
    dataset_name="rag-eval-dataset",
    description="客服 RAG 系统评估集",
)

# 写入样本
client.create_examples(
    inputs=[
        {"question": "如何退货？"},
        {"question": "会员有折扣吗？"},
    ],
    outputs=[
        {"answer": "7 天内可无理由退货。"},
        {"answer": "会员享受 9 折优惠。"},
    ],
    dataset_id=dataset.id,
)
```

### 评估运行

LangSmith 的 `evaluate` 接收一个**目标函数**（你的应用）、一个**数据集**和一组**评估器（evaluators）**。评估器对每条样本的 `(run, example)` 返回分数。

```python
from langsmith.evaluation import evaluate
from langchain.evaluation import LangChainStringEvaluator
from langsmith import wrappers


# 目标函数：把你的 RAG 链包成接受 dict、返回 dict 的形式
def target(inputs: dict) -> dict:
    wrapped_model = wrappers.wrap_llm(model)  # 可选：自动记录内部调用
    response = rag_chain.invoke(inputs["question"])
    return {"answer": response}


# 自定义评估器：精确匹配
def exact_match(run: dict, example: dict) -> dict:
    """返回 score（0/1）与可选理由。"""
    pred = run["outputs"]["answer"]
    ref = example["outputs"]["answer"]
    return {"score": 1.0 if pred == ref else 0.0, "key": "exact_match"}


# 内置评估器：用 LLM 判断问答质量
qa_evaluator = LangChainStringEvaluator("qa")

experiment_results = evaluate(
    target,
    data="rag-eval-dataset",          # 数据集名或 ID
    evaluators=[exact_match, qa_evaluator],
    experiment_prefix="rag-baseline",  # 实验名，便于对比
    metadata={"model": "gpt-4o", "version": "v1"},
)

print(experiment_results)
```

运行后，在 LangSmith 界面可以看到每次实验的分数、分布，以及不同实验之间的对比——这正是"可量化、可回归"的开发闭环。

### 在线评估 vs 离线评估

| 类型 | 何时运行 | 数据来源 | 典型用途 |
|------|----------|----------|----------|
| **离线评估** | 开发/CI 阶段 | 固定数据集 | 回归测试、版本对比 |
| **在线评估** | 生产运行时 | 真实用户流量 | 监控线上质量、捕捉分布漂移 |

**离线评估**：如上例 `evaluate`，对固定数据集批量打分，适合在合并代码前跑一遍回归。

**在线评估**：在生产链路中，对真实请求的 trace 实时运行评估器，并把分数作为 feedback 写回 LangSmith，用于持续监控。

```python
from langsmith import traceable

@traceable(name="online-eval-faithfulness")
def online_faithfulness(run_id: str, question: str, answer: str, contexts: list[str]):
    """线上实时评估忠实度，并把分数写回 trace。"""
    score = llm_as_judge(question, answer, reference="\n".join(contexts))["score"]
    client.create_feedback(
        run_id=run_id,
        key="online_faithfulness",
        score=score,
    )
    return score
```

---

## 23.5 实战：构建评估流水线

把以上能力串起来，就是一个可复用的评估流水线。核心思路：**测试集 → 应用产出 → 多评估器打分 → 汇总报告**。

### 自定义评估函数（可复用）

```python
from dataclasses import dataclass, field
from typing import Callable

EvalFn = Callable[[dict, dict], dict]  # (run, example) -> {"score": float, "key": str}


@dataclass
class EvalReport:
    """一次评估运行的汇总报告。"""
    scores: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, score: float) -> None:
        self.scores.setdefault(key, []).append(score)

    def summary(self) -> dict[str, float]:
        return {k: sum(v) / len(v) for k, v in self.scores.items()}


def run_evaluation(
    target: Callable[[dict], dict],
    dataset: list[dict],
    evaluators: list[EvalFn],
) -> EvalReport:
    """通用评估流水线：对数据集逐条打分并汇总。"""
    report = EvalReport()
    for example in dataset:
        run = target(example["inputs"])
        for evaluator in evaluators:
            result = evaluator({"outputs": run}, example)
            report.add(result["key"], result["score"])
    return report


# 把 llm_as_judge 适配成评估器签名 (run, example) -> {"score", "key"}
def llm_as_judge_evaluator(run: dict, example: dict) -> dict:
    """LLM 裁判评估器，适配流水线签名。"""
    return {
        "score": llm_as_judge(
            question=example["inputs"]["question"],
            answer=run["outputs"]["answer"],
            reference=example["outputs"]["answer"],
        )["score"],
        "key": "llm_judge",
    }


# 组装：精确匹配 + LLM 裁判
evaluators: list[EvalFn] = [exact_match, llm_as_judge_evaluator]

dataset = [
    {
        "inputs": {"question": "LangChain 是什么？"},
        "outputs": {"answer": "用于构建 LLM 应用的框架。"},
    },
]

report = run_evaluation(target, dataset, evaluators)
print("评估汇总:", report.summary())
```

### 实战案例 1：RAG 系统评估

针对第十一章的 RAG 系统，组合 RAGAS 指标 + 自定义指标，覆盖"检索"和"生成"两端。

```python
from ragas.metrics import faithfulness, answer_relevancy, context_recall

# 评估维度拆解：检索质量 + 生成质量
ragas_metrics = [faithfulness, answer_relevancy, context_recall]

ragas_result = evaluate(
    dataset,
    metrics=ragas_metrics,
    llm=llm,
    embeddings=embeddings,
)

# 叠加业务自定义指标（如：是否包含来源引用）
def has_citation(run: dict, example: dict) -> dict:
    answer = run["outputs"]["answer"]
    return {"score": 1.0 if "来源" in answer else 0.0, "key": "has_citation"}

print("Faithfulness:", ragas_result["faithfulness"])
print("Answer Relevancy:", ragas_result["answer_relevancy"])
print("Context Recall:", ragas_result["context_recall"])
```

> **诊断技巧**：若 `context_recall` 低 → 问题在检索（调 retriever、改分块）。若 `faithfulness` 低 → 问题在生成（加强"仅基于上下文回答"的约束）。

### 实战案例 2：Agent 评估

Agent 比 RAG 更复杂（多步、多工具调用），评估要关注**轨迹质量**与**最终答案**。

```python
from langsmith.evaluation import evaluate

def agent_target(inputs: dict) -> dict:
    """运行 Agent 并返回最终答案与工具调用轨迹。"""
    result = agent.invoke({"input": inputs["question"]})
    return {
        "answer": result["output"],
        "intermediate_steps": result.get("intermediate_steps", []),
    }

def tool_use_correct(run: dict, example: dict) -> dict:
    """评估器：是否调用了正确的工具。"""
    steps = run["outputs"]["intermediate_steps"]
    used_tools = [step[0].tool for step in steps if hasattr(step[0], "tool")]
    expected = example["outputs"].get("expected_tools", [])
    score = 1.0 if set(expected).issubset(set(used_tools)) else 0.0
    return {"score": score, "key": "tool_use_correct"}

def final_answer_correct(run: dict, example: dict) -> dict:
    """评估器：最终答案是否正确（LLM 裁判）。"""
    return llm_as_judge_evaluator(run, example)

agent_results = evaluate(
    agent_target,
    data="agent-eval-dataset",
    evaluators=[tool_use_correct, final_answer_correct],
    experiment_prefix="agent-v1",
)
```

---

## 常见错误与排查

### 错误 1：只用精确匹配评估生成任务

```python
# ❌ 问题：生成答案表述不同就判错
exact_match("首都是北京", "北京是首都")  # 0.0

# ✅ 解决：生成任务改用语义相似度 / LLM-as-Judge
semantic_similarity("首都是北京", "北京是首都", embeddings)  # 接近 1.0
```

### 错误 2：RAGAS 指标选错导致无法计算

```python
# ❌ 问题：没提供 ground_truth，却用了 context_recall
data = {"question": [...], "answer": [...], "contexts": [...]}
# evaluate(metrics=[context_recall])  # 报错：缺少 ground_truth

# ✅ 解决：用到的指标需要哪些字段就准备哪些字段
# faithfulness / answer_relevancy：question + answer (+ contexts)
# context_precision / context_recall：额外需要 ground_truth
```

### 错误 3：LLM-Judge 分数不可信就直接上线

```python
# ❌ 问题：直接用 LLM 分数做决策，从不校验
score = llm_as_judge(...)["score"]

# ✅ 解决：先抽 100 条做人工标注，计算与 LLM-Judge 的相关性
# 相关系数 > 0.7 才放心大规模使用
```

### 错误 4：评估集与训练/提示词泄漏

```python
# ❌ 问题：评估问题恰好是提示词 few-shot 里出现过的
# ✅ 解决：评估集与开发集严格隔离，定期用全新问题补充
```

---

## 评估指标对比速查表

| 维度 | 推荐指标 | 是否需要标注 | 自动化 |
|------|----------|--------------|--------|
| 无幻觉 | Faithfulness / LLM-Judge | 否（RAGAS 自动） | ✅ |
| 答其所问 | Answer Relevancy | 否 | ✅ |
| 检索质量 | Context Precision / Recall | 是（需 ground_truth） | ✅ |
| 答案正确 | Correctness / LLM-Judge | 是 | ✅ |
| 语义一致 | Semantic Similarity | 否 | ✅ |
| 最终裁决 | 人工评估 | 是 | ❌ |

---

## 最佳实践建议

1. **分层评估**：先拆"检索"和"生成"分别打分，避免端到端分数掩盖问题。
2. **小标注集校准**：用 50–100 条人工标注校准 LLM-Judge，确认它"值得信任"再规模化。
3. **固定评估集做回归**：每次改提示词/换模型都跑同一份数据集，关注分数变化而非绝对值。
4. **在线+离线结合**：离线保质量，线上监控漂移，二者互补。
5. **评估器本身也要被评估**：LLM-Judge 有偏差，定期用人工抽查它的误判。
6. **指标要和业务对齐**：客服场景重"正确性"，创作场景重"有用性"，不要盲目追高分。

---

## 实战练习

### 练习 1：基础指标（简单）

对一组问答，分别用精确匹配、语义相似度、LLM-as-Judge 三种方式打分，对比结果差异。

### 练习 2：RAGAS 评估（中等）

用第十一章的 RAG 系统产出答案与上下文，构造 `Dataset`，运行 RAGAS 的四大指标并分析报告。

### 练习 3：完整评估流水线（挑战）

构建一个可复用的评估流水线，满足：
1. 支持自定义评估函数注册
2. 同时接入 RAGAS 指标与 LangSmith 评估
3. 输出汇总报告（各指标均值）
4. 针对你的 Agent，额外评估"工具调用是否正确"

---

## 本章小结

**你学到了**：

- 评估让 LLM 开发从"凭感觉"变成"可量化、可回归"
- 四种核心指标：精确匹配、语义相似度、LLM-as-Judge、人工评估，各有取舍
- RAGAS 提供无需标注的 RAG 自动评估（Faithfulness / Answer Relevancy / Context Precision / Recall）
- LangSmith 用数据集 + 评估器运行实验，支持离线回归与在线监控
- 通过自定义评估函数把一切串成可复用的评估流水线
- RAG 看检索+生成两端，Agent 额外看工具调用轨迹

**下一步**：

→ 进入 [第二十四章：生产部署与运维](ch24-deployment.md) 把评估能力落到生产，或结合 [附录](appendices.md) 中的学习资源继续深入。

---

## 扩展阅读资源

- **RAGAS 官方文档**：https://docs.ragas.io/
- **LangSmith 评估指南**：https://docs.smith.langchain.com/evaluation/
- **LangChain Evaluation 概念**：https://docs.langchain.com/oss/python/langchain/evaluation/overview
- **LLM-as-a-Judge 论文**（Zheng et al., 2023）：https://arxiv.org/abs/2306.05685
- **G-Eval 方法**（基于 LLM 的评估框架）：https://arxiv.org/abs/2303.16634
- **《Better RAG Evaluation》**（RAGAS 博客）：https://blog.ragas.ai/
- **HELM**（整体语言模型评估）：https://crfm.stanford.edu/helm/latest

---

*本指南系列持续更新，欢迎基于评估数据持续打磨你的应用。*
