# 第二十二章：Multi-Agent 协作系统

[← 目录](../README.md) | [← 上一章](ch21-langgraph.md)

---

## 开篇引言

前面二十章，我们一直在和一个 Agent 打交道：它自己推理、调用工具、生成答案。但当任务变复杂——比如"调研一个领域、写出报告、再审查润色"——单个 Agent 会力不从心：上下文越来越长、职责越来越混、错误难以隔离。

这一章，我们进入 **Multi-Agent（多智能体）** 的世界：把大任务拆给多个各司其职的 Agent，让它们协作完成。这不是把代码写得更花哨，而是让**职责分离**与**可控编排**成为系统的第一公民。

学完本章，你将能够：
- 说清"为什么需要多 Agent"以及它的适用边界
- 区分顺序、并行、层级三种协作模式及其取舍
- 用共享状态、消息传递、黑板三种机制让 Agent 交换信息
- 用 LangGraph 构建一个 Supervisor 调度多个子 Agent 的系统
- 理解 A2A 协议与 LangGraph 多 Agent 的本质差异

**前置知识**：第二十章的 LangGraph 集成、第六章的 Agent 基础、第十章的记忆系统。

---

## 22.1 为什么需要 Multi-Agent？

### 一个 Agent 的天花板

单个 Agent 本质是 `模型 + 工具 + 循环`。当任务规模上升，它会遇到三类问题：

```
单 Agent 的困境：
┌─────────────────────────────────────────────┐
│ 1. 上下文膨胀   所有历史、所有工具描述都挤在   │
│                 同一个上下文窗口里，噪声变多   │
│ 2. 职责耦合     研究、写作、审查混在一个人身上   │
│                 提示词越长，模型越容易跑偏       │
│ 3. 错误难隔离   一处出错就污染整个链条，无法重试  │
│                 单个子任务                       │
└─────────────────────────────────────────────┘
```

### 多 Agent 的核心思想：分而治之

多 Agent 系统把"一个全能 Agent"拆成"一组专职 Agent"，由**编排层（Orchestration）**把它们组织起来：

```
单 Agent：
  输入 → [全能 Agent（研究+写作+审查）] → 输出

多 Agent：
  输入 → [ Supervisor 调度 ]
              │
        ┌─────┼─────────┐
        ▼     ▼         ▼
   [研究Agent] [写作Agent] [审查Agent]
        │     │         │
        └─────┼─────────┘
              ▼
            输出
```

### 适用场景 vs 不适用场景

| 场景 | 用多 Agent？ | 理由 |
|------|-------------|------|
| 单一明确任务（翻译一句话） | ❌ 不需要 | 单 Agent 或 Chain 更便宜更快 |
| 需要多种专业能力的长任务 | ✅ 适合 | 职责分离，提示词更聚焦 |
| 子任务可以并行（多源检索） | ✅ 适合 | 并行模式显著提速 |
| 需要质量门禁（写→审→改） | ✅ 适合 | 层级模式可做把关 |
| 对延迟/成本极度敏感 | ❌ 谨慎 | 多次 LLM 调用累加成本 |
| 需要跨组织/跨进程协作 | ✅ 适合 | 用 A2A 协议而非内存图 |

> **经验法则**：当你发现给单个 Agent 的 system prompt 已经超过一屏、或者它频繁"忘了"前面的约束，就该考虑拆 Agent 了。

---

## 22.2 三种协作模式

协作模式决定 Agent 之间"谁先动、谁后动、谁决定谁动"。LangGraph 用同一套 `StateGraph` 表达这三种模式，区别在于**边的连接方式**。

### 22.2.1 顺序协作（Sequential）

最简单：Agent A 完成 → 把结果交给 Agent B → 再交给 Agent C。像流水线。

```mermaid
graph LR
    IN([输入]) --> A[研究 Agent]
    A --> B[写作 Agent]
    B --> C[审查 Agent]
    C --> OUT([输出])
```

```python
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-4o")

research = create_react_agent(model, tools=[search_web], prompt="你是研究助手，只做信息收集。")
writer = create_react_agent(model, tools=[], prompt="你是写作助手，把研究结果写成报告。")
reviewer = create_react_agent(model, tools=[], prompt="你是审查助手，只检查事实与逻辑。")

def call_research(state: MessagesState):
    result = research.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

def call_writer(state: MessagesState):
    result = writer.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

def call_reviewer(state: MessagesState):
    result = reviewer.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

graph = StateGraph(MessagesState)
graph.add_node("research", call_research)
graph.add_node("writer", call_writer)
graph.add_node("reviewer", call_reviewer)
graph.add_edge(START, "research")
graph.add_edge("research", "writer")
graph.add_edge("writer", "reviewer")
graph.add_edge("reviewer", END)

app = graph.compile()
```

**优点**：简单、可预测、易调试。**缺点**：无法并行，任一步慢则整体慢。

### 22.2.2 并行协作（Parallel / Map-Reduce）

多个 Agent **同时**处理同一输入的不同部分，最后由一个"归约（Reduce）"节点汇总。适合"多源检索后综合"这类任务。

```mermaid
graph TD
    IN([输入]) --> D{分发}
    D --> P1[Agent A]
    D --> P2[Agent B]
    D --> P3[Agent C]
    P1 --> R[归约 Agent]
    P2 --> R
    P3 --> R
    R --> OUT([输出])
```

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage

# 用 Annotated 让每个分支把结果"追加"到共享列表
class ResearchState(TypedDict):
    topic: str
    findings: Annotated[list[str], lambda a, b: a + b]

def research_branch(agent):
    def _run(state: ResearchState):
        result = agent.invoke({"messages": [{"role": "user", "content": state["topic"]}]})
        return {"findings": [result["messages"][-1].content]}
    return _run

def reduce_node(state: ResearchState):
    summary = "\n\n".join(f"- {f}" for f in state["findings"])
    return {"findings": [f"[汇总]\n{summary}"]}

graph = StateGraph(ResearchState)
graph.add_node("web", research_branch(web_agent))
graph.add_node("docs", research_branch(docs_agent))
graph.add_node("news", research_branch(news_agent))
graph.add_node("reduce", reduce_node)
graph.add_edge(START, "web")
graph.add_edge(START, "docs")
graph.add_edge(START, "news")
graph.add_edge("web", "reduce")
graph.add_edge("docs", "reduce")
graph.add_edge("news", "reduce")
graph.add_edge("reduce", END)
```

> LangGraph 原生支持 `Send` API 做真正的 fan-out（动态数量的并行分支），适合"未知数量子任务"的场景。上面的写法用固定三条分支，更易理解。

**优点**：吞吐高、子任务彼此独立。**缺点**：需要一个可靠的归约步骤；分支结果顺序不保证。

### 22.2.3 层级协作（Hierarchical / Supervisor）

一个 **Supervisor（主管）** Agent 决定"下一步该派谁"，子 Agent 完成后把控制权交回 Supervisor，由它判断继续、换人或结束。这是最灵活、也是生产中最常用的模式。

```mermaid
graph TD
    IN([输入]) --> S([Supervisor])
    S -->|派研究| R[研究 Agent]
    S -->|派写作| W[写作 Agent]
    S -->|派审查| V[审查 Agent]
    R --> S
    W --> S
    V --> S
    S -->|完成| OUT([输出])
```

后面 22.4 与 22.5 会给出完整的 Supervisor 实现。

| 模式 | 控制流 | 灵活性 | 复杂度 | 典型用途 |
|------|--------|--------|--------|----------|
| 顺序 | 固定线性 | 低 | 低 | 流水线式处理 |
| 并行 | 一散一收 | 中 | 中 | 多源检索/批处理 |
| 层级 | 动态路由 | 高 | 高 | 复杂、需把关的任务 |

---

## 22.3 通信机制

Agent 之间要交换信息，必须有"通信机制"。三种主流方式对应不同的耦合程度。

### 22.3.1 共享状态（Shared State）

最常用：所有 Agent 读写**同一份状态对象**。在 LangGraph 里就是 `StateGraph` 的 `state_schema`。每个节点返回对状态的"更新"，图负责合并。

```python
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage

class TeamState(TypedDict):
    # messages 自动按对话追加（LangGraph 内置 reducer）
    messages: Annotated[list[BaseMessage], lambda a, b: a + b]
    # 自定义字段，子 Agent 写入、其他 Agent 读取
    draft: str
    review_notes: list[str]
```

- **优点**：统一、类型安全、易追踪（状态即真相来源）。
- **缺点**：所有 Agent 必须约定同一份 schema；字段膨胀后变重。

### 22.3.2 消息传递（Message Passing）

Agent 之间只通过"消息"通信，不直接共享内存。在 LangGraph 中最自然的实现就是 **`MessagesState`**——每个子 Agent 读 `messages`、追加自己的 `AIMessage`，下一个 Agent 自然看到前文。

```python
from langgraph.graph import MessagesState

# 子 Agent 作为节点：只消费/生产消息，互不直接调用
def call_subagent(agent):
    def _run(state: MessagesState):
        result = agent.invoke({"messages": state["messages"]})
        # 把子 Agent 的最终消息追加回共享消息流
        return {"messages": [result["messages"][-1]]}
    return _run
```

- **优点**：解耦、可追溯（消息流就是审计日志）、天然适配 LLM。
- **缺点**：长对话里上下文会膨胀（需要摘要/裁剪策略）。

### 22.3.3 黑板模式（Blackboard）

一个**共享的、按主题组织的"黑板"**，任何 Agent 可以读/写某个主题，无需知道谁会消费。适合"多个专家围绕同一问题贡献碎片知识"的场景。

```python
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage

class BlackboardState(TypedDict):
    messages: Annotated[list[BaseMessage], lambda a, b: a + b]
    # 黑板：key 是主题，value 是该主题下的贡献
    blackboard: dict[str, str]

def contribute(state: BlackboardState, topic: str, content: str) -> dict:
    board = dict(state.get("blackboard", {}))
    board[topic] = content
    return {"blackboard": board}
```

```mermaid
graph TD
    B[(黑板<br/>blackboard)] -.读/写.-> A1[研究 Agent]
    B -.读/写.-> A2[法律 Agent]
    B -.读/写.-> A3[财务 Agent]
    A1 --> B
    A2 --> B
    A3 --> B
```

- **优点**：完全解耦、可动态增减专家、适合开放式协作。
- **缺点**：缺少显式控制流，容易出现"没人收尾"或"主题冲突"。通常要配一个协调者来判定完成。

| 机制 | 耦合度 | 可追溯性 | 适用 |
|------|--------|----------|------|
| 共享状态 | 中 | 中 | 固定流程的团队 |
| 消息传递 | 低 | 高 | LLM 原生、审计需求强 |
| 黑板 | 最低 | 中 | 多专家开放式贡献 |

---

## 22.4 实战一：用 LangGraph 构建 Multi-Agent 系统

下面把前面三节串起来，构建一个**研究助手**——Supervisor 在"研究 / 写作 / 审查"之间动态调度。

### 22.4.1 定义子 Agent

```python
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

model = init_chat_model("openai:gpt-4o")

research_agent = create_react_agent(
    model,
    tools=[search_web, read_document],
    prompt="你是研究助手。只负责检索与摘录事实，不要写最终报告。",
)
writing_agent = create_react_agent(
    model,
    tools=[],
    prompt="你是写作助手。基于已有消息撰写清晰报告，不要做新研究。",
)
review_agent = create_react_agent(
    model,
    tools=[],
    prompt="你是审查助手。只指出事实错误、逻辑漏洞与遗漏，不要重写。",
)
```

### 22.4.2 把子 Agent 包装成图节点

每个子 Agent 作为节点消费 `MessagesState`，只把**自己的最终消息**加回消息流，避免把内部工具噪声泄露给其他 Agent。

```python
from langgraph.graph import MessagesState

def agent_node(agent, name: str):
    def _run(state: MessagesState) -> dict:
        result = agent.invoke({"messages": state["messages"]})
        last = result["messages"][-1]
        # 标注来源，便于调试与审计
        last = last.model_copy()
        last.content = f"[{name}] {last.content}"
        return {"messages": [last]}
    return _run

nodes = {
    "researcher": agent_node(research_agent, "researcher"),
    "writer": agent_node(writing_agent, "writer"),
    "reviewer": agent_node(review_agent, "reviewer"),
}
```

### 22.4.3 编译与运行

```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(MessagesState)
for key, fn in nodes.items():
    graph.add_node(key, fn)

graph.add_edge(START, "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "reviewer")
graph.add_edge("reviewer", END)

app = graph.compile()

result = app.invoke(
    {"messages": [{"role": "user", "content": "调研量子计算的最新进展，写一份简报。"}]}
)
print(result["messages"][-1].content)
```

> 这是"顺序版"的研究助手。22.5 把它升级为真正的 **Supervisor 动态调度**。

---

## 22.5 实战二：Supervisor 模式（动态路由）

Supervisor 自己也是一个 LLM 节点，它读取消息流，输出"下一步派谁"（或直接结束）。LangGraph 用 `Command(goto=...)` 做动态路由，是最地道的多 Agent 写法。

### 22.5.1 Supervisor 节点

```python
from typing import Literal
from pydantic import BaseModel
from langgraph.graph import MessagesState
from langgraph.types import Command
from langchain.chat_models import init_chat_model

members = ["researcher", "writer", "reviewer"]
system_prompt = (
    "你是一个项目主管，负责调度团队成员完成任务。\n"
    f"可选成员：{members}\n"
    "每次只选下一步要执行的一个成员；当任务完成且无遗漏时，回复 FINISH。"
)

supervisor_model = init_chat_model("openai:gpt-4o")

# 用结构化输出强制模型从候选里选择一个，避免自由文本解析出错
class Route(BaseModel):
    next: Literal["researcher", "writer", "reviewer", "FINISH"]

def supervisor(state: MessagesState) -> Command[Literal["researcher", "writer", "reviewer", "__end__"]]:
    routed = supervisor_model.with_structured_output(Route).invoke(
        [{"role": "system", "content": system_prompt}] + state["messages"]
    )
    goto = END if routed.next == "FINISH" else routed.next
    return Command(goto=goto)
```

> `Route` 用 Pydantic 模型约束输出；`Command(goto=...)` 是 LangGraph 做动态路由的标准方式。注意当 `goto=END` 时，图从该节点直接结束——前提是 `supervisor` 节点已通过 `graph.add_edge("supervisor", END)` 声明了到 `END` 的边（见 22.5.2）。

### 22.5.2 组装 Supervisor 图

```python
from langgraph.graph import StateGraph, START, END

def build_supervisor():
    graph = StateGraph(MessagesState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("researcher", nodes["researcher"])
    graph.add_node("writer", nodes["writer"])
    graph.add_node("reviewer", nodes["reviewer"])

    graph.add_edge(START, "supervisor")
    # 每个子 Agent 完成后都把控制权交回 supervisor
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("writer", "supervisor")
    graph.add_edge("reviewer", "supervisor")
    graph.add_edge("supervisor", END)  # supervisor 返回 FINISH 时结束
    return graph.compile()

app = build_supervisor()
result = app.invoke(
    {"messages": [{"role": "user", "content": "调研并撰写量子计算简报，最后做一次审查。"}]}
)
```

```mermaid
graph TD
    START --> SUP
    SUP -->|researcher| RES
    SUP -->|writer| WRI
    SUP -->|reviewer| REV
    SUP -->|FINISH| DONE([完成])
    RES --> SUP
    WRI --> SUP
    REV --> SUP
```

### 22.5.3 用官方 `langgraph-supervisor` 简化

如果不想手写路由，官方库 `langgraph-supervisor` 把上面的样板封装好了：

```python
from langgraph_supervisor import create_supervisor

workflow = create_supervisor(
    agents=[research_agent, writing_agent, review_agent],
    model=init_chat_model("openai:gpt-4o"),
    prompt="你调度研究、写作、审查三个 Agent 完成简报任务。",
)
app = workflow.compile()
```

> 手写版适合学习原理与深度定制；库版适合快速落地。二者底层都是同一套 `StateGraph + Command(goto=...)`。

---

## 22.6 实战三：代码审查系统（作者 + 审查者 + 合并者）

这是一个层级模式的完整案例：三个专职 Agent 在 Supervisor 调度下循环，直到代码通过审查。

### 22.6.1 角色定义

```python
author = create_react_agent(
    model, tools=[edit_file],
    prompt="你是作者。根据需求编写/修改代码，不做审查。",
)
reviewer = create_react_agent(
    model, tools=[run_tests, read_file],
    prompt="你是审查者。只输出问题清单（bug/坏味道/测试失败），不要改代码。",
)
merger = create_react_agent(
    model, tools=[apply_patch],
    prompt="你是合并者。根据审查意见对代码打补丁，不做新功能。",
)
```

### 22.6.2 带"质量门禁"的状态

```python
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage

class ReviewState(TypedDict):
    messages: Annotated[list[BaseMessage], lambda a, b: a + b]
    code: str                 # 当前代码
    review_round: int         # 已审查轮数
    issues: list[str]         # 当前待修复问题
```

Supervisor 根据 `issues` 是否为空与 `review_round` 是否超限来决定：有 issues 则派 `merger`，无 issues 则 `FINISH`。

### 22.6.3 调度逻辑（节选）

```python
def code_supervisor(state: ReviewState) -> Command[Literal["author", "reviewer", "merger", "__end__"]]:
    if not state["issues"]:
        return Command(goto=END)                       # 无问题，合并完成
    if state["review_round"] >= 3:
        return Command(goto=END)                       # 超过轮数，强制收尾
    return Command(goto="merger")                      # 有问题时派合并者修复
```

```mermaid
graph TD
    S([Supervisor]) -->|有需求| A[作者]
    S -->|有issues| M[合并者]
    S -->|无issues| END2([结束])
    A --> R[审查者]
    R -->|发现问题| S
    R -->|无问题| S
    M --> R
```

> 这种"写→审→改→再审"的闭环，是层级模式相比顺序模式的最大价值：**质量门禁**让系统在达标前不会放行。

---

## 22.7 A2A 协议简介与对比

前面所有内容都假设 Agent 跑在**同一个进程、同一张 LangGraph 里**。当 Agent 分属不同团队、不同服务、甚至不同公司时，就需要**Agent2Agent（A2A）协议**——由 Google 主导的开放标准，让 Agent 之间跨进程、跨组织互操作。

### 22.7.1 核心概念

| 概念 | 说明 |
|------|------|
| **Agent Card** | 一个 JSON 文件（通常位于 `/.well-known/agent.json`），描述 Agent 的能力、技能、端点、鉴权方式。相当于 Agent 的"名片" |
| **Task（任务）** | A2A 交互的基本单位。客户端 Agent 创建 Task，服务端 Agent 处理并返回产物（Artifact） |
| **Message** | Task 内的通信单元，分 `user` / `agent` 角色 |
| **Artifact** | Task 产生的输出（文本、文件、结构化数据） |
| **JSON-RPC 2.0** | A2A 的传输层协议，定义 `tasks/send`、`tasks/get`、`tasks/cancel` 等方法 |

```json
// /.well-known/agent.json 示例
{
  "name": "研究助手 Agent",
  "description": "负责网络检索与事实摘录",
  "url": "https://research.example.com/a2a",
  "capabilities": { "streaming": true },
  "skills": [
    { "id": "web_search", "name": "网页检索", "tags": ["search"] }
  ],
  "authentication": { "schemes": ["bearer"] }
}
```

### 22.7.2 A2A 交互流程

```mermaid
sequenceDiagram
    participant C as 客户端 Agent
    participant S as 服务端 Agent
    C->>S: 拉取 Agent Card（发现能力）
    C->>S: tasks/send（创建任务 + 输入）
    S-->>C: Task 进行中 / 流式产物
    C->>S: tasks/get（查询结果）
    S-->>C: Artifact（最终产物）
```

### 22.7.3 LangGraph 多 Agent vs A2A

| 维度 | LangGraph 多 Agent | A2A 协议 |
|------|-------------------|----------|
| 部署 | 同进程 / 同张图 | 跨进程、跨网络、跨组织 |
| 通信 | 内存状态 / 消息流 | JSON-RPC + Agent Card |
| 发现 | 代码内硬编码节点 | 运行时拉取 Agent Card |
| 状态 | 共享 `state_schema` | 各自维护，靠 Task 传递 |
| 适用 | 单应用内编排 | 多服务/多厂商协作 |
| 延迟/成本 | 低（无网络往返） | 高（序列化 + 网络） |

> **如何选**：应用内部的多 Agent 用 LangGraph；需要"调用别人提供的 Agent 能力"且对方不在你代码库里，用 A2A。二者不冲突——你可以在 LangGraph 的某个节点里，通过 A2A 客户端去调用外部 Agent。

---

## 常见错误与排查

### 错误 1：子 Agent 把内部工具噪声泄露给下游

```python
# ❌ 问题：直接返回子 Agent 的全部消息，包含大量 ToolMessage
def call_agent(agent):
    def _run(state):
        result = agent.invoke({"messages": state["messages"]})
        return {"messages": result["messages"]}   # 下游看到一堆工具原始返回
    return _run

# ✅ 正确：只回传子 Agent 的最终 AIMessage
def call_agent(agent, name):
    def _run(state):
        result = agent.invoke({"messages": state["messages"]})
        last = result["messages"][-1].model_copy()
        last.content = f"[{name}] {last.content}"
        return {"messages": [last]}
    return _run
```

### 错误 2：Supervisor 路由永远不结束

```python
# ❌ 问题：Supervisor 没有 FINISH 出口或结束条件，Agent 之间无限互派
# ✅ 正确：明确结束信号 + 兜底轮数上限
def supervisor(state):
    if state.get("review_round", 0) >= 3:
        return Command(goto=END)
    ...
    return Command(goto=next_member)
```

### 错误 3：共享状态字段没有 reducer

```python
# ❌ 问题：自定义字段直接覆盖，前面的写入被冲掉
class TeamState(TypedDict):
    findings: list[str]      # 节点返回时被整体覆盖

# ✅ 正确：用 Annotated 声明合并方式
from typing import Annotated
class TeamState(TypedDict):
    findings: Annotated[list[str], lambda a, b: a + b]
```

### 错误 4：跨 Agent 丢失上下文

```python
# ❌ 问题：子 Agent 各自 invoke，不共享 messages
r = research_agent.invoke({"messages": [user_msg]})
w = writing_agent.invoke({"messages": [user_msg]})  # 没拿到研究结果

# ✅ 正确：把上游消息流传入
r = research_agent.invoke({"messages": [user_msg]})
w = writing_agent.invoke({"messages": r["messages"]})  # 携带研究上下文
```

---

## 实战练习

### 练习 1：顺序流水线（简单）

用 `StateGraph` 串起"翻译 → 润色 → 摘要"三个 Agent，输入一句话，输出三步处理后的结果。

### 练习 2：并行检索（中等）

实现一个 Map-Reduce：给定主题，三个子 Agent 分别检索"技术 / 商业 / 风险"三个角度，归约 Agent 汇总成一份简报。

### 练习 3：Supervisor 代码审查（挑战）

完整实现 22.6 的代码审查系统：作者写代码、审查者列问题、合并者修复，Supervisor 控制循环，超过 3 轮或零问题时结束。要求把每轮 `code` 与 `issues` 写入状态并可打印。

---

## 扩展阅读

- **LangGraph 官方文档（多 Agent）**：https://langchain-ai.github.io/langgraph/
- **langgraph-supervisor 仓库**：https://github.com/langchain-ai/langgraph-supervisor （官方 Supervisor 封装）
- **LangGraph 中的 Send API（动态 fan-out）**：https://langchain-ai.github.io/langgraph/concepts/low_level/#send
- **Agent2Agent (A2A) 协议规范**：https://github.com/google/A2A （Agent Card、Task、JSON-RPC 定义）
- **Google A2A 介绍博客**：https://developers.googleblog.com/ （搜索 "Agent2Agent protocol"）
- **Anthropic《Effective Multi-Agent Orchestration》**：关于多 Agent 成本与编排的经验讨论
- **本章关联章节**：第六章 Agent 基础、第十章 记忆系统、第二十章 LangGraph 集成

---

## 本章小结

**你学到了**：

- 单 Agent 在上下文、职责、隔离三方面有天花板，复杂任务应拆成多 Agent
- 三种协作模式：顺序（流水线）、并行（Map-Reduce）、层级（Supervisor 动态路由）
- 三种通信机制：共享状态、消息传递、黑板，耦合度递减
- 用 `StateGraph` + `Command(goto=...)` 实现 Supervisor 动态调度
- 代码审查系统是"写→审→改"质量门禁的典型层级应用
- A2A 协议用 Agent Card + Task + JSON-RPC 解决跨进程/跨组织协作，与 LangGraph 互补

**下一步**：

→ [第二十三章：评估框架](ch23-evaluation.md)

继续学习如何用 RAGAS、LangSmith 评估与 LLM-as-Judge 量化多 Agent 系统的质量。

---

*下一章：[评估框架 →](ch23-evaluation.md) | [附录 →](../appendices.md)*
