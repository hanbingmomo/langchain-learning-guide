# 第二十一章：LangGraph 状态图与工作流

[← 目录](../README.md) | [← 上一章](ch20-advanced-topics.md)

---

## 开篇引言

在前 20 章中，你已经学会了用 LCEL（LangChain Expression Language）把 `prompt | model | parser` 串成线性链，也能用 `create_agent` 快速搭建能调用工具的 Agent。但当你面对**真实生产场景**时，会遇到一类 LCEL 并不擅长的问题：

- 需要在循环中**反复**调用模型，直到结果满足某个条件
- 需要根据模型输出**动态决定**下一步走哪条分支
- 需要让多个 Agent **分工协作**，并把中间状态在它们之间传递
- 需要在任意节点**暂停、恢复、回放**整个流程（例如人工审批）

这些恰恰是 **LangGraph** 要解决的问题。本章我们将系统学习 LangGraph 的核心抽象（状态图、节点、边、检查点），掌握条件分支与循环模式，并最终落地一个"多步骤审批工作流"实战。

学完本章，你将能够：

- 说清 LangGraph 与 LCEL、自定义循环的差异与取舍
- 用 `StateGraph` 定义状态、节点、边并编译运行
- 用 `Reducer` 与检查点（`InMemorySaver`）管理状态与持久化
- 用条件边、`Send` 实现动态路由与并行分支
- 用 `ToolNode` / `tools_condition` 把 LangChain Agent 无缝接入图
- 构建一个可暂停、可恢复的审批工作流

**前置知识**：第二十章（Agent 集成基础）、第六章（Agent 原理）、第十章（记忆与检查点概念）。

---

## 21.1 LangGraph 概述

### 为什么需要 LangGraph？

LCEL 擅长描述**确定性的线性数据流**：输入经过一串固定组件，得到输出。但 Agent 的本质是**有状态、有分支、可循环**的计算——它更像一台"状态机"而非一条"管道"。

如果你用 LCEL 硬凑循环，通常需要 `while` 循环 + 把状态存在外部变量里：

```python
# ❌ 用普通 Python 循环"模拟" Agent，状态散落在局部变量中
messages = [HumanMessage("帮我订机票")]
while True:
    ai = model.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        break
    for call in ai.tool_calls:
        messages.append(tool.invoke(call))
print(messages[-1].content)
```

这段代码能跑，但**状态不可观测、不可持久化、不可中途暂停**，一旦出现"需要人工确认"或"服务重启后恢复"，就会非常痛苦。LangGraph 把"状态"和"流程控制"变成了**一等公民**。

### LangGraph 与 LCEL、自定义循环的对比

| 维度 | LCEL 管道 | 自定义 Python 循环 | LangGraph 状态图 |
|------|-----------|--------------------|------------------|
| **控制流** | 线性、固定 | 完全自由但需手写 | 图结构：分支、循环、并行原生支持 |
| **状态管理** | 隐式（上一步输出即下一步输入） | 自己维护变量 | 显式 `State`，类型安全 |
| **持久化/恢复** | 不支持 | 需自己实现 | `checkpointer` 一行接入 |
| **人工介入（human-in-the-loop）** | 困难 | 需自己实现 | `interrupt()` 原生支持 |
| **可观测/可调试** | 好（LangSmith） | 差 | 好（图可视化 + LangSmith） |
| **学习成本** | 低 | 低 | 中 |
| **适用场景** | 简单链、RAG、批量转换 | 一次性脚本 | 多轮 Agent、审批流、复杂编排 |

> 结论：**简单的事用 LCEL，有状态/有分支/可循环/需持久化的事用 LangGraph。** 两者并不互斥——LangGraph 的节点里完全可以放一条 LCEL 链。

### 核心概念速览

```mermaid
flowchart LR
    A[START\n入口] --> B[Node 节点\n函数/Runnable]
    B --> C{Conditional Edge\n条件边}
    C -->|true| D[Node]
    C -->|false| E[Node]
    D --> F[END\n出口]
    E --> F
    B -. 更新 .-> S[(State\n共享状态)]
    D -. 更新 .-> S
```

- **`StateGraph`**：图的容器，定义状态结构并注册节点与边。
- **`Node`（节点）**：一个普通函数或 `Runnable`，接收 `State`、返回对 `State` 的"更新"。
- **`Edge`（边）**：节点间的固定转移（总是从一个节点到下一个）。
- **`Conditional Edge`（条件边）**：根据 `State` 返回下一个节点名（或 `END`/`START`）。
- **`Reducer`（归约器）**：当多个节点都写同一字段时，如何合并新旧值（例如追加消息而非覆盖）。

---

## 21.2 核心概念：StateGraph、Node、Edge

### 定义状态与节点

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage

# 1) 定义状态：图在节点间共享的数据结构
class AgentState(TypedDict):
    messages: list[BaseMessage]
    step: int

# 2) 定义节点：普通函数，接收 State，返回要合并的更新
def call_model(state: AgentState) -> dict:
    """调用模型并追加一条 AI 消息。"""
    response = model.invoke(state["messages"])
    return {
        "messages": state["messages"] + [response],
        "step": state["step"] + 1,
    }

def call_tools(state: AgentState) -> dict:
    """执行最后一条 AI 消息里的所有工具调用。"""
    last = state["messages"][-1]
    results = [tool.invoke(tc) for tc in last.tool_calls]
    return {"messages": state["messages"] + results, "step": state["step"] + 1}
```

### 组装并编译图

```python
# 3) 构建图：把状态类型传进去
builder = StateGraph(AgentState)

# 4) 注册节点
builder.add_node("agent", call_model)
builder.add_node("tools", call_tools)

# 5) 注册边
builder.add_edge(START, "agent")          # 入口先到 agent
builder.add_edge("tools", "agent")        # 工具执行完回到 agent
builder.add_conditional_edges(
    "agent",                              # 从 agent 出发
    lambda s: "tools" if s["messages"][-1].tool_calls else END,
    # 返回 "tools" 走工具分支；返回 END 则结束
)

# 6) 编译成可执行的应用
app = builder.compile()
```

### 运行图

```python
from langchain_core.messages import HumanMessage

result = app.invoke({
    "messages": [HumanMessage("北京今天天气怎么样？")],
    "step": 0,
})
print(result["messages"][-1].content)
```

> 节点函数的返回值是一个**部分状态字典**——LangGraph 会按 `Reducer`（没有显式 reducer 时默认"整体覆盖"）把它合并回 `State`。这就是为什么 `call_model` 返回 `{"messages": ...}` 而不是整个 `AgentState`。

### 用 `Reducer` 追加而非覆盖

上面的 `messages` 字段我们手动 `state["messages"] + [...]` 拼接，很啰嗦。LangGraph 提供 `Annotated` 声明**归约器**，让多节点写同一字段时自动合并：

```python
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    # 多个节点都往 messages 追加，自动合并而非覆盖
    messages: Annotated[list[BaseMessage], add_messages]
    step: int

# 节点里只需返回"要追加的部分"，无需读旧值
def call_model(state: AgentState) -> dict:
    response = model.invoke(state["messages"])
    return {"messages": [response], "step": state["step"] + 1}
```

`add_messages` 会按消息 `id` 去重并追加，是 Agent 场景的事实标准 reducer。自定义 reducer 也很容易：

```python
from typing import Annotated

def sum_values(left: int, right: int) -> int:
    """归约器：把新旧值相加。"""
    return left + right

class CountState(TypedDict):
    total: Annotated[int, sum_values]
```

---

## 21.3 检查点机制：状态持久化与恢复

LangGraph 的杀手锏之一是**检查点（checkpointer）**：每执行一个节点，整个 `State` 就会被快照保存到存储后端。这样你可以：

- 用 `thread_id` 区分不同会话/流程实例
- 中途暂停（人工审批）后，用同一个 `thread_id` "无缝续跑"
- 失败后从最近快照恢复，而非从头再来

### 使用 `InMemorySaver`

```python
from langgraph.checkpoint.memory import InMemorySaver

# 给图挂上内存检查点（进程内，重启即失）
app = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "conversation-001"}}

result = app.invoke(
    {"messages": [HumanMessage("帮我查一下订单 12345 的状态")], "step": 0},
    config,
)
print(result["messages"][-1].content)
```

同一个 `thread_id` 的后续调用会**自动携带历史状态**，无需你手动把上下文拼回去：

```python
# 续跑同一会话：只需给新的一轮输入，历史 messages 自动保留
result = app.invoke(
    {"messages": [HumanMessage("那帮我申请退款")]},
    config,
)
```

### 持久化存储（生产环境）

`InMemorySaver` 只存在内存中。生产环境应换成持久化后端（如 Redis、Postgres）。以 Redis 为例：

```python
# 安装：uv add langgraph-checkpoint-redis
from langgraph.checkpoint.redis import RedisSaver

with RedisSaver.from_conn_string("redis://localhost:6379") as saver:
    saver.setup()  # 首次运行建表
    app = builder.compile(checkpointer=saver)
    app.invoke({"messages": [HumanMessage("你好")], "step": 0}, config)
```

> **对比第十章的记忆系统**：第十章的对话记忆（如 `InMemoryChatMessageHistory`）只是"把消息列表存起来"，而 LangGraph 的检查点是"**整个流程图的完整状态快照**"，能在任意节点暂停与恢复，能力更强。

### 人工介入：`interrupt`

检查点 + `interrupt()` 可以实现 "human-in-the-loop"——流程跑到某节点先冻结，等人确认后再继续：

```python
from langgraph.types import interrupt

def human_approval(state: AgentState) -> dict:
    """暂停，等待人工批准。"""
    decision = interrupt({"question": "确认要执行这笔转账吗？"})
    # decision 是人工通过 app.invoke / app.aupdate_state 回填的值
    return {"approved": decision == "yes"}

builder.add_node("approval", human_approval)
# ... 在 approval 之后用 conditional edge 决定继续执行还是 END
```

---

## 21.4 条件分支与动态路由

### 条件边的基础用法

`add_conditional_edges` 的路由函数返回**节点名字符串**或 `START`/`END`：

```python
def route_by_intent(state: AgentState) -> str:
    """根据最后一条消息内容动态路由。"""
    last = state["messages"][-1].content
    if "天气" in last:
        return "weather_agent"
    if "新闻" in last:
        return "news_agent"
    return "general_agent"

builder.add_conditional_edges("router", route_by_intent)
```

### 动态并行分支：`Send`

如果你的节点需要**按数据数量动态生成多个分支**（例如把一篇文章拆成 N 段，每段一个摘要节点），用 `Send`：

```python
from langgraph.types import Send

class FanOutState(TypedDict):
    sections: list[str]
    summaries: Annotated[list[str], lambda a, b: a + b]

def split_input(state: FanOutState) -> list[Send]:
    """把输入切成多段，每段派发一个 summarize 节点。"""
    return [
        Send("summarize", {"text": section})
        for section in state["sections"]
    ]

def summarize(state: dict) -> dict:
    return {"summaries": [model.invoke(f"总结：{state['text']}").content]}

builder.add_node("summarize", summarize)
builder.add_conditional_edges("splitter", split_input)  # 一个节点扇出到多个
```

`mermaid` 流程示意：

```mermaid
flowchart TD
    S[START] --> SP[splitter]
    SP -->|Send| N1[summarize §1]
    SP -->|Send| N2[summarize §2]
    SP -->|Send| N3[summarize §3]
    N1 --> J[聚合 summaries]
    N2 --> J
    N3 --> J
    J --> E[END]
```

### 条件边映射：把返回值绑定到具体边

当路由函数只返回逻辑键（而非节点名）时，可以传一个 `path_map` 做映射：

```python
builder.add_conditional_edges(
    "agent",
    lambda s: "continue" if s["messages"][-1].tool_calls else "done",
    {"continue": "tools", "done": END},  # 逻辑键 -> 实际节点
)
```

---

## 21.5 循环与重试模式

### while 循环模式

在 LangGraph 里"循环"就是**让条件边把流程指回上游节点**。典型的 Agent 循环：

```mermaid
flowchart LR
    A[agent] -->|有 tool_calls| T[tools]
    T --> A
    A -->|无 tool_calls| E[END]
```

实现：

```python
builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    lambda s: "tools" if s["messages"][-1].tool_calls else END,
)
builder.add_edge("tools", "agent")
```

### 带最大步数保护的循环

不加保护的循环可能"永不停止"。用状态里的计数器在 reducer 中累加，超过阈值强制结束：

```python
from langgraph.graph import StateGraph, START, END

class LoopState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int

MAX_ITER = 5

def agent_node(state: LoopState) -> dict:
    return {"messages": [model.invoke(state["messages"])],
            "iterations": state["iterations"] + 1}

def route(state: LoopState) -> str:
    if state["messages"][-1].tool_calls and state["iterations"] < MAX_ITER:
        return "tools"
    return END  # 达到上限或没有工具调用 -> 结束

builder = StateGraph(LoopState)
builder.add_node("agent", agent_node)
builder.add_node("tools", call_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route)
builder.add_edge("tools", "agent")
app = builder.compile(checkpointer=InMemorySaver())
```

### 重试 / 自修复模式

让"校验节点"检查上一步输出，不合格就回到生成节点重做：

```python
def validate(state: LoopState) -> str:
    last = state["messages"][-1].content
    if "答案：" in last and state["iterations"] < MAX_ITER:
        return "regenerate"   # 没按要求格式输出，重做
    return END

builder.add_node("generate", agent_node)
builder.add_node("validate", lambda s: {})  # 纯判断节点
builder.add_edge(START, "generate")
builder.add_edge("generate", "validate")
builder.add_conditional_edges("validate", validate,
                              {"regenerate": "generate", END: END})
```

---

## 21.6 与 LangChain 集成：ToolNode 与 Agent 节点

手写的 `call_model` / `call_tools` 已经能跑通 Agent，但 LangGraph 提供了**预置组件**，避免重复造轮子。

### `ToolNode` + `tools_condition`

```python
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city} 今天晴，25°C。"

tools = [get_weather]

def agent_node(state: AgentState) -> dict:
    """用绑定了工具的模型作答。"""
    model_with_tools = model.bind_tools(tools)
    return {"messages": [model_with_tools.invoke(state["messages"])]}

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))   # 预置：自动执行 tool_calls
builder.add_edge(START, "agent")
# 预置路由：有 tool_calls -> tools，否则 END
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
app = builder.compile()
```

`tools_condition` 等价于 `lambda s: "tools" if s["messages"][-1].tool_calls else END`，是 `create_react_agent` 背后的核心逻辑。

### 直接用 `create_react_agent` 快速搭建

如果你的工作流就是一个"ReAct 循环 + 工具 + 检查点"，不需要手写图：

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(
    model,
    tools=tools,
    checkpointer=InMemorySaver(),   # 同样支持持久化
)

result = agent.invoke(
    {"messages": [HumanMessage("上海天气如何？")]},
    {"configurable": {"thread_id": "t-1"}},
)
```

### 把现有 LCEL 链作为节点

节点不限于普通函数，也可以是 `Runnable`（LCEL 链）：

```python
from langchain_core.prompts import ChatPromptTemplate

summarize_chain = ChatPromptTemplate.from_template(
    "用一句话总结：{text}"
) | model | (lambda m: m.content)

def summarize_node(state: AgentState) -> dict:
    text = state["messages"][-1].content
    return {"messages": [AIMessage(summarize_chain.invoke({"text": text}))]}
```

---

## 21.7 实战：多步骤审批工作流

### 场景描述

我们要构建一个**报销审批工作流**，流程如下：

1. 员工提交报销申请（金额、用途）
2. 系统用 LLM 做**合规性初筛**
3. 小额（≤ 1000）自动通过；大额需**经理审批**
4. 经理审批可批准 / 驳回；驳回需员工修改后重新提交（循环）
5. 最终生成结果并归档

```mermaid
flowchart TD
    S[START] --> SUB[提交申请]
    SUB --> CHK[合规初筛]
    CHK -->|金额≤1000| AUTO[自动通过]
    CHK -->|金额>1000| MGR[经理审批]
    MGR -->|批准| DONE[归档完成]
    MGR -->|驳回| FIX[员工修改]
    FIX --> SUB
    AUTO --> DONE
    DONE --> E[END]
```

### 完整实现

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage

class ApprovalState(TypedDict):
    messages: Annotated[list, add_messages]
    amount: float
    status: Literal["pending", "approved", "rejected", "auto"]

def submit(state: ApprovalState) -> dict:
    """提交申请，进入待审。"""
    return {"messages": [AIMessage(f"收到报销申请，金额 {state['amount']} 元。")],
            "status": "pending"}

def compliance_check(state: ApprovalState) -> dict:
    """合规初筛：小额自动通过，大额转经理。"""
    verdict = model.invoke(
        f"判断报销'{state['messages'][0].content}'是否合规，只回答 合规/不合规"
    )
    msg = f"合规初筛结果：{verdict.content}"
    return {"messages": [AIMessage(msg)]}

def route_after_check(state: ApprovalState) -> str:
    if state["amount"] <= 1000:
        return "auto_approve"
    return "manager_review"

def auto_approve(state: ApprovalState) -> dict:
    return {"status": "auto",
            "messages": [AIMessage("金额 ≤ 1000，自动通过。")]}

def manager_review(state: ApprovalState) -> dict:
    """经理审批：用 interrupt 暂停等待人工决策。"""
    from langgraph.types import interrupt
    decision = interrupt({"prompt": f"请审批 {state['amount']} 元报销"})
    if decision == "approve":
        return {"status": "approved", "messages": [AIMessage("经理已批准。")]}
    return {"status": "rejected", "messages": [AIMessage("经理已驳回，请修改后重提。")]}

def route_after_manager(state: ApprovalState) -> str:
    return END if state["status"] == "approved" else "submit"

# ---- 组装图 ----
builder = StateGraph(ApprovalState)
builder.add_node("submit", submit)
builder.add_node("compliance", compliance_check)
builder.add_node("auto_approve", auto_approve)
builder.add_node("manager_review", manager_review)

builder.add_edge(START, "submit")
builder.add_edge("submit", "compliance")
builder.add_conditional_edges("compliance", route_after_check,
                              {"auto_approve": "auto_approve",
                               "manager_review": "manager_review"})
builder.add_edge("auto_approve", END)
builder.add_conditional_edges("manager_review", route_after_manager,
                              {"submit": "submit", END: END})

app = builder.compile(checkpointer=InMemorySaver())

# ---- 运行：大额走人工审批 ----
config = {"configurable": {"thread_id": "req-2026-001"}}
app.invoke(
    {"messages": [HumanMessage("出差机票报销 3500 元")],
     "amount": 3500.0, "status": "pending"},
    config,
)
# 流程在 manager_review 的 interrupt 处暂停

# 人工回填审批结果，流程继续
from langgraph.types import Command

# 恢复中断：传入 Command(resume=决策值)
app.invoke(Command(resume="approve"), config)
# 实际项目里通过 app.invoke 的命令式更新回填 decision
```

> 注意：`interrupt` 的回填在不同 LangGraph 版本 API 略有差异，生产环境请参考官方文档的 `Command(resume=...)` 模式。核心思想是**用 `thread_id` + 检查点让流程在任意节点冻结与续跑**，这正是 LangGraph 相比 LCEL 的最大优势。

---

## 常见错误与排查

### 错误 1：节点返回值不是 dict

```python
# ❌ 返回了整个 State 或别的对象
def node(state):
    return state["messages"] + [response]

# ✅ 返回"部分更新字典"
def node(state):
    return {"messages": [response]}
```

### 错误 2：没有 `Reducer` 却想"追加"消息

```python
# ❌ 状态用 list 而非 Annotated，节点返回整体覆盖会丢掉历史
class State(TypedDict):
    messages: list  # 节点返回 {"messages": [new]} 会直接覆盖！

# ✅ 用 add_messages reducer
from langgraph.graph.message import add_messages
class State(TypedDict):
    messages: Annotated[list, add_messages]
```

### 错误 3：循环没有出口（死循环）

```python
# ❌ 永远路由回 agent，永不 END
builder.add_conditional_edges("agent", lambda s: "tools")
# ✅ 提供 END 分支 + 步数上限保护（见 21.5）
builder.add_conditional_edges("agent", route_with_limit)
```

### 错误 4：忘记传 `config` 导致检查点不生效

```python
# ❌ 没传 thread_id，每次都是新会话
app.invoke(input)

# ✅ 用 configurable thread_id 关联同一流程实例
app.invoke(input, {"configurable": {"thread_id": "abc"}})
```

### 错误 5：条件边返回了不存在的节点名

```python
# ❌ 路由返回 "tool"，但节点注册的是 "tools"
builder.add_node("tools", ...)
builder.add_conditional_edges("agent", lambda s: "tool")

# ✅ 返回名必须与 add_node 的 key 一致
builder.add_conditional_edges("agent", lambda s: "tools")
```

---

## 实战练习

### 练习 1：基础状态图（简单）

用 `StateGraph` 构建一个图：`START → 问候节点 → 结束节点`，状态里有一个 `greeting: str` 字段，节点把它设为 `"你好，世界"`。编译并 `invoke`，打印最终状态。

### 练习 2：条件分支（中等）

在练习 1 基础上加一个 `farewell` 节点，用条件边根据输入 `mood` 字段（`"happy"` / `"sad"`）决定走 `greeting` 还是 `farewell` 分支。画出对应 Mermaid 图。

### 练习 3：带检查点的 Agent（中等）

用 `ToolNode` + `tools_condition` + `InMemorySaver` 复刻 21.6 的 ReAct 循环，给它接入两个 `tool`（天气、计算器），用 `thread_id` 连续对话两轮，验证历史消息被自动保留。

### 练习 4：循环自修复（挑战）

构建一个"代码生成—测试—修复"循环：生成节点产出代码，测试节点（用 `subprocess` 跑单测）检查是否通过；不通过且迭代 < 3 次则回到生成节点，否则 `END`。画出流程图并实现。

### 练习 5：审批工作流扩展（挑战）

在 21.7 实战基础上增加一级：**总监审批**——金额 > 5000 时经理批准后还需总监审批。用条件边实现三级路由，并为每个审批节点接入 `interrupt` 人工介入。

---

## 本章小结

**你学到了**：

- LangGraph 与 LCEL、自定义循环的定位差异（有状态、有分支、可循环、需持久化时用图）
- 核心抽象：`StateGraph`、`Node`、`Edge`、`Conditional Edge`，以及如何用 `Annotated` + reducer 管理状态
- 检查点机制：`InMemorySaver` 与持久化后端，配合 `thread_id` 实现会话隔离与恢复，`interrupt` 实现人工介入
- 条件分支与动态路由：`Send` 扇出、条件边映射
- 循环与重试：用条件边指回上游 + 步数上限避免死循环，以及自修复模式
- 与 LangChain 集成：`ToolNode`、`tools_condition`、`create_react_agent`，以及把 LCEL 链作为节点
- 落地了一个可暂停、可恢复的多步骤审批工作流

**下一步**：

→ [附录](appendices.md)

回顾常用命令速查、错误排查与学习资源；如想继续深入，可探索 LangGraph 的**子图（subgraph）**、**持久化 Postgres 检查点**与 **LangGraph Platform** 部署。

---

## 扩展阅读

- **LangGraph 官方文档**：https://langchain-ai.github.io/langgraph/
- **LangGraph 源码仓库**：https://github.com/langchain-ai/langgraph
- **预置 ReAct Agent**：`langgraph.prebuilt.create_react_agent` 参考实现
- **检查点后端**：`langgraph-checkpoint-postgres`、`langgraph-checkpoint-redis`
- **Human-in-the-loop 指南**：官方 "Human-in-the-loop" 教程（含 `interrupt` / `Command(resume=...)`）
- **可视化与调试**：LangSmith Tracing + LangGraph Studio（本地图可视化）
- **进阶主题**：子图（Subgraph）、状态 schema 演化、Map-Reduce（`Send` 扇出）、时间旅行（按检查点回放）
