# 第六章：Agent——智能体的核心

[← 目录](../README.md) | [← 上一章](ch05-tools.md)

---

## 开篇引言

前五章我们学了消息、模型、工具——这些都是"零件"。这一章，我们把零件组装起来，构建 LangChain 最核心的概念：**Agent**。

Agent 不是一个简单的函数调用。它是一个**循环**——模型不断推理、调用工具、观察结果，直到任务完成。这就像一个聪明的员工：你给它一个目标，它自己决定怎么做、用什么工具、什么时候停下来。

学完本章，你将能够：
- 理解 Agent 的工作原理（ReAct 循环）
- 用 `create_agent` 创建功能完整的 Agent
- 配置系统提示词、工具、记忆
- 分析 Agent 的执行过程和返回值
- 判断何时用 Agent、何时用简单的链

**前置知识**：第五章的工具系统。

---

## 6.1 什么是 Agent？

### 一句话定义

Agent = **模型 + 工具 + 循环**。模型在循环中决定调用哪个工具、传什么参数，观察结果，直到生成最终答案。

### 传统程序 vs Agent

```
传统程序：
输入 → 固定的代码逻辑 → 输出
      （你写好每一步）

Agent：
输入 → 模型推理 → 选择工具 → 执行 → 观察 → 模型推理 → ... → 输出
      （模型自己决定每一步）
```

### Agent 的核心循环

```
用户输入: "北京今天天气怎么样？"
        │
        ▼
┌─────────────────┐
│  模型推理       │ ← SystemMessage + 工具描述
│  "需要查天气"    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  调用 get_weather │
│  参数: "北京"     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  工具返回结果    │
│  "北京: 25°C 晴" │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  模型判断：      │
│  "信息足够了"    │ → 结束循环
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  生成最终答案    │
│  "北京今天..."   │
└────────┬────────┘
         │
         ▼
返回给用户
```

**关键观察**：
1. 模型可能调用**零次**工具（直接回答）
2. 模型可能调用**多次**工具（需要多个信息）
3. 模型自己决定**什么时候停止**

---

## 6.2 创建你的第一个 Agent

### 最简版本

```python
from langchain.agents import create_agent
from langchain.tools import tool

# 1. 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息。

    Args:
        city: 城市名称，如"北京"、"上海"
    """
    weather_data = {
        "北京": "晴天，25°C，湿度40%",
        "上海": "多云，22°C，湿度65%",
        "深圳": "阵雨，28°C，湿度80%",
    }
    return weather_data.get(city, f"未找到{city}的天气信息")

# 2. 创建 Agent
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="你是一个有帮助的助手，可以查询天气。",
)

# 3. 使用 Agent
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)
print(result["messages"][-1].content)
```

### 逐步解释

```python
# 1. create_agent 是工厂函数
#    它会：
#    - 初始化模型
#    - 注册工具
#    - 设置系统提示词
#    - 配置 Agent 循环逻辑
agent = create_agent(
    model="openai:gpt-5.5",      # 模型配置
    tools=[get_weather],          # 工具列表
    system_prompt="...",          # 系统提示词
)

# 2. agent 是一个 Runnable
#    它支持 invoke, stream, batch
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)

# 3. result 是一个字典
#    result["messages"] 包含完整的对话历史
final_answer = result["messages"][-1].content
```

---

## 6.3 Agent 的返回值

### 返回值结构

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)

# result 的结构
{
    "messages": [
        HumanMessage(content="北京天气怎么样？"),      # 用户输入
        AIMessage(content="...", tool_calls=[...]),     # 模型决定调用工具
        ToolMessage(content="北京: 25°C 晴"),          # 工具返回结果
        AIMessage(content="北京今天晴天，25°C..."),     # 最终回答
    ]
}

# 获取最终回答
final_answer = result["messages"][-1].content
print(final_answer)
```

### 分析执行过程

```python
# 打印每一步
for i, msg in enumerate(result["messages"]):
    print(f"--- 步骤 {i+1} ---")
    print(f"类型: {type(msg).__name__}")
    print(f"内容: {msg.content[:100]}...")
    
    # 如果是 AIMessage 且有工具调用
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"工具调用: {msg.tool_calls}")
    print()
```

---

## 6.4 Agent = 模型 + 脚手架

理解这个公式很重要：

```
Agent = 模型 + 脚手架
```

### 模型 = 推理引擎

```python
# 模型负责：
# 1. 理解用户意图
# 2. 决定是否需要调用工具
# 3. 选择合适的工具
# 4. 生成正确的参数
# 5. 基于工具结果生成最终答案
```

### 脚手架 = 围绕模型的一切

```python
# 脚手架包括：
# 1. 系统提示词（告诉模型它是谁、能做什么）
# 2. 工具列表（模型可以调用什么）
# 3. 中间件（错误处理、重试、日志等）
# 4. 记忆系统（保持对话历史）
# 5. 输出格式控制

agent = create_agent(
    model="openai:gpt-5.5",           # 推理引擎
    tools=[get_weather, calculate],    # 工具列表
    system_prompt="你是...",           # 系统提示词
    checkpointer=InMemorySaver(),     # 记忆系统
    # 中间件通过 with_retry, with_fallbacks 添加
)
```

---

## 6.5 高级配置

### 系统提示词设计

```python
# 好的系统提示词
system_prompt = """你是一个专业的客服助手。

你的能力：
1. 查询订单状态（使用 query_order 工具）
2. 搜索常见问题（使用 search_faq 工具）
3. 转接人工客服（使用 escalate_to_human 工具）

工作原则：
- 礼貌、专业地回答用户问题
- 如果需要查询订单，先询问订单号
- 如果无法解决，主动建议转接人工
- 不要编造订单信息

禁止：
- 编造不存在的订单信息
- 承诺无法兑现的内容
- 泄露内部系统信息"""

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[query_order, search_faq, escalate_to_human],
    system_prompt=system_prompt,
)
```

### 添加记忆

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)

# 使用 thread_id 管理会话
config = {"configurable": {"thread_id": "user-123"}}

# 第一轮
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三"}]},
    config=config,
)

# 第二轮（Agent 记得你叫张三）
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    config=config,
)
print(result2["messages"][-1].content)  # "你叫张三"
```

### 流式输出

```python
# 流式查看 Agent 的每一步
for event in agent.stream(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
):
    for key, value in event.items():
        if key == "agent":
            # Agent 的推理过程
            if hasattr(value, "messages"):
                for msg in value.messages:
                    if hasattr(msg, "content") and msg.content:
                        print(f"Agent: {msg.content}")
        elif key == "tools":
            # 工具调用结果
            if hasattr(value, "messages"):
                for msg in value.messages:
                    print(f"工具结果: {msg.content}")
```

---

## 6.6 Agent 的执行模式

### 单步执行（invoke）

```python
# 一次性执行完整个循环
result = agent.invoke({"messages": [...]})
```

### 流式执行（stream）

```python
# 逐步获取中间结果
for event in agent.stream({"messages": [...]}):
    print(event)
```

### 多 Agent 协作

```python
# 一个 Agent 可以调用另一个 Agent
research_agent = create_agent(
    model="openai:gpt-5.5",
    tools=[search_web, read_document],
    system_prompt="你是一个研究助手。",
)

writing_agent = create_agent(
    model="openai:gpt-5.5",
    tools=[write_file],
    system_prompt="你是一个写作助手。",
)

# 把 research_agent 作为工具给 writing_agent
@tool
def research(topic: str) -> str:
    """研究一个主题并返回摘要"""
    result = research_agent.invoke(
        {"messages": [{"role": "user", "content": f"研究{topic}"}]}
    )
    return result["messages"][-1].content

final_agent = create_agent(
    model="openai:gpt-5.5",
    tools=[research, write_file],
    system_prompt="你是一个项目负责人，可以研究主题并撰写报告。",
)
```

---

## 6.7 Agent vs Chain：何时用哪个？

### 决策指南

```
你的任务是什么？
    │
    ├─→ 简单的输入→处理→输出（无分支）
    │   └─→ 用 Chain（更简单、更快、更便宜）
    │
    ├─→ 需要根据条件选择不同路径
    │   └─→ 用 Agent
    │
    ├─→ 需要调用外部工具
    │   └─→ 用 Agent
    │
    └─→ 需要多步推理和决策
        └─→ 用 Agent
```

### 对比

| 特性 | Chain | Agent |
|------|-------|-------|
| 执行路径 | 固定 | 动态 |
| 工具调用 | 不支持 | 支持 |
| 复杂度 | 低 | 中-高 |
| 成本 | 低（单次调用） | 高（可能多次调用） |
| 可预测性 | 高 | 低 |
| 适用场景 | 简单管道 | 复杂任务 |

**实际例子**：

```python
# Chain 适合：简单的文本处理管道
chain = prompt | model | parser  # 输入→提示词→模型→解析

# Agent 适合：需要决策和工具调用的任务
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[search, calculate, send_email],
)
```

---

## 常见错误与排查

### 错误 1：Agent 循环次数过多

```python
# 问题：Agent 反复调用工具，无法停止
# 原因：系统提示词没有明确告诉模型何时停止

# ✅ 在系统提示词中明确说明
system_prompt = """你是一个助手。

规则：
- 如果工具返回了足够的信息，直接回答用户
- 不要重复调用同一个工具
- 最多调用 3 次工具后必须给出最终答案"""
```

### 错误 2：Agent 不调用工具

```python
# 问题：Agent 直接回答，不使用工具
# 原因：工具描述不清楚，或系统提示词没有强调

# ✅ 在系统提示词中强调
system_prompt = """你是一个助手。

重要：当用户询问天气时，你必须使用 get_weather 工具查询。
不要凭记忆回答天气问题。"""
```

### 错误 3：工具调用参数错误

```python
# 问题：Agent 生成的参数格式不对
# 原因：工具的 docstring 和类型注解不清楚

# ❌ 模糊的工具定义
@tool
def query(data) -> str:
    """查询"""
    ...

# ✅ 清晰的工具定义
@tool
def query_order(order_id: str) -> str:
    """查询订单状态。

    Args:
        order_id: 订单号，格式为 "ORD" + 三位数字，如 "ORD001"
    """
    ...
```

---

## 实战练习

### 练习 1：基础 Agent（简单）

创建一个 Agent，能回答数学问题和查询当前时间。

### 练习 2：客服 Agent（中等）

构建一个客服 Agent，包含以下工具：
- 查询订单
- 搜索 FAQ
- 转接人工

并添加记忆功能。

### 练习 3：研究 Agent（挑战）

构建一个研究 Agent，能够：
1. 搜索网页信息
2. 读取文档
3. 生成研究报告
4. 保存到文件

---

## 本章小结

**你学到了**：

- Agent = 模型 + 工具 + 循环
- `create_agent` 是创建 Agent 的工厂函数
- Agent 返回包含完整对话历史的字典
- 系统提示词决定了 Agent 的行为和约束
- Agent 适合需要决策和工具调用的复杂任务
- 简单的输入→处理→输出用 Chain 更合适

**下一步**：

→ [第二部分：核心篇](../part2-core/ch07-runnable.md)

深入理解 LangChain 的灵魂——Runnable 协议。

---

*第二部分：[Runnable 协议 →](../part2-core/ch07-runnable.md)*
