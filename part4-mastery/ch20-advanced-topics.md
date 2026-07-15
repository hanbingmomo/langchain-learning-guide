# 第二十章：进阶主题

[← 目录](../README.md) | [← 上一章](ch19-security.md)

---

## 开篇引言

恭喜你完成了前 19 章！你已经掌握了 LangChain 的核心概念和实战技能。这一章，我们将探索一些高级主题，帮助你更深入地理解和使用 LangChain。

学完本章，你将能够：
- 自定义 Runnable 来满足特定需求
- 使用回调系统监控和调试
- 理解 LangGraph 的工作原理
- 构建复杂的 Agent 工作流

**前置知识**：第十九章的安全与最佳实践。

---

## 20.1 自定义 Runnable

### 基本用法

```python
from langchain_core.runnables import Runnable

class TextUpper(Runnable):
    """将文本转换为大写"""
    
    def invoke(self, input: str, config=None) -> str:
        return input.upper()

# 使用
chain = TextUpper() | model | parser
result = chain.invoke("hello world")
print(result)  # "HELLO WORLD"
```

### 更复杂的例子

```python
class KeywordExtractor(Runnable):
    """关键词提取器"""
    
    def __init__(self, max_keywords: int = 5):
        self.max_keywords = max_keywords
    
    def invoke(self, text: str, config=None) -> list[str]:
        """提取关键词"""
        # 简单的实现：按空格分割，取前 N 个
        words = text.split()
        return words[:self.max_keywords]

# 使用
extractor = KeywordExtractor(max_keywords=3)
keywords = extractor.invoke("Python 是一个强大的编程语言")
print(keywords)  # ["Python", "是", "一个"]
```

### 异步版本

```python
class AsyncTextUpper(Runnable):
    """异步文本大写转换器"""
    
    async def ainvoke(self, input: str, config=None) -> str:
        return input.upper()
    
    def invoke(self, input: str, config=None) -> str:
        return input.upper()

# 使用
chain = AsyncTextUpper() | model | parser
result = await chain.ainvoke("hello")
```

---

## 20.2 自定义中间件

### Token 计数器

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

class TokenCounter(BaseCallbackHandler):
    """Token 计数器"""
    
    def __init__(self):
        self.total_tokens = 0
        self.call_count = 0
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.call_count += 1
    
    def on_llm_end(self, response: LLMResult, **kwargs):
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {})
            tokens = usage.get("total_tokens", 0)
            self.total_tokens += tokens
            print(f"本次调用 tokens: {tokens}")
            print(f"累计 tokens: {self.total_tokens}")

# 使用
counter = TokenCounter()
model = init_chat_model("openai:gpt-5.5", callbacks=[counter])
```

### 执行时间监控

```python
import time
from langchain_core.callbacks import BaseCallbackHandler

class ExecutionTimer(BaseCallbackHandler):
    """执行时间监控"""
    
    def __init__(self):
        self.timings = {}
        self.start_times = {}
    
    def on_chain_start(self, serialized, inputs, **kwargs):
        name = serialized.get("name", "unknown")
        self.start_times[name] = time.time()
    
    def on_chain_end(self, outputs, **kwargs):
        # 获取链名称（需要从 start 事件中获取）
        for name, start_time in self.start_times.items():
            duration = time.time() - start_time
            self.timings[name] = duration
            print(f"{name} 执行时间: {duration:.2f}秒")
            break

# 使用
timer = ExecutionTimer()
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "你好"}]},
    config={"callbacks": [timer]},
)
```

---

## 20.3 与 LangGraph 集成

### 什么是 LangGraph？

LangGraph 是 LangChain 团队开发的 Agent 编排框架。它让你能够：
- 构建复杂的 Agent 工作流
- 精确控制 Agent 的执行流程
- 实现多 Agent 协作

### 基本用法

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated

# 定义状态
class AgentState(TypedDict):
    messages: list
    next_step: str

# 定义节点
def call_model(state: AgentState):
    """调用模型"""
    response = model.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

def call_tools(state: AgentState):
    """调用工具"""
    last_message = state["messages"][-1]
    # 执行工具调用
    tool_results = []
    for tool_call in last_message.tool_calls:
        result = execute_tool(tool_call)
        tool_results.append(result)
    return {"messages": state["messages"] + tool_results}

def should_continue(state: AgentState):
    """判断是否继续"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# 构建图
graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", call_tools)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue)
graph.add_edge("tools", "agent")

# 编译
app = graph.compile()

# 使用
result = app.invoke({"messages": [{"role": "user", "content": "你好"}]})
```

### 条件分支

```python
def route_based_on_input(state: AgentState):
    """根据输入路由"""
    last_message = state["messages"][-1]
    content = last_message.content
    
    if "天气" in content:
        return "weather_agent"
    elif "新闻" in content:
        return "news_agent"
    else:
        return "general_agent"

# 添加条件分支
graph.add_conditional_edges("router", route_based_on_input)
```

---

## 20.4 多 Agent 协作

### 基本模式

```python
# 场景：研究助手系统
# Agent 1：研究助手（搜索信息）
# Agent 2：写作助手（生成报告）
# Agent 3：审核助手（检查质量）

# 定义 Agent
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

# 将 Agent 转换为工具
@tool
def research_topic(topic: str) -> str:
    """研究一个主题"""
    result = research_agent.invoke(
        {"messages": [{"role": "user", "content": f"研究{topic}"}]}
    )
    return result["messages"][-1].content

# 创建协调 Agent
coordinator = create_agent(
    model="openai:gpt-5.5",
    tools=[research_topic, write_file],
    system_prompt="你是一个项目负责人，可以协调研究和写作。",
)
```

---

## 20.5 自定义解析器

### 基本用法

```python
from langchain_core.output_parsers import BaseLLMOutputParser
from langchain_core.messages import AIMessage

class CustomParser(BaseLLMOutputParser):
    """自定义输出解析器"""
    
    def parse_result(self, result, *, partial=False):
        """解析模型输出"""
        message = result[0]
        content = message.content
        
        # 自定义解析逻辑
        if "是" in content:
            return {"answer": True, "confidence": 0.9}
        elif "否" in content:
            return {"answer": False, "confidence": 0.9}
        else:
            return {"answer": None, "confidence": 0.5}
    
    @property
    def _type(self):
        return "custom_parser"

# 使用
parser = CustomParser()
chain = prompt | model | parser
result = chain.invoke({"question": "这个方案可行吗？"})
print(result)  # {"answer": True, "confidence": 0.9}
```

---

## 20.6 高级提示词技巧

### 动态提示词

```python
from langchain_core.prompts import ChatPromptTemplate

class DynamicPrompt:
    """动态提示词"""
    
    def __init__(self):
        self.base_prompt = "你是一个助手。"
    
    def get_prompt(self, user_level: str, task_type: str) -> str:
        """根据用户等级和任务类型生成提示词"""
        prompt = self.base_prompt
        
        if user_level == "beginner":
            prompt += "请用简单易懂的语言回答。"
        elif user_level == "expert":
            prompt += "请用专业术语回答。"
        
        if task_type == "coding":
            prompt += "请提供代码示例。"
        elif task_type == "writing":
            prompt += "请用优美的语言回答。"
        
        return prompt

# 使用
dynamic_prompt = DynamicPrompt()
prompt = ChatPromptTemplate.from_template(
    dynamic_prompt.get_prompt("beginner", "coding")
)
```

---

## 20.7 未来展望

### LangChain 生态系统

```
LangChain 生态：
├── langchain-core     # 核心抽象
├── langchain          # 实现层
├── langgraph          # Agent 编排
├── langsmith          # 可观测性
└── langchain-xxx      # 第三方集成
```

### 发展趋势

| 趋势 | 说明 |
|------|------|
| **更简单的 API** | 降低使用门槛 |
| **更好的可观测性** | 更容易调试和监控 |
| **更强的 Agent 能力** | 支持更复杂的任务 |
| **更好的性能** | 更快、更省 |

---

## 常见错误与排查

### 错误 1：自定义 Runnable 不工作

```python
# ❌ 问题：忘记实现 invoke 方法
class MyRunnable(Runnable):
    pass  # 缺少 invoke 方法

# ✅ 正确：实现 invoke 方法
class MyRunnable(Runnable):
    def invoke(self, input, config=None):
        return input
```

### 错误 2：LangGraph 状态定义错误

```python
# ❌ 问题：状态类型不正确
class AgentState(TypedDict):
    messages: list  # 应该是 list[BaseMessage]

# ✅ 正确：使用正确的类型
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages: list[BaseMessage]
```

### 错误 3：多 Agent 协作时上下文丢失

```python
# ❌ 问题：Agent 之间没有共享上下文
agent1_result = agent1.invoke(input1)
agent2_result = agent2.invoke(input2)  # 没有 agent1 的上下文

# ✅ 正确：传递上下文
agent1_result = agent1.invoke(input1)
agent2_result = agent2.invoke({
    "messages": [input2],
    "context": agent1_result["messages"],
})
```

---

## 实战练习

### 练习 1：自定义 Runnable（简单）

实现一个自定义的 Runnable，将输入文本转换为 JSON 格式。

### 练习 2：自定义中间件（中等）

实现一个执行时间监控中间件，记录每个步骤的耗时。

### 练习 3：多 Agent 系统（挑战）

构建一个多 Agent 系统，包含：
1. 研究 Agent
2. 写作 Agent
3. 审核 Agent
4. 协调 Agent

---

## 本章小结

**你学到了**：

- 如何自定义 Runnable 来满足特定需求
- 如何使用回调系统监控和调试
- LangGraph 的基本概念和用法
- 多 Agent 协作的模式

**下一步**：

→ [第二十一章：LangGraph 状态图与工作流](ch21-langgraph.md)

深入 Agent 编排：用状态图、检查点与条件分支构建可恢复、可循环的复杂工作流。

---

*附录：[附录 →](appendices.md)*
