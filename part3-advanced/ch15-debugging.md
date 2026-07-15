# 第十五章：调试与可观测性

[← 目录](../README.md) | [← 上一章](ch14-error-handling.md)

---

## 开篇引言

当 Agent 行为不符合预期时，你需要知道发生了什么。调试就是找出问题所在。可观测性则是让你在生产环境中持续监控系统的行为。

想象一个场景：用户说"帮我查一下订单"，但 Agent 返回了一个不相关的答案。你需要知道：
1. Agent 理解了用户意图吗？
2. Agent 调用了正确的工具吗？
3. 工具返回了正确的结果吗？
4. Agent 基于结果生成了正确的答案吗？

学完本章，你将能够：
- 使用 LangSmith 追踪 Agent 的执行过程
- 使用本地调试工具排查问题
- 设计有效的日志策略
- 监控 Agent 的性能指标

**前置知识**：第十四章的错误处理。

---

## 15.1 LangSmith 追踪

### 什么是 LangSmith？

LangSmith 是 LangChain 官方的可观测性平台。它可以：
- 追踪 Agent 的每一步执行
- 记录输入和输出
- 显示延迟和成本
- 支持团队协作

### 配置 LangSmith

```bash
# 安装
pip install langsmith

# 配置环境变量
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-api-key"
export LANGSMITH_PROJECT="my-project"
```

### 自动追踪

```python
from langchain.agents import create_agent

# 配置 LangSmith 后，所有调用都会自动追踪
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# 这次调用会被追踪到 LangSmith
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)
```

### 查看追踪结果

```bash
# 访问 LangSmith 网站
# https://smith.langchain.com

# 你可以看到：
# 1. Agent 的每一步执行
# 2. 每步的输入和输出
# 3. 延迟和成本
# 4. 错误信息
```

---

## 15.2 本地调试

### 启用详细日志

```python
import langchain

# 启用调试模式
langchain.debug = True

# 现在所有 LangChain 调用都会打印详细信息
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)
```

### 调试输出示例

```
[chain/start] Entering Chain run with input:
{'input': '北京天气怎么样？'}

[llm/start] Entering LLM run with input:
{'prompts': ['你是一个助手...']}

[tool/start] Entering Tool run with input:
{'input': '北京'}

[tool/end] Leaving Tool run with output:
'北京: 晴天，25°C'

[llm/end] Leaving LLM run with output:
AIMessage(content='北京今天晴天...')

[chain/end] Leaving Chain run with output:
{'output': '北京今天晴天...'}
```

### 使用 `langchain.verbose`

```python
import langchain

# 更详细的日志
langchain.verbose = True

# 或者只对特定组件启用
langchain.debug = True
```

---

## 15.3 流式调试

### 使用 `agent.stream()`

```python
# 流式查看 Agent 的每一步
for event in agent.stream(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
):
    print("---")
    for key, value in event.items():
        print(f"{key}: {value}")
```

### 使用 `stream_events`

```python
# 获取更详细的事件
stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]},
    version="v3",
)

for event in stream:
    kind = event["event"]
    name = event["name"]
    
    if kind == "on_chat_model_stream":
        content = event["data"]["chunk"].content
        if content:
            print(f"[模型输出] {content}", end="", flush=True)
    
    elif kind == "on_tool_start":
        print(f"\n[工具调用] {name}: {event['data'].get('input', '')}")
    
    elif kind == "on_tool_end":
        print(f"[工具结果] {event['data'].get('output', '')[:100]}")

print()
```

---

## 15.4 日志策略

### 结构化日志

```python
import logging
import json

# 配置结构化日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class StructuredLogger:
    """结构化日志记录器"""
    
    @staticmethod
    def log_agent_start(input_data):
        logger.info(json.dumps({
            "event": "agent_start",
            "input": str(input_data)[:200],
        }))
    
    @staticmethod
    def log_agent_end(output_data):
        logger.info(json.dumps({
            "event": "agent_end",
            "output": str(output_data)[:200],
        }))
    
    @staticmethod
    def log_tool_call(tool_name, input_data, output_data):
        logger.info(json.dumps({
            "event": "tool_call",
            "tool": tool_name,
            "input": str(input_data)[:100],
            "output": str(output_data)[:100],
        }))
    
    @staticmethod
    def log_error(error):
        logger.error(json.dumps({
            "event": "error",
            "error": str(error),
        }))
```

### 使用回调记录日志

```python
from langchain_core.callbacks import BaseCallbackHandler
import logging

logger = logging.getLogger(__name__)

class LoggingCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        logger.info(f"LLM 调用开始: {prompts[0][:50]}...")
    
    def on_llm_end(self, response, **kwargs):
        logger.info(f"LLM 调用完成")
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        logger.info(f"工具开始: {serialized.get('name')}")
    
    def on_tool_end(self, output, **kwargs):
        logger.info(f"工具完成: {output[:50]}...")
    
    def on_chain_start(self, serialized, inputs, **kwargs):
        logger.info(f"链开始: {serialized.get('name')}")
    
    def on_chain_end(self, outputs, **kwargs):
        logger.info(f"链完成")
    
    def on_error(self, error, **kwargs):
        logger.error(f"错误: {error}")

# 使用
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# 回调通过 invoke 的 config 传入
result = agent.invoke(
    {"messages": [{"role": "user", "content": "你好"}]},
    config={"callbacks": [LoggingCallback()]},
)
```

---

## 15.5 性能监控

### 监控指标

```python
import time
from langchain_core.callbacks import BaseCallbackHandler

class PerformanceMonitor(BaseCallbackHandler):
    def __init__(self):
        self.metrics = {
            "total_calls": 0,
            "total_duration": 0,
            "tool_calls": 0,
            "errors": 0,
        }
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.time()
        self.metrics["total_calls"] += 1
    
    def on_llm_end(self, response, **kwargs):
        duration = time.time() - self.start_time
        self.metrics["total_duration"] += duration
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        self.metrics["tool_calls"] += 1
    
    def on_error(self, error, **kwargs):
        self.metrics["errors"] += 1
    
    def get_metrics(self):
        return self.metrics

# 使用
monitor = PerformanceMonitor()
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# 执行多次调用后查看指标
for _ in range(10):
    agent.invoke(
        {"messages": [{"role": "user", "content": "测试"}]},
        config={"callbacks": [monitor]},
    )

print(monitor.get_metrics())
# {'total_calls': 10, 'total_duration': 15.5, 'tool_calls': 5, 'errors': 0}
```

### 性能分析

```python
def analyze_performance(monitor):
    """分析性能指标"""
    metrics = monitor.get_metrics()
    
    avg_duration = metrics["total_duration"] / metrics["total_calls"]
    error_rate = metrics["errors"] / metrics["total_calls"]
    
    print(f"总调用次数: {metrics['total_calls']}")
    print(f"平均延迟: {avg_duration:.2f}秒")
    print(f"错误率: {error_rate:.2%}")
    print(f"工具调用次数: {metrics['tool_calls']}")
```

---

## 15.6 调试技巧

### 分步调试

```python
# 1. 先测试模型
model = init_chat_model("openai:gpt-5.5")
result = model.invoke("你好")
print(f"模型输出: {result.content}")

# 2. 再测试工具
tool = get_weather
result = tool.invoke("北京")
print(f"工具输出: {result}")

# 3. 最后测试完整的 Agent
agent = create_agent(model=model, tools=[tool])
result = agent.invoke({"messages": [{"role": "user", "content": "北京天气怎么样？"}]})
print(f"Agent 输出: {result['messages'][-1].content}")
```

### 使用断言调试

```python
# 在代码中添加断言
def debug_agent(agent, input_data, expected_output):
    """调试 Agent"""
    result = agent.invoke(input_data)
    actual_output = result["messages"][-1].content
    
    assert expected_output in actual_output, \
        f"期望 '{expected_output}' 在输出中，但实际输出是: {actual_output}"
    
    print("调试通过！")
```

### 使用 pdb 调试

```python
import pdb

def debug_with_pdb(agent, input_data):
    """使用 pdb 调试"""
    result = agent.invoke(input_data)
    pdb.set_trace()  # 在这里设置断点
    # 检查 result 变量
```

---

## 常见错误与排查

### 错误 1：日志太多

```python
# ❌ 问题：日志太多，影响性能
langchain.debug = True  # 所有调用都打印详细信息

# ✅ 只在需要时启用
if os.getenv("DEBUG"):
    langchain.debug = True
```

### 错误 2：没有记录错误

```python
# ❌ 问题：异常被忽略，没有记录
try:
    result = agent.invoke(input_data)
except Exception:
    pass

# ✅ 正确：记录所有异常
try:
    result = agent.invoke(input_data)
except Exception as e:
    logger.error(f"Agent 执行失败: {e}")
    raise
```

### 错误 3：没有性能监控

```python
# ❌ 问题：不知道系统性能如何
result = agent.invoke(input_data)  # 没有记录延迟

# ✅ 正确：记录性能指标
start_time = time.time()
result = agent.invoke(input_data)
duration = time.time() - start_time
logger.info(f"Agent 调用耗时: {duration:.2f}秒")
```

---

## 实战练习

### 练习 1：基本调试（简单）

使用 `langchain.debug = True` 调试一个简单的 Agent 调用。

### 练习 2：结构化日志（中等）

实现一个结构化日志系统，记录 Agent 的每一步执行。

### 练习 3：完整的监控系统（挑战）

构建一个完整的监控系统，包含：
1. 结构化日志
2. 性能指标
3. 错误追踪
4. 可视化仪表板

---

## 本章小结

**你学到了**：

- LangSmith 是 LangChain 官方的可观测性平台
- `langchain.debug = True` 启用详细日志
- `agent.stream()` 和 `stream_events` 用于流式调试
- 结构化日志便于分析和查询
- 性能监控帮助发现瓶颈

**下一步**：

→ [第四部分：精通篇](../part4-mastery/ch16-source-code.md)

深入理解 LangChain 的源码和高级主题。

---

*第四部分：[精通篇 →](../part4-mastery/ch16-source-code.md)*
