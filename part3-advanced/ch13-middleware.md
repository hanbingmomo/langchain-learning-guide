# 第十三章：中间件——扩展 Agent 能力

[← 目录](../README.md) | [← 上一章](ch12-streaming.md)

---

## 开篇引言

中间件是包裹在 Agent 外层的"洋葱"，可以在 Agent 执行前后添加逻辑。它让你能够在不修改核心代码的情况下，添加重试、降级、日志、监控等功能。

想象一个场景：你的 Agent 在生产环境中运行，但偶尔会因为 API 限流而失败。你需要添加重试机制，但又不想修改 Agent 的核心逻辑。中间件就是解决这个问题的。

学完本章，你将能够：
- 理解中间件的工作原理（洋葱模型）
- 使用重试中间件处理临时故障
- 使用降级中间件提供备用方案
- 使用回调中间件记录日志和监控
- 组合多个中间件

**前置知识**：第十二章的流式输出。

---

## 13.1 什么是中间件？

### 洋葱模型

```
用户请求
    │
    ▼
┌─────────────────┐
│  中间件1（日志）  │ ← 记录请求
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  中间件2（重试）  │ ← 处理临时故障
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Agent 核心逻辑  │ ← 实际执行
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  中间件2（处理结果）│ ← 处理响应
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  中间件1（记录响应）│ ← 记录响应
└────────┬────────┘
         │
         ▼
返回给用户
```

### 中间件的作用

| 作用 | 说明 |
|------|------|
| **重试** | 处理临时故障（网络抖动、API 限流） |
| **降级** | 主模型失败时使用备用模型 |
| **日志** | 记录请求和响应 |
| **监控** | 收集性能指标 |
| **缓存** | 缓存重复请求的结果 |
| **限流** | 控制请求频率 |

---

## 13.2 重试中间件

### 基本用法

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 添加重试机制
model_with_retry = model.with_retry(
    stop_after_attempt=3,  # 最多重试3次
    wait_exponential_jitter=True,  # 指数退避+随机抖动
)
```

### 重试策略

```python
# 策略1：固定间隔重试
model_with_retry = model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=False,
    retry_on_exceptions=(ConnectionError, TimeoutError),  # 只在特定异常时重试
)

# 策略2：指数退避
model_with_retry = model.with_retry(
    stop_after_attempt=5,
    wait_exponential_jitter=True,
    wait_exponential_min=1,    # 最小等待1秒
    wait_exponential_max=60,   # 最大等待60秒
)

# 策略3：自定义重试条件
def should_retry(exception):
    """自定义重试条件"""
    if isinstance(exception, ConnectionError):
        return True
    if isinstance(exception, TimeoutError):
        return True
    return False

model_with_retry = model.with_retry(
    stop_after_attempt=3,
    retry_on=should_retry,
)
```

### 在 Agent 中使用

```python
from langchain.agents import create_agent

# 创建带有重试机制的 Agent
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# Agent 内部的模型调用会自动重试
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)
```

---

## 13.3 降级中间件

### 基本用法

```python
from langchain.chat_models import init_chat_model

primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("openai:gpt-4o-mini")

# 主模型失败时使用备用模型
model_with_fallback = primary_model.with_fallbacks(
    [fallback_model]
)
```

### 多级降级

```python
# 多个备用模型
primary_model = init_chat_model("openai:gpt-5.5")
fallback1 = init_chat_model("openai:gpt-4o-mini")
fallback2 = init_chat_model("ollama:llama3")

model_with_fallback = primary_model.with_fallbacks(
    [fallback1, fallback2]  # 依次尝试
)
```

### 降级策略

```python
# 场景：主模型是 GPT-5.5，降级到 GPT-4o-mini，再降级到本地模型
primary_model = init_chat_model("openai:gpt-5.5")
fallback1 = init_chat_model("openai:gpt-4o-mini")
fallback2 = init_chat_model("ollama:llama3")

# 组合重试和降级
model_with_retry_and_fallback = primary_model.with_retry(
    stop_after_attempt=2,
).with_fallbacks([fallback1, fallback2])
```

---

## 13.4 回调中间件

### 基本用法

```python
from langchain_core.callbacks import BaseCallbackHandler

class MyCallbackHandler(BaseCallbackHandler):
    """自定义回调处理器"""
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        """模型开始调用"""
        print(f"开始调用模型，输入: {prompts[0][:50]}...")

    def on_llm_end(self, response, **kwargs):
        """模型调用完成"""
        print(f"模型调用完成")

    def on_tool_start(self, serialized, input_str, **kwargs):
        """工具开始执行"""
        print(f"开始执行工具: {serialized.get('name')}")

    def on_tool_end(self, output, **kwargs):
        """工具执行完成"""
        print(f"工具执行完成: {output[:50]}...")

    def on_chain_start(self, serialized, inputs, **kwargs):
        """链开始执行"""
        print(f"链开始执行: {serialized.get('name')}")

    def on_chain_end(self, outputs, **kwargs):
        """链执行完成"""
        print(f"链执行完成")

# 使用回调
model = init_chat_model(
    "openai:gpt-5.5",
    callbacks=[MyCallbackHandler()],
)
```

### 回调事件

| 事件 | 说明 |
|------|------|
| `on_llm_start` | 模型开始调用 |
| `on_llm_end` | 模型调用完成 |
| `on_llm_error` | 模型调用失败 |
| `on_tool_start` | 工具开始执行 |
| `on_tool_end` | 工具执行完成 |
| `on_tool_error` | 工具执行失败 |
| `on_chain_start` | 链开始执行 |
| `on_chain_end` | 链执行完成 |
| `on_chain_error` | 链执行失败 |

---

## 13.5 实战：构建一个生产级的 Agent

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
import logging
import time

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 1. 回调处理器：记录性能指标
class PerformanceCallback(BaseCallbackHandler):
    def __init__(self):
        self.start_time = None
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.time()
        logger.info(f"LLM 调用开始")
    
    def on_llm_end(self, response, **kwargs):
        duration = time.time() - self.start_time
        logger.info(f"LLM 调用完成，耗时: {duration:.2f}秒")

# 2. 创建模型（带重试和降级）
primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("openai:gpt-4o-mini")

model_with_resilience = primary_model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True,
).with_fallbacks([fallback_model])

# 3. 创建 Agent
agent = create_agent(
    model=model_with_resilience,
    tools=[get_weather],
    system_prompt="你是一个有帮助的助手。",
)

# 4. 使用
result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)
```

---

## 13.6 组合多个中间件

### 链式组合

```python
# 按顺序添加中间件
model = init_chat_model("openai:gpt-5.5")

# 1. 添加重试
model = model.with_retry(stop_after_attempt=3)

# 2. 添加降级
model = model.with_fallbacks([fallback_model])

# 3. 添加回调
model = model.with_callbacks([PerformanceCallback()])

# 使用
agent = create_agent(model=model, tools=[get_weather])
```

### 中间件的执行顺序

```
请求 → 重试中间件 → 降级中间件 → 模型
                                   │
响应 ← 重试中间件 ← 降级中间件 ← 模型
```

---

## 13.7 用 `middleware=` 编写自定义中间件

前面几节用的是**模型层面**的 `with_retry` / `with_fallbacks` / `with_callbacks`。`create_agent` 还提供一个更强大的入口：**`middleware=` 参数**，它接收 `AgentMiddleware` 实例，可以在 Agent 调用模型与工具的"前后"统一插入自定义逻辑（审计、限流、注入上下文等），而无需改动业务代码。

### 自定义一个中间件

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import init_chat_model

class AuditMiddleware(AgentMiddleware):
    """在每次模型调用前后打印审计日志。"""

    def wrap_model_call(self, request, handler):
        print("[审计] 即将调用模型...")
        response = handler(request)  # 执行被包裹的模型调用
        print("[审计] 模型调用完成")
        return response

model = init_chat_model("openai:gpt-5.5")

agent = create_agent(
    model=model,
    tools=[get_weather],
    middleware=[AuditMiddleware()],  # ← 通过 middleware= 注入
)

agent.invoke({"messages": [{"role": "user", "content": "北京天气怎么样？"}]})
```

### 中间件能做什么

- `wrap_model_call` / `awrap_model_call`：包裹模型调用（同步 / 异步）
- `wrap_tool_call` / `awrap_tool_call`：包裹工具调用（同步 / 异步）
- `before_agent` / `before_model` / `after_model`：在 Agent / 模型调用前后插入逻辑
- 多个中间件按列表顺序组成"洋葱模型"，依次包裹同一处调用

> 提示：简单的重试 / 降级用模型层面的 `with_retry` / `with_fallbacks` 就够；需要在 **Agent 层面**统一插入横切逻辑（如审计、限流）时，才用 `middleware=`。

---

## 常见错误与排查

### 错误 1：重试次数过多

```python
# ❌ 问题：重试次数太多，浪费资源
model_with_retry = model.with_retry(
    stop_after_attempt=10,  # 太多了
)

# ✅ 合理的重试次数
model_with_retry = model.with_retry(
    stop_after_attempt=3,  # 一般3次足够
)
```

### 错误 2：降级模型不合适

```python
# ❌ 问题：降级模型能力太弱，输出质量差
primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("ollama:llama3")  # 能力差距太大

# ✅ 选择能力相近的降级模型
primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("openai:gpt-4o-mini")  # 能力相近
```

### 错误 3：回调处理器阻塞执行

```python
# ❌ 问题：回调处理器执行耗时操作
class SlowCallback(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        time.sleep(5)  # 阻塞5秒

# ✅ 异步执行耗时操作
import asyncio

class AsyncCallback(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        asyncio.create_task(self.log_async(response))
    
    async def log_async(self, response):
        await some_async_operation(response)
```

---

## 实战练习

### 练习 1：重试机制（简单）

为模型添加重试机制，处理临时故障。

### 练习 2：降级策略（中等）

实现一个三级降级策略：GPT-5.5 → GPT-4o-mini → 本地模型。

### 练习 3：完整的中间件栈（挑战）

构建一个完整的中间件栈，包含：
1. 重试机制
2. 降级策略
3. 性能监控
4. 日志记录

---

## 本章小结

**你学到了**：

- 中间件是包裹在 Agent 外层的"洋葱"
- 重试中间件处理临时故障
- 降级中间件提供备用方案
- 回调中间件记录日志和监控
- 多个中间件可以链式组合

**下一步**：

→ [下一章：错误处理](ch14-error-handling.md)

学习如何处理各种错误情况。

---

*下一章：[错误处理 →](ch14-error-handling.md)*
