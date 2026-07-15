# 第十四章：错误处理与生产实践

[← 目录](../README.md) | [← 上一章](ch13-middleware.md)

---

## 开篇引言

在生产环境中，错误是不可避免的。API 超时、网络断开、模型输出格式错误、工具执行失败——这些都是你必须处理的情况。

好的错误处理能让系统在遇到问题时优雅降级，而不是直接崩溃。用户看到"系统暂时不可用，请稍后再试"比看到一堆错误信息要好得多。

学完本章，你将能够：
- 识别和处理常见的 LangChain 错误
- 实现超时控制和优雅降级
- 构建生产级的错误处理策略
- 设计用户友好的错误信息

**前置知识**：第十三章的中间件。

---

## 14.1 常见错误类型

### API 错误

```python
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import LangChainException

model = init_chat_model("openai:gpt-5.5")

try:
    result = model.invoke("你好")
except LangChainException as e:
    print(f"LangChain 错误: {e}")
except Exception as e:
    print(f"其他错误: {e}")
```

### 常见错误类型

| 错误类型 | 原因 | 解决方案 |
|----------|------|----------|
| `RateLimitError` | API 限流 | 重试、降级 |
| `TimeoutError` | 请求超时 | 重试、增加超时时间 |
| `AuthenticationError` | API Key 错误 | 检查配置 |
| `InvalidRequestError` | 请求格式错误 | 检查参数 |
| `InternalServerError` | 服务端错误 | 重试、降级 |

> 注：`RateLimitError` / `AuthenticationError` / `InvalidRequestError` / `InternalServerError` 来自 **OpenAI SDK**（`from openai import ...`），并非 `langchain_core.exceptions`。LangChain 自身的通用异常基类是 `LangChainException`（来自 `langchain_core.exceptions`）。捕获时建议优先捕获具体 provider 异常或 `LangChainException`。

---

## 14.2 超时处理

### 模型级别超时

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 设置超时
model_with_timeout = model.with_timeout(30)  # 30秒超时

try:
    result = model_with_timeout.invoke("你好")
except TimeoutError:
    print("模型调用超时")
```

### Agent 级别超时

```python
import signal

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("操作超时")

# 设置超时
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(30)  # 30秒超时

try:
    result = agent.invoke({"messages": [...]})
finally:
    signal.alarm(0)  # 取消超时
```

### 异步超时

```python
import asyncio

async def invoke_with_timeout(agent, input_data, timeout=30):
    """带超时的异步调用"""
    try:
        result = await asyncio.wait_for(
            agent.ainvoke(input_data),
            timeout=timeout
        )
        return result
    except asyncio.TimeoutError:
        print("调用超时")
        return None
```

---

## 14.3 优雅降级

### 模型降级

```python
from langchain.chat_models import init_chat_model

# 主模型
primary_model = init_chat_model("openai:gpt-5.5")

# 备用模型
fallback_model = init_chat_model("openai:gpt-4o-mini")

# 降级策略
model_with_fallback = primary_model.with_fallbacks([fallback_model])

# 使用
try:
    result = model_with_fallback.invoke("你好")
except Exception:
    print("主模型失败，使用备用模型")
```

### 工具降级

```python
from langchain.tools import tool

@tool
def get_weather_with_fallback(city: str) -> str:
    """获取天气（带降级）"""
    try:
        # 尝试调用天气 API
        result = call_weather_api(city)
        return result
    except Exception:
        # 降级：返回默认值
        return f"无法获取{city}的天气信息，请稍后再试"

# 在 Agent 中使用
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather_with_fallback],
)
```

---

## 14.4 生产环境最佳实践

### 环境变量管理

```python
import os
from dotenv import load_dotenv

load_dotenv()

# 使用环境变量管理配置
model = init_chat_model(
    os.getenv("MODEL_NAME", "openai:gpt-5.5"),
    temperature=float(os.getenv("MODEL_TEMPERATURE", "0.7")),
)
```

### 日志记录

```python
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 在 Agent 中记录日志
class LoggingCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        logger.info(f"LLM 调用开始")
    
    def on_llm_end(self, response, **kwargs):
        logger.info(f"LLM 调用完成")
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        logger.info(f"工具开始执行: {serialized.get('name')}")
    
    def on_tool_end(self, output, **kwargs):
        logger.info(f"工具执行完成")
    
    def on_error(self, error, **kwargs):
        logger.error(f"错误: {error}")
```

### 完整的生产级配置

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
import os
import logging

# 1. 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. 环境变量
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# 3. 回调处理器
class ProductionCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        logger.info("LLM 调用开始")
    
    def on_llm_end(self, response, **kwargs):
        logger.info("LLM 调用完成")
    
    def on_error(self, error, **kwargs):
        logger.error(f"错误: {error}")

# 4. 模型配置（带重试和降级）
primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("openai:gpt-4o-mini")

model = primary_model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True,
).with_fallbacks([fallback_model])

# 5. 创建 Agent
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="你是一个有帮助的助手。",
)

# 6. 使用
try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "你好"}]},
        config={"callbacks": [ProductionCallback()]},
    )
except Exception as e:
    logger.error(f"Agent 执行失败: {e}")
    print("系统暂时不可用，请稍后再试。")
```

---

## 14.5 用户友好的错误信息

### 错误信息设计原则

```python
# ❌ 不好的错误信息
try:
    result = agent.invoke(input_data)
except Exception as e:
    print(f"Error: {str(e)}")  # 用户看不懂

# ✅ 好的错误信息
try:
    result = agent.invoke(input_data)
except Exception as e:
    logger.error(f"Agent 执行失败: {e}")
    print("系统暂时不可用，请稍后再试。如果问题持续，请联系客服。")
```

### 分类错误信息

```python
from openai import RateLimitError, AuthenticationError

def handle_agent_error(error):
    """处理 Agent 错误"""
    if isinstance(error, TimeoutError):
        return "请求超时，请稍后再试。"
    elif isinstance(error, RateLimitError):
        return "系统繁忙，请稍后再试。"
    elif isinstance(error, AuthenticationError):
        return "系统配置错误，请联系管理员。"
    else:
        return "系统暂时不可用，请稍后再试。"

# 使用
try:
    result = agent.invoke(input_data)
except Exception as e:
    message = handle_agent_error(e)
    print(message)
```

---

## 14.6 测试错误处理

### 单元测试

```python
import pytest
from unittest.mock import patch, MagicMock

def test_agent_timeout():
    """测试 Agent 超时处理"""
    with patch("langchain.chat_models.init_chat_model") as mock_model:
        mock_model.side_effect = TimeoutError("超时")
        
        with pytest.raises(TimeoutError):
            agent.invoke({"messages": [...]})

def test_agent_fallback():
    """测试 Agent 降级"""
    with patch("langchain.chat_models.init_chat_model") as mock_model:
        mock_model.return_value = MagicMock()
        
        result = agent.invoke({"messages": [...]})
        assert result is not None
```

### 集成测试

```python
from openai import RateLimitError

def test_agent_real_error_handling():
    """测试真实的错误处理"""
    # 使用真实的 API，但模拟错误条件
    try:
        # 这应该触发重试和降级
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "测试错误处理"}]}
        )
        assert result is not None
    except Exception as e:
        # 如果仍然失败，检查是否是预期的错误
        assert isinstance(e, (TimeoutError, RateLimitError))
```

---

## 常见错误与排查

### 错误 1：异常被吞没

```python
# ❌ 问题：异常被静默忽略
try:
    result = agent.invoke(input_data)
except Exception:
    pass  # 异常被吞没

# ✅ 正确：记录并处理异常
try:
    result = agent.invoke(input_data)
except Exception as e:
    logger.error(f"错误: {e}")
    # 根据错误类型决定如何处理
```

### 错误 2：错误信息不明确

```python
# ❌ 问题：错误信息对用户不友好
except Exception as e:
    print(f"Error: {e}")  # 用户看不懂

# ✅ 正确：提供用户友好的信息
except Exception as e:
    logger.error(f"详细错误: {e}")
    print("系统暂时不可用，请稍后再试。")
```

### 错误 3：没有降级策略

```python
# ❌ 问题：主模型失败就直接报错
model = init_chat_model("openai:gpt-5.5")
result = model.invoke("你好")  # 失败就失败了

# ✅ 正确：添加降级策略
model = init_chat_model("openai:gpt-5.5").with_fallbacks([
    init_chat_model("openai:gpt-4o-mini")
])
result = model.invoke("你好")  # 失败时使用备用模型
```

---

## 实战练习

### 练习 1：基础错误处理（简单）

为 Agent 添加基本的错误处理，捕获并记录所有异常。

### 练习 2：超时和降级（中等）

实现一个带有超时控制和降级策略的 Agent。

### 练习 3：完整的生产级错误处理（挑战）

构建一个完整的错误处理系统，包含：
1. 多种错误类型的处理
2. 用户友好的错误信息
3. 错误日志和监控
4. 自动恢复机制

---

## 本章小结

**你学到了**：

- 常见的 LangChain 错误类型和解决方案
- 超时控制：模型级别和 Agent 级别
- 优雅降级：模型降级和工具降级
- 生产环境最佳实践：环境变量、日志、回调
- 用户友好的错误信息设计

**下一步**：

→ [下一章：调试与可观测性](ch15-debugging.md)

学习如何调试和监控 Agent。

---

*下一章：[调试与可观测性 →](ch15-debugging.md)*
