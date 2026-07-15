# 第四章：模型接口——连接 AI 的桥梁

[← 目录](../README.md) | [← 上一章](ch03-messages.md)

---

## 开篇引言

你已经理解了消息系统——知道怎么和模型"说话"。但模型本身有很多讲究：用哪个模型？怎么调用？参数怎么设？出错了怎么办？

这一章，我们深入模型接口，让你能够：
- 选择合适的模型（不同任务用不同模型）
- 掌握三种调用方式（同步、流式、批量）
- 配置模型参数（温度、超时、重试）
- 理解不同提供商的特性差异
- 估算和控制 API 成本

**前置知识**：第三章的消息系统。

---

## 4.1 两种初始化方式

### 方式 1：init_chat_model（推荐）

```python
from langchain.chat_models import init_chat_model

# 通过字符串自动识别提供商
model = init_chat_model("openai:gpt-5.5")
model = init_chat_model("anthropic:claude-sonnet-4-6")
model = init_chat_model("google_genai:gemini-2.5-flash")
```

**字符串格式**：`"提供商:模型名"`

| 提供商字符串 | 实际包 | 环境变量 |
|-------------|--------|---------|
| `openai` | langchain-openai | OPENAI_API_KEY |
| `anthropic` | langchain-anthropic | ANTHROPIC_API_KEY |
| `google_genai` | langchain-google-genai | GOOGLE_API_KEY |
| `ollama` | langchain-ollama | 无需（本地） |

**优点**：
- 切换模型只需改一个字符串
- 适合配置驱动的应用

**缺点**：
- 无法访问提供商特有的参数
- 没有 IDE 自动补全

### 方式 2：直接使用提供商类

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# OpenAI
model = ChatOpenAI(
    model="gpt-5.5",
    temperature=0.7,
    max_tokens=2000,
    timeout=30,
)

# Anthropic
model = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0.5,
    max_tokens=4096,
)
```

**优点**：
- 可以访问提供商特有的参数
- IDE 有完整的类型提示和自动补全
- 更灵活的配置

**缺点**：
- 切换提供商需要改代码和导入
- 和特定提供商耦合更紧

### 如何选择？

```
场景                              推荐方式
─────────────────────────────────────────────
快速原型 / 频繁切换模型           init_chat_model
生产环境 / 需要精细控制           提供商类
配置驱动 / 多模型路由             init_chat_model
需要提供商特有功能                提供商类
```

---

## 4.2 三种调用方式

### 同步调用（invoke）

```python
model = init_chat_model("openai:gpt-5.5")

# 最简单的调用
response = model.invoke("你好")
print(response.content)
```

**适用场景**：单次交互、脚本、测试。

### 流式输出（stream）

```python
# 流式输出：逐字显示
print("助手: ", end="")
for chunk in model.stream("讲一个短故事"):
    print(chunk.content, end="", flush=True)
print()  # 换行
```

**适用场景**：用户体验、长文本生成、实时交互。

**流式输出的原理**：

```
模型生成: "你" → "好" → "！" → "有" → "什" → "么" → ...
         ↓      ↓      ↓      ↓      ↓      ↓
你的代码: print  print  print  print  print  print
用户看到: 你     你好    你好！  你好！有  你好！有什  ...
```

### 批量调用（batch）

```python
# 批量调用：一次处理多个请求
questions = [
    "什么是Python？",
    "什么是Java？",
    "什么是Go？",
]

responses = model.batch(questions)
for i, resp in enumerate(responses):
    print(f"问题{i+1}: {resp.content}\n")
```

**适用场景**：离线处理、数据分析、批量生成。

**性能对比**：

| 方式 | 延迟 | 吞吐量 | 适用场景 |
|------|------|--------|---------|
| invoke | 1次请求的延迟 | 低 | 交互式应用 |
| stream | 首字节快 | 中 | 用户体验 |
| batch | 总延迟 | 高 | 批量处理 |

### 异步调用

```python
import asyncio

async def main():
    model = init_chat_model("openai:gpt-5.5")
    
    # 异步调用
    response = await model.ainvoke("你好")
    print(response.content)
    
    # 异步批量
    responses = await model.abatch(["问题1", "问题2", "问题3"])
    
    # 异步流式
    async for chunk in model.astream("讲个故事"):
        print(chunk.content, end="", flush=True)

asyncio.run(main())
```

**适用场景**：Web 服务、高并发场景。

---

## 4.3 模型参数详解

### temperature（温度）

```python
# 低温度：更确定、更一致
model_deterministic = init_chat_model("openai:gpt-5.5", temperature=0)

# 中温度：平衡创造性和一致性
model_balanced = init_chat_model("openai:gpt-5.5", temperature=0.7)

# 高温度：更随机、更有创造性
model_creative = init_chat_model("openai:gpt-5.5", temperature=1.0)
```

**参数说明**：

| 值范围 | 行为 | 适用场景 |
|--------|------|---------|
| 0.0-0.3 | 非常确定，几乎每次输出相同 | 代码生成、数据提取、分类 |
| 0.4-0.7 | 平衡 | 一般对话、问答 |
| 0.8-1.0 | 随机，更有创造性 | 创意写作、头脑风暴 |

**实际影响**：

```python
# temperature=0: 每次问同一个问题，答案几乎一样
# temperature=1: 每次问同一个问题，答案可能完全不同
```

### max_tokens（最大输出长度）

```python
model = init_chat_model("openai:gpt-5.5", max_tokens=2000)
```

**注意**：`max_tokens` 是**输出**的最大 token 数，不是输入。

### timeout（超时）

```python
model = init_chat_model("openai:gpt-5.5", timeout=30)  # 30秒超时
```

### request_timeout（请求超时）

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-5.5",
    request_timeout=30,  # 单次请求超时
)
```

---

## 4.4 模型选择指南

### 按任务选模型

| 任务类型 | 推荐模型 | 原因 |
|---------|---------|------|
| 简单问答 | GPT-5-mini, Gemini Flash | 便宜、快速 |
| 复杂推理 | GPT-5.5, Claude Sonnet | 能力强 |
| 代码生成 | GPT-5.5, Claude Sonnet | 代码能力突出 |
| 长文本分析 | Gemini 2.5 Pro | 超长上下文 |
| 多模态 | GPT-5.5, Gemini 2.5 Pro | 图片理解能力强 |
| 本地部署 | Llama 3.1, Qwen 2.5 | 免费、隐私 |

### 成本对比（参考值）

| 模型 | 输入价格 | 输出价格 | 适用场景 |
|------|---------|---------|---------|
| GPT-5-mini | $0.15/M tokens | $0.60/M tokens | 简单任务 |
| GPT-5.5 | $5.00/M tokens | $30.00/M tokens | 通用 |
| Claude Sonnet | $3.00/M tokens | $15.00/M tokens | 复杂推理 |
| Gemini Flash | $0.075/M tokens | $0.30/M tokens | 大量处理 |

**成本优化建议**：
1. 简单任务用小模型（nano/flash）
2. 复杂任务用大模型
3. 使用 batch 处理降低成本（部分提供商 batch 有折扣）
4. 设置 max_tokens 避免过长输出

---

## 4.5 重试和错误处理

### 自动重试

```python
model = init_chat_model("openai:gpt-5.5")

# 添加重试
model_with_retry = model.with_retry(
    stop_after_attempt=3,           # 最多重试 3 次
    wait_exponential_jitter=True,   # 指数退避 + 随机抖动
    min_wait=1,                     # 最小等待 1 秒
    max_wait=60,                    # 最大等待 60 秒
)
```

### 降级策略

```python
# 主模型失败时使用备用模型
primary_model = init_chat_model("openai:gpt-5.5")
fallback_model = init_chat_model("anthropic:claude-sonnet-4-6")

model_with_fallback = primary_model.with_fallbacks([fallback_model])
```

### 超时处理

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5", timeout=30)

try:
    response = model.invoke("你好")
except TimeoutError:
    print("模型响应超时，请稍后重试")
except Exception as e:
    print(f"调用失败: {e}")
```

---

## 4.6 提供商特性对比

### 功能支持矩阵

| 功能 | OpenAI | Anthropic | Google | Ollama |
|------|--------|-----------|--------|--------|
| 工具调用 | ✅ | ✅ | ✅ | ✅ |
| 流式输出 | ✅ | ✅ | ✅ | ✅ |
| 结构化输出 | ✅ | ✅ | ✅ | ⚠️ 有限 |
| 多模态 | ✅ | ✅ | ✅ | ⚠️ 有限 |
| 长上下文 | 128K | 200K | 1M+ | 取决于模型 |
| JSON 模式 | ✅ | ✅ | ✅ | ⚠️ 有限 |

### 环境变量对应

```python
# 每个提供商使用不同的环境变量名
# OpenAI
OPENAI_API_KEY=sk-xxx

# Anthropic
ANTHROPIC_API_KEY=sk-ant-xxx

# Google
GOOGLE_API_KEY=xxx

# Ollama（无需 API Key，本地运行）
OLLAMA_BASE_URL=http://localhost:11434
```

---

## 常见错误与排查

### 错误 1：模型名拼写错误

```python
# ❌ 模型名错误
model = init_chat_model("openai:gpt5")  # 错误

# ✅ 正确的模型名
model = init_chat_model("openai:gpt-5.5")
```

### 错误 2：API Key 未配置

```python
# ❌ 运行时报错：APIKeyError
model = init_chat_model("openai:gpt-5.5")
response = model.invoke("你好")

# ✅ 确保环境变量已设置
import os
assert os.getenv("OPENAI_API_KEY"), "请设置 OPENAI_API_KEY"
```

### 错误 3：温度设置不当

```python
# ❌ 代码生成用高温度
model = init_chat_model("openai:gpt-5.5", temperature=1.0)
code = model.invoke("写一个排序函数")  # 输出可能不稳定

# ✅ 代码生成用低温度
model = init_chat_model("openai:gpt-5.5", temperature=0)
code = model.invoke("写一个排序函数")  # 输出更稳定
```

### 错误 4：忘记安装提供商包

```python
# ❌ ModuleNotFoundError: No module named 'langchain_anthropic'
model = init_chat_model("anthropic:claude-sonnet-4-6")

# ✅ 先安装
# uv add langchain-anthropic
```

---

## 实战练习

### 练习 1：模型对比（简单）

用同一个问题分别调用 GPT-5-mini 和 GPT-5.5，对比输出质量和速度。

### 练习 2：参数实验（中等）

用不同的 temperature 值（0, 0.5, 1.0）调用模型 5 次，观察输出的一致性变化。

### 练习 3：成本估算（挑战）

估算以下场景的 API 成本：
- 1000 个用户，每人 10 轮对话
- 每轮平均 500 输入 token + 200 输出 token
- 使用 GPT-5.5

---

## 本章小结

**你学到了**：

- `init_chat_model` 适合快速切换，提供商类适合精细控制
- 三种调用方式：invoke（同步）、stream（流式）、batch（批量）
- temperature 控制创造性，0 适合代码，1 适合创意
- 不同任务应该选择不同模型（简单任务用小模型省钱）
- with_retry 和 with_fallbacks 提高可靠性

**下一步**：

→ [下一章：工具系统](ch05-tools.md)

让 Agent 能"做事"——定义和使用工具。

---

*下一章：[工具系统 →](ch05-tools.md)*
