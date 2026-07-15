# 第三章：消息系统——与 LLM 对话的基础

[← 目录](../README.md) | [← 上一章](ch02-environment.md)

---

## 开篇引言

你已经搭建好了环境，也运行了第一个程序。但如果只是发一个字符串、收一个字符串，那和直接调 API 没什么区别。

LangChain 的真正威力在于**消息系统**——它让你能够：
- 精确控制每条消息的角色（系统？用户？助手？工具？）
- 管理多轮对话的历史
- 处理图片、音频等多模态输入
- 在 Agent 循环中追踪工具调用和结果

理解消息系统，是理解 Agent 工作原理的基础。

学完本章，你将能够：
- 区分四种基本消息类型的用途
- 构建和管理多轮对话的消息列表
- 处理多模态消息（图片、音频）
- 理解消息在 Agent 循环中的流转过程
- 掌握消息的内部数据结构

**前置知识**：第二章的环境搭建。

---

## 3.1 为什么需要消息系统？

### 从字符串到消息

在最简单的场景中，你可能这样和模型交互：

```python
response = model.invoke("你好")
```

但这很快就不够用了。考虑一个多轮对话：

```python
# 用户说："我叫张三"
# 助手说："你好张三！"
# 用户说："我叫什么名字？"
# 助手需要知道上下文才能回答
```

你需要一种方式来**标记每条消息是谁说的**。这就是消息系统的核心作用。

### 消息的角色

LLM 的 API 不是简单的"输入字符串→输出字符串"。每次调用都需要告诉模型：
- 这条消息是谁说的（用户？助手？系统？）
- 这条消息的内容是什么
- 有没有附加工具调用结果

消息系统就是 LangChain 对这些交互的标准化封装。

---

## 3.2 四种基本消息类型

```python
from langchain_core.messages import (
    HumanMessage,      # 用户说的话
    AIMessage,         # 模型说的话
    SystemMessage,     # 系统设定（定义模型的角色和行为）
    ToolMessage,      # 工具调用的结果
)
```

### 类比理解

用客服中心来类比：

```
SystemMessage = 公司给客服的培训手册
                "你是XX公司的客服，回答要专业友好，遇到投诉要耐心倾听"

HumanMessage = 客户说的话
               "我想查一下我的订单"

AIMessage = 客服的回答
            "好的，请告诉我您的订单号"

ToolMessage = 客服查询系统后得到的信息
              "订单 ORD001：已发货，预计明天送达"
```

### 各类型的详细说明

#### SystemMessage

**作用**：定义模型的角色、行为和约束。

```python
system_msg = SystemMessage(content="你是一个专业的Python教师，用简单易懂的方式解释概念，避免使用术语。")
```

**最佳实践**：
- 放在消息列表的最前面
- 明确告诉模型它是谁、能做什么、不能做什么
- 可以包含输出格式要求

```python
# 好的 SystemMessage
SystemMessage(content="""你是一个数据分析助手。

你的能力：
1. 查询数据库中的销售数据
2. 生成统计图表
3. 撰写分析报告

规则：
- 回答要基于数据，不要编造数字
- 如果数据不足以得出结论，明确说明
- 使用中文回答

输出格式：
- 先给出结论
- 再列出支持数据
- 最后给出建议""")

# 不好的 SystemMessage
SystemMessage(content="你是助手")  # 太模糊，没有指导意义
```

#### HumanMessage

**作用**：表示用户的输入。

```python
# 简单文本
msg = HumanMessage(content="什么是装饰器？")

# 带名字（可选）
msg = HumanMessage(content="什么是装饰器？", name="张三")
```

#### AIMessage

**作用**：表示模型的回复。通常由框架自动生成，你很少需要手动创建。

```python
# 模型返回的 AIMessage
response = model.invoke([HumanMessage(content="你好")])
print(type(response))  # <class 'langchain_core.messages.ai.AIMessage'>
print(response.content)  # "你好！有什么可以帮你的？"
```

**AIMessage 的特殊字段**：

```python
# 当模型决定调用工具时
response = model.invoke([HumanMessage(content="北京天气怎么样？")])

# response.tool_calls 包含工具调用信息
print(response.tool_calls)
# [{'name': 'get_weather', 'args': {'city': '北京'}, 'id': 'call_xxx'}]
```

#### ToolMessage

**作用**：包含工具执行的结果。在 Agent 循环中自动生成。

```python
# ToolMessage 的结构
tool_msg = ToolMessage(
    content="北京：晴天，25°C，湿度40%",  # 工具返回的结果
    tool_call_id="call_xxx",              # 对应的 tool_call ID
    name="get_weather",                   # 工具名称（可选）
)
```

---

## 3.3 创建和使用消息

### 基本用法

```python
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 方式1：直接传入消息列表
messages = [
    SystemMessage(content="你是一个专业的Python教师，用简单易懂的方式解释概念"),
    HumanMessage(content="什么是装饰器？"),
]

response = model.invoke(messages)
print(response.content)
```

### 使用字典格式（更简洁）

```python
# LangChain 也支持字典格式
messages = [
    {"role": "system", "content": "你是一个Python教师"},
    {"role": "user", "content": "什么是列表？"},
]

response = model.invoke(messages)
print(response.content)
```

**两种格式的区别**：

| 格式 | 优点 | 缺点 |
|------|------|------|
| 消息类（`HumanMessage`） | 类型安全，IDE 支持好 | 写起来稍长 |
| 字典格式 | 写起来简洁 | 没有类型检查 |

**建议**：在代码中使用消息类，在配置和序列化时使用字典格式。

---

## 3.4 多轮对话

### 手动管理消息历史

```python
from langchain_core.messages import HumanMessage, SystemMessage

model = init_chat_model("openai:gpt-5.5")

# 初始化消息列表
messages = [
    SystemMessage(content="你是一个Python教师"),
]

# 第一轮
messages.append(HumanMessage(content="什么是列表？"))
response1 = model.invoke(messages)
print("助手:", response1.content)

# 把助手的回答加到消息列表
messages.append(response1)

# 第二轮
messages.append(HumanMessage(content="能给我一个例子吗？"))
response2 = model.invoke(messages)
print("助手:", response2.content)

# 继续追加...
messages.append(response2)
messages.append(HumanMessage(content="列表和元组有什么区别？"))
response3 = model.invoke(messages)
print("助手:", response3.content)
```

**关键点**：每次调用都要传入完整的消息历史。这就是为什么多轮对话需要"记忆系统"来管理消息——我们会在第十章详细讲解。

### 消息列表的增长

```
第 1 轮：[System, Human] → 2 条消息
第 2 轮：[System, Human, AI, Human] → 4 条消息
第 3 轮：[System, Human, AI, Human, AI, Human] → 6 条消息
...
第 10 轮：20+ 条消息
```

**问题**：消息越来越多，会消耗大量 token，成本上升，模型可能忽略早期内容。

**解决方案**（第十章会详细讲）：
- 滑动窗口：只保留最近 N 轮
- 摘要压缩：把早期对话总结成摘要
- 向量存储：把历史消息存到向量数据库

---

## 3.5 多模态消息

### 发送图片

现代模型支持图片输入。LangChain 用**内容块列表**表示：

```python
from langchain_core.messages import HumanMessage

# 发送本地图片
message = HumanMessage(content=[
    {"type": "text", "text": "这张图片里有什么？"},
    {"type": "image_url", "image_url": {
        "url": "https://example.com/photo.jpg"  # URL 方式
    }},
])

response = model.invoke([message])
print(response.content)
```

### 发送 Base64 图片

```python
import base64

# 读取本地图片并编码
with open("photo.jpg", "rb") as f:
    image_data = base64.b64encode(f.read()).decode("utf-8")

message = HumanMessage(content=[
    {"type": "text", "text": "描述这张图片"},
    {"type": "image_url", "image_url": {
        "url": f"data:image/jpeg;base64,{image_data}"
    }},
])

response = model.invoke([message])
```

### 混合内容

```python
# 同时包含文字和多张图片
message = HumanMessage(content=[
    {"type": "text", "text": "比较这两张图片的区别"},
    {"type": "image_url", "image_url": {"url": "https://example.com/img1.jpg"}},
    {"type": "image_url", "image_url": {"url": "https://example.com/img2.jpg"}},
])
```

---

## 3.6 消息在 Agent 循环中的流转

理解消息在 Agent 中的流转过程，对调试和优化非常重要。

### 完整的 Agent 消息流

```
用户: "北京天气怎么样？"
        │
        ▼
┌─────────────────────────────────────────┐
│  消息列表：                              │
│  [                                        │
│    SystemMessage("你是天气助手..."),       │
│    HumanMessage("北京天气怎么样？"),       │
│  ]                                        │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  模型推理 → 决定调用工具                   │
│  返回: AIMessage(                         │
│    content="",                            │
│    tool_calls=[{name: "get_weather", ...}]│
│  )                                        │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  执行工具 get_weather("北京")             │
│  返回: "北京: 晴天，25°C"                 │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  消息列表更新：                           │
│  [                                        │
│    SystemMessage("你是天气助手..."),       │
│    HumanMessage("北京天气怎么样？"),       │
│    AIMessage(tool_calls=[...]),           │
│    ToolMessage("北京: 晴天，25°C"),       │
│  ]                                        │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  模型再次推理 → 生成最终答案               │
│  返回: AIMessage("北京今天晴天，25°C...") │
└────────┬────────────────────────────────┘
         │
         ▼
返回给用户
```

### 关键观察

1. **AIMessage 的 content 可能为空**：当模型决定调用工具时，content 通常是空字符串，工具调用信息在 `tool_calls` 字段中
2. **ToolMessage 必须有 tool_call_id**：它要和对应的 AIMessage.tool_calls 中的 id 匹配
3. **消息列表是只增不减的**：每轮对话都会追加新的消息，不会删除旧消息

---

## 3.7 消息的内部结构

### BaseMessage 字段

每条消息实际上是一个 Pydantic 模型：

```python
class BaseMessage:
    """消息基类"""
    
    content: str | list[dict]  # 消息内容（字符串或内容块列表）
    type: str                   # 消息类型标识（"human", "ai", "system", "tool"）
    name: str | None            # 可选的发送者名称
    additional_kwargs: dict     # 提供商特定的额外数据
```

### 各类型的消息结构

```python
# HumanMessage
HumanMessage(
    content="你好",
    name="张三",           # 可选
    additional_kwargs={}   # 通常为空
)

# AIMessage
AIMessage(
    content="你好！",
    tool_calls=[           # 如果模型调用了工具
        {
            "name": "get_weather",
            "args": {"city": "北京"},
            "id": "call_xxx",
            "type": "tool_call",
        }
    ],
    invalid_tool_calls=[], # 无效的工具调用
    usage_metadata={       # token 使用量
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }
)

# ToolMessage
ToolMessage(
    content="北京: 晴天，25°C",
    tool_call_id="call_xxx",  # 必须匹配 AIMessage 的 tool_call id
    name="get_weather",       # 工具名称
    status="success",         # 工具执行状态
)
```

### 消息序列化

消息可以轻松转换为字典格式，便于存储和传输：

```python
from langchain_core.messages import HumanMessage

msg = HumanMessage(content="你好")

# 转为字典
d = msg.dict()
print(d)
# {'content': '你好', 'type': 'human', 'name': None, 'additional_kwargs': {}}

# 从字典恢复
msg2 = HumanMessage(**d)
```

**源码位置**：`langchain_core/messages/base.py`

---

## 3.8 高级消息操作

### 消息合并

```python
from langchain_core.messages import merge_message_runs

# 流式输出时合并消息块
chunks = [
    AIMessageChunk(content="你"),
    AIMessageChunk(content="好"),
    AIMessageChunk(content="！"),
]

merged = merge_message_runs(chunks)[0]
print(merged.content)  # "你好！"
```

### 消息裁剪

```python
# 保留最近 N 条消息
def trim_messages(messages, max_messages=10):
    """保留系统消息 + 最近 N 条消息"""
    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    other_msgs = [m for m in messages if not isinstance(m, SystemMessage)]
    return system_msgs + other_msgs[-max_messages:]

# 使用
trimmed = trim_messages(messages, max_messages=10)
```

### 消息转换

```python
# 把字典列表转为消息对象列表
from langchain_core.messages import convert_to_messages

dict_messages = [
    {"role": "system", "content": "你是助手"},
    {"role": "user", "content": "你好"},
]

messages = convert_to_messages(dict_messages)
print(type(messages[0]))  # <class 'langchain_core.messages.system.SystemMessage'>
```

---

## 常见错误与排查

### 错误 1：消息顺序错误

```python
# ❌ SystemMessage 不在最前面
messages = [
    HumanMessage(content="你好"),
    SystemMessage(content="你是助手"),  # 放后面没效果
]

# ✅ SystemMessage 放最前面
messages = [
    SystemMessage(content="你是助手"),
    HumanMessage(content="你好"),
]
```

### 错误 2：ToolMessage 缺少 tool_call_id

```python
# ❌ 缺少 tool_call_id
ToolMessage(content="结果")

# ✅ 提供正确的 tool_call_id
ToolMessage(content="结果", tool_call_id="call_xxx")
```

### 错误 3：混淆消息类型

```python
# ❌ 用字符串代替消息对象
model.invoke(["你好", "帮我查一下天气"])  # 不明确

# ✅ 使用正确的消息类型
model.invoke([HumanMessage(content="你好")])
```

### 错误 4：忘记追加 AI 回复

```python
# ❌ 多轮对话忘记加 AI 回复
messages.append(HumanMessage(content="第一句"))
response = model.invoke(messages)
messages.append(HumanMessage(content="第二句"))  # 缺少上一轮的 AI 回复
response = model.invoke(messages)

# ✅ 每轮都追加 AI 回复
messages.append(HumanMessage(content="第一句"))
response = model.invoke(messages)
messages.append(response)  # 追加 AI 回复
messages.append(HumanMessage(content="第二句"))
response = model.invoke(messages)
```

---

## 实战练习

### 练习 1：基本消息（简单）

创建一个包含 SystemMessage 和 HumanMessage 的对话，让模型扮演一个 Python 教师。

### 练习 2：多轮对话（中等）

实现一个 3 轮对话，手动管理消息历史。第一轮问"什么是列表"，第二轮问"给我一个例子"，第三轮问"列表和元组的区别"。

### 练习 3：多模态（挑战）

发送一张图片给模型，让它描述图片内容。然后再发送两张图片，让模型比较它们的区别。

---

## 本章小结

**你学到了**：

- 四种基本消息类型：SystemMessage、HumanMessage、AIMessage、ToolMessage
- SystemMessage 定义模型角色，应该放在消息列表最前面
- 多轮对话需要手动管理消息历史（或使用记忆系统）
- 多模态消息用内容块列表表示
- 消息在 Agent 循环中按特定顺序流转

**下一步**：

→ [下一章：模型接口](ch04-models.md)

深入理解模型的初始化、调用方式和参数配置。

---

*下一章：[模型接口 →](ch04-models.md)*
