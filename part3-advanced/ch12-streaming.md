# 第十二章：流式输出——提升用户体验

[← 目录](../README.md) | [← 上一章](ch11-rag.md)

---

## 开篇引言

LLM 生成回答需要时间——几秒到几十秒不等。如果用户什么都看不到，体验很差。流式输出让用户能实时看到生成过程，就像在看一个打字机一样。

想象两个场景：
- 场景 A：用户点击"发送"，等待 10 秒，然后看到完整回答
- 场景 B：用户点击"发送"，1 秒后开始看到文字逐个出现

场景 B 的体验明显更好。

学完本章，你将能够：
- 使用 `model.stream()` 实现基础流式输出
- 使用 `agent.stream()` 查看 Agent 的执行过程
- 使用 `stream_events` 获取详细的流式事件
- 在 Web 应用中实现实时输出

**前置知识**：第十一章的 RAG。

---

## 12.1 为什么需要流式输出？

### 用户体验对比

```
非流式输出：
用户发送问题 → 等待 10 秒 → 看到完整回答
                        ↑
                    用户焦虑："系统卡住了？"

流式输出：
用户发送问题 → 1 秒后开始看到文字 → 持续更新 → 完成
    ↑
    用户感知："系统在工作"
```

### 流式输出的优势

| 优势 | 说明 |
|------|------|
| **感知延迟降低** | 用户 1 秒内就能看到反馈 |
| **用户体验提升** | 像在看打字，更自然 |
| **可中断** | 用户可以随时停止生成 |
| **可预览** | 可以提前看到部分结果 |

---

## 12.2 基础流式输出

### 模型级别的流式输出

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 流式输出
print("助手: ", end="")
for chunk in model.stream("讲一个短故事"):
    print(chunk.content, end="", flush=True)
print()  # 换行
```

### 输出格式

```python
# 每个 chunk 是一个 AIMessageChunk
for chunk in model.stream("讲一个短故事"):
    print(type(chunk))  # <class 'langchain_core.messages.AIMessageChunk'>
    print(chunk.content)  # 每次输出一小段文字
    print("---")
```

### 累积完整内容

```python
# 如果需要获取完整内容
full_content = ""
for chunk in model.stream("讲一个短故事"):
    full_content += chunk.content

print(full_content)  # 完整的故事
```

---

## 12.3 链级别的流式输出

### 简单链的流式输出

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("用一句话解释：{topic}")
model = init_chat_model("openai:gpt-5.5")
parser = StrOutputParser()

chain = prompt | model | parser

# 流式输出
for chunk in chain.stream({"topic": "装饰器"}):
    print(chunk, end="", flush=True)
print()
```

### RAG 链的流式输出

```python
# RAG 链也支持流式输出
for chunk in rag_chain.stream("这个文档讲了什么？"):
    print(chunk, end="", flush=True)
print()
```

---

## 12.4 Agent 的流式输出

### 使用 `agent.stream()`

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# Agent 流式输出
for event in agent.stream(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
):
    # 每个 event 是 Agent 的一个步骤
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

### 输出结构

```python
# event 的结构
{
    "agent": AIMessage(content="...", tool_calls=[...]),  # Agent 决策
    "tools": [ToolMessage(content="...")],                # 工具结果
}
```

### 更详细的流式输出

```python
# 获取每个步骤的详细信息
for event in agent.stream(
    {"messages": [{"role": "user", "content": "北京和上海的天气？"}]}
):
    for key, value in event.items():
        print(f"=== {key} ===")
        
        if key == "agent":
            if hasattr(value, "messages"):
                for msg in value.messages:
                    print(f"  类型: {type(msg).__name__}")
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        print(f"  工具调用: {msg.tool_calls}")
                    if msg.content:
                        print(f"  内容: {msg.content[:100]}...")
        
        elif key == "tools":
            if hasattr(value, "messages"):
                for msg in value.messages:
                    print(f"  工具: {msg.name}")
                    print(f"  结果: {msg.content[:100]}...")
        
        print()
```

---

## 12.5 事件流（高级）

### 使用 `stream_events`

`stream_events` 提供更详细的流式事件信息。

```python
# 使用 stream_events 获取详细的流式事件
stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]},
    version="v3",
)

for event in stream:
    kind = event["event"]
    name = event["name"]
    
    if kind == "on_chat_model_stream":
        # 模型输出的每个 token
        content = event["data"]["chunk"].content
        if content:
            print(content, end="", flush=True)
    
    elif kind == "on_tool_start":
        print(f"\n调用工具: {name}")
        print(f"输入: {event['data'].get('input', '')}")
    
    elif kind == "on_tool_end":
        print(f"工具结果: {event['data'].get('output', '')[:100]}")
    
    elif kind == "on_chain_end":
        print(f"链完成: {name}")

print()
```

### 事件类型

| 事件类型 | 说明 |
|----------|------|
| `on_chat_model_start` | 模型开始调用 |
| `on_chat_model_stream` | 模型输出 token |
| `on_chat_model_end` | 模型调用完成 |
| `on_tool_start` | 工具开始执行 |
| `on_tool_end` | 工具执行完成 |
| `on_chain_start` | 链开始执行 |
| `on_chain_end` | 链执行完成 |

---

## 12.6 Web 应用中的流式输出

### 使用 FastAPI + SSE

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain.chat_models import init_chat_model

app = FastAPI()
model = init_chat_model("openai:gpt-5.5")

@app.get("/chat")
async def chat(question: str):
    async def generate():
        for chunk in model.stream(question):
            yield f"data: {chunk.content}\n\n"
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")
```

### 使用 Streamlit

```python
import streamlit as st
from langchain.chat_models import init_chat_model

st.title("流式聊天助手")

model = init_chat_model("openai:gpt-5.5")

question = st.text_input("输入你的问题：")

if question:
    st.write("助手: ", end="")
    for chunk in model.stream(question):
        st.write(chunk.content, end="", flush=True)
```

---

## 12.7 流式输出的最佳实践

### 控制输出速度

```python
import time

# 控制输出速度（避免太快）
for chunk in model.stream("讲一个故事"):
    print(chunk.content, end="", flush=True)
    time.sleep(0.05)  # 每个 token 间隔 50ms
```

### 处理中断

```python
# 使用生成器实现可中断的流式输出
def stream_with_cancel(question: str):
    """可中断的流式输出"""
    for chunk in model.stream(question):
        # 检查是否需要取消
        if should_cancel():
            break
        yield chunk.content
```

### 错误处理

```python
# 流式输出的错误处理
try:
    for chunk in model.stream("讲一个故事"):
        print(chunk.content, end="", flush=True)
except Exception as e:
    print(f"\n错误: {e}")
```

---

## 常见错误与排查

### 错误 1：流式输出不显示

```python
# ❌ 问题：没有使用 flush=True
for chunk in model.stream("讲一个故事"):
    print(chunk.content)  # 会等到缓冲区满才显示

# ✅ 正确：使用 flush=True
for chunk in model.stream("讲一个故事"):
    print(chunk.content, end="", flush=True)
```

### 错误 2：Agent 流式输出结构错误

```python
# ❌ 错误：直接访问 event 的内容
for event in agent.stream(...):
    print(event.content)  # 报错

# ✅ 正确：先获取 key，再访问 value
for event in agent.stream(...):
    for key, value in event.items():
        if key == "agent":
            print(value.messages[-1].content)
```

### 错误 3：Web 应用中流式输出不工作

```python
# ❌ 问题：没有设置正确的响应头
@app.get("/chat")
async def chat(question: str):
    return {"answer": model.invoke(question)}  # 非流式

# ✅ 正确：使用 StreamingResponse
@app.get("/chat")
async def chat(question: str):
    async def generate():
        for chunk in model.stream(question):
            yield f"data: {chunk.content}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")
```

---

## 实战练习

### 练习 1：基础流式输出（简单）

实现一个简单的流式聊天界面，用户输入问题，实时显示回答。

### 练习 2：Agent 流式输出（中等）

实现一个 Agent 的流式输出，显示 Agent 的推理过程和工具调用。

### 练习 3：Web 应用（挑战）

构建一个完整的 Web 应用，包含：
1. 流式输出
2. 对话历史
3. 错误处理
4. 可中断生成

---

## 本章小结

**你学到了**：

- 流式输出能显著提升用户体验
- `model.stream()` 实现模型级别的流式输出
- `agent.stream()` 查看 Agent 的执行过程
- `stream_events` 获取详细的流式事件
- Web 应用中使用 SSE 实现实时输出

**下一步**：

→ [下一章：中间件](ch13-middleware.md)

学习如何扩展 Agent 的能力。

---

*下一章：[中间件 →](ch13-middleware.md)*
