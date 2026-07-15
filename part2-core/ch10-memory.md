# 第十章：记忆系统——让 Agent 记住对话

[← 目录](../README.md) | [← 上一章](ch09-output-parsers.md)

---

## 开篇引言

默认情况下，每次调用 Agent 都是独立的——Agent 不记得你之前说过什么。这就像一个患有失忆症的助手，每次对话都要重新自我介绍。

记忆系统解决了这个问题。它让 Agent 能够：
- 记住当前对话的历史
- 在多轮对话中保持上下文
- 跨会话记住用户偏好

想象一个场景：用户说"我叫张三"，然后问"我叫什么名字？"。没有记忆，Agent 会回答"我不知道你叫什么"。有了记忆，Agent 会回答"你叫张三"。

学完本章，你将能够：
- 为 Agent 添加短期记忆（对话历史）
- 使用 `InMemorySaver` 进行本地存储
- 使用 `RedisSaver` 和 `PostgresSaver` 进行持久化存储
- 理解记忆系统的工作原理
- 设计有效的记忆管理策略

**前置知识**：第九章的输出解析。

---

## 10.1 为什么需要记忆？

### 无记忆的 Agent

```python
from langchain.agents import create_agent

# 创建 Agent（没有记忆）
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

# 第一轮
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三"}]}
)
print(result1["messages"][-1].content)  # "你好，张三！"

# 第二轮（Agent 不记得张三）
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]}
)
print(result2["messages"][-1].content)  # "我不知道你叫什么名字"
```

### 有记忆的 Agent

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# 创建检查点（内存存储）
checkpointer = InMemorySaver()

# 创建 Agent（有记忆）
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)

# 第一轮
config = {"configurable": {"thread_id": "user-123"}}
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三"}]},
    config=config,
)
print(result1["messages"][-1].content)  # "你好，张三！"

# 第二轮（Agent 记得张三）
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    config=config,
)
print(result2["messages"][-1].content)  # "你叫张三"
```

---

## 10.2 短期记忆：InMemorySaver

### 基本用法

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# 创建检查点
checkpointer = InMemorySaver()

# 创建 Agent
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)

# 使用 thread_id 管理会话
config = {"configurable": {"thread_id": "user-123"}}

# 多轮对话
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]},
    config=config,
)

result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "上海呢？"}]},
    config=config,
)

result3 = agent.invoke(
    {"messages": [{"role": "user", "content": "对比一下两个城市"}]},
    config=config,
)
```

### thread_id 的作用

```python
# 不同的 thread_id = 不同的对话
config1 = {"configurable": {"thread_id": "user-123"}}
config2 = {"configurable": {"thread_id": "user-456"}}

# 用户 123 的对话
agent.invoke({"messages": [{"role": "user", "content": "我叫张三"}]}, config=config1)

# 用户 456 的对话（不知道张三）
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    config=config2,
)
print(result["messages"][-1].content)  # "我不知道你叫什么名字"
```

### InMemorySaver 的特点

| 特性 | 说明 |
|------|------|
| 存储位置 | 内存（RAM） |
| 持久性 | 重启后丢失 |
| 性能 | 最快 |
| 适用场景 | 开发、测试 |

---

## 10.3 长期记忆：持久化存储

### Redis 持久化

```python
from langgraph.checkpoint.redis import RedisSaver

# 创建 Redis 检查点
checkpointer = RedisSaver(redis_url="redis://localhost:6379")

# 使用方式与 InMemorySaver 相同
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)
```

### PostgreSQL 持久化

```python
from langgraph.checkpoint.postgres import PostgresSaver

# 创建 PostgreSQL 检查点
checkpointer = PostgresSaver(
    conn_string="postgresql://user:pass@localhost:5432/mydb"
)

# 使用方式相同
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)
```

### 存储后端对比

| 后端 | 持久性 | 性能 | 适用场景 |
|------|--------|------|----------|
| InMemorySaver | ❌ | ⚡⚡⚡ | 开发、测试 |
| Redis | ✅ | ⚡⚡ | 生产环境（快速） |
| PostgreSQL | ✅ | ⚡ | 生产环境（可靠） |

---

## 10.4 记忆的工作原理

### 检查点机制

```
用户: "我叫张三"
        │
        ▼
┌─────────────────┐
│  检查点加载历史  │ ← 之前的对话消息
│  (如果有)        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  追加新消息      │
│  [历史..., 新消息]│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Agent 处理      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  保存到检查点    │ → 下次加载
└─────────────────┘
```

### 数据结构

```python
# 检查点存储的数据结构
checkpoint = {
    "configurable": {
        "thread_id": "user-123"
    },
    "messages": [
        HumanMessage(content="我叫张三"),
        AIMessage(content="你好，张三！"),
        HumanMessage(content="我叫什么名字？"),
        AIMessage(content="你叫张三"),
    ],
    "metadata": {
        "created_at": "2024-01-01T00:00:00",
        "step": 2,
    }
}
```

---

## 10.5 记忆管理策略

### 限制历史长度

```python
# 场景：对话历史太长，需要截断
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
)

# 在系统提示词中限制历史长度
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    checkpointer=checkpointer,
    system_prompt="你是一个助手。只参考最近5轮对话历史。"
)
```

### 使用摘要压缩历史

```python
# 场景：使用摘要替代完整历史
def compress_history(messages: list, max_messages: int = 10) -> list:
    """压缩对话历史"""
    if len(messages) <= max_messages:
        return messages
    
    # 保留最近的消息
    recent_messages = messages[-max_messages:]
    
    # 对旧消息生成摘要
    old_messages = messages[:-max_messages]
    summary = summarize_messages(old_messages)
    
    # 用摘要替代旧消息
    return [SystemMessage(content=f"对话摘要：{summary}")] + recent_messages
```

### 分离不同类型的记忆

```python
# 场景：分离用户信息和对话历史
from langgraph.checkpoint.memory import InMemorySaver

# 用户信息存储
user_info_store = {}

# 对话历史存储
checkpointer = InMemorySaver()

def save_user_info(user_id: str, info: dict):
    """保存用户信息"""
    user_info_store[user_id] = info

def get_user_info(user_id: str) -> dict:
    """获取用户信息"""
    return user_info_store.get(user_id, {})
```

---

## 10.6 实战：构建一个有记忆的客服系统

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import SystemMessage

# 1. 定义工具
@tool
def query_order(order_id: str) -> str:
    """查询订单状态"""
    orders = {
        "ORD001": "已发货，预计3天到达",
        "ORD002": "处理中，预计明天发货",
    }
    return orders.get(order_id, "未找到订单")

@tool
def search_faq(question: str) -> str:
    """搜索常见问题"""
    faqs = {
        "退货": "7天无理由退货，请在APP中申请",
        "发票": "电子发票可在订单详情页下载",
    }
    for key, value in faqs.items():
        if key in question:
            return value
    return "未找到相关FAQ，请联系人工客服"

# 2. 创建检查点
checkpointer = InMemorySaver()

# 3. 创建 Agent
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[query_order, search_faq],
    checkpointer=checkpointer,
    system_prompt="""你是一个专业的客服助手。

工作原则：
1. 礼貌、专业地回答用户问题
2. 如果需要查询订单，先询问订单号
3. 如果无法解决，建议转接人工
4. 记住用户之前提到的信息

禁止：
- 编造订单信息
- 承诺无法兑现的内容""",
)

# 4. 使用
config = {"configurable": {"thread_id": "customer-123"}}

# 第一轮：用户询问订单
result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "我想查一下订单ORD001的状态"}]},
    config=config,
)
print(result1["messages"][-1].content)

# 第二轮：用户询问退货（Agent 记得之前的对话）
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "如果我不想要了，可以退货吗？"}]},
    config=config,
)
print(result2["messages"][-1].content)
```

---

## 10.7 高级记忆模式

### 对话摘要

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

def summarize_conversation(messages: list) -> str:
    """生成对话摘要"""
    model = init_chat_model("openai:gpt-5.5")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "请为以下对话生成一个简短的摘要，保留关键信息。"),
        ("human", "{conversation}"),
    ])
    
    conversation_text = "\n".join(
        f"{msg.type}: {msg.content}" for msg in messages
    )
    
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"conversation": conversation_text})
```

### 用户偏好记忆

```python
# 场景：记住用户偏好
user_preferences = {}

def save_preference(user_id: str, key: str, value: str):
    """保存用户偏好"""
    if user_id not in user_preferences:
        user_preferences[user_id] = {}
    user_preferences[user_id][key] = value

def get_preference(user_id: str, key: str) -> str:
    """获取用户偏好"""
    return user_preferences.get(user_id, {}).get(key)

# 在 Agent 中使用
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """获取天气"""
    # 根据用户偏好选择单位
    return f"{city}: 25°{unit[0].upper()}"
```

### 多会话隔离

```python
# 场景：同一用户的不同会话
config_work = {"configurable": {"thread_id": "user-123-work"}}
config_personal = {"configurable": {"thread_id": "user-123-personal"}}

# 工作会话
agent.invoke(
    {"messages": [{"role": "user", "content": "帮我查一下项目进度"}]},
    config=config_work,
)

# 个人会话（相互隔离）
agent.invoke(
    {"messages": [{"role": "user", "content": "今天天气怎么样？"}]},
    config=config_personal,
)
```

---

## 常见错误与排查

### 错误 1：忘记传入 config

```python
# ❌ 错误：没有传入 config，记忆不会生效
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三"}]}
)

# ✅ 正确：传入 config
config = {"configurable": {"thread_id": "user-123"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫张三"}]},
    config=config,
)
```

### 错误 2：thread_id 不一致

```python
# ❌ 错误：每次使用不同的 thread_id
config1 = {"configurable": {"thread_id": "user-123"}}
config2 = {"configurable": {"thread_id": "user-456"}}

# ✅ 正确：同一会话使用相同的 thread_id
config = {"configurable": {"thread_id": "user-123"}}
```

### 错误 3：内存溢出

```python
# ❌ 问题：对话历史太长，消耗大量内存
# ✅ 解决：限制历史长度或使用摘要

# 方案1：在系统提示词中限制
system_prompt = "只参考最近5轮对话历史。"

# 方案2：使用摘要
def trim_messages(messages, max_messages=10):
    """裁剪消息历史"""
    if len(messages) > max_messages:
        return messages[-max_messages:]
    return messages
```

---

## 实战练习

### 练习 1：基础记忆（简单）

创建一个有记忆的聊天 Agent，能够记住用户的名字和偏好。

### 练习 2：持久化存储（中等）

使用 Redis 实现持久化存储，确保 Agent 重启后仍然记得之前的对话。

### 练习 3：智能记忆管理（挑战）

构建一个智能记忆系统，要求：
1. 自动压缩过长的对话历史
2. 分离用户信息和对话历史
3. 支持多会话隔离
4. 实现记忆的过期清理

---

## 本章小结

**你学到了**：

- 记忆系统让 Agent 能够记住对话历史
- `InMemorySaver` 用于本地开发和测试
- `RedisSaver` 和 `PostgresSaver` 用于生产环境持久化
- `thread_id` 是会话的唯一标识
- 合理管理记忆长度可以避免内存溢出

**下一步**：

→ [第三部分：进阶篇](../part3-advanced/ch11-rag.md)

学习更高级的主题：RAG、流式输出、中间件等。

---

*第三部分：[进阶篇 →](../part3-advanced/ch11-rag.md)*
