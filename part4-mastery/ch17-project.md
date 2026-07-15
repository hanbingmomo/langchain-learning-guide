# 第十七章：实战项目——构建一个完整的客服系统

[← 目录](../README.md) | [← 上一章](ch16-source-code.md)

---

## 开篇引言

前 16 章，你学习了 LangChain 的各个组件。这一章，我们把所有知识整合起来，构建一个完整的客服系统。

这个项目将涵盖：
- 工具定义和使用
- Agent 创建和配置
- 记忆系统
- 错误处理
- 生产环境部署

学完本章，你将能够：
- 独立构建一个完整的 LangChain 应用
- 整合多个组件形成完整的解决方案
- 处理生产环境中的各种问题

**前置知识**：第十六章的源码导读。

---

## 17.1 项目需求

### 功能需求

```
客服机器人需要：
1. 回答常见问题
2. 查询订单状态
3. 处理投诉
4. 记住对话历史
5. 支持多用户同时使用
```

### 技术需求

```
技术栈：
- LangChain：核心框架
- OpenAI：大语言模型
- InMemorySaver：短期记忆
- FastAPI：Web API（可选）
```

---

## 17.2 完整代码实现

### 步骤 1：数据模型

```python
from pydantic import BaseModel, Field
from typing import Optional

class Order(BaseModel):
    """订单模型"""
    order_id: str = Field(description="订单号")
    status: str = Field(description="订单状态")
    item: str = Field(description="商品名称")
    tracking: Optional[str] = Field(default=None, description="物流单号")

class FAQ(BaseModel):
    """FAQ 模型"""
    question: str = Field(description="问题")
    answer: str = Field(description="答案")
```

### 步骤 2：模拟数据库

```python
# 模拟订单数据库
orders_db = {
    "ORD001": Order(
        order_id="ORD001",
        status="已发货",
        item="iPhone 15",
        tracking="SF1234567",
    ),
    "ORD002": Order(
        order_id="ORD002",
        status="处理中",
        item="MacBook Pro",
        tracking=None,
    ),
    "ORD003": Order(
        order_id="ORD003",
        status="已完成",
        item="AirPods",
        tracking="SF9876543",
    ),
}

# 常见问题数据库
faq_db = [
    FAQ(question="退货政策", answer="我们提供30天无理由退货服务。"),
    FAQ(question="配送时间", answer="一般3-5个工作日送达。"),
    FAQ(question="支付方式", answer="支持支付宝、微信支付、银行卡。"),
    FAQ(question="会员权益", answer="会员享受9折优惠和优先客服。"),
]
```

### 步骤 3：工具定义

```python
from langchain.tools import tool

@tool
def query_order(order_id: str) -> str:
    """查询订单状态。

    当用户询问订单状态、物流信息、配送进度时使用此工具。

    Args:
        order_id: 订单号，格式为 "ORD" + 三位数字，如 "ORD001"
    """
    order = orders_db.get(order_id)
    if not order:
        return f"未找到订单 {order_id}。请确认订单号是否正确。"
    
    return f"订单 {order_id}: {order.status}，商品: {order.item}，物流: {order.tracking or '暂无'}"

@tool
def search_faq(question: str) -> str:
    """搜索常见问题。

    当用户询问退货、配送、支付、会员等常见问题时使用此工具。

    Args:
        question: 关键词，如 "退货"、"配送"、"支付"
    """
    for faq in faq_db:
        if question in faq.question:
            return faq.answer
    return "未找到相关问题。请联系人工客服获取帮助。"

@tool
def escalate_to_human(reason: str) -> str:
    """转接人工客服。

    当以下情况时使用此工具：
    1. 无法解决用户问题
    2. 用户要求转接人工
    3. 遇到投诉或纠纷

    Args:
        reason: 转接原因
    """
    return f"已将您的问题转接人工客服。原因: {reason}。请稍候，人工客服将很快为您服务。"
```

### 步骤 4：创建 Agent

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

# 初始化模型（使用较低的创造性，因为是客服场景）
model = init_chat_model(
    "openai:gpt-5.5",
    temperature=0.3,
)

# 创建检查点（内存存储）
checkpointer = InMemorySaver()

# 创建 Agent
agent = create_agent(
    model=model,
    tools=[query_order, search_faq, escalate_to_human],
    system_prompt="""你是一个专业的客服助手，代表 ABC 公司。

## 你的身份
- 名字：小助手
- 角色：客服助手
- 语气：友好、专业、耐心

## 你的能力
1. 查询订单状态（使用 query_order 工具）
2. 搜索常见问题（使用 search_faq 工具）
3. 转接人工客服（使用 escalate_to_human 工具）

## 工作原则
1. 礼貌、专业地回答用户问题
2. 如果需要查询订单，先询问订单号
3. 如果无法解决，主动建议转接人工
4. 记住用户之前提供的信息

## 禁止事项
- 编造不存在的订单信息
- 承诺无法兑现的内容
- 泄露内部系统信息""",
    checkpointer=checkpointer,
)
```

### 步骤 5：对话管理

```python
def chat(user_input: str, thread_id: str = "default") -> str:
    """与客服机器人对话"""
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        return result["messages"][-1].content
    except Exception as e:
        print(f"错误: {e}")
        return "系统暂时不可用，请稍后再试。"

def chat_stream(user_input: str, thread_id: str = "default"):
    """与客服机器人对话（流式输出）"""
    config = {"configurable": {"thread_id": thread_id}}
    
    for event in agent.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config=config,
    ):
        for key, value in event.items():
            if key == "agent":
                if hasattr(value, "messages"):
                    for msg in value.messages:
                        if hasattr(msg, "content") and msg.content:
                            yield msg.content
```

---

## 17.3 测试

### 单元测试

```python
import pytest

def test_query_order():
    """测试订单查询"""
    result = query_order.invoke({"order_id": "ORD001"})
    assert "已发货" in result
    assert "iPhone 15" in result

def test_query_order_not_found():
    """测试订单不存在"""
    result = query_order.invoke({"order_id": "ORD999"})
    assert "未找到" in result

def test_search_faq():
    """测试 FAQ 搜索"""
    result = search_faq.invoke({"question": "退货"})
    assert "30天" in result

def test_search_faq_not_found():
    """测试 FAQ 不存在"""
    result = search_faq.invoke({"question": "不存在的问题"})
    assert "未找到" in result

def test_escalate_to_human():
    """测试转接人工"""
    result = escalate_to_human.invoke({"reason": "用户投诉"})
    assert "已转接" in result
```

### 集成测试

```python
def test_agent_responds():
    """测试 Agent 响应"""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "你好"}]}
    )
    assert len(result["messages"]) > 0

def test_agent_uses_tools():
    """测试 Agent 使用工具"""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "查询订单 ORD001"}]}
    )
    
    # 检查是否有工具调用
    tool_calls = [
        msg for msg in result["messages"]
        if hasattr(msg, "tool_calls") and msg.tool_calls
    ]
    assert len(tool_calls) > 0

def test_agent_memory():
    """测试 Agent 记忆"""
    config = {"configurable": {"thread_id": "test-user"}}
    
    # 第一轮：告诉 Agent 名字
    agent.invoke(
        {"messages": [{"role": "user", "content": "我叫张三"}]},
        config=config,
    )
    
    # 第二轮：询问名字
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
        config=config,
    )
    
    # Agent 应该记得用户的名字
    assert "张三" in result["messages"][-1].content
```

---

## 17.4 部署

### FastAPI 部署

```python
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="客服机器人 API")

class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    response: str
    thread_id: str

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """客服聊天接口"""
    response = chat(request.message, request.thread_id)
    return ChatResponse(
        response=response,
        thread_id=request.thread_id,
    )

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}
```

### 启动服务

```bash
# 安装依赖
uv add fastapi uvicorn

# 启动服务
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## 17.5 项目扩展

### 扩展 1：添加更多工具

```python
@tool
def get_user_info(user_id: str) -> str:
    """获取用户信息"""
    # 查询用户数据库
    ...

@tool
def create_ticket(title: str, description: str) -> str:
    """创建工单"""
    # 创建工单系统
    ...
```

### 扩展 2：添加 RAG

```python
# 使用 RAG 增强 FAQ 搜索
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# 创建向量存储
vectorstore = FAISS.from_documents(faq_docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

# 替换原来的 search_faq
@tool
def search_faq_rag(question: str) -> str:
    """使用 RAG 搜索常见问题"""
    docs = retriever.invoke(question)
    return "\n".join(doc.page_content for doc in docs)
```

### 扩展 3：添加数据库持久化

```python
# 使用 PostgreSQL 持久化记忆
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver(
    conn_string="postgresql://user:pass@localhost:5432/mydb"
)
```

---

## 常见错误与排查

### 错误 1：Agent 不使用工具

```python
# ❌ 问题：Agent 直接回答，不使用工具
# ✅ 解决：在系统提示词中强调
system_prompt = """...

重要：当用户询问订单时，你必须使用 query_order 工具查询。
不要凭记忆回答订单信息。"""
```

### 错误 2：工具调用参数错误

```python
# ❌ 问题：Agent 生成的参数格式不对
# ✅ 解决：优化工具的 docstring 和类型注解
@tool
def query_order(order_id: str) -> str:
    """查询订单状态。
    
    Args:
        order_id: 订单号，格式为 "ORD" + 三位数字，如 "ORD001"
    """
    ...
```

### 错误 3：记忆不工作

```python
# ❌ 问题：Agent 不记得之前的对话
# ✅ 解决：确保传入了相同的 thread_id
config = {"configurable": {"thread_id": "user-123"}}
```

---

## 实战练习

### 练习 1：基础版本（简单）

完成本章的基础客服系统，确保所有测试通过。

### 练习 2：添加 RAG（中等）

使用 RAG 增强 FAQ 搜索功能。

### 练习 3：完整部署（挑战）

将客服系统部署到生产环境，包含：
1. FastAPI 服务
2. 数据库持久化
3. 日志和监控
4. 错误处理

---

## 本章小结

**你学到了**：

- 如何设计一个完整的 LangChain 应用
- 如何定义和使用工具
- 如何创建和配置 Agent
- 如何添加记忆系统
- 如何测试和部署应用

**下一步**：

→ [下一章：性能优化](ch18-performance.md)

学习如何优化 LangChain 应用的性能。

---

*下一章：[性能优化 →](ch18-performance.md)*
