# 第一章：认识 LangChain

> 从零基础到生产部署，基于源码与官方文档的系统性学习教材。

[← 目录](../README.md)

---

## 开篇引言

想象你是一家电商平台的技术负责人。老板要求你用 AI 做一个智能客服——能回答用户问题、查订单、退换货。你的第一反应是："好的，我去调 OpenAI 的 API。"

但问题接踵而来：
- 今天用 GPT-5.5，明天老板说 Claude 更便宜，你得改代码
- 用户问"我上周买的手机壳什么时候到"，模型根本不知道用户买了什么
- 模型回答完还要查数据库、调物流 API，你需要写一堆胶水代码
- 1000 个用户同时咨询，你的串行调用根本扛不住

**这就是 LangChain 要解决的问题。**

学完本章，你将能够：
- 理解 LangChain 的定位和核心价值
- 区分 LangChain 生态中各组件的职责
- 判断一个项目是否适合使用 LangChain
- 规划自己的 LangChain 学习路径

**前置知识**：基本的 Python 编程能力，了解 HTTP API 的概念。

---

## 1.1 什么是 LangChain？

### 一句话定义

LangChain 是一个用于构建 **LLM（大语言模型）驱动应用**的开源框架。它提供标准化的接口，让开发者能快速连接不同的 AI 模型、外部数据源和工具。

### 为什么需要 LangChain？

让我们用一个具体的对比来理解。

**没有 LangChain 时**，你需要这样构建一个客服机器人：

```python
# ❌ 裸调 API 的方式
import openai

def chat_with_customer(user_message: str, conversation_history: list):
    # 1. 你需要自己管理消息格式
    messages = [{"role": "system", "content": "你是客服助手"}]
    for msg in conversation_history:
        messages.append(msg)
    messages.append({"role": "user", "content": user_message})
    
    # 2. 你需要自己处理 API 调用
    response = openai.chat.completions.create(
        model="gpt-5.5",
        messages=messages,
        tools=[{
            "type": "function",
            "function": {
                "name": "query_order",
                "description": "查询订单状态",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "订单号"}
                    },
                    "required": ["order_id"]
                }
            }
        }]
    )
    
    # 3. 你需要自己解析工具调用
    if response.choices[0].message.tool_calls:
        tool_call = response.choices[0].message.tool_calls[0]
        if tool_call.function.name == "query_order":
            import json
            args = json.loads(tool_call.function.arguments)
            result = query_order_from_db(args["order_id"])
            # 4. 你需要自己把结果发回模型
            messages.append(response.choices[0].message)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
            # 5. 你需要自己循环调用直到模型给出最终答案
            response = openai.chat.completions.create(
                model="gpt-5.5",
                messages=messages,
                tools=[...]  # 还得再传一遍工具定义
            )
    
    return response.choices[0].message.content
```

这段代码有几个明显的问题：
1. **模型耦合**：换模型要改一堆代码
2. **工具调用复杂**：解析 JSON、管理 tool_call_id、循环调用
3. **没有记忆**：每次调用都要传完整历史
4. **没有流式**：用户体验差
5. **没有错误处理**：API 调用失败就崩溃

**用 LangChain 时**，同样的功能只需要：

```python
# ✅ LangChain 的方式
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def query_order(order_id: str) -> str:
    """查询订单状态。"""
    return f"订单 {order_id}：已发货，预计明天送达"

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[query_order],
    system_prompt="你是一个专业的客服助手。",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "我的订单 ORD001 到哪了？"}]}
)
print(result["messages"][-1].content)
```

**对比**：从 50+ 行胶水代码缩减到 20 行业务代码。换模型？改一个字符串。加工具？加一个函数。加记忆？加一个 checkpointer。

### 核心价值

| 能力 | 手动实现 | LangChain |
|------|---------|-----------|
| 模型切换 | 改大量代码 | 改一个字符串 |
| 工具调用 | 手动解析 JSON、管理循环 | 装饰器搞定 |
| 对话记忆 | 手动管理消息列表 | checkpointer 自动管理 |
| 流式输出 | 手动处理 SSE/WebSocket | `.stream()` 一行搞定 |
| 错误重试 | 手动实现重试逻辑 | `.with_retry()` 搞定 |
| 可观测性 | 自己写日志 | LangSmith 自动追踪 |

---

## 1.2 LangChain 生态系统

LangChain 不是一个包，而是一个**生态系统**。理解各组件的定位是学习的第一步。

### 架构全景图

```
┌─────────────────────────────────────────────────────┐
│                    应用层                            │
│  你构建的 Agent / RAG 应用 / 客服机器人               │
│  ───────────────────────────────────────────────     │
│  用户界面、API 网关、业务逻辑                         │
├─────────────────────────────────────────────────────┤
│                  脚手架层                            │
│  Deep Agents：内置规划、文件系统、子Agent            │
│  ───────────────────────────────────────────────     │
│  预构建的 Agent 模板，开箱即用                        │
├─────────────────────────────────────────────────────┤
│                  框架层                              │
│  langchain：create_agent、工具、中间件、提示词       │
│  ───────────────────────────────────────────────     │
│  Agent 工厂函数、工具注册、链式组合                   │
├─────────────────────────────────────────────────────┤
│                  运行时层                            │
│  LangGraph：持久执行、流式输出、状态管理             │
│  ───────────────────────────────────────────────     │
│  图执行引擎、检查点、人机交互                         │
├─────────────────────────────────────────────────────┤
│                  基础层                              │
│  langchain-core：Runnable、消息、工具接口            │
│  ───────────────────────────────────────────────     │
│  所有抽象的根基，定义了整个框架的协议                 │
├─────────────────────────────────────────────────────┤
│                  集成层                              │
│  langchain-openai / langchain-anthropic / ...       │
│  ───────────────────────────────────────────────     │
│  各模型提供商的具体实现                              │
└─────────────────────────────────────────────────────┘
```

### 组件详解

#### langchain-core（基础层）

**一句话**：所有抽象接口的根基包。

```
langchain-core 定义了：
├── Runnable 协议    → 所有组件的统一接口（invoke/stream/batch）
├── 消息系统        → HumanMessage/AIMessage/SystemMessage/ToolMessage
├── 工具接口        → BaseTool, @tool 装饰器
├── 提示词模板      → ChatPromptTemplate, FewShotPromptTemplate
├── 输出解析器      → StrOutputParser, JsonOutputParser
└── 嵌入接口        → Embeddings 抽象类
```

**你不需要直接安装它**（它会被其他包自动安装），但理解它很重要，因为它是整个框架的"物理定律"。

#### langchain（框架层）

**一句话**：Agent 框架，快速开发标准应用。

```python
# langchain 提供的核心功能
from langchain.agents import create_agent      # 创建 Agent
from langchain.tools import tool               # 定义工具
from langchain.chat_models import init_chat_model  # 初始化模型
```

**注意**：`langchain` 包本身不实现具体的模型调用——它依赖 `langchain-openai`、`langchain-anthropic` 等集成包。

#### 集成层（partners/）

每个模型提供商是一个独立的包：

| 包名 | 提供商 | 安装命令 |
|------|--------|---------|
| `langchain-openai` | OpenAI, Azure OpenAI | `uv add langchain-openai` |
| `langchain-anthropic` | Anthropic (Claude) | `uv add langchain-anthropic` |
| `langchain-google-genai` | Google (Gemini) | `uv add langchain-google-genai` |
| `langchain-ollama` | Ollama (本地模型) | `uv add langchain-ollama` |
| `langchain-deepseek` | DeepSeek | `uv add langchain-deepseek` |
| `langchain-openrouter` | OpenRouter | `uv add langchain-openrouter` |

#### LangGraph（运行时层）

**一句话**：Agent 运行时引擎，处理复杂工作流。

```python
# 什么时候用 LangGraph？
# 需要以下任一能力时：
# - 复杂的多步骤工作流
# - 持久化状态（跨会话记忆）
# - 人机交互（人工审核节点）
# - 循环和分支逻辑
```

#### LangSmith（可观测性）

**一句话**：调试、评估、监控生产环境 Agent。

```bash
# 配置 LangSmith
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-api-key"

# 之后所有调用自动追踪
python your_agent.py  # 在 smith.langchain.com 可以看到完整追踪
```

#### Deep Agents（脚手架层）

**一句话**：高级 Agent 脚手架，内置规划和文件系统。

```python
# Deep Agents 内置的能力：
# - 自动规划（把大任务拆成小步骤）
# - 文件系统访问（读写文件）
# - 子 Agent（把子任务委托给专门的 Agent）
# - 代码执行（运行 Python 代码）
```

### 各组件关系图

```
你的代码
    │
    ▼
Deep Agents（可选，高级脚手架）
    │
    ▼
langchain（Agent 框架）
    │
    ├──→ langchain-core（抽象接口）
    │         │
    │         ▼
    │    langchain-openai（OpenAI 实现）
    │    langchain-anthropic（Claude 实现）
    │    langchain-ollama（本地模型）
    │
    └──→ LangGraph（运行时引擎，可选）
              │
              ▼
         LangSmith（可观测性，可选）
```

---

## 1.3 LangChain vs 竞品对比

### 主流框架对比

| 特性 | LangChain | LlamaIndex | HayStack | Semantic Kernel |
|------|-----------|------------|----------|-----------------|
| **定位** | 通用 Agent 框架 | 数据索引和检索 | NLP 管道框架 | 企业级 AI 编排 |
| **核心能力** | Agent + 工具 + 链 | RAG + 索引 | 搜索 + QA | 插件 + 记忆 |
| **学习曲线** | 中等 | 较低 | 中等 | 较高 |
| **社区活跃度** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| **生产就绪** | ✅ | ✅ | ✅ | ✅ |
| **多模型支持** | ✅ 丰富 | ✅ 良好 | ✅ 良好 | ✅ 良好 |
| **最佳场景** | 复杂 Agent 工作流 | 知识库问答 | 传统 NLP 管道 | 微软生态集成 |

### 什么时候不该用 LangChain？

LangChain 不是银弹。以下场景可能不需要它：

1. **简单的 API 调用**：如果你只是想调一下 GPT-5.5 的 API，不需要 LangChain
2. **性能极致敏感**：LangChain 有抽象层开销，极端场景可能需要手写
3. **团队对框架有强烈偏好**：团队已经深度使用其他框架，没必要迁移
4. **纯规则系统**：不需要 LLM 的传统自动化，用 LangChain 是杀鸡用牛刀

---

## 1.4 LangChain 的设计哲学

### 核心原则

#### 1. Runnable 协议——万物归一

LangChain 最核心的设计决策是：**所有组件都实现同一个接口**。

```python
# 模型、工具、解析器、链——全都有这些方法
component.invoke(input)       # 同步调用
component.ainvoke(input)      # 异步调用
component.stream(input)       # 流式输出
component.batch(inputs)       # 批量调用
```

这意味着它们可以自由组合：

```python
# 提示词 → 模型 → 解析器，用 | 串起来
chain = prompt | model | parser
result = chain.invoke({"topic": "Python"})
```

#### 2. 组合优于继承

LangChain 鼓励通过组合构建复杂功能，而不是创建庞大的类层次。

```python
# ✅ 组合：用现有的组件拼出新功能
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | parser
)

# ❌ 继承：不推荐创建复杂的子类
class MyRAGChain(BaseChain):  # 不需要这样做
    ...
```

#### 3. 提供商无关

同一个接口可以切换不同的后端：

```python
# 切换模型只需改一个字符串
agent = create_agent(model="openai:gpt-5.5", ...)
agent = create_agent(model="anthropic:claude-sonnet-4-6", ...)
agent = create_agent(model="google_genai:gemini-2.5-flash", ...)
```

### 设计模式

LangChain 大量使用了以下设计模式：

```
模板方法模式  →  Runnable 基类定义流程，子类实现具体逻辑
组合模式      →  Runnable 可以自由组合成更大的 Runnable
装饰器模式    →  with_retry()、with_fallbacks() 返回包装后的新 Runnable
工厂模式      →  create_agent()、init_chat_model() 隐藏创建细节
策略模式      →  不同的检索策略、解析策略可以互换
```

---

## 1.5 实际案例：谁在用 LangChain？

### 已知的使用案例

1. **Elastic**：用 LangChain 构建安全 AI 助手，分析安全事件
2. **Replit**：用 LangChain 构建 AI 编程助手
3. **Vercel**：在 AI SDK 中集成 LangChain 生态
4. **多个 RAG 初创公司**：基于 LangChain 构建文档问答系统

### 典型应用场景

```
┌─────────────────────────────────────────────────┐
│                 常见应用场景                      │
├─────────────────────────────────────────────────┤
│  📄 文档问答（RAG）                              │
│     企业知识库、法律文档分析、学术论文检索         │
├─────────────────────────────────────────────────┤
│  🤖 智能客服                                     │
│     多轮对话、订单查询、问题分类、人工转接         │
├─────────────────────────────────────────────────┤
│  🔍 数据分析助手                                 │
│     自然语言查数据库、生成报表、数据可视化         │
├─────────────────────────────────────────────────┤
│  💻 代码助手                                     │
│     代码生成、代码审查、Bug 修复                  │
├─────────────────────────────────────────────────┤
│  🎓 教育应用                                     │
│     个性化学习、作业批改、知识测验                 │
└─────────────────────────────────────────────────┘
```

---

## 1.6 学习路线图

### 四周学习计划

```
第一周：基础（第1-6章）
├── Day 1-2: 环境搭建 + 第一个程序
├── Day 3:   消息系统（理解与 LLM 对话的基础）
├── Day 4:   模型接口（同步/流式/批量调用）
├── Day 5:   工具系统（让 Agent 能"做事"）
├── Day 6-7: Agent（核心概念，多练几个例子）
│
│   🎯 里程碑：能独立创建一个带工具的 Agent
│
第二周：核心（第7-10章）
├── Day 8-9:  Runnable 协议（最核心，要深入理解）
├── Day 10:   提示词模板
├── Day 11:   输出解析
├── Day 12:   记忆系统
├── Day 13-14: 复习 + 做一个完整的 RAG 链
│
│   🎯 里程碑：能用 | 操作符组合任意组件
│
第三周：进阶（第11-15章）
├── Day 15-16: RAG（最重要的进阶主题）
├── Day 17:    流式输出
├── Day 18:    中间件
├── Day 19:    错误处理
├── Day 20:    调试与可观测性
│
│   🎯 里程碑：能构建一个生产级 RAG 系统
│
第四周：精通（第16-20章）
├── Day 21-22: 源码导读（理解框架内部）
├── Day 23-25: 实战项目（完整客服系统）
├── Day 26:    性能优化
├── Day 27:    安全最佳实践
├── Day 28:    进阶主题 + 课程总结
│
│   🎯 里程碑：能独立设计和实现一个完整的 AI 应用
```

### 学习建议

1. **不要跳过基础**：即使你有经验，也要过一遍消息系统和工具系统
2. **多写代码**：每章的练习题一定要做，看懂 ≠ 会写
3. **读源码**：第十六章的源码导读很重要，理解原理才能用好框架
4. **做项目**：第十七章的实战项目是整个课程的高潮，要认真完成

---

## 1.7 常见问题

### Q: LangChain 收费吗？

LangChain 本身完全开源免费。但你使用的 LLM API（如 OpenAI）需要付费。LangSmith 有免费额度，超出后按量付费。

### Q: 我需要多少 Python 基础？

需要基本的 Python 能力：函数、类、装饰器、列表/字典操作、异步基础。不需要高级特性。

### Q: LangChain 会过时吗？

LangChain 的核心抽象（Runnable、消息、工具）相对稳定。即使框架演进，这些概念也会迁移。学习的是"思维模型"而不仅仅是 API。

### Q: 我应该先学 LangGraph 还是 LangChain？

先学 LangChain。LangChain 提供了更高层的抽象，LangGraph 是更底层的运行时。大多数应用用 LangChain 就够了。

---

## 常见错误与排查

### 错误 1：导入路径错误

```python
# ❌ 旧版导入路径（已废弃）
from langchain.chat_models import ChatOpenAI

# ✅ 正确做法：使用 init_chat_model
from langchain.chat_models import init_chat_model
model = init_chat_model("openai:gpt-5.5")

# ✅ 或者直接使用提供商包
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-5.5")
```

### 错误 2：混淆 langchain 和 langchain-core

```python
# ❌ 从 langchain-core 导入不存在的功能
from langchain_core.agents import create_agent  # 不存在！

# ✅ create_agent 在 langchain 包中
from langchain.agents import create_agent
```

### 错误 3：忘记安装提供商包

```python
from langchain.agents import create_agent

# ❌ 运行时报错：No module named 'langchain_openai'
agent = create_agent(model="openai:gpt-5.5", tools=[])

# ✅ 先安装
# uv add langchain-openai
```

---

## 实战练习

### 练习 1：环境验证（简单）

安装 LangChain 并运行第一个程序：

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")
response = model.invoke("用一句话介绍 LangChain")
print(response.content)
```

### 练习 2：生态探索（中等）

画一张图，说明如果你要构建一个"能搜索网页并总结新闻"的 Agent，需要用到 LangChain 生态中的哪些组件？每个组件负责什么？

**提示**：需要模型、工具、Agent 框架、可能还需要 RAG。

### 练习 3：选型判断（挑战）

以下项目，哪些适合用 LangChain？哪些不适合？为什么？

1. 一个简单的聊天机器人（无工具、无记忆）
2. 一个能查询公司内部文档的 RAG 系统
3. 一个图像分类器（输入图片，输出类别）
4. 一个多步骤的研究助手（搜索 → 阅读 → 总结 → 生成报告）

---

## 本章小结

**你学到了**：

- LangChain 是构建 LLM 应用的开源框架，核心价值是**标准化**和**可组合性**
- 生态系统包含 6 个主要组件：core、langchain、集成包、LangGraph、LangSmith、Deep Agents
- LangChain 的设计哲学：Runnable 协议、组合优于继承、提供商无关
- 不是所有项目都需要 LangChain——简单的 API 调用手写更直接

**下一步**：

→ [下一章：环境搭建](ch02-environment.md)

搭建开发环境，写出你的第一个 LangChain 程序。

---

*下一章：[环境搭建 →](ch02-environment.md)*
