# 附录

[← 目录](README.md)

---

## A. 常用命令速查

### 环境管理

```bash
# 项目初始化
uv init my-project          # 创建新项目
cd my-project               # 进入项目目录

# 依赖管理
uv add langchain            # 添加 LangChain
uv add langchain-openai     # 添加 OpenAI 集成
uv add langchain-community  # 添加社区集成
uv add langgraph            # 添加 LangGraph
uv add langsmith            # 添加 LangSmith

# 运行脚本
uv run python script.py     # 运行 Python 脚本
uv run jupyter notebook     # 启动 Jupyter

# 同步环境
uv sync                     # 同步所有依赖
uv sync --group test        # 同步测试依赖
```

### LangSmith 配置

```bash
# 设置环境变量
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-api-key"
export LANGSMITH_PROJECT="my-project"

# 或者在 .env 文件中设置
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-api-key
LANGSMITH_PROJECT=my-project
```

### 调试命令

```bash
# 启用详细日志
python -c "import langchain; langchain.debug = True"

# 查看 LangChain 版本
python -c "import langchain; print(langchain.__version__)"

# 查看 langchain-core 位置
python -c "import langchain_core; print(langchain_core.__file__)"
```

---

## B. 常见错误排查

### API 相关错误

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| `APIKeyError` | API Key 未设置 | 检查环境变量 `OPENAI_API_KEY` |
| `RateLimitError` | 请求频率过高 | 添加重试机制，等待后重试 |
| `InvalidRequestError` | 请求格式错误 | 检查参数类型和格式 |
| `AuthenticationError` | API Key 无效 | 检查 API Key 是否正确 |
| `InternalServerError` | 服务端错误 | 稍后重试或使用备用模型 |

### 输入输出错误

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| `ValidationError` | 输入格式错误 | 使用 Pydantic 验证输入 |
| `OutputParserError` | 模型输出无法解析 | 优化提示词，明确输出格式 |
| `KeyError` | 字典键不存在 | 检查输入数据结构 |
| `TypeError` | 类型不匹配 | 检查参数类型注解 |

### Agent 相关错误

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| Agent 不使用工具 | 工具描述不清楚 | 优化工具的 docstring |
| Agent 循环次数过多 | 系统提示词不明确 | 在系统提示词中限制循环次数 |
| Agent 输出格式错误 | 提示词没有指定格式 | 在提示词中明确输出格式 |

### 记忆相关错误

| 错误 | 原因 | 解决方案 |
|------|------|---------|
| Agent 不记得历史 | 没有传入 config | 确保传入了相同的 thread_id |
| 记忆占用太多内存 | 对话历史太长 | 限制历史长度或使用摘要 |

---

## C. 学习资源

### 官方资源

- [LangChain 文档](https://docs.langchain.com/oss/python/langchain/overview) - 官方文档
- [API 参考](https://reference.langchain.com/python) - 完整的 API 参考
- [LangChain Academy](https://academy.langchain.com/) - 免费课程
- [GitHub 仓库](https://github.com/langchain-ai/langchain) - 源码和示例
- [LangSmith](https://smith.langchain.com/) - 可观测性平台

### 社区资源

- [LangChain Discord](https://discord.gg/langchain) - 官方 Discord 社区
- [LangChain 论坛](https://forum.langchain.com/) - 官方论坛
- [GitHub Discussions](https://github.com/langchain-ai/langchain/discussions) - GitHub 讨论

### 推荐阅读

- [LangChain 博客](https://blog.langchain.dev/) - 官方博客
- [LangChain 案例](https://github.com/langchain-ai/langchain/tree/master/cookbook) - 官方案例

---

## D. 代码模板

### 基础 Agent 模板

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

# 1. 定义工具
@tool
def my_tool(input: str) -> str:
    """工具描述"""
    return f"结果: {input}"

# 2. 创建 Agent
model = init_chat_model("openai:gpt-5.5")
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[my_tool],
    system_prompt="你是一个助手。",
    checkpointer=checkpointer,
)

# 3. 使用
config = {"configurable": {"thread_id": "user-123"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "你好"}]},
    config=config,
)
print(result["messages"][-1].content)
```

### RAG 链模板

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# 1. 创建向量存储
vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

# 2. 定义提示词
prompt = ChatPromptTemplate.from_template("""
基于以下上下文回答问题。

上下文：{context}
问题：{question}
""")

# 3. 格式化函数
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 4. 构建链
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# 5. 使用
answer = rag_chain.invoke("这个文档讲了什么？")
```

### FastAPI 模板

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"

class ChatResponse(BaseModel):
    response: str

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": request.message}]},
        config=config,
    )
    return ChatResponse(response=result["messages"][-1].content)

@app.get("/health")
async def health():
    return {"status": "healthy"}
```

---

## E. 版本兼容性

### LangChain 版本

| 版本 | 发布时间 | 主要变化 |
|------|----------|----------|
| 0.1.x | 2024年初 | 初始版本 |
| 0.2.x | 2024年中 | 性能优化 |
| 0.3.x | 2024年末 | 新功能 |
| 1.x | 2025年 | 稳定版本 |
| 1.3.x | 2026年 | 当前稳定版本（本指南基准） |

### 依赖版本建议

```toml
# pyproject.toml
[project]
dependencies = [
    "langchain>=1.0",
    "langchain-openai>=1.3",
    "langchain-community>=0.3",
    "langgraph>=0.3",
    "langsmith>=0.3",
]
```

---

## 结语

恭喜你完成了这份 LangChain 完全学习指南！

**回顾你学到的**：

1. **基础篇**：消息系统、模型接口、工具系统、Agent
2. **核心篇**：Runnable 协议、提示词、输出解析、记忆系统
3. **进阶篇**：RAG、流式输出、中间件、错误处理
4. **精通篇**：源码导读、实战项目、性能优化、安全最佳实践

**下一步建议**：

1. **动手实践**：完成第十七章的客服系统项目
2. **阅读源码**：重点关注 `langchain_core/runnables/base.py`
3. **构建自己的项目**：选择一个你感兴趣的领域，用 LangChain 实现
4. **加入社区**：在 GitHub 上关注 LangChain，参与讨论

**记住**：LangChain 是工具，解决问题才是目的。不要为了用 LangChain 而用 LangChain——如果简单的方式能解决问题，就用简单的方式。

---

*本指南基于 LangChain v1.3.x 源码编写，共24章，覆盖从入门到精通的完整学习路径。*

*最后更新：2026年*
