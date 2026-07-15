# 第十六章：源码导读

[← 目录](../README.md) | [← 上一章](../part3-advanced/ch15-debugging.md)

---

## 开篇引言

前面 15 章，你学会了如何使用 LangChain。这一章，我们深入源码，理解它是如何工作的。

理解源码不是为了"炫技"，而是为了：
- 遇到问题时能自己排查
- 需要定制时能知道从哪里入手
- 评估一个框架是否值得信赖

想象一个场景：你的 Agent 在生产环境中偶尔会返回空结果。你查看文档没有找到答案，查看 GitHub issues 也没有类似的问题。这时候，阅读源码就是最后的手段。

学完本章，你将能够：
- 理解 LangChain 的项目结构和模块划分
- 掌握核心类的继承关系
- 理解 Runnable 的核心实现
- 知道关键代码的位置

**前置知识**：第十五章的调试与可观测性。

---

## 16.1 项目结构

### 整体架构

```
langchain/
├── libs/
│   ├── core/                          # langchain-core（核心抽象层）
│   ├── langchain_v1/                  # langchain (v1，实现层)
│   ├── partners/                      # 第三方集成
│   ├── text-splitters/                # 文本分块
│   ├── standard-tests/                # 标准测试
│   └── model-profiles/                # 模型配置
```

### 核心模块详解

```
langchain_core/
├── messages/              # 消息系统
│   ├── base.py            # BaseMessage（518行）
│   ├── ai.py              # AIMessage
│   ├── human.py           # HumanMessage
│   ├── system.py          # SystemMessage
│   └── tool.py            # ToolMessage
│
├── runnables/             # Runnable 框架（核心）
│   ├── base.py            # Runnable 基类（6713行！）
│   ├── config.py          # 配置系统
│   ├── passthrough.py     # RunnablePassthrough
│   ├── router.py          # 路由器
│   └── graph.py           # 可视化
│
├── tools/                 # 工具系统
│   ├── base.py            # BaseTool（1711行）
│   └── convert.py         # @tool 装饰器
│
├── output_parsers/        # 输出解析器
├── prompts/               # 提示词模板
├── embeddings/            # 嵌入接口
└── vectorstores/          # 向量存储接口
```

### 实现层模块

```
langchain/
├── agents/                # Agent 实现
│   └── factory.py         # create_agent
│
├── chat_models/           # 模型初始化
│   └── base.py            # init_chat_model
│
├── tools/                 # 工具转换
└── ...
```

---

## 16.2 核心类继承关系

### 继承树

```
Serializable (Pydantic)
  └── Runnable[Input, Output] (ABC)
        │
        ├── BaseLanguageModel
        │     └── BaseChatModel
        │           ├── ChatOpenAI
        │           ├── ChatAnthropic
        │           └── ChatGoogleGenerativeAI
        │
        ├── BaseTool
        │     ├── StructuredTool
        │     └── Tool
        │
        ├── BaseOutputParser
        │     ├── StrOutputParser
        │     ├── JsonOutputParser
        │     └── PydanticOutputParser
        │
        └── BasePromptTemplate
              ├── ChatPromptTemplate
              └── PromptTemplate
```

### 关键接口

```python
# 所有 Runnable 都实现这个接口
class Runnable(ABC, Generic[Input, Output]):
    """可调用、可批处理、可流式、可组合的工作单元"""
    
    @abstractmethod
    def invoke(self, input: Input, config: RunnableConfig = None) -> Output:
        """同步调用"""
        ...
    
    def batch(self, inputs: list[Input], ...) -> list[Output]:
        """批量调用"""
        ...
    
    def stream(self, input: Input, ...) -> Iterator[Output]:
        """流式输出"""
        ...
    
    def __or__(self, other: Runnable) -> RunnableSequence:
        """支持 | 运算符"""
        ...
```

---

## 16.3 Runnable 的核心实现

### `langchain_core/runnables/base.py`

这是整个框架的核心，6713 行代码定义了：

```python
class Runnable(ABC, Generic[Input, Output]):
    """可调用、可批处理、可流式、可组合的工作单元"""

    @abstractmethod
    def invoke(self, input: Input, config: RunnableConfig = None) -> Output:
        """同步调用"""
        ...

    def batch(self, inputs: list[Input], ...) -> list[Output]:
        """批量调用（默认用线程池并行执行 invoke）"""
        ...

    def stream(self, input: Input, ...) -> Iterator[Output]:
        """流式输出"""
        ...

    def __or__(self, other: Runnable) -> RunnableSequence:
        """支持 | 运算符"""
        ...

    def with_retry(self, **kwargs) -> RunnableWithRetry:
        """添加重试"""
        ...

    def with_fallbacks(self, fallbacks: list) -> RunnableWithFallbacks:
        """添加降级"""
        ...
```

### 设计模式

| 模式 | 说明 | 应用位置 |
|------|------|----------|
| **模板方法** | 子类只需实现 `_invoke`，框架处理配置、回调、错误处理 | 所有 Runnable |
| **组合模式** | 所有 Runnable 可以自由组合 | `__or__` 运算符 |
| **装饰器模式** | `with_retry`、`with_fallbacks` 返回新的 Runnable | 中间件系统 |

### 管道操作符的实现

```python
class RunnableSequence(Runnable):
    """管道序列"""
    
    def __init__(self, *steps: Runnable):
        self.steps = steps
    
    def invoke(self, input, config=None):
        """依次执行每个步骤"""
        result = input
        for step in self.steps:
            result = step.invoke(result, config)
        return result

def __or__(self, other: Runnable) -> RunnableSequence:
    """重载 | 运算符"""
    return RunnableSequence(self, other)
```

---

## 16.4 消息系统的实现

### `langchain_core/messages/base.py`

```python
class BaseMessage(Serializable):
    """消息基类"""
    
    content: Union[str, list[Union[str, dict]]]
    type: str
    
    def __add__(self, other):
        """支持消息拼接"""
        if isinstance(other, BaseMessage):
            return [self, other]
        raise ValueError(...)
    
    def pretty_print(self):
        """美化打印"""
        ...
```

### 消息类型

```python
class AIMessage(BaseMessage):
    """AI 消息"""
    type: str = "ai"
    tool_calls: list[ToolCall] = []
    invalid_tool_calls: list[ToolCall] = []

class HumanMessage(BaseMessage):
    """用户消息"""
    type: str = "human"

class SystemMessage(BaseMessage):
    """系统消息"""
    type: str = "system"

class ToolMessage(BaseMessage):
    """工具消息"""
    type: str = "tool"
    tool_call_id: str
    name: str = ""
```

---

## 16.5 工具系统的实现

### `langchain_core/tools/base.py`

```python
class BaseTool(Runnable[dict, Any], ABC):
    """工具基类"""
    
    name: str
    description: str
    args_schema: type[BaseModel]
    
    @abstractmethod
    def _run(self, *args, **kwargs) -> Any:
        """同步执行"""
        ...
    
    async def _arun(self, *args, **kwargs) -> Any:
        """异步执行（可选）"""
        raise NotImplementedError(...)
    
    def invoke(self, input, config=None):
        """执行工具"""
        return self._run(**input)
```

### `@tool` 装饰器

```python
def tool(func=None, *, args_schema=None, return_direct=False):
    """将函数转换为工具"""
    
    def decorator(func):
        # 从函数签名生成 args_schema
        schema = create_schema_from_function(func)
        
        return StructuredTool(
            name=func.__name__,
            description=func.__doc__,
            args_schema=schema,
            func=func,
            return_direct=return_direct,
        )
    
    if func is not None:
        return decorator(func)
    return decorator
```

---

## 16.6 Agent 的实现

### `langchain/agents/factory.py`

```python
def create_agent(
    model,
    tools,
    system_prompt="",
    checkpointer=None,
):
    """创建 Agent 的工厂函数"""
    
    # 1. 初始化模型
    if isinstance(model, str):
        model = init_chat_model(model)
    
    # 2. 转换工具
    converted_tools = [convert_to_langchain_tool(t) for t in tools]
    
    # 3. 构建提示词
    prompt = build_prompt(system_prompt, converted_tools)
    
    # 4. 构建 Agent 图
    agent = build_agent_graph(
        model=model,
        tools=converted_tools,
        prompt=prompt,
        checkpointer=checkpointer,
    )
    
    return agent
```

---

## 16.7 如何阅读 LangChain 源码

### 推荐的阅读顺序

```
1. 从简单的开始
   messages/base.py → messages/ai.py → messages/human.py
        ↓
2. 理解核心抽象
   runnables/base.py（先看接口定义，再看实现）
        ↓
3. 理解工具系统
   tools/base.py → tools/convert.py
        ↓
4. 理解 Agent
   agents/factory.py
```

### 调试技巧

```python
# 1. 使用 pdb 调试
import pdb; pdb.set_trace()

# 2. 使用 langchain.debug = True
import langchain
langchain.debug = True

# 3. 使用 print 追踪
def invoke_with_debug(self, input, config=None):
    print(f"输入: {input}")
    result = self._invoke(input, config)
    print(f"输出: {result}")
    return result
```

---

## 常见错误与排查

### 错误 1：找不到源码

```python
# ❌ 问题：不知道源码在哪里
# ✅ 解决：使用 IDE 的跳转功能
# 或者使用命令行：
python -c "import langchain_core; print(langchain_core.__file__)"
```

### 错误 2：源码太复杂

```python
# ❌ 问题：runnables/base.py 有 6713 行，看不完
# ✅ 解决：先看接口定义，忽略实现细节
# 只关注：
# - 类的公开方法
# - 方法的参数和返回值
# - 关键的设计模式
```

### 错误 3：版本不一致

```python
# ❌ 问题：文档说的功能在源码里找不到
# ✅ 解决：检查版本号
import langchain_core
print(langchain_core.__version__)
```

---

## 实战练习

### 练习 1：探索源码（简单）

使用 IDE 跳转功能，查看 `ChatPromptTemplate` 的源码实现。

### 练习 2：理解 Runnable（中等）

阅读 `langchain_core/runnables/base.py`，理解 `RunnableSequence` 的实现。

### 练习 3：自定义 Runnable（挑战）

基于对源码的理解，实现一个自定义的 Runnable。

---

## 本章小结

**你学到了**：

- LangChain 的项目结构和模块划分
- 核心类的继承关系
- Runnable 的核心实现和设计模式
- 消息系统、工具系统、Agent 的实现原理
- 如何高效阅读 LangChain 源码

**下一步**：

→ [下一章：实战项目](ch17-project.md)

将所学知识应用到一个完整的项目中。

---

*下一章：[实战项目 →](ch17-project.md)*
