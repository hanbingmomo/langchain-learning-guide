# 第七章：Runnable 协议——LangChain 的灵魂

[← 目录](../README.md) | [← 上一章](../part1-basics/ch06-agents.md)

---

## 开篇引言

在第一部分，你学会了消息、模型、工具、Agent。它们都是 LangChain 的组件，但你知道它们为什么能自由组合吗？

答案就是 **Runnable 协议**——LangChain 最核心的抽象。它是连接所有组件的"通用语言"。

想象一个场景：你正在构建一个处理管道。数据从一端流入，经过提示词模板填充、模型推理、结果解析，最后输出。这个管道的每一节都是一个"黑盒"，它们遵循相同的输入输出协议。

学完本章，你将能够：
- 理解 Runnable 协议的核心思想
- 熟练使用管道操作符 `|` 组合组件
- 掌握 RunnableParallel、RunnablePassthrough、RunnableLambda 等核心工具
- 构建复杂的处理管道
- 使用 batch 进行批量处理

**前置知识**：第六章的 Agent。

---

## 7.1 什么是 Runnable？

### 一句话定义

Runnable 是 LangChain 所有组件的**统一接口**。模型、工具、解析器、链——它们都实现同一个接口，因此可以自由组合。

```python
# 所有组件都有这些方法
component.invoke(input)       # 同步调用
component.ainvoke(input)      # 异步调用
component.stream(input)       # 流式输出
component.batch(inputs)       # 批量调用
```

**为什么这很重要？**

因为这意味着所有组件可以**自由组合**。模型可以接在提示词后面，提示词可以接在解析器后面——它们都遵循相同的协议。

### 类比：乐高积木

```
Runnable = 乐高积木的标准接口

每个组件都是一个"黑盒"：
输入 → 处理 → 输出

只要遵循相同的接口，就可以自由拼接：
组件A → 组件B → 组件C → ...
```

---

## 7.2 管道操作符 `|`

LangChain 用 `|` 运算符组合组件，就像 Unix 管道一样。

### 基础用法

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

# 创建组件
prompt = ChatPromptTemplate.from_template(
    "用一句话解释什么是{topic}"
)
model = init_chat_model("openai:gpt-5.5")
parser = StrOutputParser()

# 用 | 组合成链
chain = prompt | model | parser

# 调用链
result = chain.invoke({"topic": "装饰器"})
print(result)  # 直接得到字符串结果
```

**数据流**：

```
{"topic": "装饰器"}
    │
    ▼
prompt (ChatPromptTemplate)
    │ 输出: [SystemMessage(content="用一句话解释什么是装饰器")]
    ▼
model (ChatOpenAI)
    │ 输出: AIMessage(content="装饰器是...")
    ▼
parser (StrOutputParser)
    │ 输出: "装饰器是..."
    ▼
最终结果: "装饰器是..."
```

### 管道的类型推断

```python
# 链的类型是 Runnable
chain = prompt | model | parser
print(type(chain))  # <class 'langchain_core.runnables.passthrough.RunnableSequence'>
```

### 管道的组合规则

```python
# ✅ 正确：输入输出类型匹配
prompt | model | parser
# dict → ChatPromptTemplate → AIMessage → StrOutputParser → str

# ❌ 错误：类型不匹配
parser | prompt  # parser 输出 str，prompt 期望 dict
```

---

## 7.3 并行执行 RunnableParallel

有时候你需要同时执行多个任务，然后将结果合并。

### 使用 RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

# 并行执行两个任务
parallel_chain = RunnableParallel(
    joke=ChatPromptTemplate.from_template("讲一个关于{topic}的笑话") | model | parser,
    poem=ChatPromptTemplate.from_template("写一首关于{topic}的诗") | model | parser,
)

# 同时得到笑话和诗
result = parallel_chain.invoke({"topic": "猫"})
print(result["joke"])  # 笑话
print(result["poem"])  # 诗
```

**数据流**：

```
{"topic": "猫"}
    │
    ├──────────────────────┐
    ▼                      ▼
    joke chain             poem chain
    (并行执行)              (并行执行)
    │                      │
    ▼                      ▼
{"joke": "笑话内容", "poem": "诗内容"}
```

### 使用字面量语法（更简洁）

```python
chain = prompt | model | {
    "joke": prompt_joke | model | parser,
    "poem": prompt_poem | model | parser,
}
```

### 实际应用场景

```python
# 场景：同时生成中文和英文翻译
parallel_chain = RunnableParallel(
    zh=ChatPromptTemplate.from_template("将以下内容翻译成中文：{text}") | model | parser,
    en=ChatPromptTemplate.from_template("Translate to English: {text}") | model | parser,
)

result = parallel_chain.invoke({"text": "LangChain是一个强大的AI开发框架"})
print(result["zh"])  # 中文翻译
print(result["en"])  # 英文翻译
```

---

## 7.4 RunnablePassthrough 和 RunnableLambda

### RunnablePassthrough：原样传递

当你需要在链中保留原始输入时使用。

```python
from langchain_core.runnables import RunnablePassthrough

# 场景：保留原始问题，同时生成答案
chain = RunnablePassthrough() | model | parser

# 输入会被原样传递
result = chain.invoke("什么是AI？")
```

### 实际应用：RAG 中保留原始问题

```python
# 在 RAG 中，我们需要同时保留原始问题和检索结果
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | parser
)

# 这样 prompt 可以同时访问 {context} 和 {question}
```

### RunnableLambda：包装普通函数

将普通函数包装成 Runnable，使其可以参与管道。

```python
from langchain_core.runnables import RunnableLambda

def process_text(text: str) -> str:
    """处理文本"""
    return text.upper()

chain = RunnableLambda(process_text) | model | parser
```

### 更复杂的例子

```python
# 场景：对检索结果进行后处理
def format_docs(docs):
    """格式化文档列表"""
    return "\n\n".join(doc.page_content for doc in docs)

def filter_docs(docs, keyword):
    """过滤包含关键词的文档"""
    return [doc for doc in docs if keyword in doc.page_content]

# 构建链
chain = (
    {"context": retriever | RunnableLambda(lambda docs: filter_docs(docs, "AI")) | format_docs,
     "question": RunnablePassthrough()}
    | prompt
    | model
    | parser
)
```

---

## 7.5 Runnable 的高级特性

### 重试机制

```python
from langchain_core.runnables import RunnablePassthrough

# 自动重试
chain = prompt | model.with_retry(stop_after_attempt=3) | parser
```

### 超时控制

```python
# 设置超时
chain = prompt | model.with_timeout(30) | parser
```

### 批量处理

```python
# 批量处理多个输入
results = chain.batch([
    {"topic": "装饰器"},
    {"topic": "生成器"},
    {"topic": "上下文管理器"},
])
# results 是一个列表，包含三个结果
```

### 异步支持

```python
# 异步调用
result = await chain.ainvoke({"topic": "装饰器"})

# 异步批量
results = await chain.abatch([
    {"topic": "装饰器"},
    {"topic": "生成器"},
])
```

---

## 7.6 实战：构建一个完整的 RAG 链

让我们构建一个完整的 RAG（检索增强生成）链，展示 Runnable 的威力。

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# 1. 加载文档
loader = TextLoader("my_document.txt")
documents = loader.load()

# 2. 分块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(documents)

# 3. 创建向量存储
vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

# 4. 定义提示词
prompt = ChatPromptTemplate.from_template("""
基于以下上下文回答问题。如果上下文中没有相关信息，请说"我不知道"。

上下文：
{context}

问题：{question}
""")

# 5. 定义格式化函数
def format_docs(docs):
    """将文档列表格式化为字符串"""
    return "\n\n".join(doc.page_content for doc in docs)

# 6. 构建 RAG 链
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# 7. 使用
answer = rag_chain.invoke("这个文档讲了什么？")
print(answer)
```

**这个例子展示了 Runnable 的威力**：
- `retriever` 是一个 Runnable
- `format_docs` 通过 `|` 连接
- `prompt`、`model`、`parser` 都是 Runnable
- 整个链自动支持 `invoke`、`stream`、`batch`

---

## 常见错误与排查

### 错误 1：类型不匹配

```python
# ❌ 错误：parser 输出 str，prompt 期望 dict
chain = parser | prompt  # 类型不匹配

# ✅ 正确：确保输入输出类型匹配
chain = prompt | model | parser
```

### 错误 2：忘记导入

```python
# ❌ 错误：没有导入 RunnablePassthrough
chain = {"context": retriever} | prompt

# ✅ 正确：导入并使用
from langchain_core.runnables import RunnablePassthrough
chain = {"context": retriever, "question": RunnablePassthrough()} | prompt
```

### 错误 3：异步调用错误

```python
# ❌ 错误：在同步代码中使用异步调用
result = await chain.ainvoke(input)

# ✅ 正确：使用同步调用
result = chain.invoke(input)
```

---

## 实战练习

### 练习 1：基础管道（简单）

构建一个管道，将输入文本转换为大写，然后统计字数。

### 练习 2：并行生成（中等）

构建一个并行链，同时生成三个不同风格的标题（正式、幽默、创意）。

### 练习 3：复杂 RAG（挑战）

构建一个完整的 RAG 系统，包含：
1. 文档加载和分块
2. 向量存储和检索
3. 查询改写
4. 多步推理

---

## 本章小结

**你学到了**：

- Runnable 是 LangChain 所有组件的统一接口
- 管道操作符 `|` 可以自由组合组件
- RunnableParallel 支持并行执行
- RunnablePassthrough 保留原始输入
- RunnableLambda 将普通函数包装成 Runnable
- 支持重试、超时、批量处理、异步

**下一步**：

→ [下一章：提示词模板](ch08-prompts.md)

深入学习如何设计有效的提示词。

---

*下一章：[提示词模板 →](ch08-prompts.md)*
