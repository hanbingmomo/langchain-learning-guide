# 第十一章：RAG——检索增强生成

[← 目录](../README.md) | [← 上一章](../part2-core/ch10-memory.md)

---

## 开篇引言

LLM 的知识是静态的——它只知道训练数据截止前的世界。它不知道你公司的最新文档，不知道今天的新闻，更不知道你私人笔记里的内容。

**RAG（Retrieval-Augmented Generation）** 解决了这个问题。它的思路很简单：先从知识库中检索相关文档，再让 LLM 基于这些文档回答。

想象一个场景：用户问"我们公司的退货政策是什么？"。没有 RAG，模型只能编造一个答案。有了 RAG，模型可以检索到真实的退货政策文档，然后基于文档内容准确回答。

学完本章，你将能够：
- 理解 RAG 的两种架构（2-Step 和 Agentic）
- 构建完整的 RAG 流水线：文档加载→分块→向量化→检索→生成
- 掌握混合检索和查询改写等高级技巧
- 评估 RAG 系统的效果

**前置知识**：第十章的记忆系统。

---

## 11.1 什么是 RAG？

### 核心问题

```
LLM 的知识限制：
1. 训练数据有截止日期
2. 不知道私有/内部数据
3. 可能产生幻觉（编造事实）
```

### RAG 的解决方案

```
用户问题: "我们公司的退货政策是什么？"
        │
        ▼
┌─────────────────┐
│  检索相关文档    │ ← 从知识库中找到退货政策文档
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LLM 基于文档   │ ← 不是编造，而是基于真实文档回答
│  生成答案       │
└────────┬────────┘
         │
         ▼
"根据公司退货政策，7天内可无理由退货..."
```

### RAG vs 微调 vs 上下文学习

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **RAG** | 实时更新、可追溯、低成本 | 需要向量存储、检索质量影响大 | 知识库问答、文档助手 |
| **微调** | 深度定制、减少提示词 | 成本高、需要训练数据 | 特定领域任务 |
| **上下文学习** | 简单、无需额外配置 | 上下文窗口有限 | 简单任务、few-shot |

---

## 11.2 RAG 的两种架构

### 2-Step RAG（简单可预测）

```
用户问题 → 检索文档 → LLM 生成答案
```

**特点**：
- 流程固定，可预测
- 实现简单
- 适合 FAQ、文档问答

### Agentic RAG（灵活但复杂）

```
用户问题 → Agent 决定是否需要检索
                │
                ├─→ 不需要检索 → 直接回答
                │
                └─→ 需要检索 → 选择检索工具
                                │
                                ├─→ 检索知识库
                                ├─→ 搜索网页
                                └─→ 查询数据库
                                        │
                                        ▼
                                判断是否足够
                                        │
                                        ├─→ 不够 → 继续检索
                                        └─→ 足够 → 生成答案
```

**特点**：
- 灵活，可以处理复杂问题
- 可以使用多种检索工具
- 适合研究助手、多数据源查询

---

## 11.3 完整的 RAG 实现

### 步骤 1：加载文档

```python
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader,
)

# 加载 PDF
loader = PyPDFLoader("document.pdf")
documents = loader.load()
print(f"PDF 共 {len(documents)} 页")

# 加载文本
loader = TextLoader("document.txt")
documents = loader.load()

# 加载 CSV
loader = CSVLoader("data.csv")
documents = loader.load()

# 加载网页
loader = WebBaseLoader("https://example.com/article")
documents = loader.load()
```

### 步骤 2：文档分块

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # 每个块的最大字符数
    chunk_overlap=200,    # 块之间的重叠字符数
    length_function=len,  # 计算长度的函数
    separators=["\n\n", "\n", "。", "！", "？", "，", " "],  # 中文分隔符
)

chunks = splitter.split_documents(documents)
print(f"原始文档: {len(documents)} 个")
print(f"分块后: {len(chunks)} 个")
```

**分块策略**：

| 策略 | 说明 | 适用场景 |
|------|------|----------|
| 固定大小 | 按字符数分割 | 简单文本 |
| 递归分割 | 按分隔符层级分割 | 结构化文本 |
| 语义分割 | 按语义边界分割 | 长文档 |
| 按段落 | 按段落分割 | 文章、报告 |

### 步骤 3：创建向量存储

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embeddings)

# 保存到本地（可选）
vectorstore.save_local("my_vectorstore")

# 从本地加载（可选）
vectorstore = FAISS.load_local("my_vectorstore", embeddings)
```

### 步骤 4：创建检索器

```python
# 基础检索器
retriever = vectorstore.as_retriever(
    search_type="similarity",  # 相似度搜索
    search_kwargs={"k": 3},    # 返回最相关的3个文档
)

# 测试检索
docs = retriever.invoke("什么是 RAG？")
for i, doc in enumerate(docs):
    print(f"--- 文档 {i+1} ---")
    print(doc.page_content[:200])
    print()
```

### 步骤 5：构建 RAG 链

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 提示词模板
prompt = ChatPromptTemplate.from_template("""
你是一个专业的文档助手。请基于以下上下文回答问题。

规则：
1. 只基于提供的上下文回答
2. 如果上下文中没有相关信息，请说"根据现有文档，我无法回答这个问题"
3. 引用文档中的具体内容来支持你的回答

上下文：
{context}

问题：{question}
""")

# 格式化检索到的文档
def format_docs(docs):
    """将文档列表格式化为字符串"""
    return "\n\n".join(f"[文档{i+1}] {doc.page_content}" 
                       for i, doc in enumerate(docs))

# 构建 RAG 链
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# 使用
answer = rag_chain.invoke("这个文档的主要内容是什么？")
print(answer)
```

---

## 11.4 高级 RAG 技巧

### 混合检索（结合关键词和语义搜索）

```python
from langchain_community.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# 关键词检索器（BM25）
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

# 语义检索器（向量搜索）
semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 混合检索（加权融合）
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.3, 0.7],  # 语义搜索权重更高
)

# 测试
docs = ensemble_retriever.invoke("退货政策")
```

### 查询改写（让检索更精准）

```python
from langchain_core.prompts import ChatPromptTemplate

rewrite_prompt = ChatPromptTemplate.from_template("""
请将以下用户问题改写为更适合搜索的形式。

要求：
1. 保留核心意图
2. 去除口语化表达
3. 补充关键术语

原始问题：{question}
改写后的搜索查询：
""")

rewrite_chain = rewrite_prompt | model | StrOutputParser()

# 先改写，再检索
def rewrite_and_retrieve(question):
    rewritten = rewrite_chain.invoke({"question": question})
    print(f"原始问题: {question}")
    print(f"改写后: {rewritten}")
    return retriever.invoke(rewritten)
```

### 多步检索（Refine）

```python
# 场景：初始检索不够精准，需要迭代优化
def refine_retrieval(question, max_iterations=3):
    """多步检索优化"""
    current_query = question
    all_docs = []
    
    for i in range(max_iterations):
        # 检索
        docs = retriever.invoke(current_query)
        all_docs.extend(docs)
        
        # 判断是否需要继续检索
        judge_prompt = ChatPromptTemplate.from_template("""
基于以下问题和已检索的文档，判断是否还需要更多信息。

问题：{question}
已检索文档数量：{doc_count}

如果信息足够，回答"足够"。如果不够，给出改进后的搜索查询。
""")
        
        judge_chain = judge_prompt | model | StrOutputParser()
        result = judge_chain.invoke({
            "question": question,
            "doc_count": len(all_docs),
        })
        
        if "足够" in result:
            break
        else:
            current_query = result
    
    return all_docs
```

### 上下文压缩（减少噪音）

```python
from langchain_community.retrievers import ContextualCompressionRetriever
from langchain_community.retrievers.document_compressors import LLMChainExtractor

# 压缩器：只保留与问题相关的部分
compressor = LLMChainExtractor.from_llm(model)

# 压缩检索器
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever,
)

# 测试
docs = compression_retriever.invoke("退货政策")
# 每个文档只包含与退货相关的内容
```

---

## 11.5 向量存储对比

| 向量存储 | 特点 | 适用场景 |
|----------|------|----------|
| **FAISS** | 本地、快速、免费 | 开发、小规模 |
| **Chroma** | 本地、简单 | 原型开发 |
| **Pinecone** | 云服务、可扩展 | 生产环境 |
| **Weaviate** | 开源、功能丰富 | 复杂查询 |
| **Milvus** | 开源、高性能 | 大规模数据 |

---

## 11.6 评估 RAG 系统

### 评估指标

```python
# 1. 检索质量
# - 召回率（Recall）：相关文档是否被检索到
# - 精确率（Precision）：检索到的文档是否相关

# 2. 生成质量
# - 忠实度（Faithfulness）：答案是否基于检索到的文档
# - 相关性（Relevancy）：答案是否回答了用户的问题

# 3. 端到端质量
# - 回答正确性：答案是否正确
```

### 简单评估方法

```python
def evaluate_rag(rag_chain, test_cases):
    """简单评估 RAG 系统"""
    results = []
    
    for case in test_cases:
        question = case["question"]
        expected = case["expected_answer"]
        
        # 生成答案
        answer = rag_chain.invoke(question)
        
        # 简单评估（实际项目中使用 LLM 评估）
        results.append({
            "question": question,
            "expected": expected,
            "actual": answer,
            "match": expected in answer or answer in expected,
        })
    
    # 统计
    accuracy = sum(r["match"] for r in results) / len(results)
    print(f"准确率: {accuracy:.2%}")
    
    return results
```

---

## 常见错误与排查

### 错误 1：分块大小不合适

```python
# ❌ 块太大：检索到的内容太多噪音
splitter = RecursiveCharacterTextSplitter(chunk_size=5000)

# ❌ 块太小：丢失上下文
splitter = RecursiveCharacterTextSplitter(chunk_size=100)

# ✅ 合适的块大小（根据文档类型调整）
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,    # 一般文档
    chunk_overlap=200,  # 保留上下文
)
```

### 错误 2：检索结果不相关

```python
# ❌ 只用语义搜索，可能遗漏关键词匹配
retriever = vectorstore.as_retriever(search_type="similarity")

# ✅ 使用混合检索
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.3, 0.7],
)
```

### 错误 3：生成答案时幻觉

```python
# ❌ 提示词没有限制回答范围
prompt = ChatPromptTemplate.from_template("回答：{question}")

# ✅ 明确要求基于上下文回答
prompt = ChatPromptTemplate.from_template("""
基于以下上下文回答问题。
如果上下文中没有相关信息，请说"我不知道"。

上下文：{context}
问题：{question}
""")
```

---

## 实战练习

### 练习 1：基础 RAG（简单）

构建一个简单的文档问答系统，加载一个文本文件，回答关于文件内容的问题。

### 练习 2：多文档 RAG（中等）

构建一个支持多种文档格式（PDF、TXT、CSV）的 RAG 系统。

### 练习 3：高级 RAG（挑战）

构建一个包含以下功能的高级 RAG 系统：
1. 混合检索
2. 查询改写
3. 上下文压缩
4. 评估指标

---

## 本章小结

**你学到了**：

- RAG 通过检索+生成解决 LLM 知识静态的问题
- 2-Step RAG 简单可预测，Agentic RAG 灵活但复杂
- 完整的 RAG 流水线：文档加载→分块→向量化→检索→生成
- 混合检索、查询改写、上下文压缩等高级技巧
- 评估 RAG 系统的指标和方法

**下一步**：

→ [下一章：流式输出](ch12-streaming.md)

学习如何让 Agent 实时输出，提升用户体验。

---

*下一章：[流式输出 →](ch12-streaming.md)*
