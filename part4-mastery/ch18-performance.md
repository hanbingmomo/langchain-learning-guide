# 第十八章：性能优化

[← 目录](../README.md) | [← 上一章](ch17-project.md)

---

## 开篇引言

当你的 LangChain 应用从原型走向生产时，性能就成了关键问题。用户不会等待 10 秒才看到回答，批量处理 1000 条数据不能花一整天。

这一章，我们将学习如何优化 LangChain 应用的性能，让它更快、更省、更可靠。

学完本章，你将能够：
- 使用批量处理提升吞吐量
- 使用并行执行减少延迟
- 使用缓存避免重复调用
- 使用异步处理提升并发能力

**前置知识**：第十七章的实战项目。

---

## 18.1 批量处理

### 基本用法

```python
# ❌ 低效：逐个处理
questions = ["问题1", "问题2", "问题3", ...]
results = []
for question in questions:
    result = chain.invoke({"question": question})
    results.append(result)
# 耗时：100 个问题 × 1 秒 = 100 秒

# ✅ 高效：批量处理
results = chain.batch([
    {"question": "问题1"},
    {"question": "问题2"},
    {"question": "问题3"},
])
# 耗时：约 10 秒（并行处理）
```

### 性能对比

```
逐个处理：100 个问题 × 1 秒 = 100 秒
批量处理：100 个问题 ÷ 10 并发 = 10 秒
提升：10 倍
```

### 控制批量大小

```python
# 控制批量大小，避免超过 API 限制
results = chain.batch(
    inputs,
    batch_size=10,  # 每批 10 个
    max_concurrency=5,  # 最多 5 个并发
)
```

---

## 18.2 并行执行

### 使用 RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

# 并行执行多个任务
parallel = RunnableParallel(
    task1=chain1,
    task2=chain2,
    task3=chain3,
)

# 三个任务并行执行
result = parallel.invoke(input)
# 耗时：取最慢任务的时间，而不是三个任务之和
```

### 实际应用场景

```python
# 场景：同时获取多个数据源
parallel_chain = RunnableParallel(
    weather=get_weather_chain,
    news=get_news_chain,
    stocks=get_stocks_chain,
)

# 并行获取
result = parallel_chain.invoke({"city": "北京"})
# result = {"weather": "...", "news": "...", "stocks": "..."}
```

---

## 18.3 缓存

### 基本用法

```python
from langchain_core.globals import set_llm_cache

# 使用 SQLite 缓存
from langchain_community.cache import SQLiteCache
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# 相同的调用会直接返回缓存结果
result1 = chain.invoke({"question": "什么是装饰器？"})  # 调用 API
result2 = chain.invoke({"question": "什么是装饰器？"})  # 直接返回缓存
```

### 缓存策略

```python
# 1. 内存缓存（最快，重启丢失）
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache
set_llm_cache(InMemoryCache())

# 2. SQLite 缓存（持久化）
from langchain_community.cache import SQLiteCache
set_llm_cache(SQLiteCache(database_path=".langchain.db"))

# 3. Redis 缓存（分布式）
from langchain_community.cache import RedisCache
set_llm_cache(RedisCache(redis_url="redis://localhost:6379"))
```

### 缓存的适用场景

| 场景 | 是否适合缓存 |
|------|-------------|
| 相同的查询 | ✅ 适合 |
| 实时数据 | ❌ 不适合 |
| 个性化回答 | ❌ 不适合 |
| 批量处理 | ✅ 适合 |

---

## 18.4 异步处理

### 基本用法

```python
import asyncio

# 异步调用
async def process_async():
    tasks = [chain.ainvoke(q) for q in questions]
    results = await asyncio.gather(*tasks)
    return results

# 运行
results = asyncio.run(process_async())
```

### 异步批量处理

```python
import asyncio

async def batch_async(chain, inputs, max_concurrency=10):
    """异步批量处理"""
    semaphore = asyncio.Semaphore(max_concurrency)
    
    async def process_one(input_data):
        async with semaphore:
            return await chain.ainvoke(input_data)
    
    tasks = [process_one(input_data) for input_data in inputs]
    return await asyncio.gather(*tasks)

# 使用
results = asyncio.run(batch_async(chain, inputs))
```

### FastAPI 中的异步

```python
from fastapi import FastAPI

app = FastAPI()

@app.post("/chat")
async def chat(request: ChatRequest):
    """异步聊天接口"""
    result = await chain.ainvoke({"question": request.message})
    return {"response": result}
```

---

## 18.5 模型选择优化

### 选择合适的模型

```python
# 简单任务：使用小模型
simple_model = init_chat_model("openai:gpt-4o-mini")

# 复杂任务：使用大模型
complex_model = init_chat_model("openai:gpt-5.5")

# 根据任务复杂度选择
def select_model(task_complexity: str):
    if task_complexity == "simple":
        return simple_model
    else:
        return complex_model
```

### 调整模型参数

```python
# 降低 temperature 减少随机性（更快）
model = init_chat_model(
    "openai:gpt-5.5",
    temperature=0,  # 确定性输出
    max_tokens=100,  # 限制输出长度
)

# 使用 streaming 提升感知速度
for chunk in model.stream("你好"):
    print(chunk.content, end="", flush=True)
```

---

## 18.6 向量存储优化

### 选择合适的向量存储

```python
# 开发环境：FAISS（本地、快速）
from langchain_community.vectorstores import FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# 生产环境：Pinecone（云服务、可扩展）
from langchain_community.vectorstores import Pinecone
vectorstore = Pinecone.from_documents(docs, embeddings, index_name="my-index")
```

### 优化检索参数

```python
# 调整检索数量
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3,  # 返回 3 个最相关文档
        "score_threshold": 0.7,  # 相似度阈值
    },
)
```

---

## 18.7 性能监控

### 监控指标

```python
import time
from langchain_core.callbacks import BaseCallbackHandler

class PerformanceMonitor(BaseCallbackHandler):
    def __init__(self):
        self.metrics = {
            "total_calls": 0,
            "total_duration": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.start_time = time.time()
        self.metrics["total_calls"] += 1
    
    def on_llm_end(self, response, **kwargs):
        duration = time.time() - self.start_time
        self.metrics["total_duration"] += duration
    
    def get_metrics(self):
        return self.metrics

# 使用
monitor = PerformanceMonitor()
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "你好"}]},
    config={"callbacks": [monitor]},
)
```

### 性能分析

```python
def analyze_performance(monitor):
    """分析性能"""
    metrics = monitor.get_metrics()
    
    avg_duration = metrics["total_duration"] / metrics["total_calls"]
    print(f"总调用次数: {metrics['total_calls']}")
    print(f"平均延迟: {avg_duration:.2f}秒")
    print(f"总耗时: {metrics['total_duration']:.2f}秒")
```

---

## 常见错误与排查

### 错误 1：批量处理超时

```python
# ❌ 问题：批量太大，超过 API 限制
results = chain.batch(inputs)  # 1000 个输入

# ✅ 解决：控制批量大小
results = chain.batch(inputs, batch_size=10)
```

### 错误 2：缓存导致数据过期

```python
# ❌ 问题：缓存了实时数据
set_llm_cache(SQLiteCache(database_path=".langchain.db"))
result = chain.invoke({"question": "今天天气怎么样？"})  # 缓存了

# ✅ 解决：对实时数据禁用缓存
# 方法1：使用不同的链
# 方法2：在缓存键中加入时间戳
```

### 错误 3：异步调用错误

```python
# ❌ 问题：在同步代码中使用异步
results = asyncio.run(chain.ainvoke(input))  # 可能有问题

# ✅ 正确：在异步上下文中使用
async def main():
    results = await chain.ainvoke(input)

asyncio.run(main())
```

---

## 实战练习

### 练习 1：批量处理（简单）

将 100 个问题批量处理，对比逐个处理的性能差异。

### 练习 2：缓存策略（中等）

实现一个缓存策略，对相同查询直接返回缓存结果。

### 练习 3：完整的性能优化（挑战）

对一个完整的 LangChain 应用进行性能优化，包含：
1. 批量处理
2. 缓存
3. 异步
4. 模型选择
5. 性能监控

---

## 本章小结

**你学到了**：

- 批量处理可以显著提升吞吐量
- 并行执行可以减少延迟
- 缓存可以避免重复调用
- 异步处理可以提升并发能力
- 选择合适的模型和参数很重要

**下一步**：

→ [下一章：安全与最佳实践](ch19-security.md)

学习如何安全地使用 LangChain。

---

*下一章：[安全与最佳实践 →](ch19-security.md)*
