# 第二十四章：生产部署与运维

[← 目录](../README.md) | [← 上一章](ch23-evaluation.md)

---

## 开篇引言

让你的 LangChain 应用"跑通 demo"只是第一步。真正的挑战在把它放进生产环境：

> 它要 **7×24 小时稳定可用**、**被真实的流量冲击**、**有人盯着它的成本和错误率**、**某天凌晨三点报警把你叫醒**。

本地脚本和线上服务的差异，不只在于"有没有 `if __name__ == '__main__'`"，而在于一整套工程能力：架构选型、容器化、可观测性、成本控制、安全防护。

这一章，我们站在"上线"的视角，把 LangChain 应用从 Notebook 推向生产环境。学完本章，你将能够：

- 根据业务规模选择合适的部署架构（单体 / 微服务 / Serverless / 混合）
- 用 Docker 与 Docker Compose 容器化你的应用，并了解 Kubernetes 的角色
- 接入 LangSmith 与 OpenTelemetry，构建追踪与自定义指标
- 通过模型路由、缓存、批处理三大手段优化成本
- 落实 API Key 管理、输入过滤与输出审核的安全基线
- 动手部署一个 RAG 服务，并配上监控与告警

**前置知识**：第十一章的 RAG、第十五章的 LangSmith 追踪、第十九章的安全与最佳实践、第二十三章的评估。

> **本章代码示例约定**：基于 Python 3.14+，依赖 `langchain` / `langchain-openai` / `langsmith` / `fastapi` / `opentelemetry` 等生产级工具。模型名以示例形式给出，请以各厂商官方文档的最新 GA 模型为准。

---

## 24.1 部署架构设计

部署前最先要回答的问题是：**把应用拆成几块、每块怎么跑？** 架构没有绝对好坏，只有是否契合你当前的团队规模、流量特征和迭代速度。

### 24.1.1 单体架构（Monolith）

所有逻辑——接口、检索、链、模型调用——打包在一个进程 / 一个服务里。

```mermaid
flowchart LR
    U[用户 / 前端] -->|HTTP| A[单体服务]
    A -->|检索| V[(向量库)]
    A -->|调用| LLM[LLM API]
    A -->|追踪| LS[LangSmith]
```

**优点**：开发简单、部署一个镜像即可、调试链路短。
**缺点**：一个模块拖慢整体、扩缩容只能整体扩、团队大了容易耦合。

**适用**：早期验证、MVP、流量平稳的 internal 工具。

### 24.1.2 微服务架构（Microservices）

按能力拆分：网关、RAG 检索服务、Agent 决策服务、模型网关各自独立部署。

```mermaid
flowchart LR
    U[用户] --> GW[API 网关]
    GW --> RET[RAG 检索服务]
    GW --> AG[Agent 服务]
    GW --> MG[模型网关 / 路由]
    RET --> V[(向量库)]
    MG --> LLM[LLM API]
    RET --> MG
    AG --> MG
    GW --> LS[LangSmith / OTel]
```

**优点**：独立扩缩容、团队并行、故障隔离。
**缺点**：运维复杂度陡增、跨服务追踪与一致性更难、需要服务网格 / 配置中心。

**适用**：多团队、流量差异大（检索便宜、生成贵）、需要灰度与独立发布的场景。

### 24.1.3 无服务器架构（Serverless）

把应用部署为函数（如 AWS Lambda、Cloudflare Workers、Cloud Run），按请求计费、自动伸缩到零。

```mermaid
flowchart LR
    U[用户] --> API[API 网关 / 函数触发器]
    API --> FN[函数实例 自动伸缩]
    FN --> V[(托管向量库)]
    FN --> LLM[LLM API]
    FN --> LS[LangSmith]
```

**优点**：零流量零成本、无需管服务器、弹性极强。
**缺点**：冷启动延迟（LLM 应用尤其敏感）、执行时长上限、长链路调试困难、需要无状态设计。

**适用**：流量波动大、请求短、对冷启动可容忍的轻量场景。可通过"预热"与"保活实例"缓解冷启动。

### 24.1.4 混合架构（Hybrid）

现实中多数生产系统是混合的：**常驻服务**承载稳态流量，**Serverless 函数**承接突发 / 批处理。

```mermaid
flowchart LR
    U[用户] --> LB[负载均衡]
    LB --> SVC[常驻服务 Pod 稳态流量]
    LB --> FN[Serverless 函数 突发 / 批处理]
    SVC --> MG[模型网关]
    FN --> MG
    MG --> LLM[LLM API]
    SVC --> V[(向量库)]
    FN --> Q[任务队列]
    Q --> W[Worker 批处理]
```

> **核心思想**：没有"银弹架构"。先单体快速上线，用指标驱动演进——当某条链路成为瓶颈或团队开始互相阻塞时，再把那一块拆出去。

---

## 24.2 容器化部署

容器化是生产部署的事实标准：把代码、依赖、运行环境打包成不可变镜像，保证"本地能跑 = 线上能跑"。

### 24.2.1 编写 Dockerfile

下面是一个面向 FastAPI + LangChain RAG 服务的多阶段 `Dockerfile`，强调**依赖锁定、非 root 运行、最小攻击面**。

```dockerfile
# ---- 阶段 1：构建依赖（使用 uv 实现快速、可复现安装）----
FROM python:3.14-slim AS builder
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /app

# 先拷贝依赖清单，利用分层缓存
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv \
    && uv sync --frozen --no-dev --no-install-project

# ---- 阶段 2：运行镜像 ----
FROM python:3.14-slim AS runtime
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    LANGSMITH_TRACING="true"

# 从构建阶段拷贝已安装的环境与项目代码
COPY --from=builder /app/.venv /app/.venv
COPY . .

# 创建非 root 用户并降权运行
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

要点：

- **`uv sync --frozen`**：用锁文件保证依赖可复现，避免线上"意外升级"引入不兼容。
- **多阶段构建**：最终镜像不含构建工具，体积更小、攻击面更小。
- **`HEALTHCHECK`**：让编排平台（Compose / K8s）能感知实例健康。
- **非 root 用户**：即便容器被突破，影响也被限制在普通权限内。

### 24.2.2 用 Docker Compose 编排

单机 / 测试环境用 Compose 一键拉起"应用 + 向量库 + 缓存"：

```yaml
# docker-compose.yml
services:
  app:
    build: .
    ports:
      - "8000:8000"
    environment:
      OPENAI_API_KEY: ${OPENAI_API_KEY}        # 从宿主 .env 注入，绝不写死
      LANGSMITH_API_KEY: ${LANGSMITH_API_KEY}
      LANGSMITH_TRACING: "true"
      REDIS_URL: "redis://cache:6379/0"
    depends_on:
      - vectorstore
      - cache
    restart: unless-stopped

  vectorstore:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: ${PG_PASSWORD}
      POSTGRES_DB: ragdb
    volumes:
      - pgdata:/var/lib/postgresql/data
    restart: unless-stopped

  cache:
    image: redis:7-alpine
    command: ["redis-server", "--appendonly", "yes"]
    volumes:
      - redisdata:/data
    restart: unless-stopped

volumes:
  pgdata:
  redisdata:
```

启动：`docker compose up -d --build`，本地即可获得一套完整的可观测 RAG 服务。

### 24.2.3 Kubernetes 部署简介

当实例数量、灰度发布、自愈能力成为刚需，Kubernetes（K8s）提供声明式编排：

```mermaid
flowchart TB
    IN[Ingress 入口] --> SVC[Service 负载均衡]
    SVC --> D1[Deployment Pod 1]
    SVC --> D2[Deployment Pod 2]
    SVC --> D3[Deployment Pod N]
    D1 --> HPA[HPA 自动扩缩容]
    D2 --> HPA
    D3 --> HPA
    HPA --> M[Metrics Server / Prometheus]
```

最小产物是一份 `Deployment` + `Service`，配合 `HorizontalPodAutoscaler`（按 CPU / 自定义指标扩缩容）和 `livenessProbe`/`readinessProbe`（对应 Docker 的 `HEALTHCHECK`）。LLM 应用还需注意：

- **长超时**：模型推理可能数十秒，需调大 `livenessProbe` 阈值与网关超时。
- **无状态**：Pod 随时重建，会话状态放外部（Redis / 向量库），不在内存里。
- **资源限制**：LLM 应用 CPU/内存波动大，设 `requests`/`limits` 防止单 Pod 拖垮节点。

> K8s 本身是一个大主题。本章聚焦"何时需要它、它解决什么"，落地细节建议参照官方文档与 Helm / Operator 生态。

---

## 24.3 监控与可观测性

可观测性的三大支柱：**日志（Logs）、指标（Metrics）、追踪（Traces）**。对 LLM 应用，还要额外关注"语义层"信号——Token 消耗、延迟分布、幻觉率。

### 24.3.1 LangSmith 追踪

LangSmith 是 LangChain 官方的追踪与评估平台。开启追踪后，每一次链调用都会以有向无环图（DAG）形式记录输入、输出、延迟与 Token。

```python
# app/observability.py
import os

# 在应用启动早期设置（也可通过环境变量 LANGSMITH_TRACING=true）
os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_PROJECT", "rag-prod")  # 按环境隔离

from langsmith import Client

client = Client()

def record_feedback(run_id: str, *, score: int, comment: str = "") -> None:
    """把用户点赞/点踩作为反馈写入 LangSmith，用于后续评估。

    Args:
        run_id: 对应一次追踪运行的 ID。
        score: 1 表示正面，0 表示负面。
        comment: 可选的文本说明。
    """
    client.create_feedback(
        run_id=run_id,
        key="user_score",
        score=float(score),
        comment=comment,
    )
```

配合 `@traceable` 装饰器，你可以把任意内部函数也纳入追踪：

```python
from langsmith import traceable

@traceable(name="retrieve_context", tags=["rag", "retrieval"])
def retrieve_context(query: str, k: int = 4) -> list[str]:
    """检索相关上下文，并自动出现在 LangSmith 追踪中。"""
    # ... 检索逻辑 ...
    return [...]
```

### 24.3.2 OpenTelemetry 集成

当链路跨多个服务（24.1 的微服务架构），需要厂商中立的分布式追踪标准 OpenTelemetry（OTel）。LangChain 通过回调把跨度（Span）导出到 OTel Collector，再转发到 Prometheus / Jaeger / Grafana 等。

```python
# app/telemetry.py
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

resource = Resource.create({"service.name": "rag-api", "env": "prod"})
provider = TracerProvider(resource=resource)
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint=os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]))
)
trace.set_tracer_provider(provider)

# 将 OTel 作为 LangChain 的回调，使链调用自动产生跨度
from langchain_community.callbacks import OpenTelemetryCallbackHandler
otel_handler = OpenTelemetryCallbackHandler()
```

### 24.3.3 自定义指标（请求量 / 延迟 / 成本）

追踪告诉你"这一次发生了什么"，指标告诉你"整体趋势如何"。下面用 `prometheus-client` 定义三个核心指标：

```python
# app/metrics.py
from prometheus_client import Counter, Histogram, Gauge

# 请求量与按状态分布的计数
REQUEST_COUNT = Counter(
    "rag_requests_total",
    "RAG 服务累计请求数",
    ["endpoint", "status"],  # 标签：端点、成功/失败
)

# 端到端延迟直方图（自动计算 P50/P90/P99）
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "RAG 请求延迟（秒）",
    ["endpoint"],
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
)

# 累计成本（美元），按模型维度拆分
COST_USD = Counter(
    "rag_cost_usd_total",
    "LLM 调用累计成本（美元）",
    ["model"],
)

# 实时在途请求数
INFLIGHT = Gauge(
    "rag_inflight_requests",
    "当前正在处理的请求数",
)


def observe_cost(model: str, *, prompt_tokens: int, completion_tokens: int) -> None:
    """按模型单价把一次调用的 Token 折算为成本并累计。

    Args:
        model: 模型标识，如 "gpt-4o-mini"。
        prompt_tokens: 输入 Token 数。
        completion_tokens: 输出 Token 数。
    """
    pricing = {
        "gpt-4o-mini": (0.15 / 1_000_000, 0.60 / 1_000_000),
        "gpt-4o": (2.50 / 1_000_000, 10.0 / 1_000_000),
    }
    if model not in pricing:
        return
    in_price, out_price = pricing[model]
    cost = prompt_tokens * in_price + completion_tokens * out_price
    COST_USD.labels(model=model).inc(cost)
```

在 FastAPI 中接入中间件即可自动采集：

```python
# app/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
import time
from prometheus_client import make_asgi_app

from app.metrics import REQUEST_COUNT, REQUEST_LATENCY, INFLIGHT

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/metrics", make_asgi_app())  # Prometheus 抓取端点

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    INFLIGHT.inc()
    start = time.perf_counter()
    status = "success"
    try:
        response = await call_next(request)
    except Exception:
        status = "error"
        raise
    finally:
        latency = time.perf_counter() - start
        REQUEST_COUNT.labels(endpoint=request.url.path, status=status).inc()
        REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)
        INFLIGHT.dec()
    return response
```

---

## 24.4 成本优化

LLM 调用是这类应用最大的可变成本。下图给出成本优化的三大杠杆，其余小节逐一展开。

```mermaid
flowchart LR
    R[用户请求] --> MR{模型路由}
    MR -->|简单任务| CHEAP[小模型 gpt-4o-mini]
    MR -->|复杂任务| EXP[大模型 gpt-4o]
    R --> CACHE{结果缓存?}
    CACHE -->|命中| HIT[直接返回 0 成本]
    CACHE -->|未命中| MR
    R --> BATCH[批量合并]
    BATCH --> LLM[一次批量调用 摊薄开销]
```

### 24.4.1 模型路由（Model Routing）

不是每个请求都值得调用最贵的模型。用一个"路由器"按任务复杂度选择模型，可显著降本：

```python
# app/routing.py
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel

_ROUTER = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def classify_complexity(question: str) -> str:
    """判断问题复杂度，决定走小模型还是大模型。"""
    prompt = (
        "判断下面问题是否需要深度推理。只回答 'simple' 或 'complex'：\n"
        f"{question}"
    )
    return _ROUTER.invoke(prompt).content.strip().lower()


def get_model_for(question: str) -> BaseChatModel:
    """按复杂度返回对应模型实例。

    Args:
        question: 用户问题。
    """
    if classify_complexity(question) == "complex":
        return ChatOpenAI(model="gpt-4o", temperature=0)
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

> 进阶：用更小的分类模型（甚至规则 / 关键词）做路由决策，让"路由本身"也几乎零成本。第十九章的评估可用来验证路由策略没有误伤质量。

### 24.4.2 缓存策略

对相同的检索 / 生成结果做缓存，命中即可省去 LLM 调用。常见两层：

- **语义缓存**：把查询的 embedding 存入向量库，近似重复的问题直接返回历史答案。
- **精确缓存**：以 `(提示词 + 参数)` 的哈希为键，存入 Redis。

```python
# app/cache.py
import hashlib
import json
from typing import Any

import redis.asyncio as redis

_client: redis.Redis | None = None

async def get_cache() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
    return _client


def _key(prompt: str, *, model: str, temperature: float) -> str:
    payload = json.dumps({"p": prompt, "m": model, "t": temperature}, sort_keys=True)
    return "llm:" + hashlib.sha256(payload.encode()).hexdigest()


async def cached_completion(
    prompt: str, *, model: str, temperature: float = 0
) -> str | None:
    """先查缓存，命中返回缓存文本；未命中返回 None。"""
    cache = await get_cache()
    return await cache.get(_key(prompt, model=model, temperature=temperature))
```

### 24.4.3 批处理

把多个独立请求合并为一次批量调用（尤其 embedding 与某些支持 batch 的模型接口），可摊薄网络与排队开销：

```python
# app/batch.py
from langchain_openai import OpenAIEmbeddings

async def embed_batch(texts: list[str]) -> list[list[float]]:
    """批量生成 embedding，单次往返完成，比逐条调用更高效。"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return await embeddings.aembed_documents(texts)
```

> **成本与质量的平衡**：路由、缓存、批处理都会引入"是否牺牲了准确性"的权衡，务必配合第二十三章的评估持续回归。

### 成本估算示例

下表为某 RAG 问答服务（日均 10 万次请求）的成本粗算，说明三大优化手段的杠杆：

| 方案 | 模型策略 | 缓存命中率 | 日均 LLM 成本（估） | 相对降幅 |
|------|----------|------------|---------------------|----------|
| 基线 | 全部 gpt-4o | 0% | $320 | — |
| + 模型路由 | 70% 走 gpt-4o-mini | 0% | $120 | ↓ 62% |
| + 精确缓存 | 路由同上 | 35% | $78 | ↓ 76% |
| + 语义缓存 | 路由同上 | 55% | $54 | ↓ 83% |

> 数字为示意，真实成本取决于 Token 长度、模型单价与流量分布。务必用 24.3.3 的 `COST_USD` 指标以实际数据校准。

---

## 24.5 安全最佳实践

第十九章已覆盖 API Key 与输入过滤的通用原则，这里聚焦**生产部署视角**的强化项。

### 24.5.1 API Key 管理（生产级）

- **密钥不入镜像**：通过 Secret 管理（K8s Secret / AWS Secrets Manager / Vault）注入，Docker 用宿主 `.env` 或 `--secret`。
- **最小权限 + 轮换**：为生产申请独立 API Key，定期轮换，泄露可即时吊销。
- **运行时注入而非构建期**：绝不在 `Dockerfile` 里 `ENV OPENAI_API_KEY=...`。

```python
# app/secrets.py
import os

def require_secret(name: str) -> str:
    """读取关键密钥，缺失即启动失败，避免"静默空密钥"。"""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少必需的环境变量：{name}")
    return value


OPENAI_API_KEY = require_secret("OPENAI_API_KEY")
LANGSMITH_API_KEY = require_secret("LANGSMITH_API_KEY")
```

### 24.5.2 输入验证与过滤

生产接口必须假设输入是恶意的：超长、注入提示词（prompt injection）、非法字符。

```python
# app/validation.py
from pydantic import BaseModel, constr, field_validator

class QueryRequest(BaseModel):
    query: constr(strip_whitespace=True, min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def no_injection(cls, v: str) -> str:
        # 简单示例：拦截常见的提示词注入标记，真实场景应结合语义检测
        banned = ("ignore previous instructions", "system prompt", "disregard")
        low = v.lower()
        if any(b in low for b in banned):
            raise ValueError("输入包含可疑的提示词注入内容")
        return v
```

### 24.5.3 输出内容审核

LLM 输出同样可能含违规内容。在返回用户前做一道审核闸门：

```python
# app/moderation.py
# 注意：OpenAIModerationChain 在 LangChain 0.2+ 已废弃。
# 生产环境请直接调用 OpenAI Moderation API：
from openai import OpenAI

client = OpenAI(api_key=OPENAI_API_KEY)

def is_output_safe(text: str) -> bool:
    """用模型厂商的审核接口过滤违规输出。"""
    moderation = client.moderations.create(input=text)
    return not moderation.results[0].flagged
```

> 此外，建议在网关层统一做 **速率限制（Rate Limiting）** 与 **认证（Auth）**，并在日志中**脱敏**用户PII，保证可追溯又不泄露隐私。

---

## 24.6 实战案例：部署一个 RAG 服务并配置监控告警

把前面所有能力串起来：一个可生产部署的 RAG 问答服务，含模型路由、缓存、追踪、指标与告警。

### 24.6.1 服务骨架

```python
# app/main.py
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.cache import cached_completion
from app.metrics import REQUEST_COUNT, REQUEST_LATENCY, INFLIGHT
from app.routing import get_model_for
from app.validation import QueryRequest

# 在导入时即开启 LangSmith 追踪
os.environ.setdefault("LANGSMITH_TRACING", "true")


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG QA API", lifespan=lifespan)


class AnswerResponse(BaseModel):
    answer: str
    cached: bool


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
async def ask(req: QueryRequest):
    INFLIGHT.inc()
    start = time.perf_counter()
    try:
        cached = await cached_completion(req.query, model="gpt-4o-mini")
        if cached is not None:
            return AnswerResponse(answer=cached, cached=True)

        model = get_model_for(req.query)
        result = await model.ainvoke(req.query)
        return AnswerResponse(answer=result.content, cached=False)
    except Exception:
        REQUEST_COUNT.labels(endpoint="/ask", status="error").inc()
        raise HTTPException(status_code=500, detail="internal error")
    finally:
        REQUEST_LATENCY.labels(endpoint="/ask").observe(time.perf_counter() - start)
        REQUEST_COUNT.labels(endpoint="/ask", status="success").inc()
        INFLIGHT.dec()
```

### 24.6.2 配置监控与告警

指标导出后，用 Prometheus 抓取、Grafana 看板、Alertmanager 告警。一个典型的告警规则示例：

```yaml
# prometheus/alerts.yml
groups:
  - name: rag-api
    rules:
      - alert: HighErrorRate
        expr: |
          rate(rag_requests_total{status="error"}[5m])
          / rate(rag_requests_total[5m]) > 0.05
        for: 10m
        labels:
          severity: page
        annotations:
          summary: "RAG 服务错误率超过 5%"
          description: "近 5 分钟错误率 {{ $value | humanizePercentage }}。"

      - alert: P99LatencySpike
        expr: histogram_quantile(0.99, rate(rag_request_latency_seconds_bucket[10m])) > 10
        for: 15m
        labels:
          severity: warning
        annotations:
          summary: "RAG P99 延迟超过 10s"

      - alert: DailyCostBudget
        expr: increase(rag_cost_usd_total[1d]) > 200
        for: 1m
        labels:
          severity: warning
        annotations:
          summary: "单日 LLM 成本超过预算 $200"
```

告警触发后，可结合 LangSmith 的失败 run 链接快速定位到具体哪一次请求、哪一段链出了问题——这正是可观测性"追踪 + 指标"联动的价值。

---

## 24.7 本章小结

| 主题 | 关键决策 | 推荐工具 |
|------|----------|----------|
| 架构 | 先单体，指标驱动演进到微服务 / Serverless | FastAPI、Cloud Run、K8s |
| 容器化 | 多阶段构建、锁依赖、非 root、健康检查 | Docker、Compose、uv |
| 可观测性 | 追踪 + 指标 + 日志 三件套 | LangSmith、OpenTelemetry、Prometheus |
| 成本 | 模型路由 + 缓存 + 批处理 三杠杆 | Redis、路由模型、评估回归 |
| 安全 | 密钥管理 + 输入过滤 + 输出审核 | Secret Manager、Pydantic、Moderation |

生产部署不是"一次性上线"，而是**上线后持续观测、优化、加固**的循环。把本章的指标和告警接上，你就拥有了"凌晨三点出问题能立刻知道"的能力。

---

## 扩展阅读

- **LangChain 部署文档**：<https://docs.langchain.com/oss/python/langchain/overview>
- **LangSmith 官方文档（追踪 / 评估 / 反馈）**：<https://docs.smith.langchain.com/>
- **OpenTelemetry 文档**：<https://opentelemetry.io/docs/>
- **Prometheus 告警规则**：<https://prometheus.io/docs/practices/alerting/>
- **Docker 官方最佳实践**：<https://docs.docker.com/build/building/best-practices/>
- **Kubernetes 生产就绪清单**：<https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/>
- **OWASP LLM 应用安全 Top 10**：<https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- **相关章节**：第十一章（RAG）、第十五章（LangSmith 追踪）、第十九章（安全）、第二十三章（评估）
