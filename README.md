# LangChain 完全学习指南

> 从零基础到生产部署，基于源码与官方文档的系统性学习教材。
>
> 本指南共 24 章 + 附录，覆盖从入门到精通的完整学习路径。

---

## 前言

欢迎来到《LangChain 完全学习指南》。这是一份面向开发者的系统性学习教材，从零基础出发，带你一路走到生产部署。本指南基于 **LangChain v1.3.x（2026 年 7 月）** 编写，所有示例均使用当前稳定可用的 API 与模型（如 `openai:gpt-5.5`），确保你学到的内容与官方最新状态一致。

无论你是刚接触大语言模型应用开发的新手，还是希望把原型打磨成可靠生产系统的工程师，都能在这里找到对应的内容。整本指南分为四个递进的篇章，外加一份速查附录：

**第一部分：基础篇（第 1–6 章）** —— 建立对 LangChain 的整体认知，掌握消息系统、模型接口、工具与 Agent 的核心用法，跑通你的第一个程序。

- 第一章 认识 LangChain：什么是 LangChain、生态系统、设计哲学与学习路线图
- 第二章 环境搭建：安装 uv、创建项目、配置 API Key、运行第一个示例
- 第三章 消息系统：四种消息类型、多轮对话、多模态，以及消息在 Agent 循环中的流转
- 第四章 模型接口：初始化方式、调用方式、模型参数与多提供商配置
- 第五章 工具系统：`@tool` 装饰器、Pydantic 定义与 `BaseTool` 子类
- 第六章 Agent：Agent 原理、`create_agent` 与返回值结构

**第二部分：核心篇（第 7–10 章）** —— 深入 LangChain 的 Runnable 抽象与提示词、输出解析、记忆三大支柱。

- 第七章 Runnable 协议：管道操作符、并行执行与实战 RAG 链
- 第八章 提示词模板：`ChatPromptTemplate`、消息模板与 Few-shot
- 第九章 输出解析：基本解析器、结构化输出与 Agent 输出
- 第十章 记忆系统：短期记忆、长期持久化与检查点机制

**第三部分：进阶篇（第 11–15 章）** —— 面向真实场景的 RAG、流式、中间件、错误处理与可观测性。

- 第十一章 RAG：两种架构、完整实现、混合检索与查询改写
- 第十二章 流式输出：基本流式、Agent 流式与事件流
- 第十三章 中间件：重试、降级与回调
- 第十四章 错误处理：常见错误、超时处理与生产最佳实践
- 第十五章 调试与可观测性：LangSmith 追踪与本地调试

**第四部分：精通篇（第 16–24 章）** —— 从源码到多智能体协作，再到评估与生产运维的完整闭环。

- 第十六章 源码导读：项目结构、类继承与 Runnable 核心实现
- 第十七章 实战项目：完整客服系统（工具 + 记忆 + 结构化输出）
- 第十八章 性能优化：批量处理、并行、缓存与异步
- 第十九章 安全与最佳实践：API Key 安全、输入验证与输出过滤
- 第二十章 进阶主题：自定义 Runnable、自定义中间件与 LangGraph 集成
- 第二十一章 LangGraph 状态图与工作流：StateGraph、检查点、条件分支、循环与审批实战
- 第二十二章 Multi-Agent 协作系统：多 Agent 架构、协作模式与通信机制
- 第二十三章 评估框架：RAGAS、LangSmith 评估与 LLM-as-Judge
- 第二十四章 生产部署与运维：容器化、K8s、监控、成本优化与安全

**附录** —— 常用命令速查、错误排查、学习资源与代码模板，方便随时查阅。

建议按顺序学习，每章的代码示例都要亲手运行，并完成章末的实战练习。祝你学习愉快，早日把想法变成可靠的产品。

## 目录

### 第一部分：基础篇

| 章节 | 内容 | 难度 |
|------|------|------|
| [第一章：认识 LangChain](part1-basics/ch01-introduction.md) | 什么是 LangChain、生态系统、学习路线图 | ⭐ |
| [第二章：环境搭建](part1-basics/ch02-environment.md) | 安装 uv、创建项目、配置 API Key | ⭐ |
| [第三章：消息系统](part1-basics/ch03-messages.md) | 四种消息类型、多轮对话、多模态 | ⭐⭐ |
| [第四章：模型接口](part1-basics/ch04-models.md) | 初始化方式、调用方式、模型参数 | ⭐⭐ |
| [第五章：工具系统](part1-basics/ch05-tools.md) | @tool 装饰器、Pydantic 定义、BaseTool | ⭐⭐ |
| [第六章：Agent](part1-basics/ch06-agents.md) | Agent 原理、create_agent、返回值结构 | ⭐⭐⭐ |

### 第二部分：核心篇

| 章节 | 内容 | 难度 |
|------|------|------|
| [第七章：Runnable 协议](part2-core/ch07-runnable.md) | 管道操作符、并行执行、实战 RAG 链 | ⭐⭐⭐ |
| [第八章：提示词模板](part2-core/ch08-prompts.md) | ChatPromptTemplate、消息模板、Few-shot | ⭐⭐ |
| [第九章：输出解析](part2-core/ch09-output-parsers.md) | 基本解析器、结构化输出、Agent 输出 | ⭐⭐⭐ |
| [第十章：记忆系统](part2-core/ch10-memory.md) | 短期记忆、长期持久化、检查点机制 | ⭐⭐⭐ |

### 第三部分：进阶篇

| 章节 | 内容 | 难度 |
|------|------|------|
| [第十一章：RAG](part3-advanced/ch11-rag.md) | 两种架构、完整实现、混合检索、查询改写 | ⭐⭐⭐⭐ |
| [第十二章：流式输出](part3-advanced/ch12-streaming.md) | 基本流式、Agent 流式、事件流 | ⭐⭐⭐ |
| [第十三章：中间件](part3-advanced/ch13-middleware.md) | 重试、降级、回调 | ⭐⭐⭐ |
| [第十四章：错误处理](part3-advanced/ch14-error-handling.md) | 常见错误、超时处理、生产最佳实践 | ⭐⭐⭐ |
| [第十五章：调试与可观测性](part3-advanced/ch15-debugging.md) | LangSmith 追踪、本地调试 | ⭐⭐⭐ |

### 第四部分：精通篇

| 章节 | 内容 | 难度 |
|------|------|------|
| [第十六章：源码导读](part4-mastery/ch16-source-code.md) | 项目结构、类继承、Runnable 核心实现 | ⭐⭐⭐⭐ |
| [第十七章：实战项目](part4-mastery/ch17-project.md) | 完整客服系统（工具 + 记忆 + 结构化输出） | ⭐⭐⭐⭐⭐ |
| [第十八章：性能优化](part4-mastery/ch18-performance.md) | 批量处理、并行、缓存、异步 | ⭐⭐⭐⭐ |
| [第十九章：安全与最佳实践](part4-mastery/ch19-security.md) | API Key 安全、输入验证、输出过滤 | ⭐⭐⭐ |
| [第二十章：进阶主题](part4-mastery/ch20-advanced-topics.md) | 自定义 Runnable、自定义中间件、LangGraph 集成 | ⭐⭐⭐⭐⭐ |
| [第二十一章：LangGraph 状态图与工作流](part4-mastery/ch21-langgraph.md) | StateGraph、检查点、条件分支、循环、审批实战 | ⭐⭐⭐⭐⭐ |
| [第二十二章：Multi-Agent 协作系统](part4-mastery/ch22-multi-agent.md) | 多 Agent 架构、协作模式、通信机制 | ⭐⭐⭐⭐⭐ |
| [第二十三章：评估框架](part4-mastery/ch23-evaluation.md) | RAGAS、LangSmith 评估、LLM-as-Judge | ⭐⭐⭐⭐ |
| [第二十四章：生产部署与运维](part4-mastery/ch24-deployment.md) | 容器化、K8s、监控、成本优化、安全 | ⭐⭐⭐⭐ |

### 附录

| 内容 | 说明 |
|------|------|
| [附录](appendices.md) | 常用命令速查、错误排查、学习资源、代码模板 |

---

## 学习建议

### 按水平选择

- **新手**：按顺序阅读第一部分（第1-6章）
- **有基础**：直接跳到第二部分（第7-10章）
- **进阶**：重点看第三部分的 RAG 和第四部分的源码导读
- **实战**：完成第十七章的客服系统项目

### 每章结构

每章包含：
- **知识体系导图**：本章的核心概念
- **代码示例**：可运行的完整代码
- **对比表格**：不同方案的优缺点
- **常见错误**：初学者容易犯的错误
- **实战练习**：从简单到挑战的练习
- **扩展阅读**：深入学习的资源

### 学习方法

1. **动手实践**：每章的代码示例都要运行
2. **做练习**：完成每章末尾的实战练习
3. **记笔记**：记录重要的概念和代码片段
4. **做项目**：学完基础后，尝试构建自己的项目

---

## 快速开始

### 1. 环境准备

```bash
# 安装 uv
pip install uv

# 创建项目
uv init my-langchain-project
cd my-langchain-project

# 添加 LangChain
uv add langchain langchain-openai
```

### 2. 配置 API Key

```bash
# 创建 .env 文件
echo "OPENAI_API_KEY=your-api-key" > .env

# 或者设置环境变量
export OPENAI_API_KEY=your-api-key
```

### 3. 运行第一个示例

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")
result = model.invoke("你好！")
print(result.content)
```

---

## 常见问题

### Q: 需要什么前置知识？

A: 基本的 Python 编程知识。不需要机器学习或 AI 背景。

### Q: 需要多少钱？

A: 需要 OpenAI API Key，按使用量付费。入门阶段每月约 5-10 美元。

### Q: 可以用其他模型吗？

A: 可以！LangChain 支持 OpenAI、Anthropic、Google、本地模型等。

### Q: 遇到问题怎么办？

A: 查看每章的"常见错误与排查"部分，或者在 LangChain 社区提问。

---

## 贡献

欢迎提交 Issue 和 Pull Request！

---

## 版权声明

© 2026 俊哥. 版权所有，保留所有权利。

本指南为 LangChain 中文学习教程，内容仅供个人学习与交流使用。

## 许可证

本指南保留所有权利（All Rights Reserved）。未经版权持有人书面许可，不得以任何方式用于商业用途或大规模转载、改编。
