# 第二章：环境搭建

[← 目录](../README.md) | [← 上一章](ch01-introduction.md)

---

## 开篇引言

你已经知道 LangChain 能做什么了。现在，让我们动手搭建开发环境。

这一章的目标很简单：**让你的电脑能运行 LangChain 程序**。但我们会走得更深一点——不只是"复制粘贴命令"，而是理解每个工具的作用、为什么选择它们、以及如何避免常见的环境问题。

学完本章，你将能够：
- 安装和配置 uv 包管理器
- 创建 LangChain 项目并管理依赖
- 配置 API Key 和环境变量
- 运行你的第一个 LangChain 程序
- 排查常见的环境问题

**前置知识**：基本的命令行操作，Python 的基本概念。

---

## 2.1 为什么选择 uv？

### 包管理器对比

Python 世界有好几个包管理器，为什么 LangChain 推荐 uv？

| 工具 | 速度 | 依赖解析 | 虚拟环境 | 推荐度 |
|------|------|---------|---------|--------|
| pip | 慢 | 基础 | 需手动 | ⭐⭐ |
| poetry | 中等 | 好 | 自动 | ⭐⭐⭐ |
| pdm | 中等 | 好 | 自动 | ⭐⭐⭐ |
| conda | 慢 | 好 | 自动 | ⭐⭐ |
| **uv** | **极快** | **优秀** | **自动** | ⭐⭐⭐⭐⭐ |

uv 用 Rust 编写，比 pip 快 10-100 倍。在 LangChain 这种依赖众多的项目中，速度差异非常明显。

### 安装 uv

**Windows（PowerShell）：**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux：**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**验证安装：**

```bash
uv --version
# 应该输出类似：uv 0.x.x
```

### 常见安装问题

**问题 1：Windows 上 PowerShell 执行策略错误**

```
无法加载文件 C:\Users\xxx\...\profile.ps1，因为在此系统上禁止运行脚本。
```

**解决**：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**问题 2：macOS 上权限被拒绝**

```bash
# 如果 curl 报权限错误
sudo curl -LsSf https://astral.sh/uv/install.sh | sudo sh
```

**问题 3：网络问题（国内用户）**

如果官方源下载慢，可以使用镜像或手动下载：

```bash
# 方式 1：使用 pip 安装 uv
pip install uv

# 方式 2：从 GitHub Releases 手动下载
# https://github.com/astral-sh/uv/releases
```

---

## 2.2 创建项目

### 方式 1：全新项目（推荐）

```bash
# 1. 创建项目目录
uv init my-langchain-app
cd my-langchain-app

# 2. 查看项目结构
ls -la
```

项目结构：

```
my-langchain-app/
├── pyproject.toml      # 项目配置（依赖、Python 版本等）
├── uv.lock             # 锁定文件（确保可复现构建）
├── README.md           # 项目说明
└── hello.py            # 示例文件
```

**pyproject.toml 解析**：

```toml
[project]
name = "my-langchain-app"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.11"          # Python 版本要求
dependencies = []                    # 依赖列表（暂时为空）

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

### 方式 2：已有项目

如果你已有项目，直接添加依赖即可：

```bash
cd your-existing-project

# 添加 LangChain 核心
uv add langchain

# 添加模型提供商（按需选择）
uv add langchain-openai        # OpenAI
uv add langchain-anthropic     # Claude
uv add langchain-google-genai  # Gemini
```

### 理解 uv.lock

`uv.lock` 是锁定文件，确保团队成员和生产环境使用完全相同的依赖版本。

```bash
# 提交 uv.lock 到 git
git add uv.lock

# 不要手动编辑 uv.lock——它是自动生成的
# 修改依赖时用 uv add/remove，它会自动更新 lock 文件
```

---

## 2.3 配置 API Key

### 环境变量方式（推荐）

**Linux / macOS：**

```bash
# 临时设置（当前终端有效）
export OPENAI_API_KEY="sk-your-key-here"

# 永久设置（写入 shell 配置）
echo 'export OPENAI_API_KEY="sk-your-key-here"' >> ~/.bashrc
source ~/.bashrc
```

**Windows PowerShell：**

```powershell
# 临时设置（当前终端有效）
$env:OPENAI_API_KEY = "sk-your-key-here"

# 永久设置
[System.Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "sk-your-key-here", "User")
```

### .env 文件方式（开发推荐）

```bash
# 创建 .env 文件
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# 如果有多个 API Key
cat > .env << 'EOF'
OPENAI_API_KEY=sk-your-openai-key
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key
LANGSMITH_API_KEY=ls-your-langsmith-key
EOF
```

**在代码中加载 .env：**

```python
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# 之后 os.getenv() 就能读到值了
import os
api_key = os.getenv("OPENAI_API_KEY")
```

**安全提醒**：

```bash
# ✅ 把 .env 加入 .gitignore
echo ".env" >> .gitignore

# ❌ 永远不要把 API Key 提交到 git
git add .env  # 危险！
```

### 多提供商配置示例

```python
# .env 文件
OPENAI_API_KEY=sk-your-openai-key
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key
GOOGLE_API_KEY=your-google-key
TAVILY_API_KEY=tvly-your-tavily-key  # 搜索工具
```

```python
# 不同的提供商使用不同的环境变量名
from langchain.chat_models import init_chat_model

# OpenAI（读取 OPENAI_API_KEY）
model_openai = init_chat_model("openai:gpt-5.5")

# Anthropic（读取 ANTHROPIC_API_KEY）
model_anthropic = init_chat_model("anthropic:claude-sonnet-4-6")

# Google（读取 GOOGLE_API_KEY）
model_google = init_chat_model("google_genai:gemini-2.5-flash")
```

---

## 2.4 IDE 配置

### VS Code 推荐配置

**推荐扩展：**

```
1. Python（ms-python.python）
2. Pylance（ms-python.vscode-pylance）- 类型检查
3. Ruff（charliermarsh.ruff）- 代码格式化
4. Python Debugger（ms-python.debugpy）- 调试
```

**推荐设置（.vscode/settings.json）：**

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
    "[python]": {
        "editor.defaultFormatter": "charliermarsh.ruff",
        "editor.formatOnSave": true,
        "editor.codeActionsOnSave": {
            "source.fixAll.ruff": "explicit"
        }
    },
    "python.analysis.typeCheckingMode": "basic"
}
```

### 虚拟环境管理

uv 自动管理虚拟环境，你不需要手动创建：

```bash
# uv sync 会自动创建 .venv 目录
uv sync

# 查看虚拟环境
ls .venv/

# 激活虚拟环境（通常不需要，uv run 会自动处理）
# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

**为什么不需要手动激活？**

`uv run` 会自动使用项目的虚拟环境：

```bash
# 这个命令会自动激活虚拟环境并运行脚本
uv run python hello.py

# 你不需要先 source .venv/bin/activate
```

---

## 2.5 第一个程序

### 最简单的版本

创建 `hello.py`：

```python
from langchain.chat_models import init_chat_model

# 初始化模型
# "openai:gpt-5.5" 格式：提供商:模型名
model = init_chat_model("openai:gpt-5.5")

# 调用模型
response = model.invoke("用一句话解释什么是 LangChain")
print(response.content)
```

运行：

```bash
uv run hello.py
```

### 逐步解释

```python
# 1. 导入初始化函数
from langchain.chat_models import init_chat_model

# 2. 初始化模型
#    init_chat_model 会根据字符串自动选择提供商
#    "openai:gpt-5.5" → 使用 langchain-openai 包
model = init_chat_model("openai:gpt-5.5")

# 3. 同步调用
#    invoke() 是 Runnable 协议的核心方法
#    输入可以是字符串，也可以是消息列表
response = model.invoke("用一句话解释什么是 LangChain")

# 4. 获取结果
#    response 是 AIMessage 类型
#    response.content 是字符串，包含模型的回答
print(response.content)
```

### 进阶版本：带流式输出

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 流式输出：逐字显示
print("助手: ", end="")
for chunk in model.stream("讲一个关于 Python 的冷笑话"):
    print(chunk.content, end="", flush=True)
print()  # 换行
```

### 进阶版本：带工具调用

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """将两个数字相加。

    Args:
        a: 第一个数字
        b: 第二个数字
    """
    return a + b

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[add],
    system_prompt="你是一个数学助手，可以做加法运算。",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "计算 123 + 456"}]}
)
print(result["messages"][-1].content)
```

### 进阶版本：带 RAG

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")
prompt = ChatPromptTemplate.from_template("用一句话解释{topic}")
parser = StrOutputParser()

# 用 | 组合成链
chain = prompt | model | parser

result = chain.invoke({"topic": "装饰器"})
print(result)
```

---

## 2.6 多提供商配置

### 同时使用多个模型

```python
from langchain.chat_models import init_chat_model

# 不同的任务用不同的模型
model_fast = init_chat_model("openai:gpt-5.5")        # 快速任务
model_smart = init_chat_model("anthropic:claude-sonnet-4-6")  # 复杂推理
model_cheap = init_chat_model("openai:gpt-5-nano")    # 简单任务
```

### 本地模型（Ollama）

```bash
# 1. 安装 Ollama
# macOS: brew install ollama
# Linux: curl -fsSL https://ollama.com/install.sh | sh
# Windows: https://ollama.com/download

# 2. 拉取模型
ollama pull llama3.1:8b

# 3. 添加 LangChain Ollama 集成
uv add langchain-ollama
```

```python
from langchain_ollama import ChatOllama

# 使用本地模型
model = ChatOllama(model="llama3.1:8b")
response = model.invoke("你好")
print(response.content)
```

### OpenRouter（统一接口）

```bash
uv add langchain-openrouter
```

```python
from langchain_openrouter import ChatOpenRouter

# 通过 OpenRouter 访问多个模型
model = ChatOpenRouter(
    model="anthropic/claude-sonnet-4-6",
    api_key="your-openrouter-key",
)
```

---

## 2.7 项目管理最佳实践

### 依赖管理

```bash
# 添加依赖
uv add langchain
uv add langchain-openai
uv add pytest --group test  # 测试依赖分组

# 移除依赖
uv remove some-package

# 更新依赖
uv lock --upgrade

# 查看依赖树
uv tree
```

### 依赖分组

```toml
# pyproject.toml
[dependency-groups]
test = ["pytest", "pytest-asyncio"]
lint = ["ruff", "mypy"]
dev = [{include-group = "test"}, {include-group = "lint"}]
```

```bash
# 只安装测试依赖
uv sync --group test

# 安装所有开发依赖
uv sync --all-groups
```

### 项目结构建议

```
my-langchain-app/
├── pyproject.toml          # 项目配置
├── uv.lock                 # 依赖锁定
├── .env                    # 环境变量（不提交到 git）
├── .gitignore              # Git 忽略规则
├── README.md               # 项目说明
│
├── src/                    # 源代码
│   ├── __init__.py
│   ├── agent.py            # Agent 定义
│   ├── tools.py            # 工具定义
│   ├── prompts.py          # 提示词模板
│   └── config.py           # 配置管理
│
├── tests/                  # 测试
│   ├── __init__.py
│   ├── test_tools.py
│   └── test_agent.py
│
└── docs/                   # 文档
    └── learning-guide/     # 本课程
```

---

## 2.8 调试环境

### 验证安装

```python
# check_env.py - 验证环境是否正确配置
import sys
print(f"Python 版本: {sys.version}")

# 检查 LangChain
try:
    import langchain
    print(f"LangChain 版本: {langchain.__version__}")
except ImportError:
    print("❌ LangChain 未安装")

# 检查提供商
try:
    import langchain_openai
    print(f"langchain-openai: 已安装")
except ImportError:
    print("⚠️  langchain-openai 未安装")

# 检查 API Key
import os
if os.getenv("OPENAI_API_KEY"):
    print("✅ OPENAI_API_KEY 已配置")
else:
    print("❌ OPENAI_API_KEY 未配置")
```

### 常见错误排查

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| `ModuleNotFoundError: No module named 'langchain'` | 未安装 langchain | `uv add langchain` |
| `ModuleNotFoundError: No module named 'langchain_openai'` | 未安装提供商包 | `uv add langchain-openai` |
| `APIKeyError: Error code: 401` | API Key 无效或未设置 | 检查环境变量 |
| `RateLimitError: 429` | 请求频率过高 | 添加重试或降低频率 |
| `NotFoundError: Model not found` | 模型名拼写错误 | 检查模型名是否正确 |
| `TimeoutError` | 网络超时 | 增加 timeout 参数 |

### 启用调试模式

```python
# 方式 1：全局调试
import langchain
langchain.debug = True

# 方式 2：使用环境变量
# export LANGCHAIN_DEBUG=true
```

启用后，每次调用都会打印详细的输入输出信息，非常适合排查问题。

---

## 实战练习

### 练习 1：环境搭建（简单）

按照以下步骤搭建环境：

1. 安装 uv
2. 创建项目 `uv init my-first-app`
3. 添加 LangChain 和 OpenAI
4. 配置 API Key
5. 运行 `uv run hello.py` 验证

### 练习 2：多模型测试（中等）

创建一个脚本，分别用 OpenAI 和 Anthropic 模型回答同一个问题，对比输出：

```python
from langchain.chat_models import init_chat_model

question = "用一句话解释什么是量子计算"

# OpenAI
model_openai = init_chat_model("openai:gpt-5.5")
response_openai = model_openai.invoke(question)
print(f"OpenAI: {response_openai.content}")

# Anthropic（需要安装 langchain-anthropic）
model_claude = init_chat_model("anthropic:claude-sonnet-4-6")
response_claude = model_claude.invoke(question)
print(f"Claude: {response_claude.content}")
```

### 练习 3：项目结构（挑战）

创建一个完整的项目结构，包含：
- `src/agent.py`：定义一个简单的 Agent
- `src/tools.py`：定义工具
- `tests/test_tools.py`：测试工具
- `pyproject.toml`：正确配置依赖分组

---

## 常见错误与排查

### 错误 1：虚拟环境混乱

```bash
# ❌ 手动创建虚拟环境导致冲突
python -m venv .venv  # 不需要这样做！

# ✅ 让 uv 自动管理
uv sync
```

### 错误 2：依赖版本冲突

```
ERROR: Cannot install langchain-openai==0.x and langchain-anthropic==0.y
because these package versions have conflicting dependencies.
```

```bash
# ✅ 让 uv 自动解决冲突
uv lock
uv sync
```

### 错误 3：Windows 路径问题

```python
# ❌ 使用反斜杠
load_dotenv("C:\Users\name\project\.env")  # \U 和 \p 被转义

# ✅ 使用原始字符串或正斜杠
load_dotenv(r"C:\Users\name\project\.env")
load_dotenv("C:/Users/name/project/.env")
```

---

## 本章小结

**你学到了**：

- uv 是推荐的包管理器，比 pip 快 10-100 倍
- `uv init` 创建项目，`uv add` 添加依赖，`uv run` 运行代码
- API Key 应该通过环境变量或 .env 文件配置，永远不要硬编码
- `uv.lock` 确保可复现构建，应该提交到 git
- `uv run` 自动处理虚拟环境，不需要手动激活

**下一步**：

→ [下一章：消息系统](ch03-messages.md)

理解与 LLM 对话的基础——消息系统。

---

*下一章：[消息系统 →](ch03-messages.md)*
