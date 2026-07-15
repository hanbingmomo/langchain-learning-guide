# 第五章：工具系统——让 Agent 与世界交互

[← 目录](../README.md) | [← 上一章](ch04-models.md)

---

## 开篇引言

LLM 是一个强大的推理引擎，但它有一个根本性的限制：**它只能处理文本**。它不能查数据库、不能调 API、不能发邮件、不能操作文件。

工具系统就是解决这个问题的桥梁——它让 LLM 能够"动手做事"。

想象一个场景：用户问"帮我查一下订单 ORD001 的物流状态"。没有工具，模型只能回答"我无法查询外部系统"。有了工具，模型可以：
1. 识别出需要调用 `query_order` 工具
2. 生成正确的参数 `{"order_id": "ORD001"}`
3. 等待工具返回结果
4. 基于结果生成自然语言回答

学完本章，你将能够：
- 用三种方式定义工具
- 编写高质量的工具描述（让模型准确调用）
- 理解工具调用的完整流程
- 设计安全、可靠的工具
- 测试和调试工具

**前置知识**：第四章的模型接口。

---

## 5.1 为什么需要工具？

### LLM 的能力边界

```
LLM 能做的：
✅ 文本生成、翻译、摘要
✅ 代码生成、调试
✅ 逻辑推理、分析
✅ 创意写作

LLM 不能做的：
❌ 访问实时数据（今天的天气、股票价格）
❌ 执行操作（发邮件、下单、修改数据库）
❌ 访问私有数据（公司内部文档、用户信息）
❌ 精确计算（大数乘法、复杂公式）
```

### 工具 = LLM 的"手和脚"

```
用户: "北京今天天气怎么样？"
        │
        ▼
┌─────────────────┐
│  LLM 推理       │
│  "我需要查天气"  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  调用 get_weather│ ← 工具就是"手"
│  参数: "北京"     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  天气 API 返回   │
│  "晴天，25°C"    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LLM 生成回答    │
│  "北京今天晴天..."│
└─────────────────┘
```

---

## 5.2 定义工具的三种方式

### 方式 1：@tool 装饰器（最简单，推荐）

```python
from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """将两个数字相加。

    Args:
        a: 第一个数字
        b: 第二个数字
    """
    return a + b
```

**关键点**：
- `@tool` 会自动从函数签名生成工具的输入 schema
- **docstring 会成为工具的描述**，模型根据它决定何时调用
- 类型注解是必须的，它定义了输入格式

**使用工具**：

```python
# 直接调用
result = add.invoke({"a": 3, "b": 5})
print(result)  # 8

# 在 Agent 中使用
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[add],
)
```

**更多示例**：

```python
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息。

    Args:
        city: 城市名称，如"北京"、"上海"
    """
    # 实际项目中调用天气 API
    weather_data = {
        "北京": "晴天，25°C，湿度40%",
        "上海": "多云，22°C，湿度65%",
    }
    return weather_data.get(city, f"未找到{city}的天气信息")

@tool
def search_web(query: str, max_results: int = 5) -> str:
    """搜索网页内容。

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数，默认为5
    """
    # 实际项目中调用搜索 API
    return f"搜索'{query}'的结果：找到{max_results}条相关内容"

@tool
def calculate(expression: str) -> str:
    """计算数学表达式。

    Args:
        expression: 数学表达式，如 "2 + 3 * 4"
    """
    try:
        # 注意：生产环境应使用安全的计算方式
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"
```

### 方式 2：Pydantic 模型定义复杂输入

```python
from pydantic import BaseModel, Field
from langchain.tools import tool

class SearchInput(BaseModel):
    """搜索输入"""
    query: str = Field(description="搜索关键词")
    max_results: int = Field(default=10, description="最大结果数")
    language: str = Field(default="zh", description="搜索语言，zh 或 en")

@tool(args_schema=SearchInput)
def search_database(query: str, max_results: int = 10, language: str = "zh") -> str:
    """在数据库中搜索记录。

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数
        language: 搜索语言
    """
    return f"在{language}数据库中搜索'{query}'，找到{max_results}条结果"
```

**为什么用 Pydantic？**
- 更复杂的输入验证
- 默认值和描述更清晰
- 支持嵌套结构

### 方式 3：继承 BaseTool（完全控制）

```python
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

class MyToolInput(BaseModel):
    """自定义工具输入"""
    query: str = Field(description="查询内容")
    limit: int = Field(default=10, description="结果数量限制")

class MyCustomTool(BaseTool):
    """完全自定义的工具"""
    
    name: str = "my_custom_tool"
    description: str = "我的自定义工具，用于处理复杂查询"
    args_schema: type[BaseModel] = MyToolInput
    return_direct: bool = False  # 是否直接返回给用户（跳过模型处理）

    def _run(self, query: str, limit: int = 10) -> str:
        """同步执行"""
        return f"处理'{query}'，限制{limit}条结果"

    async def _arun(self, query: str, limit: int = 10) -> str:
        """异步执行（可选）"""
        return f"异步处理'{query}'，限制{limit}条结果"
```

**BaseTool 的特殊属性**：

| 属性 | 类型 | 说明 |
|------|------|------|
| `name` | str | 工具名称（模型用它来调用） |
| `description` | str | 工具描述（模型根据它决定何时调用） |
| `args_schema` | BaseModel | 输入参数的 schema |
| `return_direct` | bool | True 时直接返回结果，跳过模型处理 |

---

## 5.3 工具设计原则

### 命名规范

```python
# ✅ 推荐：snake_case，清晰表达功能
@tool
def get_weather(city: str) -> str:
    """获取天气"""
    ...

@tool
def search_documents(query: str) -> str:
    """搜索文档"""
    ...

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """发送邮件"""
    ...

# ❌ 避免：模糊或误导性名称
@tool
def do_something(data: str) -> str:  # 太模糊
    ...

@tool
def weather(city: str) -> str:  # 缺少动词
    ...
```

### 描述编写

**工具的描述是模型决定何时调用它的唯一依据。** 描述质量直接影响调用准确率。

```python
# ❌ 不好的描述
@tool
def query(data: str) -> str:
    """查询数据"""
    ...

# ✅ 好的描述
@tool
def query_order_status(order_id: str) -> str:
    """查询订单的物流状态和配送信息。

    当用户询问订单状态、物流信息、配送进度时使用此工具。

    Args:
        order_id: 订单号，格式为 "ORD" + 数字，如 "ORD001"
    """
    ...
```

**描述的最佳实践**：
1. 说明工具**做什么**
2. 说明**何时**使用它
3. 说明参数的**格式和约束**
4. 避免技术术语，用自然语言

### 错误处理

```python
@tool
def divide(a: float, b: float) -> str:
    """将两个数字相除。

    Args:
        a: 被除数
        b: 除数（不能为0）
    """
    if b == 0:
        return "错误：除数不能为0"
    return str(a / b)
```

**原则**：工具应该返回错误信息字符串，而不是抛出异常。这样模型可以理解错误并调整策略。

---

## 5.4 工具的内部机制

### 工具调用流程

```
1. 用户输入: "北京天气怎么样？"
        │
        ▼
2. 模型推理 → 决定调用 get_weather("北京")
   返回: AIMessage(
     content="",
     tool_calls=[{
       "name": "get_weather",
       "args": {"city": "北京"},
       "id": "call_xxx"
     }]
   )
        │
        ▼
3. LangChain 解析 tool_calls
   找到对应的工具: get_weather
   提取参数: {"city": "北京"}
        │
        ▼
4. 执行工具: get_weather.invoke({"city": "北京"})
   返回: "北京: 晴天，25°C"
        │
        ▼
5. 包装成 ToolMessage:
   ToolMessage(
     content="北京: 晴天，25°C",
     tool_call_id="call_xxx"
   )
        │
        ▼
6. ToolMessage 加入消息列表，发回给模型
        │
        ▼
7. 模型基于工具结果生成最终答案:
   "北京今天晴天，气温25°C，适合外出。"
```

### 工具注册

```python
# 创建 Agent 时注册工具
agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather, search_web, calculate],  # 工具列表
    system_prompt="你是一个有帮助的助手。",
)
```

**源码位置**：`langchain_core/tools/base.py` 和 `langchain_core/tools/convert.py`

---

## 5.5 实战：构建一个完整的工具集

### 场景：个人助手

```python
from langchain.tools import tool
from datetime import datetime
import json

# 工具 1：获取当前时间
@tool
def get_current_time() -> str:
    """获取当前的日期和时间。

    当用户询问"现在几点"、"今天几号"、"当前时间"时使用。
    """
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S")

# 工具 2：文本摘要
@tool
def summarize_text(text: str, max_length: int = 100) -> str:
    """对文本进行摘要。

    Args:
        text: 需要摘要的文本
        max_length: 摘要的最大长度，默认100字
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."

# 工具 3：JSON 查询
@tool
def query_json(json_str: str, path: str) -> str:
    """从 JSON 数据中查询指定路径的值。

    Args:
        json_str: JSON 字符串
        path: 查询路径，如 "user.name" 或 "items[0].price"
    """
    try:
        data = json.loads(json_str)
        # 简化的路径查询
        for key in path.split("."):
            if key.isdigit():
                data = data[int(key)]
            else:
                data = data[key]
        return str(data)
    except Exception as e:
        return f"查询失败: {e}"

# 使用
tools = [get_current_time, summarize_text, query_json]
agent = create_agent(
    model="openai:gpt-5.5",
    tools=tools,
    system_prompt="你是一个个人助手，可以帮助用户处理各种任务。",
)
```

---

## 5.6 工具安全

### 避免危险操作

```python
# ❌ 危险：直接执行用户输入的代码
@tool
def run_code(code: str) -> str:
    """运行 Python 代码"""
    return str(eval(code))  # 安全风险！

# ✅ 安全：使用受限的执行环境
@tool
def calculate(expression: str) -> str:
    """计算数学表达式（只支持基本运算）"""
    import ast
    import operator
    
    # 只允许基本数学运算
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    
    try:
        tree = ast.parse(expression, mode='eval')
        return str(_eval_node(tree.body, allowed_ops))
    except Exception as e:
        return f"计算错误: {e}"
```

### 输入验证

```python
from pydantic import BaseModel, Field, field_validator

class EmailInput(BaseModel):
    """邮件输入"""
    to: str = Field(description="收件人邮箱")
    subject: str = Field(description="邮件主题")
    body: str = Field(description="邮件正文")
    
    @field_validator("to")
    def validate_email(cls, v):
        if "@" not in v:
            raise ValueError("无效的邮箱地址")
        return v
    
    @field_validator("subject")
    def validate_subject(cls, v):
        if len(v) > 200:
            raise ValueError("主题不能超过200字")
        return v
```

---

## 5.7 工具测试

### 单元测试

```python
import pytest

def test_get_weather():
    result = get_weather.invoke({"city": "北京"})
    assert "北京" in result
    assert "°C" in result

def test_divide():
    result = divide.invoke({"a": 10, "b": 2})
    assert result == "5.0"

def test_divide_by_zero():
    result = divide.invoke({"a": 10, "b": 0})
    assert "错误" in result
```

### 集成测试

```python
def test_agent_uses_tool():
    agent = create_agent(
        model="openai:gpt-5.5",
        tools=[get_weather],
    )
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
    )
    
    # 检查 Agent 是否调用了工具
    messages = result["messages"]
    tool_calls = [m for m in messages if hasattr(m, "tool_calls") and m.tool_calls]
    assert len(tool_calls) > 0
```

---

## 常见错误与排查

### 错误 1：描述太模糊

```python
# ❌ 模型不知道什么时候调用
@tool
def query(data: str) -> str:
    """查询"""
    ...

# ✅ 明确说明用途
@tool
def query_order_status(order_id: str) -> str:
    """查询订单状态。当用户询问订单、物流、配送时使用。"""
    ...
```

### 错误 2：参数名不匹配

```python
# ❌ 工具定义的参数名和调用时不一致
@tool
def get_weather(city_name: str) -> str:  # 参数名是 city_name
    ...

# 模型可能生成: get_weather("北京")
# 但工具期望: get_weather({"city_name": "北京"})
```

### 错误 3：工具抛出异常

```python
# ❌ 异常会导致 Agent 循环中断
@tool
def risky_tool(query: str) -> str:
    result = some_api.call(query)  # 可能抛出异常
    return result

# ✅ 捕获异常并返回错误信息
@tool
def safe_tool(query: str) -> str:
    try:
        result = some_api.call(query)
        return result
    except Exception as e:
        return f"工具执行失败: {e}"
```

---

## 实战练习

### 练习 1：基础工具（简单）

定义一个工具 `convert_currency`，可以将人民币转换为美元。汇率固定为 1 USD = 7.2 CNY。

### 练习 2：工具集（中等）

构建一个包含 3 个工具的集合：获取当前时间、计算数学表达式、文本统计（字数、行数）。

### 练习 3：安全工具（挑战）

设计一个文件读取工具，但要确保：
1. 只能读取指定目录下的文件
2. 不能读取 .env 等敏感文件
3. 文件大小不能超过 1MB

---

## 本章小结

**你学到了**：

- 三种定义工具的方式：@tool 装饰器（推荐）、Pydantic 模型、BaseTool 继承
- 工具描述是模型决定调用的唯一依据，要写清楚
- 工具应该返回错误字符串，而不是抛出异常
- 工具调用流程：模型推理 → 生成 tool_calls → 执行工具 → 返回 ToolMessage → 模型继续
- 安全性很重要：避免 eval、验证输入、限制权限

**下一步**：

→ [下一章：Agent](ch06-agents.md)

理解 LangChain 最核心的概念——Agent。

---

*下一章：[Agent →](ch06-agents.md)*
