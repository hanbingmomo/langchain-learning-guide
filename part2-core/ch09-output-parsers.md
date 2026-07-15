# 第九章：输出解析——让模型输出结构化数据

[← 目录](../README.md) | [← 上一章](ch08-prompts.md)

---

## 开篇引言

LLM 输出的是自由文本，但你的程序需要结构化数据。比如用户说"帮我查一下张三的订单"，模型返回一段自然语言描述，但你的数据库需要的是 `{"customer_name": "张三", "action": "query_order"}` 这样的结构化数据。

输出解析器就是连接"自由文本"和"结构化数据"的桥梁。

学完本章，你将能够：
- 理解输出解析器的作用和分类
- 使用 `StrOutputParser`、`JsonOutputParser` 等基础解析器
- 用 `with_structured_output` 实现类型安全的结构化输出
- 在 Agent 中使用结构化输出
- 处理解析错误和边界情况

**前置知识**：第八章的提示词模板。

---

## 9.1 为什么需要输出解析？

### 问题场景

```python
# ❌ 直接使用模型输出
model = init_chat_model("openai:gpt-5.5")
response = model.invoke("提取以下文本中的个人信息：张三，25岁，住在北京")

# response 是 AIMessage，内容是自由文本
print(response.content)
# "根据文本，提取的个人信息如下：
#  姓名：张三
#  年龄：25岁
#  城市：北京"

# 你需要手动解析这些文本...
```

### 解决方案

```python
# ✅ 使用输出解析器
from pydantic import BaseModel, Field

class PersonInfo(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    city: str = Field(description="城市")

model = init_chat_model("openai:gpt-5.5")
structured_model = model.with_structured_output(PersonInfo)

result = structured_model.invoke("提取以下文本中的个人信息：张三，25岁，住在北京")

# result 是 Pydantic 对象，可以直接访问属性
print(result.name)  # "张三"
print(result.age)   # 25
print(result.city)  # "北京"
```

### 输出解析器的作用

| 作用 | 说明 |
|------|------|
| **类型安全** | 确保输出符合预期的类型 |
| **自动验证** | 验证输出是否符合 Schema |
| **错误处理** | 处理解析失败的情况 |
| **代码补全** | IDE 可以提供属性补全 |

---

## 9.2 基础解析器

### StrOutputParser：提取字符串

最简单的解析器，直接从 `AIMessage` 中提取字符串内容。

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

parser = StrOutputParser()

# 输入 AIMessage，输出字符串
result = parser.invoke(AIMessage(content="你好"))
print(result)  # "你好"
print(type(result))  # <class 'str'>
```

### JsonOutputParser：解析 JSON

从模型输出中提取并解析 JSON 数据。

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()

# 输入包含 JSON 的文本
result = parser.invoke(AIMessage(content='{"name": "张三", "age": 25}'))
print(result)  # {"name": "张三", "age": 25}
print(type(result))  # <class 'dict'>
```

### 在管道中使用

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("用一句话解释：{topic}")
model = init_chat_model("openai:gpt-5.5")
parser = StrOutputParser()

chain = prompt | model | parser
result = chain.invoke({"topic": "装饰器"})
print(type(result))  # <class 'str'>
```

---

## 9.3 结构化输出（最强大）

### 使用 `with_structured_output`

这是最推荐的方式，它能保证输出的类型安全。

```python
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

# 定义输出结构
class PersonInfo(BaseModel):
    """个人信息"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    skills: list[str] = Field(description="技能列表")

model = init_chat_model("openai:gpt-5.5")

# 使用 with_structured_output
structured_model = model.with_structured_output(PersonInfo)

# 调用
result = structured_model.invoke(
    "从以下文本中提取个人信息：张三，25岁，会Python和Java"
)

print(result.name)      # "张三"
print(result.age)       # 25
print(result.skills)    # ["Python", "Java"]
print(type(result))     # <class 'PersonInfo'>
```

### 工作原理

```
1. 定义 Pydantic 模型
   class PersonInfo(BaseModel):
       name: str
       age: int
           │
           ▼
2. LangChain 将 Pydantic 转换为 JSON Schema
   {
     "type": "object",
     "properties": {
       "name": {"type": "string"},
       "age": {"type": "integer"}
     }
   }
           │
           ▼
3. 将 Schema 传给模型
   "请按照这个 JSON Schema 输出"
           │
           ▼
4. 模型生成符合 Schema 的 JSON
   {"name": "张三", "age": 25}
           │
           ▼
5. LangChain 解析 JSON 并验证
   验证通过 → 返回 Pydantic 实例
   验证失败 → 抛出异常
```

### 复杂的结构化输出

```python
from pydantic import BaseModel, Field
from enum import Enum

class Sentiment(str, Enum):
    """情感类型"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"

class AnalysisResult(BaseModel):
    """分析结果"""
    sentiment: Sentiment = Field(description="情感类型")
    confidence: float = Field(ge=0, le=1, description="置信度 0-1")
    keywords: list[str] = Field(description="关键词列表")
    summary: str = Field(description="一句话总结")

# 使用
structured_model = model.with_structured_output(AnalysisResult)
result = structured_model.invoke(
    "分析以下评论的情感：这家餐厅的菜非常好吃，服务也很棒！"
)

print(result.sentiment)    # Sentiment.POSITIVE
print(result.confidence)   # 0.95
print(result.keywords)     # ["好吃", "服务棒"]
print(result.summary)      # "正面评价，对菜品和服务都满意"
```

---

## 9.4 Agent 中的结构化输出

### 使用 `response_format` 参数

```python
from pydantic import BaseModel
from langchain.agents import create_agent

class WeatherReport(BaseModel):
    """天气报告"""
    city: str
    temperature: str
    condition: str
    advice: str

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    response_format=WeatherReport,  # 指定输出格式
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "北京天气怎么样？"}]}
)

# 结构化输出在 structured_response 键中
report = result["structured_response"]
print(report.city)       # "北京"
print(report.temperature) # "25°C"
print(report.condition)  # "晴天"
print(report.advice)     # "适合外出"
```

### 分析 Agent 的执行过程

```python
# 查看完整的消息历史
for i, msg in enumerate(result["messages"]):
    print(f"--- 步骤 {i+1} ---")
    print(f"类型: {type(msg).__name__}")
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"工具调用: {msg.tool_calls}")
    print(f"内容: {msg.content[:100]}...")
    print()

# 最终的结构化输出
print("结构化输出:")
print(result["structured_response"])
```

---

## 9.5 自定义输出解析器

### 继承 BaseLLMOutputParser

```python
from langchain_core.output_parsers import BaseLLMOutputParser
from langchain_core.messages import AIMessage

class CustomParser(BaseLLMOutputParser):
    """自定义输出解析器"""
    
    def parse_result(self, result, *, partial=False):
        """解析模型输出"""
        message = result[0]  # 获取 AIMessage
        content = message.content
        
        # 自定义解析逻辑
        if "是" in content:
            return True
        elif "否" in content:
            return False
        else:
            return None
    
    @property
    def _type(self):
        return "custom_parser"

# 使用
parser = CustomParser()
result = parser.invoke([AIMessage(content="是的，这个方案可行")])
print(result)  # True
```

### 使用 RunnableLambda 自定义解析

```python
from langchain_core.runnables import RunnableLambda

def custom_parse(message: AIMessage) -> dict:
    """自定义解析函数"""
    content = message.content
    
    # 简单的关键词提取
    keywords = [word for word in content.split() if len(word) > 2]
    
    return {
        "original": content,
        "keywords": keywords,
        "length": len(content),
    }

# 在管道中使用
chain = prompt | model | RunnableLambda(custom_parse)
result = chain.invoke({"text": "Python是一种简单易学的编程语言"})
print(result)
# {'original': 'Python是一种简单易学的编程语言', 'keywords': ['Python是一种简单易学的编程语言'], 'length': 20}
```

---

## 9.6 错误处理与重试

### 解析失败的情况

```python
from pydantic import BaseModel, Field

class StrictOutput(BaseModel):
    """严格格式的输出"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄，必须是整数")

# 如果模型输出不符合格式，会抛出异常
try:
    result = structured_model.invoke("张三今年二十五岁")
except Exception as e:
    print(f"解析失败: {e}")
```

### 使用 `model.with_structured_output` 的重试机制

```python
# 带重试的结构化输出
structured_model = model.with_structured_output(StrictOutput)

# 如果解析失败，可以重试
for attempt in range(3):
    try:
        result = structured_model.invoke("提取：张三，25岁")
        break
    except Exception as e:
        print(f"尝试 {attempt + 1} 失败: {e}")
        if attempt == 2:
            raise
```

### 更健壮的解析

```python
from pydantic import BaseModel, Field, field_validator

class FlexibleOutput(BaseModel):
    """灵活格式的输出"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    
    @field_validator("age", mode="before")
    def parse_age(cls, v):
        """尝试将字符串转换为整数"""
        if isinstance(v, str):
            # 提取数字
            import re
            numbers = re.findall(r'\d+', v)
            if numbers:
                return int(numbers[0])
        return v

# 使用
structured_model = model.with_structured_output(FlexibleOutput)
result = structured_model.invoke("张三今年二十五岁")
print(result.age)  # 25（自动从"二十五"提取）
```

---

## 9.7 实战：构建一个完整的数据提取管道

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser

# 1. 定义输出结构
class ContactInfo(BaseModel):
    """联系信息"""
    name: str = Field(description="姓名")
    phone: str = Field(description="电话号码")
    email: str = Field(description="邮箱地址")
    company: str = Field(default="未知", description="公司名称")

# 2. 创建提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个信息提取助手。

请从用户输入中提取联系信息，并按以下JSON格式输出：
{format_instructions}"""),
    ("human", "{text}"),
])

# 3. 创建模型和解析器
model = init_chat_model("openai:gpt-5.5")
structured_model = model.with_structured_output(ContactInfo)

# 4. 构建完整的提取链
extraction_chain = (
    prompt
    | model
    | StrOutputParser()
)

# 5. 使用
text = "请联系张三，电话13800138000，邮箱zhangsan@example.com，他在腾讯工作。"

result = extraction_chain.invoke({
    "text": text,
    "format_instructions": """{
  "name": "姓名",
  "phone": "电话",
  "email": "邮箱",
  "company": "公司"
}"""
})

print(result)
```

---

## 常见错误与排查

### 错误 1：模型输出格式不匹配

```python
# ❌ 模型输出不是有效的 JSON
result = parser.invoke(AIMessage(content="这是一个普通文本"))

# ✅ 在提示词中明确要求 JSON 格式
prompt = ChatPromptTemplate.from_template("""
请以JSON格式输出以下信息：
{format_instructions}

输入：{text}
""")
```

### 错误 2：字段类型不匹配

```python
# ❌ 模型输出字符串，但期望整数
class StrictOutput(BaseModel):
    age: int = Field(description="年龄")

# ✅ 使用 field_validator 进行类型转换
    @field_validator("age", mode="before")
def parse_age(cls, v):
    if isinstance(v, str):
        import re
        numbers = re.findall(r'\d+', v)
        if numbers:
            return int(numbers[0])
    return v
```

### 错误 3：缺少必填字段

```python
# ❌ 模型没有输出所有必填字段
class StrictOutput(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")

# ✅ 使用默认值或 field_validator
class FlexibleOutput(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(default=0, description="年龄")
```

---

## 实战练习

### 练习 1：基础解析（简单）

创建一个解析器，从模型输出中提取所有 URL 链接。

### 练习 2：复杂结构化输出（中等）

设计一个产品评论分析器，输出包含：
- 情感（正面/负面/中性）
- 置信度（0-1）
- 关键词列表
- 改进建议

### 练习 3：完整的数据提取管道（挑战）

构建一个完整的联系信息提取系统，要求：
1. 支持多种输入格式
2. 自动验证和清洗数据
3. 处理缺失字段
4. 输出标准化的 JSON

---

## 本章小结

**你学到了**：

- 输出解析器是连接自由文本和结构化数据的桥梁
- `StrOutputParser` 提取字符串
- `JsonOutputParser` 解析 JSON
- `with_structured_output` 实现类型安全的结构化输出
- 自定义解析器可以处理复杂的解析逻辑
- 错误处理和重试是保证鲁棒性的关键

**下一步**：

→ [下一章：记忆系统](ch10-memory.md)

学习如何让 Agent 记住对话历史。

---

*下一章：[记忆系统 →](ch10-memory.md)*
