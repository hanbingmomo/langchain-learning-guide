# 第八章：提示词模板——与模型沟通的艺术

[← 目录](../README.md) | [← 上一章](ch07-runnable.md)

---

## 开篇引言

提示词是与 LLM 沟通的唯一方式。同样的问题，不同的提示词可以导致完全不同的回答质量。

想象一个场景：你正在构建一个客服系统。用户问"我的订单怎么了？"。一个简单的提示词可能只返回"请提供订单号"，而一个好的提示词会返回"您好！请提供您的订单号，我会立即为您查询物流状态。"

学完本章，你将能够：
- 用 `ChatPromptTemplate` 创建灵活的提示词
- 使用 `MessagesPlaceholder` 管理对话历史
- 掌握 Few-shot 提示的技巧
- 设计系统提示词来控制模型行为
- 构建复杂的提示词模板

**前置知识**：第三章的消息系统。

---

## 8.1 为什么需要提示词模板？

### 直接拼接字符串的问题

```python
# ❌ 直接拼接：容易出错、难以复用
user_input = "什么是装饰器？"
prompt = f"用简单易懂的方式解释：{user_input}"

# ❌ 如果用户输入包含特殊字符，可能破坏格式
user_input = "{system}"  # 花括号会被当作模板变量
prompt = f"解释：{user_input}"
```

### 提示词模板的优势

```python
# ✅ 使用模板：安全、灵活、可复用
prompt = ChatPromptTemplate.from_template(
    "用简单易懂的方式解释：{question}"
)

# 安全：特殊字符不会破坏格式
result = prompt.invoke({"question": "什么是{system}？"})
```

---

## 8.2 基本用法：ChatPromptTemplate

### 最简单的模板

```python
from langchain_core.prompts import ChatPromptTemplate

# 创建模板
prompt = ChatPromptTemplate.from_template(
    "你是一个{role}。请用{style}的方式回答：{question}"
)

# 使用模板
messages = prompt.invoke({
    "role": "Python教师",
    "style": "简单易懂",
    "question": "什么是装饰器？"
})

print(messages)
# ChatPromptTemplate 的输出是一个消息列表
```

### 输出格式

```python
# prompt.invoke() 返回的是一个字典
result = prompt.invoke({"role": "助手", "style": "专业", "question": "什么是AI？"})

# 你可以直接传给模型
response = model.invoke(result)
```

### 多变量模板

```python
# 复杂的模板可以有多个变量
prompt = ChatPromptTemplate.from_template("""
你是一个{domain}领域的专家。

用户的问题是：{question}

请用{language}回答，要求：
1. 回答要准确
2. 举例说明
3. 避免专业术语
""")

result = prompt.invoke({
    "domain": "机器学习",
    "question": "什么是过拟合？",
    "language": "中文",
    "expertise_level": "初级",
})
```

---

## 8.3 消息模板

### 使用 `from_messages` 构建多条消息

```python
from langchain_core.prompts import ChatPromptTemplate

# 创建包含系统消息的模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}"),
    ("human", "{question}"),
])

result = prompt.invoke({
    "role": "Python教师",
    "question": "什么是装饰器？"
})
```

### 消息类型

```python
# 系统消息
("system", "你是一个助手")

# 用户消息
("human", "{question}")

# AI 消息（用于 few-shot）
("ai", "这是一个示例回答")
```

### 使用 MessagesPlaceholder 管理对话历史

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 带历史消息的模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}"),
    MessagesPlaceholder(variable_name="history"),  # 历史消息占位符
    ("human", "{question}"),
])

# 使用
messages = prompt.invoke({
    "role": "助手",
    "history": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮你的？"},
    ],
    "question": "今天天气怎么样？",
})
```

### 动态系统消息

```python
# 系统消息也可以是动态的
prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

# 根据不同场景使用不同的系统消息
customer_service_prompt = prompt.invoke({
    "system_prompt": "你是一个专业的客服助手，语气要友好。",
    "history": [],
    "question": "我的订单怎么了？",
})

tech_support_prompt = prompt.invoke({
    "system_prompt": "你是一个技术支持专家，语气要专业。",
    "history": [],
    "question": "我的软件崩溃了。",
})
```

---

## 8.4 Few-shot 提示

Few-shot 提示通过提供示例来引导模型生成更好的回答。

### 基本用法

```python
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

# 定义示例
examples = [
    {"input": "高兴", "output": "开心、快乐、愉悦"},
    {"input": "悲伤", "output": "难过、忧伤、沮丧"},
]

# 示例模板
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# Few-shot 模板
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 完整提示词
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个同义词专家"),
    few_shot_prompt,
    ("human", "{input}"),
])

# 使用
result = prompt.invoke({"input": "愤怒"})
print(result)
```

### 动态 Few-shot 示例

```python
# 根据输入动态选择示例
def get_relevant_examples(query: str) -> list[dict]:
    """根据查询选择相关的示例"""
    # 实际项目中可以从向量存储中检索相似示例
    if "翻译" in query:
        return [
            {"input": "Hello", "output": "你好"},
            {"input": "Thank you", "output": "谢谢"},
        ]
    else:
        return [
            {"input": "高兴", "output": "开心、快乐、愉悦"},
            {"input": "悲伤", "output": "难过、忧伤、沮丧"},
        ]

# 动态 Few-shot
dynamic_few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    input_variables=["query"],
    examples=get_relevant_examples("请翻译这段话"),
)
```

### Few-shot 的最佳实践

```python
# 1. 示例要多样化
examples = [
    {"input": "正面", "output": "优秀、出色、卓越"},
    {"input": "负面", "output": "糟糕、差劲、失败"},
    {"input": "中性", "output": "普通、一般、平常"},
]

# 2. 示例要覆盖边界情况
examples = [
    {"input": "简单问题", "output": "直接回答"},
    {"input": "复杂问题", "output": "分步骤回答"},
    {"input": "模糊问题", "output": "先澄清再回答"},
]

# 3. 示例数量控制在 3-5 个
# 太少：引导不足
# 太多：占用上下文窗口
```

---

## 8.5 系统提示词设计

### 好的系统提示词的要素

```python
system_prompt = """你是一个专业的客服助手。

## 身份
- 你代表 ABC 公司
- 你的名字是小助手
- 你友好、专业、耐心

## 能力
- 查询订单状态
- 解答常见问题
- 处理投诉和建议

## 规则
1. 始终保持礼貌和专业
2. 如果不确定答案，建议转接人工
3. 不要编造信息
4. 保护用户隐私

## 回答风格
- 使用简洁明了的语言
- 避免专业术语
- 必要时使用列表或步骤"""
```

### 系统提示词的常见模式

```python
# 1. 角色定义模式
system_prompt = """你是一个{role}。

你的职责是：
- {responsibility_1}
- {responsibility_2}

你的回答风格：{style}"""

# 2. 约束模式
system_prompt = """你是一个助手。

## 必须做
- 回答要准确
- 使用中文

## 禁止做
- 不要编造信息
- 不要泄露内部信息

## 边界情况
- 如果不确定，说"我不确定"
- 如果无法回答，说"这超出了我的能力范围"
"""
```

---

## 8.6 复杂的提示词模板

### 多步骤提示词

```python
# 场景：代码审查助手
code_review_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个代码审查助手。

审查步骤：
1. 检查代码语法
2. 检查代码风格
3. 检查潜在bug
4. 给出改进建议

请按步骤输出审查结果。"""),
    ("human", """请审查以下代码：

语言：{language}
代码：
```{language}
{code}
```"""),
])
```

### 条件提示词

```python
# 根据不同条件使用不同的提示词
def create_prompt(user_level: str) -> ChatPromptTemplate:
    if user_level == "beginner":
        return ChatPromptTemplate.from_messages([
            ("system", "你是一个耐心的老师，用简单易懂的语言解释概念。"),
            ("human", "{question}"),
        ])
    else:
        return ChatPromptTemplate.from_messages([
            ("system", "你是一个技术专家，用专业术语回答问题。"),
            ("human", "{question}"),
        ])

beginner_prompt = create_prompt("beginner")
expert_prompt = create_prompt("expert")
```

### 带输出格式的提示词

```python
# 要求模型输出特定格式
structured_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个信息提取助手。

请从用户输入中提取信息，并按以下格式输出：

姓名：[提取的姓名]
年龄：[提取的年龄]
城市：[提取的城市]

如果信息不存在，请填写"未知"。"""),
    ("human", "{text}"),
])

result = structured_prompt.invoke({
    "text": "我叫张三，今年25岁，住在北京。"
})
```

---

## 8.7 提示词测试与调试

### 测试模板

```python
# 测试模板是否正确
prompt = ChatPromptTemplate.from_template(
    "用{style}的方式解释：{topic}"
)

# 测试用例
test_cases = [
    {"style": "简单", "topic": "装饰器"},
    {"style": "专业", "topic": "元类"},
    {"style": "幽默", "topic": "GIL"},
]

for test in test_cases:
    result = prompt.invoke(test)
    print(f"输入: {test}")
    print(f"输出: {result}")
    print()
```

### 调试技巧

```python
# 1. 打印模板的输入变量
print(prompt.input_variables)  # ['style', 'topic']

# 2. 打印模板的完整格式
print(prompt.format(style="简单", topic="装饰器"))

# 3. 检查消息类型
for message in result.messages:
    print(f"类型: {type(message).__name__}")
    print(f"内容: {message.content}")
    print()
```

---

## 常见错误与排查

### 错误 1：变量名不匹配

```python
# ❌ 模板中使用 {topic}，但传入 {"subject": "装饰器"}
prompt = ChatPromptTemplate.from_template("解释{topic}")
result = prompt.invoke({"subject": "装饰器"})  # 报错

# ✅ 确保变量名一致
result = prompt.invoke({"topic": "装饰器"})
```

### 错误 2：忘记导入 MessagesPlaceholder

```python
# ❌ 错误：使用 MessagesPlaceholder 但没有导入
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个助手"),
    MessagesPlaceholder(variable_name="history"),  # 报错
])

# ✅ 正确：导入
from langchain_core.prompts import MessagesPlaceholder
```

### 错误 3：Few-shot 示例格式错误

```python
# ❌ 示例模板和实际示例格式不匹配
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])
examples = [{"question": "什么是AI？", "answer": "人工智能"}]  # 键名不匹配

# ✅ 确保键名一致
examples = [{"input": "什么是AI？", "output": "人工智能"}]
```

---

## 实战练习

### 练习 1：基础模板（简单）

创建一个翻译助手模板，可以将中文翻译成英文，支持不同的翻译风格（正式、非正式）。

### 练习 2：对话模板（中等）

构建一个客服对话模板，包含：
1. 系统提示词
2. 对话历史
3. 当前用户输入

### 练习 3：复杂模板（挑战）

设计一个代码审查助手模板，要求：
1. 接收代码和语言
2. 按步骤输出审查结果
3. 支持不同编程语言
4. 使用 Few-shot 示例

---

## 本章小结

**你学到了**：

- `ChatPromptTemplate` 是创建提示词模板的主要工具
- `MessagesPlaceholder` 可以管理对话历史
- Few-shot 提示通过示例引导模型
- 好的系统提示词包含身份、能力、规则、风格
- 测试和调试模板是保证质量的关键

**下一步**：

→ [下一章：输出解析](ch09-output-parsers.md)

学习如何将模型的输出解析为结构化数据。

---

*下一章：[输出解析 →](ch09-output-parsers.md)*
