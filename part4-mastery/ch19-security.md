# 第十九章：安全与最佳实践

[← 目录](../README.md) | [← 上一章](ch18-performance.md)

---

## 开篇引言

安全是生产环境中最重要的考虑因素之一。API Key 泄露、用户数据泄露、恶意输入攻击——这些都是你必须防范的风险。

这一章，我们将学习如何安全地使用 LangChain，保护你的应用和用户数据。

学完本章，你将能够：
- 安全地管理 API Key
- 验证和过滤用户输入
- 过滤敏感信息输出
- 实施速率限制和访问控制

**前置知识**：第十八章的性能优化。

---

## 19.1 API Key 安全

### 常见错误

```python
# ❌ 不要这样：硬编码 API Key
api_key = "sk-your-key-here"  # 会被提交到 Git！

# ❌ 不要这样：打印 API Key
print(f"API Key: {api_key}")  # 会显示在日志中！

# ❌ 不要这样：传递给不信任的第三方
send_to_third_party(api_key)  # 可能被泄露！
```

### 正确做法

```python
# ✅ 使用环境变量
import os
api_key = os.getenv("OPENAI_API_KEY")

# ✅ 使用 .env 文件（不要提交到 Git）
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# ✅ 在 .gitignore 中忽略 .env
# .gitignore
.env
*.env
```

### .env 文件模板

```bash
# .env.example（提交到 Git，供其他开发者参考）
OPENAI_API_KEY=your-api-key-here
LANGSMITH_API_KEY=your-langsmith-key-here
```

---

## 19.2 输入验证

### 使用 Pydantic 验证

```python
from pydantic import BaseModel, Field, field_validator

class UserInput(BaseModel):
    """用户输入"""
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="用户问题"
    )
    
    @field_validator("question")
    def validate_question(cls, v):
        """验证用户输入"""
        # 1. 检查长度
        if len(v) > 1000:
            raise ValueError("问题太长，请简化后重试")
        
        # 2. 检查是否包含恶意内容
        if "<script>" in v.lower():
            raise ValueError("输入包含不允许的内容")
        
        # 3. 检查是否包含敏感信息
        if "password" in v.lower() or "密码" in v:
            raise ValueError("请勿在问题中包含密码")
        
        return v
```

### 工具输入验证

```python
from langchain.tools import tool

@tool
def query_order(order_id: str) -> str:
    """查询订单状态。
    
    Args:
        order_id: 订单号，格式为 "ORD" + 三位数字
    """
    # 验证订单号格式
    import re
    if not re.match(r"^ORD\d{3}$", order_id):
        return "订单号格式不正确，应为 ORD + 三位数字，如 ORD001"
    
    # 查询订单
    order = orders_db.get(order_id)
    if not order:
        return f"未找到订单 {order_id}"
    
    return f"订单 {order_id}: {order.status}"
```

---

## 19.3 输出过滤

### 过滤敏感信息

```python
import re

def filter_output(text: str) -> str:
    """过滤敏感信息"""
    # 1. 过滤 API Key
    text = re.sub(r'sk-[a-zA-Z0-9]{48}', '[REDACTED]', text)
    
    # 2. 过滤电话号码
    text = re.sub(r'1[3-9]\d{9}', '[电话已隐藏]', text)
    
    # 3. 过滤邮箱地址
    text = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[邮箱已隐藏]', text)
    
    # 4. 过滤身份证号
    text = re.sub(r'\d{17}[\dXx]', '[身份证已隐藏]', text)
    
    return text

# 在 Agent 中使用
def chat_with_filter(user_input: str) -> str:
    """带过滤的聊天"""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )
    response = result["messages"][-1].content
    return filter_output(response)
```

### 工具输出过滤

```python
from langchain.tools import tool

@tool
def get_user_info(user_id: str) -> str:
    """获取用户信息"""
    user = query_user_database(user_id)
    
    # 过滤敏感信息
    return f"""
    姓名: {user.name}
    手机: [已隐藏]
    邮箱: [已隐藏]
    地址: {user.city}
    """
```

---

## 19.4 速率限制

### 基本速率限制

```python
import time
from collections import defaultdict

class RateLimiter:
    """简单的速率限制器"""
    
    def __init__(self, max_requests: int = 10, time_window: int = 60):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = defaultdict(list)
    
    def is_allowed(self, user_id: str) -> bool:
        """检查是否允许请求"""
        now = time.time()
        user_requests = self.requests[user_id]
        
        # 清理过期的请求记录
        user_requests = [r for r in user_requests if now - r < self.time_window]
        self.requests[user_id] = user_requests
        
        # 检查是否超过限制
        if len(user_requests) >= self.max_requests:
            return False
        
        # 记录当前请求
        user_requests.append(now)
        return True

# 使用
rate_limiter = RateLimiter(max_requests=10, time_window=60)

def chat_with_rate_limit(user_id: str, message: str) -> str:
    """带速率限制的聊天"""
    if not rate_limiter.is_allowed(user_id):
        return "请求过于频繁，请稍后再试。"
    
    return chat(message)
```

### 使用 LangChain 的重试机制

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5.5")

# 添加重试机制（处理 API 限流）
model_with_retry = model.with_retry(
    stop_after_attempt=5,
    wait_exponential_jitter=True,
    min_wait=1,
    max_wait=60,
    retry_on_exceptions=(RateLimitError,),
)
```

---

## 19.5 访问控制

### 基于角色的访问控制

```python
from enum import Enum

class UserRole(str, Enum):
    USER = "user"
    ADMIN = "admin"
    SUPPORT = "support"

class AccessControl:
    """访问控制"""
    
    def __init__(self):
        self.permissions = {
            UserRole.USER: ["query_order", "search_faq"],
            UserRole.ADMIN: ["query_order", "search_faq", "manage_users", "view_analytics"],
            UserRole.SUPPORT: ["query_order", "search_faq", "escalate_to_human"],
        }
    
    def has_permission(self, role: UserRole, tool_name: str) -> bool:
        """检查是否有权限"""
        return tool_name in self.permissions.get(role, [])

# 使用
access_control = AccessControl()

def get_tools_for_role(role: UserRole) -> list:
    """获取角色可用的工具"""
    all_tools = [query_order, search_faq, escalate_to_human]
    return [t for t in all_tools if access_control.has_permission(role, t.name)]
```

---

## 19.6 日志和审计

### 安全日志

```python
import logging
from datetime import datetime

# 配置安全日志
security_logger = logging.getLogger("security")
security_logger.setLevel(logging.INFO)

def log_security_event(event_type: str, user_id: str, details: str):
    """记录安全事件"""
    security_logger.info(f"[{datetime.now()}] {event_type}: user={user_id}, details={details}")

# 记录各种安全事件
log_security_event("LOGIN_SUCCESS", "user123", "登录成功")
log_security_event("RATE_LIMIT", "user456", "超过速率限制")
log_security_event("INVALID_INPUT", "user789", "输入验证失败")
log_security_event("UNAUTHORIZED", "user012", "未授权访问")
```

### 审计日志

```python
import json
from datetime import datetime

def audit_log(action: str, user_id: str, input_data: str, output_data: str):
    """审计日志"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "action": action,
        "user_id": user_id,
        "input": input_data[:200],
        "output": output_data[:200],
    }
    
    # 写入审计日志文件
    with open("audit.log", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
```

---

## 19.7 生产环境安全清单

### 安全配置

```python
# 1. 不要在代码中硬编码敏感信息
# ❌
api_key = "sk-..."

# ✅
api_key = os.getenv("OPENAI_API_KEY")

# 2. 使用 HTTPS
# ❌
url = "http://api.example.com"

# ✅
url = "https://api.example.com"

# 3. 验证输入
# ❌
user_input = request.form["input"]  # 直接使用用户输入

# ✅
user_input = validate_input(request.form["input"])

# 4. 过滤输出
# ❌
return response  # 可能包含敏感信息

# ✅
return filter_output(response)
```

### 安全最佳实践

| 实践 | 说明 |
|------|------|
| **最小权限原则** | 只给 Agent 必要的工具和权限 |
| **输入验证** | 验证所有用户输入 |
| **输出过滤** | 过滤敏感信息 |
| **速率限制** | 防止滥用 |
| **日志审计** | 记录所有操作 |
| **定期更新** | 保持依赖最新 |

---

## 常见错误与排查

### 错误 1：API Key 泄露

```python
# ❌ 问题：API Key 被提交到 Git
# ✅ 解决：
# 1. 立即轮换 API Key
# 2. 从 Git 历史中删除
# 3. 使用 .gitignore 忽略 .env
```

### 错误 2：输入验证不足

```python
# ❌ 问题：没有验证用户输入
result = agent.invoke(
    {"messages": [{"role": "user", "content": user_input}]}
)

# ✅ 解决：验证输入
validated_input = validate_input(user_input)
result = agent.invoke(
    {"messages": [{"role": "user", "content": validated_input}]}
)
```

### 错误 3：没有速率限制

```python
# ❌ 问题：任何人都可以无限调用
# ✅ 解决：添加速率限制
if not rate_limiter.is_allowed(user_id):
    return "请求过于频繁，请稍后再试。"
```

---

## 实战练习

### 练习 1：输入验证（简单）

实现一个输入验证器，检查用户输入的长度和内容。

### 练习 2：输出过滤（中等）

实现一个输出过滤器，过滤电话号码、邮箱地址等敏感信息。

### 练习 3：完整的安全系统（挑战）

构建一个完整的安全系统，包含：
1. 输入验证
2. 输出过滤
3. 速率限制
4. 访问控制
5. 日志审计

---

## 本章小结

**你学到了**：

- API Key 要使用环境变量，不要硬编码
- 使用 Pydantic 验证用户输入
- 过滤输出中的敏感信息
- 实施速率限制防止滥用
- 使用日志审计记录操作

**下一步**：

→ [下一章：进阶主题](ch20-advanced-topics.md)

学习自定义 Runnable、LangGraph 集成等高级主题。

---

*下一章：[进阶主题 →](ch20-advanced-topics.md)*
