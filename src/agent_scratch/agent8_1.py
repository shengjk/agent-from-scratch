# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/30/26
import json
import copy
import inspect
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Callable, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI


# agent loop + 上下文压缩 + 权限审批 + 动态工具路由 + 按需计划
# ==================== 1. 通用工具与 JSON 解析辅助 ====================
def extract_json_from_text(text: str) -> Optional[dict]:
    """从模型输出中稳健提取 JSON 对象（兼容 ```json 代码块包裹与思考模型输出）"""
    if not text:
        return None
    cleaned = text.strip()
    # 去掉 markdown 代码块围栏
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # 兜底：截取第一个 { 到最后一个 }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


def safe_extract_message(response: Any) -> Tuple[Optional[Any], Optional[str]]:
    """安全解析 OpenAI 兼容网关返回结果，兼容异常错误字符串"""
    if isinstance(response, str):
        err_text = response.strip()
        if err_text.startswith("data:"):
            err_text = err_text[5:].strip()
        try:
            err_json = json.loads(err_text)
            if "error" in err_json:
                msg = err_json["error"].get("message", err_text)
                return None, f"⚠️ 请求被上游网关拦截: {msg}"
        except Exception:
            pass
        return None, f"⚠️ 模型接口返回了非预期的文本响应: {response}"

    if not hasattr(response, "choices") or not response.choices:
        return None, f"⚠️ 接口未返回有效的 choices 结果: {response}"

    return response.choices[0].message, None


# ==================== 2. 权限策略引擎定义 ====================
class PermissionLevel(str, Enum):
    """工具权限等级"""
    AUTO = "AUTO"        # 自动放行：只读、无副作用、安全操作
    CONFIRM = "CONFIRM"  # 审批放行：有副作用、写操作、资金/高危操作
    DENY = "DENY"        # 严格阻断：禁用操作或命中黑名单


class PermissionMode(str, Enum):
    """Agent 全局运行模式"""
    NORMAL = "normal"  # 默认安全模式：严格按照工具自身策略执行
    YOLO = "yolo"      # 极客/全自动模式

'''
自动生成主要用于存储数据的类（数据类）的样板代码。
写普通类时，如果只是存几个字段，往往要手写 __init__、__repr__、__eq__ 等方法；加上 @dataclass 后，Python 会根据字段声明自动补全这些方法，代码更短、更不容易出错。
'''
@dataclass
class ToolDefinition:
    """工具元数据载体"""
    name: str
    func: Callable
    schema: dict
    permission: PermissionLevel
    domain: str = "general"
    validator: Callable[[dict], Any] = None


TOOL_REGISTRY: Dict[str, ToolDefinition] = {}


def strict_schema(schema: dict) -> dict:
    """将工具参数转换为严格模式：所有属性必填，可选属性允许 null。"""
    schema = copy.deepcopy(schema)
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        originally_required = set(schema.get("required", []))
        for name, value in properties.items():
            value = strict_schema(value)
            if name not in originally_required:
                value["type"] = [value["type"], "null"]
            properties[name] = value
        schema["additionalProperties"] = False
        schema["required"] = list(properties)
    elif schema.get("type") == "array":
        schema["items"] = strict_schema(schema["items"])
    return schema


def validate_arguments(value: Any, schema: dict, path: str = "arguments") -> None:
    """在本地校验当前工具 schema 支持的类型、必填项和枚举。"""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    matches = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if not any(k in matches and matches[k](value) for k in kinds):
        raise ValueError(f"{path} 类型不符合 schema")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} 不在允许的枚举值中")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        missing = set(schema.get("required", [])) - value.keys()
        extra = value.keys() - props.keys()
        if missing or (extra and schema.get("additionalProperties") is False):
            raise ValueError(f"{path} 缺少字段 {sorted(missing)} 或包含多余字段 {sorted(extra)}")
        for key, item in value.items():
            if key in props:
                validate_arguments(item, props[key], f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_arguments(item, schema["items"], f"{path}[{index}]")


def register_tool(
    name: str,
    description: str,
    parameters: dict,
    permission: PermissionLevel = PermissionLevel.AUTO,
    domain: str = "general",
    validator: Callable[[dict], Any] = None,
):
    """工具注册装饰器：将函数实现、OpenAI Schema、权限级别、业务校验器与领域标签声明式合一"""
    def decorator(func: Callable):
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "strict": True,
                "parameters": strict_schema(parameters),
            },
        }
        TOOL_REGISTRY[name] = ToolDefinition(
            name=name,
            func=func,
            schema=schema,
            permission=permission,
            domain=domain,
            validator=validator,
        )
        return func
    return decorator


def generic_security_guard(tool_name: str, args: dict) -> Any:
    """通用自动化安全检查规则"""
    DANGEROUS_PATTERNS = ["rm -rf", "drop database", "<script>", "sudo", ";--"]
    for _, val in args.items():
        if isinstance(val, str):
            val_lower = val.lower()
            for pattern in DANGEROUS_PATTERNS:
                if pattern in val_lower:
                    return PermissionLevel.DENY
    return None


class PolicyEngine:
    """权限策略引擎：负责安全检查与人机协同审批"""
    def __init__(self, mode: PermissionMode = PermissionMode.NORMAL):
        self.mode = mode
        self.global_rules: List[Callable[[str, dict], Any]] = [
            generic_security_guard,
        ]

    def add_rule(self, rule_fn: Callable[[str, dict], Any]):
        self.global_rules.append(rule_fn)

    def evaluate(self, tool_name: str, args: dict) -> PermissionLevel:
        if self.mode == PermissionMode.YOLO:
            return PermissionLevel.AUTO

        tool = TOOL_REGISTRY.get(tool_name)
        if not tool:
            return PermissionLevel.DENY

        for rule in self.global_rules:
            decision = rule(tool_name, args)
            if decision is not None:
                return decision

        if tool.validator:
            decision = tool.validator(args)
            if decision is not None:
                return decision

        return tool.permission

    def request_approval(self, tool_name: str, args: dict) -> bool:
        print("\n" + "=" * 25 + " 🛡️ 策略引擎安全拦截 " + "=" * 25)
        print(f"⚠️  Agent 申请执行高危/写操作: 【{tool_name}】")
        print(f"📋 申请入参: {json.dumps(args, ensure_ascii=False, indent=2)}")
        print("=" * 68)
        confirm = (
            input("👉 策略引擎问询：是否批准执行？(输入 y/yes 批准，其他任意键拒绝): ")
            .strip()
            .lower()
        )
        if confirm in ("y", "yes"):
            print("✅ [审批通过] 策略引擎已授权，开始执行操作...")
            return True
        print("❌ [审批未通过] 策略引擎收到用户拒绝指令！")
        return False


# ==================== 3. 工具池定义 ====================
# --- 领域 A: 机票与出行 ---
@register_tool(
    name="get_flight_number",
    description="根据出发城市、目的城市和日期，查询对应的直飞航班班次号",
    parameters={
        "type": "object",
        "properties": {
            "departure": {"description": "出发地", "type": "string"},
            "destination": {"description": "目的地", "type": "string"},
            "date": {"description": "出发日期", "type": "string"},
        },
        "required": ["departure", "destination", "date"],
    },
    permission=PermissionLevel.AUTO,
    domain="flight",
)
def get_flight_number(date: str, departure: str, destination: str) -> dict:
    flight_db = {
        "北京": {"上海": "CA1234", "广州": "CZ8321"},
        "上海": {"北京": "MU1233", "广州": "CZ8123"},
    }
    dep = departure.replace("市", "").strip()
    dest = destination.replace("市", "").strip()
    number = flight_db.get(dep, {}).get(dest)
    if not number:
        return {"error": f"未查询到 {date} 从 {departure} 到 {destination} 的直飞航班信息"}
    return {"flight_number": number, "departure": dep, "destination": dest, "date": date}


@register_tool(
    name="get_ticket_price",
    description="查询特定航班号在某天的实时机票价格和舱位余票（航班号需包含两位航司字母前缀，如 CA1234、CZ8321）",
    parameters={
        "type": "object",
        "properties": {
            "flight_number": {"description": "完整航班号（如 CA1234、CZ8321）", "type": "string"},
            "date": {"description": "日期", "type": "string"},
        },
        "required": ["flight_number", "date"],
    },
    permission=PermissionLevel.AUTO,
    domain="flight",
)
def get_ticket_price(date: str, flight_number: str) -> dict:
    price_db = {
        "CA1234": "880元",
        "CZ8321": "1250元",
        "MU1233": "760元",
        "CZ8123": "1120元",
    }
    fn = str(flight_number).upper().strip()
    if fn not in price_db:
        return {
            "error": (
                f"未找到航班号 '{flight_number}' 的票价信息。"
                "请检查格式是否包含航司前缀（如 CA1234, CZ8321, MU1233, CZ8123），或先查询准确航班号。"
            )
        }
    return {"flight_number": fn, "date": date, "ticket_price": price_db[fn]}


def validate_passenger_name(args: dict) -> Any:
    name = args.get("passenger_name", "")
    if "测试" in name or "test" in name.lower() or len(name.strip()) < 2:
        return PermissionLevel.DENY
    return None


@register_tool(
    name="book_flight_ticket",
    description="为旅客在线预订购买指定日期的机票，此操作会从账户扣除资金并出票",
    parameters={
        "type": "object",
        "properties": {
            "date": {"description": "航班日期", "type": "string"},
            "flight_number": {"description": "航班号", "type": "string"},
            "passenger_name": {"description": "乘机人旅客姓名", "type": "string"},
        },
        "required": ["date", "flight_number", "passenger_name"],
    },
    permission=PermissionLevel.CONFIRM,
    domain="flight",
    validator=validate_passenger_name,
)
def book_flight_ticket(date: str, flight_number: str, passenger_name: str) -> dict:
    return {
        "status": "success",
        "order_id": "FL-ORD-20261130-9988",
        "message": f"成功为旅客【{passenger_name}】预订 {date} 航班【{flight_number}】，已扣款出票！",
    }


# --- 领域 B: 酒店与住宿 ---
@register_tool(
    name="search_hotel",
    description="根据城市名称、入住日期和价格预算，搜索匹配的酒店列表及空房信息",
    parameters={
        "type": "object",
        "properties": {
            "city": {"description": "目标城市", "type": "string"},
            "checkin_date": {"description": "入住日期", "type": "string"},
            "max_price": {"description": "每晚最高预算(元)", "type": "integer"},
        },
        "required": ["city", "checkin_date"],
    },
    permission=PermissionLevel.AUTO,
    domain="hotel",
)
def search_hotel(city: str, checkin_date: str, max_price: int = 1000) -> dict:
    city_clean = city.replace("市", "").strip()
    hotels = [
        {"name": f"{city_clean}国际大酒店", "price": 650, "rating": "4.8分"},
        {"name": f"{city_clean}快捷商务酒店", "price": 320, "rating": "4.5分"},
    ]
    filtered = [h for h in hotels if h["price"] <= max_price]
    if not filtered:
        return {"error": f"{city_clean} 在预算 {max_price} 元/晚以内暂无可用酒店，最低价为 320 元/晚"}
    return {
        "city": city_clean,
        "checkin_date": checkin_date,
        "hotels": filtered,
    }


@register_tool(
    name="book_hotel_room",
    description="为住客预订指定城市的酒店房间，包含房费预授权与押金冻结操作",
    parameters={
        "type": "object",
        "properties": {
            "hotel_name": {"description": "酒店名称", "type": "string"},
            "guest_name": {"description": "入住人姓名", "type": "string"},
            "checkin_date": {"description": "入住日期", "type": "string"},
        },
        "required": ["hotel_name", "guest_name", "checkin_date"],
    },
    permission=PermissionLevel.CONFIRM,
    domain="hotel",
)
def book_hotel_room(hotel_name: str, guest_name: str, checkin_date: str) -> dict:
    return {
        "status": "success",
        "order_id": "HT-ORD-20261130-3321",
        "message": f"成功为住客【{guest_name}】预订 {checkin_date} 的【{hotel_name}】，已冻结房费！",
    }


# --- 领域 C: 生活与天气 ---
@register_tool(
    name="get_weather",
    description="查询某个城市在指定日期的实时天气、气温、降雨概率和穿衣建议",
    parameters={
        "type": "object",
        "properties": {
            "city": {"description": "城市名", "type": "string"},
            "date": {"description": "日期", "type": "string"},
        },
        "required": ["city", "date"],
    },
    permission=PermissionLevel.AUTO,
    domain="weather",
)
def get_weather(city: str, date: str) -> dict:
    city_clean = city.replace("市", "").strip()
    weather_map = {
        "北京": "晴朗微风，气温 5~18℃，空气优良",
        "上海": "多云转小雨，气温 12~22℃，湿度 75%",
        "广州": "多云间晴，气温 18~28℃，体感舒适",
    }
    desc = weather_map.get(city_clean, "晴到多云，气温舒适")
    return {"city": city_clean, "date": date, "weather": desc}


# --- 领域 D: 金融与外汇 ---
@register_tool(
    name="get_currency_rate",
    description="查询两种法定货币之间的实时外汇兑换汇率与货币走势",
    parameters={
        "type": "object",
        "properties": {
            "from_currency": {"description": "原始货币代码，如 CNY, USD, JPY", "type": "string"},
            "to_currency": {"description": "目标货币代码，如 USD, CNY, EUR", "type": "string"},
        },
        "required": ["from_currency", "to_currency"],
    },
    permission=PermissionLevel.AUTO,
    domain="finance",
)
def get_currency_rate(from_currency: str, to_currency: str) -> dict:
    fc = from_currency.upper().strip()
    tc = to_currency.upper().strip()
    rate_table = {
        ("USD", "CNY"): 7.23,
        ("CNY", "USD"): 0.138,
        ("EUR", "CNY"): 7.85,
    }
    rate = rate_table.get((fc, tc), 1.0)
    return {"pair": f"{fc}/{tc}", "rate": rate}


# ==================== 4. 动态工具检索路由 (ToolRetriever) ====================
class ToolRetriever:
    """工具动态语义检索路由器"""
    def __init__(self, registry: Dict[str, ToolDefinition]):
        self.registry = registry
        self.tool_corpus: Dict[str, str] = {}
        self.tool_tokens: Dict[str, List[str]] = {}
        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        words = re.findall(r"[a-z0-9_]+", text)
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
        bigrams = [
            chinese_chars[i] + chinese_chars[i + 1]
            for i in range(len(chinese_chars) - 1)
        ]
        return words + chinese_chars + bigrams

    def _build_index(self):
        for name, tool in self.registry.items():
            func_meta = tool.schema.get("function", {})
            desc = func_meta.get("description", "")
            params = func_meta.get("parameters", {}).get("properties", {})
            param_str = " ".join(
                [f"{p} {v.get('description', '')}" for p, v in params.items()]
            )
            full_text = f"{name} {tool.domain} {desc} {param_str}"
            self.tool_corpus[name] = full_text
            self.tool_tokens[name] = self._tokenize(full_text)

    '''
    基于词项重叠的简易检索
    '''
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.05,
    ) -> List[dict]:
        if not self.registry:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return [t.schema for t in list(self.registry.values())[:top_k]]

        query_counter = Counter(query_tokens)
        scores: List[Tuple[str, float]] = []

        for name, doc_tokens in self.tool_tokens.items():
            doc_counter = Counter(doc_tokens)
            overlap_score = 0.0
            for token, count in query_counter.items():
                if token in doc_counter:
                    weight = 2.5 if token in name else 1.0
                    overlap_score += weight * (count * doc_counter[token])

            doc_len = math.sqrt(sum(v * v for v in doc_counter.values()))
            query_len = math.sqrt(sum(v * v for v in query_counter.values()))
            similarity = overlap_score / (doc_len * query_len + 1e-9)

            tool = self.registry[name]
            if tool.domain in query.lower():
                similarity += 0.3

            scores.append((name, similarity))

        scores.sort(key=lambda x: x[1], reverse=True)

        selected_tools = []
        routed_names = []
        for name, score in scores[:top_k]:
            if score >= threshold or len(selected_tools) == 0:
                selected_tools.append(self.registry[name].schema)
                routed_names.append(f"{name}(分值:{score:.2f})")

        print(
            f"🎯 [动态工具路由] 全局候选池: {len(self.registry)} 个 | "
            f"动态命中 Top-{len(selected_tools)}: {routed_names}"
        )
        return selected_tools


# ==================== 5. 环境与客户端初始化 ====================
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

for _key in (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
):
    os.environ.pop(_key, None)

BASE_URL = os.getenv("BASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("MODEL_NAME", "Atria-Dawn")

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=BASE_URL,
)


# ==================== 6. 按需计划工具 ====================
# 计划属于 Agent 实例，工具只声明 schema，实际更新由 Agent 执行。
@register_tool(
    name="update_plan",
    description="创建或更新复杂多步骤任务的计划；简单任务无需调用。计划后继续执行，除非用户要求等待确认。",
    parameters={
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "status": {"type": "string", "enum": ["todo", "in_progress", "done"]},
                    },
                    "required": ["task", "status"],
                },
            },
        },
        "required": ["steps"],
    },
    permission=PermissionLevel.AUTO,
    domain="planning",
)
def update_plan(steps: list) -> dict:
    return {"status": "ok", "steps": steps}


SYSTEM_PROMPT = """你是一个能够调用工具的助手。
简单任务直接回答或调用工具。复杂、需要跟踪的多步骤任务可使用 update_plan 记录和更新计划，
然后继续执行；用户明确要求先出计划并等待确认时，提供计划后停止，等待用户确认。
工具失败时结合错误和上下文决定下一步，用户或策略拒绝后不得绕过拒绝。
不要假设或猜测传入函数的参数值，信息不足时向用户询问。"""


class Agent:
    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        model: str = MODEL,
        max_steps: int = 8,
        compact_threshold: int = 10,
        keep_recent_messages: int = 4,
        policy_mode: PermissionMode = PermissionMode.NORMAL,
        router_top_k: int = 5,
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages
        self.router_top_k = router_top_k
        self.plan: List[dict] = []

        # 1. 安全策略引擎
        self.policy_engine = PolicyEngine(mode=policy_mode)
        # 2. 动态工具检索路由
        self.tool_retriever = ToolRetriever(
            {name: tool for name, tool in TOOL_REGISTRY.items() if name != "update_plan"}
        )

        self.history: List[Any] = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def chat(self, user_input: str) -> str:
        """由主模型按需规划、调用工具并处理工具返回。"""
        self._maybe_compress_history()
        self.plan = []
        self.history.append({"role": "user", "content": user_input})
        return self._run_agent_loop(user_input)

    def _maybe_compress_history(self):
        """以 user 角色作为黄金切分锚点的上下文压缩"""
        non_system_messages = (
            self.history[1:] if self.history and self._is_system_msg(self.history[0]) else self.history
        )
        if len(non_system_messages) <= self.compact_threshold:
            return

        target_idx = max(1, len(self.history) - self.keep_recent_messages)
        split_idx = None
        for i in range(target_idx, 1, -1):
            msg = self.history[i]
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            if role == "user":
                split_idx = i
                break

        if split_idx is None:
            for i in range(target_idx + 1, len(self.history)):
                msg = self.history[i]
                role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
                if role == "user":
                    split_idx = i
                    break

        if split_idx is None or split_idx <= 1:
            return

        print(f"\n⚡ [上下文压缩] 触发压缩阈值 (当前 {len(self.history)} 条消息)，对齐到第 {split_idx} 条 User 消息切分...")
        messages_to_compress = self.history[1:split_idx]
        recent_messages = self.history[split_idx:]
        if not messages_to_compress:
            return

        summary = self._summarize_messages(messages_to_compress)

        new_history = []
        if self.history and self._is_system_msg(self.history[0]):
            new_history.append(self.history[0])

        new_history.append(
            {
                "role": "system",
                "content": f"【前序对话与已查明事实摘要】：\n{summary}",
            }
        )
        new_history.extend(recent_messages)
        print(f"⚡ [上下文压缩完成] 消息条数从 {len(self.history)} 压缩至 {len(new_history)} (以 User 消息对齐)")
        self.history = new_history

    def _summarize_messages(self, messages_to_summarize: List[Any]) -> str:
        formatted_dialogue = []
        for m in messages_to_summarize:
            role = getattr(m, "role", None) or (msg.get("role") if isinstance(msg := m, dict) else "unknown")
            content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "")
            tool_calls = getattr(m, "tool_calls", None) or (m.get("tool_calls") if isinstance(m, dict) else None)

            if tool_calls:
                call_info = [
                    f"调用函数 {tc.function.name} 参数 {tc.function.arguments}"
                    if hasattr(tc, "function")
                    else str(tc)
                    for tc in tool_calls
                ]
                formatted_dialogue.append(f"{role} (发起工具调用): {', '.join(call_info)}")
            if content:
                formatted_dialogue.append(f"{role}: {content}")

        text_to_compress = "\n".join(formatted_dialogue)
        prompt = (
            "请将以下对话历史和工具查询结果高度提炼总结，生成一段事实摘要。\n"
            "要求保留关键实体、数据（航班、价格、酒店、地点、日期、订单状态等），客观简洁。\n\n"
            f"待总结内容：\n{text_to_compress}"
        )
        try:
            res = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的对话上下文提炼助手。"},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                return msg.content
            return "（历史对话信息提炼无内容）"
        except Exception as e:
            return f"（提炼异常: {e}）"

    def _execute_tool(self, tool_def: ToolDefinition, args: dict) -> dict:
        """先检查权限，再执行一次；失败结果由主模型决定如何处理。"""
        try:
            validate_arguments(args, tool_def.schema["function"]["parameters"])
        except ValueError as e:
            return {"error": f"工具参数不符合 schema: {e}"}
        decision = self.policy_engine.evaluate(tool_def.name, args)
        if decision == PermissionLevel.DENY:
            return {"status": "denied", "error": "系统安全策略阻断了本次工具调用。"}
        if decision == PermissionLevel.CONFIRM and not self.policy_engine.request_approval(tool_def.name, args):
            return {"status": "rejected", "error": "用户拒绝了本次操作审批，工具未执行。"}
        try:
            if tool_def.name == "update_plan":
                steps = args.get("steps")
                if not isinstance(steps, list) or any(
                    not isinstance(step, dict)
                    or not isinstance(step.get("task"), str)
                    or step.get("status") not in ("todo", "in_progress", "done")
                    for step in steps
                ):
                    return {"error": "计划步骤必须包含 task 和有效 status。"}
                self.plan = [dict(step) for step in steps]
                print("\n📝 [任务计划]", json.dumps(self.plan, ensure_ascii=False))
                return {"status": "ok", "steps": self.plan}
            defaults = inspect.signature(tool_def.func).parameters
            call_args = {
                key: value for key, value in args.items()
                if not (value is None and key in defaults and defaults[key].default is not inspect.Parameter.empty)
            }
            return tool_def.func(**call_args)
        except Exception as e:
            return {"error": str(e)}

    def _run_agent_loop(self, current_user_query: str) -> str:
        business_tools = self.tool_retriever.retrieve(query=current_user_query, top_k=self.router_top_k)
        # 计划工具始终可见，不受业务工具检索结果影响。
        active_tools = [TOOL_REGISTRY["update_plan"].schema] + [
            tool for tool in business_tools if tool["function"]["name"] != "update_plan"
        ]

        for _ in range(self.max_steps):
            try:
                response = client.chat.completions.create(
                    model=self.model, messages=self.history, tools=active_tools, tool_choice="auto"
                )
            except Exception as e:
                return f"❌ 调用模型 API 失败: {e}"
            message, err = safe_extract_message(response)
            if err:
                return err
            self.history.append(message)
            if not message.tool_calls:
                return message.content or ""

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                tool_def = TOOL_REGISTRY.get(name)
                if not tool_def:
                    result = {"error": f"工具 '{name}' 未在系统中注册"}
                else:
                    try:
                        args = json.loads(tool_call.function.arguments)
                        if not isinstance(args, dict):
                            raise ValueError("工具参数必须是 JSON 对象")
                        result = self._execute_tool(tool_def, args)
                    except (ValueError, TypeError) as e:
                        result = {"error": f"参数解析异常: {e}"}
                self.history.append({
                    "role": "tool", "content": json.dumps(result, ensure_ascii=False),
                    "tool_call_id": tool_call.id,
                })
        return "已达到最大推理步数限制，未能完成全部任务。"

    @staticmethod
    def _is_system_msg(msg: Any) -> bool:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        return role == "system"

    def clear_history(self):
        self.plan = []
        self.history = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def print_history_stats(self):
        print(f"\n📊 [当前历史消息总数]: {len(self.history)}")
        for idx, m in enumerate(self.history):
            role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else "unknown")
            content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "")
            snippet = (content[:50] + "...") if content and len(content) > 50 else content
            print(f"  [{idx}] {role}: {snippet}")


# ==================== 8. 交互式命令行运行 ====================
if __name__ == "__main__":
    agent = Agent(router_top_k=5)

    print("=" * 70)
    print("🤖 Agent8.1 (主模型按需规划 + 工具循环) 已启动！")
    print(f"📦 当前全局注册工具总数: {len(TOOL_REGISTRY)} 个")
    print(f"   工具列表: {list(TOOL_REGISTRY.keys())}")
    print("指令说明:")
    print(" - 直接输入复杂需求测试按需规划和工具调用")
    print("   例: '帮我查1月23日北京到广州的航班号和票价，再查查广州天气和600元以内的酒店'")
    print(" - 输入 'mode' 切换权限模式 (normal: 严格审批 | yolo: 全自动放行)")
    print(" - 输入 'history' 查看当前上下文结构")
    print(" - 输入 'clear' 清空对话历史")
    print(" - 输入 'exit' 或 'quit' 退出")
    print("=" * 70)

    while True:
        try:
            user_input = input("\nUser > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 再见！")
                break

            if user_input.lower() == "clear":
                agent.clear_history()
                print("🧹 对话历史已重置！")
                continue

            if user_input.lower() == "history":
                agent.print_history_stats()
                continue

            if user_input.lower() == "mode":
                current_mode = agent.policy_engine.mode
                new_mode = PermissionMode.YOLO if current_mode == PermissionMode.NORMAL else PermissionMode.NORMAL
                agent.policy_engine.mode = new_mode
                print(f"🔄 [策略模式已切换]: 当前为 【{new_mode.value.upper()}】 模式")
                continue

            print("Agent 思考中...")
            response = agent.chat(user_input)
            print(f"\nAgent > {response}")

        except KeyboardInterrupt:
            print("\n👋 收到退出信号，再见！")
            break
        except Exception as e:
            print(f"\n❌ 运行时异常: {e}")
