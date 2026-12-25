# -*- coding: utf-8 -*-
# Create by shengjk1 on 12/20/26
import asyncio
import inspect
import json
import math
import os
import re
import sqlite3
import time
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import AsyncOpenAI


# agent10: Production-grade Agent Runtime Harness
# 架构能力：Async 流式事件总线 + 并发工具执行(asyncio.gather) + 预算/超时/死循环熔断 + 结构化 Trace 可观测性
# + SQLite/Redis 状态快照 + 异步 Pause/Resume + 策略引擎 + 动态路由 + 规划/反思/Critic + 向量记忆(RAG)

# ==================== 1. 通用辅助函数 ====================
def extract_json_from_text(text: str) -> Optional[dict]:
    """从模型输出中稳健提取 JSON 对象（兼容 ```json 代码块包裹与思考模型输出）"""
    if not text:
        return None
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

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
    """安全解析非流式 OpenAI 兼容网关返回结果，兼容异常错误字符串"""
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


def tokenize_text(text: str) -> List[str]:
    """中英文分词与双字窗口切分（纯标准库实现）"""
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = [
        chinese_chars[i] + chinese_chars[i + 1]
        for i in range(len(chinese_chars) - 1)
    ]
    return words + chinese_chars + bigrams


def estimate_tokens(text_or_messages: Any) -> int:
    """当网关未返回 usage 时的 Token 兜底估算"""
    if isinstance(text_or_messages, str):
        return max(1, len(text_or_messages) // 2)
    raw = json.dumps(text_or_messages, ensure_ascii=False)
    return max(1, len(raw) // 2)


# ==================== 2. 流式事件总线与可观测性模型 ====================
@dataclass
class AgentEvent:
    """流式事件总线统一载荷"""
    type: str
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))


@dataclass
class TraceRecord:
    """结构化执行轨迹（Observability / Tracing）"""
    trace_id: str
    thread_id: str
    user_id: str
    status: str = "RUNNING"
    start_ts: float = field(default_factory=time.monotonic)
    duration_ms: int = 0
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls_count: int = 0
    critic_rejections: int = 0
    guardrail_triggered: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


# ==================== 3. 权限策略引擎定义 ====================
class PermissionLevel(str, Enum):
    AUTO = "AUTO"
    CONFIRM = "CONFIRM"
    DENY = "DENY"


class PermissionMode(str, Enum):
    NORMAL = "normal"
    YOLO = "yolo"


@dataclass
class ToolDefinition:
    name: str
    func: Callable
    schema: dict
    permission: PermissionLevel
    domain: str = "general"
    validator: Optional[Callable[[dict], Any]] = None


TOOL_REGISTRY: Dict[str, ToolDefinition] = {}


def register_tool(
    name: str,
    description: str,
    parameters: dict,
    permission: PermissionLevel = PermissionLevel.AUTO,
    domain: str = "general",
    validator: Optional[Callable[[dict], Any]] = None,
):
    def decorator(func: Callable):
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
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
    DANGEROUS_PATTERNS = ["rm -rf", "drop database", "<script>", "sudo", ";--"]
    for _, val in args.items():
        if isinstance(val, str):
            val_lower = val.lower()
            for pattern in DANGEROUS_PATTERNS:
                if pattern in val_lower:
                    return PermissionLevel.DENY
    return None


class PolicyEngine:
    def __init__(self, mode: PermissionMode = PermissionMode.NORMAL):
        self.mode = mode
        self.global_rules: List[Callable[[str, dict], Any]] = [generic_security_guard]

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


# ==================== 4. 工具池定义（支持同步与异步工具） ====================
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
async def get_flight_number(date: str, departure: str, destination: str) -> dict:
    await asyncio.sleep(0.05)  # 模拟异步 I/O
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
async def get_ticket_price(date: str, flight_number: str) -> dict:
    await asyncio.sleep(0.05)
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
        "order_id": "FL-ORD-20261220-9988",
        "message": f"成功为旅客【{passenger_name}】预订 {date} 航班【{flight_number}】，已扣款出票！",
    }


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
async def search_hotel(city: str, checkin_date: str, max_price: int = 1000) -> dict:
    await asyncio.sleep(0.05)
    city_clean = city.replace("市", "").strip()
    hotels = [
        {"name": f"{city_clean}国际大酒店", "price": 650, "rating": "4.8分"},
        {"name": f"{city_clean}快捷商务酒店", "price": 320, "rating": "4.5分"},
    ]
    filtered = [h for h in hotels if h["price"] <= max_price]
    if not filtered:
        return {"error": f"{city_clean} 在预算 {max_price} 元/晚以内暂无可用酒店，最低价为 320 元/晚"}
    return {"city": city_clean, "checkin_date": checkin_date, "hotels": filtered}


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
        "order_id": "HT-ORD-20261220-3321",
        "message": f"成功为住客【{guest_name}】预订 {checkin_date} 的【{hotel_name}】，已冻结房费！",
    }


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
async def get_weather(city: str, date: str) -> dict:
    await asyncio.sleep(0.05)
    city_clean = city.replace("市", "").strip()
    weather_map = {
        "北京": "晴朗微风，气温 5~18℃，空气优良",
        "上海": "多云转小雨，气温 12~22℃，湿度 75%",
        "广州": "多云间晴，气温 18~28℃，体感舒适",
    }
    desc = weather_map.get(city_clean, "晴到多云，气温舒适")
    return {"city": city_clean, "date": date, "weather": desc}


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


# ==================== 5. 动态工具检索路由 ====================
class ToolRetriever:
    def __init__(self, registry: Dict[str, ToolDefinition]):
        self.registry = registry
        self.tool_tokens: Dict[str, List[str]] = {}
        self._build_index()

    def _build_index(self):
        for name, tool in self.registry.items():
            func_meta = tool.schema.get("function", {})
            desc = func_meta.get("description", "")
            params = func_meta.get("parameters", {}).get("properties", {})
            param_str = " ".join([f"{p} {v.get('description', '')}" for p, v in params.items()])
            full_text = f"{name} {tool.domain} {desc} {param_str}"
            self.tool_tokens[name] = tokenize_text(full_text)

    def retrieve(self, query: str, top_k: int = 5, threshold: float = 0.05) -> Tuple[List[dict], List[str]]:
        if not self.registry:
            return [], []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            selected = [t.schema for t in list(self.registry.values())[:top_k]]
            return selected, [t["function"]["name"] for t in selected]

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
        routed_labels = []
        for name, score in scores[:top_k]:
            if score >= threshold or len(selected_tools) == 0:
                selected_tools.append(self.registry[name].schema)
                routed_labels.append(f"{name}({score:.2f})")

        return selected_tools, routed_labels


# ==================== 6. 环境与异步客户端初始化 ====================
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
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=BASE_URL,
)


# ==================== 7. 状态快照与 Trace 持久化层 ====================
@dataclass
class AgentState:
    thread_id: str
    user_id: str = "default_user"
    status: str = "IDLE"
    history: List[dict] = field(default_factory=list)
    current_user_query: str = ""
    plan_steps: List[dict] = field(default_factory=list)
    memory_context: str = ""
    tool_execution_records: List[dict] = field(default_factory=list)
    pending_tool_calls: List[dict] = field(default_factory=list)
    pending_approval: Optional[dict] = None
    step: int = 0
    critic_retries: int = 0
    recent_tool_signatures: List[str] = field(default_factory=list)
    turn_tokens: int = 0
    final_reply: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "AgentState":
        return cls(**json.loads(raw))


class BaseCheckpointStore(ABC):
    @abstractmethod
    def save(self, state: AgentState) -> str: ...

    @abstractmethod
    def load_latest(self, thread_id: str) -> Optional[AgentState]: ...

    @abstractmethod
    def list_threads(self) -> List[dict]: ...

    @abstractmethod
    def delete_thread(self, thread_id: str): ...

    @abstractmethod
    def save_trace(self, trace: TraceRecord): ...

    @abstractmethod
    def list_traces(self, limit: int = 10) -> List[dict]: ...


class SQLiteCheckpointStore(BaseCheckpointStore):
    """SQLite 状态快照 + Trace 审计日志持久化存储"""

    def __init__(self, db_path: Optional[Path] = None):
        default_path = Path(__file__).resolve().parents[2] / "data" / "agent10_state.db"
        self.db_path = Path(db_path) if db_path else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    checkpoint_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ckpt10_thread ON checkpoints(thread_id, id DESC)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    tool_calls_count INTEGER NOT NULL,
                    critic_rejections INTEGER NOT NULL,
                    guardrail_triggered TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, state: AgentState) -> str:
        ckpt_id = f"ckpt_{uuid.uuid4().hex[:10]}"
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (checkpoint_id, thread_id, user_id, status, state_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ckpt_id, state.thread_id, state.user_id, state.status, state.to_json(), now),
            )
        return ckpt_id

    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE thread_id = ? ORDER BY id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return AgentState.from_json(row[0]) if row else None

    def list_threads(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.thread_id, c.user_id, c.status, c.checkpoint_id, c.created_at
                FROM checkpoints c
                INNER JOIN (
                    SELECT thread_id, MAX(id) AS max_id FROM checkpoints GROUP BY thread_id
                ) latest ON c.id = latest.max_id
                ORDER BY c.id DESC
                """
            ).fetchall()
        return [
            {"thread_id": r[0], "user_id": r[1], "status": r[2], "checkpoint_id": r[3], "updated_at": r[4]}
            for r in rows
        ]

    def delete_thread(self, thread_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))

    def save_trace(self, trace: TraceRecord):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_traces (
                    trace_id, thread_id, user_id, status, duration_ms, steps,
                    prompt_tokens, completion_tokens, total_tokens,
                    tool_calls_count, critic_rejections, guardrail_triggered, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.thread_id,
                    trace.user_id,
                    trace.status,
                    trace.duration_ms,
                    trace.steps,
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.total_tokens,
                    trace.tool_calls_count,
                    trace.critic_rejections,
                    trace.guardrail_triggered,
                    trace.created_at,
                ),
            )

    def list_traces(self, limit: int = 10) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT trace_id, thread_id, status, duration_ms, steps, total_tokens,
                       tool_calls_count, critic_rejections, guardrail_triggered, created_at
                FROM execution_traces
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "trace_id": r[0],
                "thread_id": r[1],
                "status": r[2],
                "duration_ms": r[3],
                "steps": r[4],
                "total_tokens": r[5],
                "tool_calls_count": r[6],
                "critic_rejections": r[7],
                "guardrail_triggered": r[8],
                "created_at": r[9],
            }
            for r in rows
        ]


# ==================== 8. 跨会话向量长期记忆 (Vector Memory / RAG) ====================
class VectorMemoryStore:
    def __init__(self, db_path: Optional[Path] = None, model: str = MODEL):
        default_path = Path(__file__).resolve().parents[2] / "data" / "agent10_state.db"
        self.db_path = Path(db_path) if db_path else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    vec_type TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mem10_user ON vector_memories(user_id)")

    async def _embed(self, text: str) -> Tuple[str, Any]:
        if EMBEDDING_MODEL:
            try:
                res = await client.embeddings.create(model=EMBEDDING_MODEL, input=text)
                if hasattr(res, "data") and res.data:
                    return "dense", res.data[0].embedding
            except Exception:
                pass
        return "sparse", dict(Counter(tokenize_text(text)))

    @staticmethod
    def _cosine_similarity(vec_type_a: str, vec_a: Any, vec_type_b: str, vec_b: Any) -> float:
        if vec_type_a != vec_type_b:
            return 0.0
        if vec_type_a == "dense":
            dot = sum(a * b for a, b in zip(vec_a, vec_b))
            norm_a = math.sqrt(sum(a * a for a in vec_a))
            norm_b = math.sqrt(sum(b * b for b in vec_b))
            return dot / (norm_a * norm_b + 1e-9)

        common = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b + 1e-9)

    async def add_memory(self, user_id: str, content: str, category: str = "fact") -> bool:
        content_clean = content.strip()
        if not content_clean:
            return False

        vec_type, vec = await self._embed(content_clean)
        existing = self.list_memories(user_id)
        for item in existing:
            sim = self._cosine_similarity(vec_type, vec, item["vec_type"], item["vector"])
            if sim >= 0.92 or item["content"] == content_clean:
                return False

        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vector_memories (user_id, category, content, vec_type, vector_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, category, content_clean, vec_type, json.dumps(vec), now),
            )
        return True

    async def search(self, user_id: str, query: str, top_k: int = 3, min_score: float = 0.08) -> List[dict]:
        items = self.list_memories(user_id)
        if not items:
            return []

        q_type, q_vec = await self._embed(query)
        scored = []
        for item in items:
            if q_type != item["vec_type"]:
                s_q = dict(Counter(tokenize_text(query)))
                s_d = dict(Counter(tokenize_text(item["content"])))
                score = self._cosine_similarity("sparse", s_q, "sparse", s_d)
            else:
                score = self._cosine_similarity(q_type, q_vec, item["vec_type"], item["vector"])
            if score >= min_score:
                scored.append({**item, "score": score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def list_memories(self, user_id: str) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, vec_type, vector_json, created_at
                FROM vector_memories WHERE user_id = ? ORDER BY id DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "category": r[1],
                "content": r[2],
                "vec_type": r[3],
                "vector": json.loads(r[4]),
                "created_at": r[5],
            }
            for r in rows
        ]


class MemoryExtractor:
    EXTRACT_PROMPT = """你是一个长期记忆提炼专家。请从【用户输入】和【助手回复】中，判断是否有值得跨会话长期保存的“用户个人特征、长期偏好或重要事实”。
不要保存一次性闲聊。严格返回纯 JSON：
{
  "should_save": true 或 false,
  "memories": [{"category": "preference 或 profile 或 fact", "content": "精炼的一句话事实描述"}]
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def extract(self, user_query: str, assistant_reply: str) -> List[dict]:
        if len(user_query.strip()) < 4:
            return []
        prompt = f"【用户输入】：{user_query}\n【助手回复】：{assistant_reply[:400]}"
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.EXTRACT_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed and parsed.get("should_save") and isinstance(parsed.get("memories"), list):
                    return parsed["memories"]
        except Exception:
            pass
        return []


# ==================== 9. 异步规划、自愈反思与质检组件 ====================
class TaskPlanner:
    PLANNER_PROMPT = """你是一个高级任务规划专家。判断任务是否需要拆解为多个执行步骤。
如果只是普通闲聊、简单问候或单一简单问答，不需要拆解（needs_plan 为 false）。
严格返回纯 JSON：
{"needs_plan": true/false, "steps": [{"id": 1, "task": "步骤描述", "status": "todo"}]}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def generate_plan(self, user_query: str, recent_context: List[dict]) -> List[dict]:
        ctx_lines = [
            f"{m.get('role')}: {m.get('content', '')[:200]}"
            for m in recent_context[-4:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        available_summary = [
            f"- {t.name} ({t.domain}): {t.schema['function']['description']}"
            for t in TOOL_REGISTRY.values()
        ]
        user_msg = (
            "当前可用工具：\n" + "\n".join(available_summary) + "\n\n"
            + ("近期上下文：\n" + "\n".join(ctx_lines) + "\n\n" if ctx_lines else "")
            + f"用户最新提问：{user_query}"
        )
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.PLANNER_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed and parsed.get("needs_plan") and isinstance(parsed.get("steps"), list):
                    return parsed["steps"]
        except Exception:
            pass
        return []


class ToolReflector:
    REFLECT_PROMPT = """你是工具调用自愈专家。分析工具失败根因并判断是否可通过修改参数修复。
严格返回纯 JSON：
{"can_fix_args": true/false, "reason": "根因", "fixed_args": {}, "suggestion": "备选建议"}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def reflect(self, tool_def: ToolDefinition, failed_args: dict, error_msg: str, user_query: str) -> dict:
        prompt = (
            f"用户需求：{user_query}\n失败工具：{tool_def.name}\n"
            f"Schema：{json.dumps(tool_def.schema['function'], ensure_ascii=False)}\n"
            f"失败入参：{json.dumps(failed_args, ensure_ascii=False)}\n错误信息：{error_msg}"
        )
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.REFLECT_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed:
                    return parsed
        except Exception:
            pass
        return {"can_fix_args": False, "reason": error_msg, "fixed_args": {}, "suggestion": "请向用户如实说明情况。"}


class PreOutputCritic:
    CRITIC_PROMPT = """你是严格的质量审查员（Critic）。对比【用户提问】【规划清单】【工具真实记录】【拟输出回复】，检查完整性、真实性（禁止编造未查到的数据）和合规性。
严格返回纯 JSON：
{"approved": true/false, "reason": "结论", "feedback": "若不通过给出具体修改指令"}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def evaluate(
        self,
        user_query: str,
        plan_steps: List[dict],
        tool_records: List[dict],
        proposed_answer: str,
    ) -> dict:
        critic_input = (
            f"【用户提问】：{user_query}\n"
            f"【规划清单】：{json.dumps(plan_steps, ensure_ascii=False) if plan_steps else '无'}\n"
            f"【工具记录】：{json.dumps(tool_records, ensure_ascii=False) if tool_records else '无'}\n"
            f"【拟输出回复】：\n{proposed_answer}"
        )
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.CRITIC_PROMPT},
                    {"role": "user", "content": critic_input},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed and "approved" in parsed:
                    return parsed
        except Exception:
            pass
        return {"approved": True, "reason": "质检默认放行", "feedback": ""}


# ==================== 10. Agent10 主引擎 (Async Streaming Harness) ====================
class AgentHarness:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 20,                # 高安全天花板，主要靠预算/超时/死循环熔断
        token_budget: int = 30000,          # 单轮任务 Token 预算上限
        turn_timeout_seconds: float = 120.0, # 单轮全局超时
        tool_timeout_seconds: float = 15.0,  # 单次工具执行超时
        loop_detection_threshold: int = 3,  # 连续相同工具+入参重复触发死循环熔断阈值
        compact_threshold: int = 10,
        keep_recent_messages: int = 4,
        policy_mode: PermissionMode = PermissionMode.NORMAL,
        router_top_k: int = 5,
        max_tool_retries: int = 2,
        max_critic_retries: int = 2,
        checkpoint_store: Optional[BaseCheckpointStore] = None,
        memory_store: Optional[VectorMemoryStore] = None,
    ):
        self.model = model
        self.max_steps = max_steps
        self.token_budget = token_budget
        self.turn_timeout_seconds = turn_timeout_seconds
        self.tool_timeout_seconds = tool_timeout_seconds
        self.loop_detection_threshold = loop_detection_threshold
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages
        self.router_top_k = router_top_k
        self.max_tool_retries = max_tool_retries
        self.max_critic_retries = max_critic_retries

        self.policy_engine = PolicyEngine(mode=policy_mode)
        self.tool_retriever = ToolRetriever(TOOL_REGISTRY)
        self.planner = TaskPlanner(model=model)
        self.reflector = ToolReflector(model=model)
        self.critic = PreOutputCritic(model=model)

        self.checkpoint_store = checkpoint_store or SQLiteCheckpointStore()
        self.memory_store = memory_store or VectorMemoryStore(model=model)
        self.memory_extractor = MemoryExtractor(model=model)

    def _get_or_init_state(self, thread_id: str, user_id: str) -> AgentState:
        state = self.checkpoint_store.load_latest(thread_id)
        if state is None:
            history = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
            state = AgentState(thread_id=thread_id, user_id=user_id, history=history)
        return state

    async def chat(self, user_input: str, thread_id: str = "default", user_id: str = "default_user") -> dict:
        """非流式便捷封装：消费事件流并返回最终状态结果"""
        final_data = {}
        async for ev in self.chat_stream(user_input, thread_id=thread_id, user_id=user_id):
            if ev.type in ("completed", "paused", "failed"):
                final_data = {"status": ev.type, **ev.data}
        return final_data

    async def resume(self, thread_id: str, approved: bool, reason: str = "") -> dict:
        """非流式恢复封装"""
        final_data = {}
        async for ev in self.resume_stream(thread_id, approved=approved, reason=reason):
            if ev.type in ("completed", "paused", "failed"):
                final_data = {"status": ev.type, **ev.data}
        return final_data

    async def chat_stream(
        self,
        user_input: str,
        thread_id: str = "default",
        user_id: str = "default_user",
    ) -> AsyncIterator[AgentEvent]:
        """流式事件驱动入口"""
        state = self._get_or_init_state(thread_id, user_id)
        if state.status == "PAUSED_APPROVAL":
            yield AgentEvent(
                "paused",
                {
                    "thread_id": thread_id,
                    "pending_approval": state.pending_approval,
                    "message": "当前会话有待审批的高危操作，请先处理审批。",
                },
            )
            return

        # 1. 上下文对齐压缩
        compressed = await self._maybe_compress_history(state)
        if compressed:
            yield AgentEvent("context_compressed", compressed)

        # 2. 向量长期记忆召回 (RAG)
        recalled = await self.memory_store.search(user_id=user_id, query=user_input, top_k=3)
        if recalled:
            mem_lines = [f"- [{m['category']}] {m['content']} (相关度:{m['score']:.2f})" for m in recalled]
            state.memory_context = "【用户跨会话长期记忆参考（可直接使用其中的已知偏好或实体）】：\n" + "\n".join(mem_lines)
            yield AgentEvent("memory_recalled", {"count": len(recalled), "memories": recalled})
        else:
            state.memory_context = ""

        # 3. 任务规划 (Plan-and-Solve)
        state.plan_steps = await self.planner.generate_plan(user_input, state.history)
        if state.plan_steps:
            yield AgentEvent("plan_created", {"steps": state.plan_steps})

        # 4. 初始化本轮状态
        state.status = "RUNNING"
        state.current_user_query = user_input
        state.tool_execution_records = []
        state.pending_tool_calls = []
        state.pending_approval = None
        state.step = 0
        state.critic_retries = 0
        state.recent_tool_signatures = []
        state.turn_tokens = 0
        state.final_reply = ""
        state.history.append({"role": "user", "content": user_input})
        self.checkpoint_store.save(state)

        async for ev in self._run_agent_loop_stream(state):
            yield ev

    async def resume_stream(
        self,
        thread_id: str,
        approved: bool,
        reason: str = "",
    ) -> AsyncIterator[AgentEvent]:
        """流式异步审批恢复入口"""
        state = self.checkpoint_store.load_latest(thread_id)
        if not state or state.status != "PAUSED_APPROVAL" or not state.pending_tool_calls:
            yield AgentEvent(
                "failed",
                {"thread_id": thread_id, "reply": f"会话 '{thread_id}' 不存在或未处于待审批状态"},
            )
            return

        current_tc = state.pending_tool_calls.pop(0)
        func_name = current_tc["name"]
        tool_call_id = current_tc["id"]
        args = current_tc["arguments"]
        tool_def = TOOL_REGISTRY.get(func_name)

        if approved:
            yield AgentEvent("tool_start", {"tool": func_name, "args": args, "resumed": True})
            if not tool_def:
                tool_result = {"error": f"工具 '{func_name}' 未注册"}
            else:
                tool_result = await self._execute_tool_with_self_healing(
                    tool_def=tool_def,
                    initial_args=args,
                    user_query=state.current_user_query,
                    pre_approved=True,
                )
            yield AgentEvent("tool_end", {"tool": func_name, "result": tool_result})
        else:
            reject_note = f"原因：{reason}" if reason else ""
            tool_result = {
                "status": "rejected",
                "error": f"用户拒绝了本次操作审批，未执行写操作或扣款。{reject_note}".strip(),
            }
            yield AgentEvent("tool_end", {"tool": func_name, "result": tool_result, "rejected": True})

        state.tool_execution_records.append({"tool": func_name, "args": args, "result": tool_result})
        state.history.append(
            {
                "role": "tool",
                "content": json.dumps(tool_result, ensure_ascii=False),
                "tool_call_id": tool_call_id,
            }
        )
        state.pending_approval = None
        state.status = "RUNNING"
        self.checkpoint_store.save(state)

        async for ev in self._run_agent_loop_stream(state):
            yield ev

    def _build_llm_messages(self, state: AgentState) -> List[dict]:
        messages = list(state.history)
        injections = []
        if state.memory_context:
            injections.append({"role": "system", "content": state.memory_context})
        if state.plan_steps:
            plan_text = "\n".join([f"{s.get('id')}. {s.get('task')}" for s in state.plan_steps])
            injections.append(
                {
                    "role": "system",
                    "content": f"【本轮任务执行计划参考（请逐项完成并汇总结果）】：\n{plan_text}",
                }
            )
        if injections:
            insert_pos = 1 if messages and messages[0].get("role") == "system" else 0
            messages = messages[:insert_pos] + injections + messages[insert_pos:]
        return messages

    async def _stream_llm_call(
        self,
        messages: List[dict],
        active_tools: List[dict],
    ) -> AsyncIterator[AgentEvent]:
        """流式调用 LLM，实时推送 reasoning_delta / token_delta，最后发射 _llm_done 汇总事件"""
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=active_tools if active_tools else None,
            stream=True,
        )

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tc_acc: Dict[int, dict] = {}
        prompt_tokens = 0
        completion_tokens = 0

        async for chunk in stream:
            if hasattr(chunk, "usage") and chunk.usage:
                prompt_tokens = getattr(chunk.usage, "prompt_tokens", 0) or prompt_tokens
                completion_tokens = getattr(chunk.usage, "completion_tokens", 0) or completion_tokens

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta

            r_chunk = getattr(delta, "reasoning_content", None)
            if r_chunk:
                reasoning_parts.append(r_chunk)
                yield AgentEvent("thinking_delta", {"delta": r_chunk})

            c_chunk = getattr(delta, "content", None)
            if c_chunk:
                content_parts.append(c_chunk)
                yield AgentEvent("token_delta", {"delta": c_chunk})

            tc_deltas = getattr(delta, "tool_calls", None)
            if tc_deltas:
                for tcd in tc_deltas:
                    idx = tcd.index
                    if idx not in tc_acc:
                        tc_acc[idx] = {
                            "id": tcd.id or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tcd.id:
                        tc_acc[idx]["id"] = tcd.id
                    if tcd.function:
                        if tcd.function.name:
                            tc_acc[idx]["function"]["name"] += tcd.function.name
                        if tcd.function.arguments:
                            tc_acc[idx]["function"]["arguments"] += tcd.function.arguments

        full_content = "".join(content_parts)
        tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys())]

        if prompt_tokens == 0:
            prompt_tokens = estimate_tokens(messages)
        if completion_tokens == 0:
            completion_tokens = estimate_tokens(full_content + json.dumps(tool_calls, ensure_ascii=False))

        msg_dict: Dict[str, Any] = {"role": "assistant", "content": full_content or None}
        if tool_calls:
            msg_dict["tool_calls"] = tool_calls

        yield AgentEvent(
            "_llm_done",
            {
                "message": msg_dict,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )

    async def _process_pending_tools_stream(
        self,
        state: AgentState,
        trace: TraceRecord,
    ) -> AsyncIterator[AgentEvent]:
        """
        并发安全调度待执行工具队列：
        - 连续的 AUTO 工具批量通过 asyncio.gather 并发提速执行
        - 遇到 CONFIRM 工具则立刻保存快照并挂起返回 paused 事件
        - 死循环检测：相同工具+相同入参连续重复达到阈值时自动熔断
        """
        while state.pending_tool_calls:
            # 1. 死循环检测（Loop Detection）
            head_tc = state.pending_tool_calls[0]
            sig = f"{head_tc['name']}:{json.dumps(head_tc['arguments'], sort_keys=True, ensure_ascii=False)}"
            repeat_count = sum(1 for s in state.recent_tool_signatures[-self.loop_detection_threshold :] if s == sig)
            if repeat_count >= self.loop_detection_threshold - 1:
                msg = f"检测到死循环调用模式（连续重复调用 {head_tc['name']} 相同参数），已熔断拦截。"
                trace.guardrail_triggered = "LOOP_DETECTION"
                yield AgentEvent("guardrail_triggered", {"reason": "LOOP_DETECTION", "detail": msg})
                tool_result = {"status": "aborted", "error": msg}
                state.history.append(
                    {"role": "tool", "content": json.dumps(tool_result, ensure_ascii=False), "tool_call_id": head_tc["id"]}
                )
                state.pending_tool_calls.pop(0)
                self.checkpoint_store.save(state)
                continue

            # 2. 切分出一批可并发执行的连续 AUTO/DENY 工具，遇到第一个 CONFIRM 停止
            auto_batch: List[dict] = []
            confirm_tc: Optional[dict] = None
            for tc in list(state.pending_tool_calls):
                tool_def = TOOL_REGISTRY.get(tc["name"])
                decision = self.policy_engine.evaluate(tc["name"], tc["arguments"]) if tool_def else PermissionLevel.DENY
                if decision == PermissionLevel.CONFIRM:
                    confirm_tc = tc
                    break
                auto_batch.append({"tc": tc, "decision": decision, "tool_def": tool_def})

            # 3. 并发执行 auto_batch（借助 asyncio.gather）
            if auto_batch:
                async def _run_one(item: dict) -> dict:
                    tc = item["tc"]
                    decision = item["decision"]
                    tool_def = item["tool_def"]
                    fn = tc["name"]
                    args = tc["arguments"]
                    if not tool_def:
                        return {"error": f"工具 '{fn}' 未在系统中注册"}
                    if decision == PermissionLevel.DENY:
                        return {
                            "status": "denied",
                            "error": f"系统安全策略阻断：工具 '{fn}' 存在安全风险或参数不合规，禁止执行。",
                        }
                    return await self._execute_tool_with_self_healing(
                        tool_def=tool_def,
                        initial_args=args,
                        user_query=state.current_user_query,
                        pre_approved=True,
                    )

                for item in auto_batch:
                    tc = item["tc"]
                    yield AgentEvent("tool_start", {"tool": tc["name"], "args": tc["arguments"]})

                results = await asyncio.gather(*[_run_one(item) for item in auto_batch])

                for item, res in zip(auto_batch, results):
                    tc = item["tc"]
                    sig_item = f"{tc['name']}:{json.dumps(tc['arguments'], sort_keys=True, ensure_ascii=False)}"
                    state.recent_tool_signatures.append(sig_item)
                    trace.tool_calls_count += 1
                    state.tool_execution_records.append({"tool": tc["name"], "args": tc["arguments"], "result": res})
                    state.history.append(
                        {
                            "role": "tool",
                            "content": json.dumps(res, ensure_ascii=False),
                            "tool_call_id": tc["id"],
                        }
                    )
                    state.pending_tool_calls.pop(0)
                    yield AgentEvent("tool_end", {"tool": tc["name"], "result": res})

                self.checkpoint_store.save(state)

            # 4. 如果队列头部遇到 CONFIRM 工具，保存快照并触发 Pause 挂起
            if confirm_tc:
                state.status = "PAUSED_APPROVAL"
                state.pending_approval = {
                    "tool_call_id": confirm_tc["id"],
                    "tool_name": confirm_tc["name"],
                    "args": confirm_tc["arguments"],
                }
                ckpt_id = self.checkpoint_store.save(state)
                trace.status = "PAUSED_APPROVAL"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent(
                    "paused",
                    {
                        "thread_id": state.thread_id,
                        "checkpoint_id": ckpt_id,
                        "pending_approval": state.pending_approval,
                    },
                )
                return

    async def _run_agent_loop_stream(self, state: AgentState) -> AsyncIterator[AgentEvent]:
        trace = TraceRecord(
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            thread_id=state.thread_id,
            user_id=state.user_id,
        )

        retrieval_query = state.current_user_query
        if state.plan_steps:
            retrieval_query = f"{state.current_user_query} " + " ".join(s.get("task", "") for s in state.plan_steps)

        active_tools, routed_labels = self.tool_retriever.retrieve(query=retrieval_query, top_k=self.router_top_k)
        yield AgentEvent("tools_routed", {"total": len(TOOL_REGISTRY), "selected": routed_labels})

        # 如果从 Resume 恢复且仍有剩余待执行工具，先消费队列
        if state.pending_tool_calls:
            paused = False
            async for ev in self._process_pending_tools_stream(state, trace):
                yield ev
                if ev.type == "paused":
                    paused = True
            if paused:
                return
            state.step += 1
            self.checkpoint_store.save(state)

        while state.step < self.max_steps:
            # 熔断检查 1：全局超时
            elapsed = time.monotonic() - trace.start_ts
            if elapsed > self.turn_timeout_seconds:
                trace.guardrail_triggered = "TURN_TIMEOUT"
                yield AgentEvent("guardrail_triggered", {"reason": "TURN_TIMEOUT", "elapsed_s": round(elapsed, 2)})
                break

            # 熔断检查 2：Token 预算上限
            if state.turn_tokens >= self.token_budget:
                trace.guardrail_triggered = "TOKEN_BUDGET"
                yield AgentEvent("guardrail_triggered", {"reason": "TOKEN_BUDGET", "used_tokens": state.turn_tokens})
                break

            llm_messages = self._build_llm_messages(state)
            msg_dict = None
            try:
                async for ev in self._stream_llm_call(llm_messages, active_tools):
                    if ev.type == "_llm_done":
                        msg_dict = ev.data["message"]
                        pt = ev.data["prompt_tokens"]
                        ct = ev.data["completion_tokens"]
                        trace.prompt_tokens += pt
                        trace.completion_tokens += ct
                        trace.total_tokens += pt + ct
                        state.turn_tokens += pt + ct
                    else:
                        yield ev
            except Exception as e:
                state.status = "FAILED"
                self.checkpoint_store.save(state)
                trace.status = "FAILED"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent("failed", {"thread_id": state.thread_id, "reply": f"❌ 调用模型 API 失败: {e}"})
                return

            if not msg_dict:
                break

            state.history.append(msg_dict)
            trace.steps += 1
            self.checkpoint_store.save(state)

            # 场景 A：无工具调用 -> Critic 质检
            if not msg_dict.get("tool_calls"):
                proposed_answer = msg_dict.get("content") or ""
                if (state.plan_steps or state.tool_execution_records) and state.critic_retries < self.max_critic_retries:
                    yield AgentEvent("critic_checking", {})
                    critic_res = await self.critic.evaluate(
                        user_query=state.current_user_query,
                        plan_steps=state.plan_steps,
                        tool_records=state.tool_execution_records,
                        proposed_answer=proposed_answer,
                    )
                    yield AgentEvent("critic_result", critic_res)
                    if not critic_res.get("approved", True):
                        state.critic_retries += 1
                        trace.critic_rejections += 1
                        feedback = critic_res.get("feedback") or critic_res.get("reason")
                        state.history.append(
                            {"role": "user", "content": f"【系统质检 Critic 驳回，请修正或补充后再回答】：{feedback}"}
                        )
                        state.step += 1
                        self.checkpoint_store.save(state)
                        continue

                # 长期记忆提取
                extracted = await self.memory_extractor.extract(state.current_user_query, proposed_answer)
                saved_cnt = 0
                for mem in extracted:
                    if await self.memory_store.add_memory(
                        user_id=state.user_id,
                        content=mem.get("content", ""),
                        category=mem.get("category", "fact"),
                    ):
                        saved_cnt += 1
                if saved_cnt:
                    yield AgentEvent("memory_saved", {"count": saved_cnt, "user_id": state.user_id})

                state.status = "COMPLETED"
                state.final_reply = proposed_answer
                ckpt_id = self.checkpoint_store.save(state)
                trace.status = "COMPLETED"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent(
                    "completed",
                    {
                        "thread_id": state.thread_id,
                        "checkpoint_id": ckpt_id,
                        "reply": proposed_answer,
                        "trace": asdict(trace),
                    },
                )
                return

            # 场景 B：有工具调用 -> 入队并交由并发调度器执行
            pending_list = []
            for tc in msg_dict["tool_calls"]:
                try:
                    parsed_args = json.loads(tc["function"]["arguments"])
                except Exception:
                    parsed_args = {}
                pending_list.append(
                    {"id": tc["id"], "name": tc["function"]["name"], "arguments": parsed_args}
                )
            state.pending_tool_calls = pending_list
            self.checkpoint_store.save(state)

            paused = False
            async for ev in self._process_pending_tools_stream(state, trace):
                yield ev
                if ev.type == "paused":
                    paused = True
            if paused:
                return

            state.step += 1
            self.checkpoint_store.save(state)

        # 触发天花板或熔断收尾
        fallback_reply = (
            f"任务因触发安全熔断（{trace.guardrail_triggered}）或达到最大步数限制而提前结束，请查看已获取的信息。"
        )
        state.status = "COMPLETED"
        state.final_reply = fallback_reply
        ckpt_id = self.checkpoint_store.save(state)
        trace.status = "GUARDRAIL_STOPPED" if trace.guardrail_triggered else "MAX_STEPS"
        trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
        self.checkpoint_store.save_trace(trace)
        yield AgentEvent(
            "completed",
            {
                "thread_id": state.thread_id,
                "checkpoint_id": ckpt_id,
                "reply": fallback_reply,
                "trace": asdict(trace),
            },
        )

    async def _invoke_tool_with_timeout(self, tool_def: ToolDefinition, args: dict) -> Any:
        """统一调度同步/异步工具函数，并附加单次执行超时保护"""
        if inspect.iscoroutinefunction(tool_def.func):
            return await asyncio.wait_for(tool_def.func(**args), timeout=self.tool_timeout_seconds)
        return await asyncio.wait_for(
            asyncio.to_thread(tool_def.func, **args),
            timeout=self.tool_timeout_seconds,
        )

    async def _execute_tool_with_self_healing(
        self,
        tool_def: ToolDefinition,
        initial_args: dict,
        user_query: str,
        pre_approved: bool = False,
    ) -> dict:
        current_args = initial_args
        func_name = tool_def.name

        for attempt in range(self.max_tool_retries + 1):
            if attempt > 0 or not pre_approved:
                decision = self.policy_engine.evaluate(func_name, current_args)
                if decision == PermissionLevel.DENY:
                    return {
                        "status": "denied",
                        "error": f"系统安全策略阻断：修正后的参数未通过安全检查 ({current_args})。",
                    }
                if decision == PermissionLevel.CONFIRM and not pre_approved:
                    return {"status": "denied", "error": "需要人工二次审批的参数变更无法在自愈重试中自动放行。"}

            error_msg = None
            tool_result = None
            try:
                tool_result = await self._invoke_tool_with_timeout(tool_def, current_args)
                if isinstance(tool_result, dict) and "error" in tool_result:
                    error_msg = tool_result["error"]
            except asyncio.TimeoutError:
                error_msg = f"工具 '{func_name}' 执行超时（超过 {self.tool_timeout_seconds}s）"
            except Exception as e:
                error_msg = str(e)

            if error_msg is None:
                return tool_result

            if attempt < self.max_tool_retries:
                reflection = await self.reflector.reflect(tool_def, current_args, error_msg, user_query)
                fixed_args = reflection.get("fixed_args")
                if (
                    reflection.get("can_fix_args")
                    and isinstance(fixed_args, dict)
                    and fixed_args
                    and fixed_args != current_args
                ):
                    current_args = fixed_args
                    continue
                return {
                    "error": error_msg,
                    "reflection_analysis": reflection.get("reason", ""),
                    "next_step_suggestion": reflection.get("suggestion", ""),
                }
            return {"error": f"经过 {self.max_tool_retries} 次反思重试后仍失败: {error_msg}"}

        return {"error": "工具执行未返回有效结果"}

    async def _maybe_compress_history(self, state: AgentState) -> Optional[dict]:
        history = state.history
        non_system = history[1:] if history and history[0].get("role") == "system" else history
        if len(non_system) <= self.compact_threshold:
            return None

        target_idx = max(1, len(history) - self.keep_recent_messages)
        split_idx = None
        for i in range(target_idx, 1, -1):
            if history[i].get("role") == "user":
                split_idx = i
                break
        if split_idx is None:
            for i in range(target_idx + 1, len(history)):
                if history[i].get("role") == "user":
                    split_idx = i
                    break
        if split_idx is None or split_idx <= 1:
            return None

        messages_to_compress = history[1:split_idx]
        recent_messages = history[split_idx:]
        if not messages_to_compress:
            return None

        summary = await self._summarize_messages(messages_to_compress)
        new_history = []
        if history and history[0].get("role") == "system":
            new_history.append(history[0])
        new_history.append({"role": "system", "content": f"【前序对话与已查明事实摘要】：\n{summary}"})
        new_history.extend(recent_messages)
        old_len = len(history)
        state.history = new_history
        return {"before": old_len, "after": len(new_history)}

    async def _summarize_messages(self, messages_to_summarize: List[dict]) -> str:
        formatted = []
        for m in messages_to_summarize:
            role = m.get("role", "unknown")
            content = m.get("content", "")
            tool_calls = m.get("tool_calls")
            if tool_calls:
                calls = [f"{tc['function']['name']}({tc['function']['arguments']})" for tc in tool_calls]
                formatted.append(f"{role} (调用工具): {', '.join(calls)}")
            if content:
                formatted.append(f"{role}: {content}")

        prompt = "请将以下对话历史和工具查询结果高度提炼总结，保留关键实体与数据，客观简洁：\n\n" + "\n".join(formatted)
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的对话上下文提炼助手。"},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                return msg.content
        except Exception as e:
            return f"（提炼异常: {e}）"
        return "（历史对话信息提炼）"


# ==================== 11. 异步流式交互终端 ====================
async def render_event_stream(stream: AsyncIterator[AgentEvent]) -> Optional[dict]:
    """消费流式事件总线并实时渲染到终端"""
    final_payload = None
    printing_tokens = False

    async for ev in stream:
        t = ev.type
        d = ev.data
        if t == "context_compressed":
            print(f"\n⚡ [上下文压缩] {d['before']} -> {d['after']} 条消息")
        elif t == "memory_recalled":
            print(f"\n🧠 [向量记忆 RAG] 召回 {d['count']} 条跨会话记忆")
        elif t == "plan_created":
            print("\n📝 [Plan-and-Solve] 任务拆解:")
            for s in d["steps"]:
                print(f"   [{s.get('id', '-')}] {s.get('task', '')}")
        elif t == "tools_routed":
            print(f"🎯 [动态工具路由] 候选 {d['total']} 个 | 命中: {d['selected']}")
        elif t == "tool_start":
            if printing_tokens:
                print()
                printing_tokens = False
            tag = "(恢复执行)" if d.get("resumed") else ""
            print(f"🔧 [调用工具{tag}] {d['tool']} -> {json.dumps(d['args'], ensure_ascii=False)}")
        elif t == "tool_end":
            print(f"📦 [工具返回] {d['tool']} -> {json.dumps(d['result'], ensure_ascii=False)}")
        elif t == "token_delta":
            if not printing_tokens:
                print("\nAgent > ", end="", flush=True)
                printing_tokens = True
            print(d["delta"], end="", flush=True)
        elif t == "critic_checking":
            if printing_tokens:
                print()
                printing_tokens = False
            print("🧐 [Critic 质检] 核查完整性与真实性...")
        elif t == "critic_result":
            ok = "✅ 通过" if d.get("approved", True) else f"❌ 驳回: {d.get('feedback')}"
            print(f"   [{ok}] {d.get('reason', '')}")
        elif t == "guardrail_triggered":
            print(f"\n🛑 [安全熔断] {d.get('reason')}: {d.get('detail', '')}")
        elif t == "memory_saved":
            print(f"💾 [长期记忆] 自动提炼保存 {d['count']} 条向量记忆")
        elif t == "paused":
            if printing_tokens:
                print()
            final_payload = {"status": "paused", **d}
        elif t == "completed":
            if printing_tokens:
                print()
            tr = d.get("trace", {})
            print(
                f"\n📊 [Trace] id={tr.get('trace_id')} | 耗时={tr.get('duration_ms')}ms | "
                f"步数={tr.get('steps')} | Tokens={tr.get('total_tokens')} | 工具={tr.get('tool_calls_count')}"
            )
            final_payload = {"status": "completed", **d}
        elif t == "failed":
            if printing_tokens:
                print()
            print(f"\n❌ {d.get('reply')}")
            final_payload = {"status": "failed", **d}

    return final_payload


async def interactive_main():
    agent = AgentHarness()
    current_thread = "thread_demo_1"
    current_user = "user_zhangsan"

    print("=" * 74)
    print("🚀 Agent10 (Async 流式事件总线 + 并发工具 + 熔断护栏 + Trace 可观测性)")
    print(f"📌 会话线程: {current_thread} | 用户: {current_user}")
    print("指令: 直接对话 | 'thread <id>' | 'threads' | 'traces' | 'memories' | 'mode' | 'clear' | 'exit'")
    print("=" * 74)

    while True:
        try:
            user_input = await asyncio.to_thread(input, f"\n[{current_thread}] User > ")
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 再见！")
                break
            if user_input.lower() == "clear":
                agent.checkpoint_store.delete_thread(current_thread)
                print(f"🧹 已清除 '{current_thread}' 快照！")
                continue
            if user_input.lower().startswith("thread "):
                current_thread = user_input[7:].strip() or "default"
                print(f"🔀 已切换会话线程: {current_thread}")
                continue
            if user_input.lower() == "threads":
                for r in agent.checkpoint_store.list_threads():
                    print(f"  - {r['thread_id']} | status={r['status']} | {r['updated_at']}")
                continue
            if user_input.lower() == "traces":
                for tr in agent.checkpoint_store.list_traces(limit=10):
                    print(
                        f"  - {tr['trace_id']} | {tr['thread_id']} | {tr['status']} | "
                        f"{tr['duration_ms']}ms | tokens={tr['total_tokens']} | guardrail={tr['guardrail_triggered']}"
                    )
                continue
            if user_input.lower() == "memories":
                for m in agent.memory_store.list_memories(current_user):
                    print(f"  - [{m['category']}] {m['content']}")
                continue
            if user_input.lower() == "mode":
                nxt = PermissionMode.YOLO if agent.policy_engine.mode == PermissionMode.NORMAL else PermissionMode.NORMAL
                agent.policy_engine.mode = nxt
                print(f"🔄 [模式切换]: {nxt.value.upper()}")
                continue

            result = await render_event_stream(
                agent.chat_stream(user_input, thread_id=current_thread, user_id=current_user)
            )
            while result and result.get("status") == "paused":
                pa = result["pending_approval"]
                print(f"\n🛡️ [异步审批] 工具【{pa['tool_name']}】 参数: {json.dumps(pa['args'], ensure_ascii=False)}")
                choice = (await asyncio.to_thread(input, "👉 审批 (y 批准 / n 拒绝 / exit 挂起退出): ")).strip().lower()
                if choice == "exit":
                    print("💾 快照已保存，可随时恢复。")
                    break
                result = await render_event_stream(
                    agent.resume_stream(current_thread, approved=(choice in ("y", "yes")))
                )
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 异常: {e}")


if __name__ == "__main__":
    asyncio.run(interactive_main())
