# -*- coding: utf-8 -*-
# Create by shengjk1 on 12/15/26
import json
import math
import os
import re
import sqlite3
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI


# agent_loop + 上下文压缩 + 策略引擎(PolicyEngine) + 动态工具路由(ToolRetriever) + 规划反思(Planner/Reflector/Critic)
# + 持久化状态快照(SQLite/Redis Checkpoint) + 异步中断恢复(Pause/Resume) + 向量长期记忆(RAG)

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


def message_to_dict(msg: Any) -> dict:
    """将 OpenAI Pydantic Message 对象统一转为可 JSON 序列化的纯 dict"""
    if isinstance(msg, dict):
        return msg
    if hasattr(msg, "model_dump"):
        return msg.model_dump(exclude_none=True)
    return {"role": getattr(msg, "role", "assistant"), "content": getattr(msg, "content", "")}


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


# ==================== 2. 权限策略引擎定义 ====================
class PermissionLevel(str, Enum):
    AUTO = "AUTO"        # 自动放行
    CONFIRM = "CONFIRM"  # 需要人工审批（触发 Pause 挂起）
    DENY = "DENY"        # 严格阻断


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
    """策略引擎：只负责评估决策，不再在循环内部直接 input() 阻塞"""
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


# ==================== 3. 工具池定义 ====================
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
        "order_id": "FL-ORD-20261215-9988",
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
def search_hotel(city: str, checkin_date: str, max_price: int = 1000) -> dict:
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
        "order_id": "HT-ORD-20261215-3321",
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
def get_weather(city: str, date: str) -> dict:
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


# ==================== 4. 动态工具检索路由 ====================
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

    def retrieve(self, query: str, top_k: int = 5, threshold: float = 0.05) -> List[dict]:
        if not self.registry:
            return []

        query_tokens = tokenize_text(query)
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
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=BASE_URL,
)


# ==================== 6. 状态快照与持久化层 (State Checkpoint) ====================
@dataclass
class AgentState:
    """完全可 JSON 序列化的 Agent 运行时状态"""
    thread_id: str
    user_id: str = "default_user"
    status: str = "IDLE"  # IDLE | RUNNING | PAUSED_APPROVAL | COMPLETED | FAILED
    history: List[dict] = field(default_factory=list)
    current_user_query: str = ""
    plan_steps: List[dict] = field(default_factory=list)
    memory_context: str = ""
    tool_execution_records: List[dict] = field(default_factory=list)
    pending_tool_calls: List[dict] = field(default_factory=list)
    pending_approval: Optional[dict] = None
    step: int = 0
    critic_retries: int = 0
    final_reply: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "AgentState":
        data = json.loads(raw)
        return cls(**data)


class BaseCheckpointStore(ABC):
    """状态快照存储抽象基类（支持 SQLite / Redis 切换）"""

    @abstractmethod
    def save(self, state: AgentState) -> str:
        """保存状态快照，返回 checkpoint_id"""

    @abstractmethod
    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        """读取指定 thread_id 的最新快照"""

    @abstractmethod
    def list_threads(self) -> List[dict]:
        """列出所有会话线程及状态"""

    @abstractmethod
    def delete_thread(self, thread_id: str):
        """清空指定线程的快照"""


class SQLiteCheckpointStore(BaseCheckpointStore):
    """基于 Python 标准库 SQLite 的零依赖持久化快照存储"""

    def __init__(self, db_path: Optional[Path] = None):
        default_path = Path(__file__).resolve().parents[2] / "data" / "agent9_state.db"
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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ckpt_thread ON checkpoints(thread_id, id DESC)"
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
                """
                SELECT state_json FROM checkpoints
                WHERE thread_id = ?
                ORDER BY id DESC LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return AgentState.from_json(row[0])

    def list_threads(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.thread_id, c.user_id, c.status, c.checkpoint_id, c.created_at
                FROM checkpoints c
                INNER JOIN (
                    SELECT thread_id, MAX(id) AS max_id
                    FROM checkpoints
                    GROUP BY thread_id
                ) latest ON c.id = latest.max_id
                ORDER BY c.id DESC
                """
            ).fetchall()
        return [
            {
                "thread_id": r[0],
                "user_id": r[1],
                "status": r[2],
                "checkpoint_id": r[3],
                "updated_at": r[4],
            }
            for r in rows
        ]

    def delete_thread(self, thread_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))


class RedisCheckpointStore(BaseCheckpointStore):
    """可选的 Redis 持久化状态快照适配器（需安装 redis 包并配置连接）"""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", prefix: str = "agent9:ckpt:"):
        try:
            import redis  # type: ignore
        except ImportError as e:
            raise ImportError("使用 RedisCheckpointStore 需要先安装 redis 包: pip install redis") from e
        self.client = redis.from_url(redis_url, decode_responses=True)
        self.prefix = prefix

    def save(self, state: AgentState) -> str:
        ckpt_id = f"ckpt_{uuid.uuid4().hex[:10]}"
        payload = {
            "checkpoint_id": ckpt_id,
            "thread_id": state.thread_id,
            "user_id": state.user_id,
            "status": state.status,
            "state_json": state.to_json(),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.client.set(f"{self.prefix}{state.thread_id}", json.dumps(payload, ensure_ascii=False))
        return ckpt_id

    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        raw = self.client.get(f"{self.prefix}{thread_id}")
        if not raw:
            return None
        payload = json.loads(raw)
        return AgentState.from_json(payload["state_json"])

    def list_threads(self) -> List[dict]:
        keys = self.client.keys(f"{self.prefix}*")
        results = []
        for k in keys:
            raw = self.client.get(k)
            if raw:
                p = json.loads(raw)
                results.append(
                    {
                        "thread_id": p["thread_id"],
                        "user_id": p["user_id"],
                        "status": p["status"],
                        "checkpoint_id": p["checkpoint_id"],
                        "updated_at": p["updated_at"],
                    }
                )
        return results

    def delete_thread(self, thread_id: str):
        self.client.delete(f"{self.prefix}{thread_id}")


# ==================== 7. 跨会话向量长期记忆 (Vector Memory / RAG) ====================
class VectorMemoryStore:
    """
    跨会话向量记忆存储（按 user_id 隔离，持久化于 SQLite）：
    - 双模向量化：若配置并可用 EMBEDDING_MODEL，则使用稠密向量（Dense Embedding）；
      否则自动降级为 TF + 字符 Bigram 稀疏向量余弦检索，保证任意网关/离线可用。
    """

    def __init__(self, db_path: Optional[Path] = None, model: str = MODEL):
        default_path = Path(__file__).resolve().parents[2] / "data" / "agent9_state.db"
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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mem_user ON vector_memories(user_id)"
            )

    def _embed(self, text: str) -> Tuple[str, Any]:
        """生成向量表示：优先调用 Embedding API，不可用时自动降级为稀疏语义向量"""
        if EMBEDDING_MODEL:
            try:
                res = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
                if hasattr(res, "data") and res.data:
                    return "dense", res.data[0].embedding
            except Exception:
                pass

        tokens = tokenize_text(text)
        counts = dict(Counter(tokens)) # 统计每个词出现次数，转成普通 dict
        return "sparse", counts

    @staticmethod
    def _cosine_similarity(vec_type_a: str, vec_a: Any, vec_type_b: str, vec_b: Any) -> float:
        if vec_type_a != vec_type_b:
            return 0.0
        if vec_type_a == "dense":
            dot = sum(a * b for a, b in zip(vec_a, vec_b))
            norm_a = math.sqrt(sum(a * a for a in vec_a))
            norm_b = math.sqrt(sum(b * b for b in vec_b))
            return dot / (norm_a * norm_b + 1e-9)

        # sparse dict cosine
        common = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b + 1e-9)

    def add_memory(self, user_id: str, content: str, category: str = "fact") -> bool:
        """存入一条长期记忆（带去重防重复写入）"""
        content_clean = content.strip()
        if not content_clean:
            return False

        vec_type, vec = self._embed(content_clean)
        # 简单语义去重：若已存在高度相似（>0.92）记忆则跳过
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

    def search(self, user_id: str, query: str, top_k: int = 3, min_score: float = 0.08) -> List[dict]:
        """根据当前 Query 向量检索最相关的长期记忆"""
        items = self.list_memories(user_id)
        if not items:
            return []

        q_type, q_vec = self._embed(query)
        scored = []
        for item in items:
            if q_type != item["vec_type"]:
                # 若向量类型不同（例如历史记录是 sparse 而新配置了 dense），用 sparse 兜底比较
                _, s_q = "sparse", dict(Counter(tokenize_text(query)))
                _, s_d = "sparse", dict(Counter(tokenize_text(item["content"])))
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
                FROM vector_memories
                WHERE user_id = ?
                ORDER BY id DESC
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

    def clear_memories(self, user_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM vector_memories WHERE user_id = ?", (user_id,))


class MemoryExtractor:
    """对话结束后的长期记忆自动提炼器"""

    EXTRACT_PROMPT = """你是一个长期记忆提炼专家。请从【用户最新输入】和【本轮最终结果】中，判断是否有值得跨会话长期保存的“用户个人特征、长期偏好或重要事实”。
例如：用户的姓名、常用乘机人、预算偏好、常驻城市、饮食/住宿/航班习惯等。
注意：不要保存一次性的临时闲聊或“你好”之类无长期价值的信息。

必须严格以纯 JSON 格式返回：
{
  "should_save": true 或 false,
  "memories": [
    {"category": "preference 或 profile 或 fact", "content": "精炼的一句话事实描述"}
  ]
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    def extract(self, user_query: str, assistant_reply: str) -> List[dict]:
        # 快速启发式预过滤：极短问候不浪费模型调用
        if len(user_query.strip()) < 4:
            return []

        prompt = f"【用户输入】：{user_query}\n【助手回复】：{assistant_reply[:400]}"
        try:
            res = client.chat.completions.create(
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


# ==================== 8. 规划、自愈反思与质检组件 ====================
class TaskPlanner:
    PLANNER_PROMPT = """你是一个高级任务规划专家。请分析用户的最新提问以及对话历史，判断任务是否需要拆解为多个执行步骤。
如果只是普通闲聊、简单问候或单一简单问答，不需要拆解计划（needs_plan 为 false）。
如果包含多个子目标、需要跨领域或按依赖顺序调用工具，请拆解为精简有序的子任务清单。

必须严格以纯 JSON 格式返回：
{
  "needs_plan": true,
  "steps": [
    {"id": 1, "task": "步骤1的具体目标描述", "status": "todo"}
  ]
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    def generate_plan(self, user_query: str, recent_context: List[dict]) -> List[dict]:
        ctx_lines = []
        for m in recent_context[-4:]:
            role = m.get("role")
            content = m.get("content", "")
            if role in ("user", "assistant") and content:
                ctx_lines.append(f"{role}: {content[:200]}")

        available_summary = [
            f"- {t.name} ({t.domain}): {t.schema['function']['description']}"
            for t in TOOL_REGISTRY.values()
        ]
        user_msg = (
            "当前可用工具能力概览：\n" + "\n".join(available_summary) + "\n\n"
            + ("近期对话上下文：\n" + "\n".join(ctx_lines) + "\n\n" if ctx_lines else "")
            + f"用户最新提问：{user_query}"
        )

        try:
            res = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.PLANNER_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            msg, err = safe_extract_message(res)
            if err or not msg or not msg.content:
                return []

            parsed = extract_json_from_text(msg.content)
            if parsed and parsed.get("needs_plan") and isinstance(parsed.get("steps"), list):
                steps = parsed["steps"]
                print(f"\n📝 [Plan-and-Solve 规划器] 已拆解 {len(steps)} 个执行步骤:")
                for s in steps:
                    print(f"   [{s.get('id', '-')}] {s.get('task', '')}")
                return steps
        except Exception as e:
            print(f"⚠️ [Planner] 规划生成异常（降级为直接执行）: {e}")
        return []


class ToolReflector:
    REFLECT_PROMPT = """你是一个工具调用自愈专家。Agent 在调用工具时遇到了错误，请你分析错误原因并决定是否可以通过修改当前工具的入参来自动修复。
要求严格以 JSON 格式返回：
{
  "can_fix_args": true 或 false,
  "reason": "分析错误产生的根本原因",
  "fixed_args": {},
  "suggestion": "若无法通过改参自愈，给主 Agent 的下一步备选行动建议"
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    def reflect(
        self,
        tool_def: ToolDefinition,
        failed_args: dict,
        error_msg: str,
        user_query: str,
    ) -> dict:
        prompt = (
            f"用户原始需求：{user_query}\n"
            f"失败的工具名：{tool_def.name}\n"
            f"工具定义 Schema：{json.dumps(tool_def.schema['function'], ensure_ascii=False)}\n"
            f"本次传入的参数：{json.dumps(failed_args, ensure_ascii=False)}\n"
            f"返回的错误信息：{error_msg}"
        )
        try:
            res = client.chat.completions.create(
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
        except Exception as e:
            print(f"⚠️ [Reflector] 反思分析异常: {e}")

        return {
            "can_fix_args": False,
            "reason": error_msg,
            "fixed_args": {},
            "suggestion": "无法自动修正参数，请尝试其他工具或向用户反馈真实情况。",
        }


class PreOutputCritic:
    CRITIC_PROMPT = """你是一个严格严谨的质量审查员（Critic）。请对比【用户原始提问】、【任务规划清单】、【工具真实执行记录】以及【Agent 拟输出回复】。

请从以下维度严格审查：
1. 完整性：是否遗漏了用户提问中的任何子要求（或计划中的关键步骤）？若明确查询失败或被用户/策略拒绝，是否如实交代了结果？
2. 真实性（防幻觉）：回复中的关键事实和数据（如航班号、票价、酒店名、价格、天气、汇率、订单号等），是否与【工具真实执行记录】完全一致？有无私自编造未查询的数据？
3. 合规性：如果有操作被拒绝（status: rejected/denied），不可谎称操作成功。

必须严格以 JSON 格式返回：
{
  "approved": true 或 false,
  "reason": "简短说明校验结论",
  "feedback": "若 approved 为 false，请明确指出漏了哪一项、或哪项数据与工具结果不一致，以便 Agent 立即补救"
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    def evaluate(
        self,
        user_query: str,
        plan_steps: List[dict],
        tool_records: List[dict],
        proposed_answer: str,
    ) -> dict:
        critic_input = (
            f"【用户原始提问】：{user_query}\n\n"
            f"【任务规划清单】：{json.dumps(plan_steps, ensure_ascii=False) if plan_steps else '无（单步任务）'}\n\n"
            f"【本轮工具真实执行记录】：{json.dumps(tool_records, ensure_ascii=False) if tool_records else '本轮未调用任何工具'}\n\n"
            f"【Agent 拟输出回复】：\n{proposed_answer}"
        )
        try:
            res = client.chat.completions.create(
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
        except Exception as e:
            print(f"⚠️ [Critic] 质检异常（默认放行）: {e}")

        return {"approved": True, "reason": "质检默认放行", "feedback": ""}


# ==================== 9. Agent9 主类 (状态快照 + 异步审批 + 向量记忆) ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 8,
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
            history = []
            if self.system_prompt:
                history.append({"role": "system", "content": self.system_prompt})
            state = AgentState(thread_id=thread_id, user_id=user_id, history=history)
        return state

    def chat(
        self,
        user_input: str,
        thread_id: str = "default",
        user_id: str = "default_user",
    ) -> dict:
        """
        异步中断友好型对话入口：
        - 返回 {"status": "completed", "reply": "...", "thread_id": ..., "checkpoint_id": ...}
        - 或返回 {"status": "paused", "thread_id": ..., "checkpoint_id": ..., "pending_approval": {...}}
        """
        state = self._get_or_init_state(thread_id, user_id)

        if state.status == "PAUSED_APPROVAL":
            return {
                "status": "paused",
                "thread_id": thread_id,
                "pending_approval": state.pending_approval,
                "message": "当前会话有待审批的高危操作，请先调用 resume() 处理审批。",
            }

        # 1. 上下文压缩（若达阈值）
        self._maybe_compress_history(state)

        # 2. 检索跨会话向量长期记忆 (RAG)
        recalled = self.memory_store.search(user_id=user_id, query=user_input, top_k=3)
        if recalled:
            mem_lines = [f"- [{m['category']}] {m['content']} (相关度:{m['score']:.2f})" for m in recalled]
            state.memory_context = "【用户跨会话长期记忆参考（可直接使用其中的已知偏好或实体）】：\n" + "\n".join(mem_lines)
            print(f"🧠 [向量记忆 RAG] 成功召回 {len(recalled)} 条长期记忆:")
            for line in mem_lines:
                print(f"   {line}")
        else:
            state.memory_context = ""

        # 3. 任务规划 (Plan-and-Solve)
        state.plan_steps = self.planner.generate_plan(user_input, state.history)

        # 4. 初始化本轮运行状态并落盘快照
        state.status = "RUNNING"
        state.current_user_query = user_input
        state.tool_execution_records = []
        state.pending_tool_calls = []
        state.pending_approval = None
        state.step = 0
        state.critic_retries = 0
        state.final_reply = ""
        state.history.append({"role": "user", "content": user_input})
        self.checkpoint_store.save(state)

        return self._run_agent_loop(state)

    def resume(
        self,
        thread_id: str,
        approved: bool,
        reason: str = "",
    ) -> dict:
        """
        恢复因安全审批而挂起的会话（支持跨进程重启后恢复）
        """
        state = self.checkpoint_store.load_latest(thread_id)
        if not state:
            return {"status": "error", "message": f"未找到 thread_id='{thread_id}' 的状态快照"}

        if state.status != "PAUSED_APPROVAL" or not state.pending_tool_calls:
            return {"status": "error", "message": f"会话 '{thread_id}' 当前不处于待审批状态 (status={state.status})"}

        # 取出队首正在等待审批的 tool_call
        current_tc = state.pending_tool_calls.pop(0)
        func_name = current_tc["name"]
        tool_call_id = current_tc["id"]
        args = current_tc["arguments"]
        tool_def = TOOL_REGISTRY.get(func_name)

        if approved:
            print(f"\n✅ [异步审批通过] 恢复会话 '{thread_id}'，开始执行【{func_name}】...")
            if not tool_def:
                tool_result = {"error": f"工具 '{func_name}' 未在系统中注册"}
            else:
                tool_result = self._execute_tool_with_self_healing(
                    tool_def=tool_def,
                    initial_args=args,
                    user_query=state.current_user_query,
                    pre_approved=True,
                )
        else:
            print(f"\n❌ [异步审批拒绝] 恢复会话 '{thread_id}'，已拒绝执行【{func_name}】")
            reject_note = f"原因：{reason}" if reason else ""
            tool_result = {
                "status": "rejected",
                "error": f"用户拒绝了本次操作审批，未执行写操作或扣款。{reject_note}".strip(),
            }

        state.tool_execution_records.append(
            {"tool": func_name, "args": args, "result": tool_result}
        )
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

        return self._run_agent_loop(state)

    def _build_llm_messages(self, state: AgentState) -> List[dict]:
        """构造送入 LLM 的瞬时上下文：将长期记忆与计划指引动态注入，不污染持久化 history"""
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

    def _process_pending_tools(self, state: AgentState) -> Optional[dict]:
        """
        处理状态机中待执行的 tool_calls 队列；
        若遇到需要 CONFIRM 的工具，立刻持久化状态并挂起返回 Pause 响应。
        """
        while state.pending_tool_calls:
            tc = state.pending_tool_calls[0]
            func_name = tc["name"]
            tool_call_id = tc["id"]
            args = tc["arguments"]
            tool_def = TOOL_REGISTRY.get(func_name)

            if not tool_def:
                tool_result = {"error": f"工具 '{func_name}' 未在系统中注册"}
            else:
                decision = self.policy_engine.evaluate(func_name, args)
                if decision == PermissionLevel.DENY:
                    print(f"🚫 [策略引擎阻断] 工具调用被策略拒绝: 【{func_name}】 参数: {args}")
                    tool_result = {
                        "status": "denied",
                        "error": f"系统安全策略阻断：工具 '{func_name}' 存在安全风险或参数不合规，禁止执行。",
                    }
                elif decision == PermissionLevel.CONFIRM:
                    # 挂起中断！保存状态快照，等待外部调用 resume()
                    state.status = "PAUSED_APPROVAL"
                    state.pending_approval = {
                        "tool_call_id": tool_call_id,
                        "tool_name": func_name,
                        "args": args,
                    }
                    ckpt_id = self.checkpoint_store.save(state)
                    print(
                        f"\n⏸️  [异步审批挂起] 会话 '{state.thread_id}' 已保存快照 ({ckpt_id})，"
                        f"等待审批高危操作【{func_name}】..."
                    )
                    return {
                        "status": "paused",
                        "thread_id": state.thread_id,
                        "checkpoint_id": ckpt_id,
                        "pending_approval": state.pending_approval,
                    }
                else:
                    tool_result = self._execute_tool_with_self_healing(
                        tool_def=tool_def,
                        initial_args=args,
                        user_query=state.current_user_query,
                        pre_approved=True,
                    )

            state.tool_execution_records.append(
                {"tool": func_name, "args": args, "result": tool_result}
            )
            state.history.append(
                {
                    "role": "tool",
                    "content": json.dumps(tool_result, ensure_ascii=False),
                    "tool_call_id": tool_call_id,
                }
            )
            state.pending_tool_calls.pop(0)
            self.checkpoint_store.save(state)

        return None

    def _run_agent_loop(self, state: AgentState) -> dict:
        retrieval_query = state.current_user_query
        if state.plan_steps:
            plan_keywords = " ".join([s.get("task", "") for s in state.plan_steps])
            retrieval_query = f"{state.current_user_query} {plan_keywords}"

        active_tools = self.tool_retriever.retrieve(query=retrieval_query, top_k=self.router_top_k)

        # 若是从 Resume 恢复且队列里还有剩余并行工具调用，先消费完队列
        if state.pending_tool_calls:
            pause_resp = self._process_pending_tools(state)
            if pause_resp:
                return pause_resp
            state.step += 1
            self.checkpoint_store.save(state)

        while state.step < self.max_steps:
            llm_messages = self._build_llm_messages(state)
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=llm_messages,
                    tools=active_tools if active_tools else None,
                )
            except Exception as e:
                state.status = "FAILED"
                self.checkpoint_store.save(state)
                return {"status": "failed", "thread_id": state.thread_id, "reply": f"❌ 调用模型 API 失败: {e}"}

            message, err = safe_extract_message(response)
            if err:
                state.status = "FAILED"
                self.checkpoint_store.save(state)
                return {"status": "failed", "thread_id": state.thread_id, "reply": err}

            state.history.append(message_to_dict(message))
            self.checkpoint_store.save(state)

            # 场景 A：模型准备给出最终文本回复 -> Critic 质检门禁
            if not getattr(message, "tool_calls", None):
                proposed_answer = message.content or ""

                if (state.plan_steps or state.tool_execution_records) and state.critic_retries < self.max_critic_retries:
                    print("\n🧐 [Critic 质检] 正在对拟输出答案进行完整性与真实性核查...")
                    critic_res = self.critic.evaluate(
                        user_query=state.current_user_query,
                        plan_steps=state.plan_steps,
                        tool_records=state.tool_execution_records,
                        proposed_answer=proposed_answer,
                    )
                    if critic_res.get("approved", True):
                        print(f"✅ [Critic 通过] {critic_res.get('reason', '校验通过，准予输出')}")
                    else:
                        state.critic_retries += 1
                        feedback = critic_res.get("feedback") or critic_res.get("reason")
                        print(f"❌ [Critic 驳回] 第 {state.critic_retries} 次质检未通过: {feedback}")
                        state.history.append(
                            {
                                "role": "user",
                                "content": f"【系统质检 Critic 驳回，请修正或补充后再回答】：{feedback}",
                            }
                        )
                        state.step += 1
                        self.checkpoint_store.save(state)
                        continue

                # 质检通过：提取长期向量记忆并完成状态落盘
                extracted = self.memory_extractor.extract(state.current_user_query, proposed_answer)
                saved_cnt = 0
                for mem in extracted:
                    if self.memory_store.add_memory(
                        user_id=state.user_id,
                        content=mem.get("content", ""),
                        category=mem.get("category", "fact"),
                    ):
                        saved_cnt += 1
                if saved_cnt:
                    print(f"💾 [长期记忆写入] 已自动提炼并保存 {saved_cnt} 条向量记忆至用户 '{state.user_id}'")

                state.status = "COMPLETED"
                state.final_reply = proposed_answer
                ckpt_id = self.checkpoint_store.save(state)
                return {
                    "status": "completed",
                    "thread_id": state.thread_id,
                    "checkpoint_id": ckpt_id,
                    "reply": proposed_answer,
                }

            # 场景 B：模型发起工具调用 -> 全部入队后交由 _process_pending_tools 逐个评估执行
            pending_list = []
            for tc in message.tool_calls:
                try:
                    parsed_args = json.loads(tc.function.arguments)
                except Exception:
                    parsed_args = {}
                pending_list.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": parsed_args,
                    }
                )
            state.pending_tool_calls = pending_list
            self.checkpoint_store.save(state)

            pause_resp = self._process_pending_tools(state)
            if pause_resp:
                return pause_resp

            state.step += 1
            self.checkpoint_store.save(state)

        state.status = "COMPLETED"
        state.final_reply = "已达到最大推理步数限制，未能完成全部任务。"
        ckpt_id = self.checkpoint_store.save(state)
        return {
            "status": "completed",
            "thread_id": state.thread_id,
            "checkpoint_id": ckpt_id,
            "reply": state.final_reply,
        }

    def _execute_tool_with_self_healing(
        self,
        tool_def: ToolDefinition,
        initial_args: dict,
        user_query: str,
        pre_approved: bool = False,
    ) -> dict:
        current_args = initial_args
        func_name = tool_def.name

        for attempt in range(self.max_tool_retries + 1):
            # 如果是反思修正后的新参数，必须重新过 PolicyEngine 校验，防止越权
            if attempt > 0 or not pre_approved:
                decision = self.policy_engine.evaluate(func_name, current_args)
                if decision == PermissionLevel.DENY:
                    return {
                        "status": "denied",
                        "error": f"系统安全策略阻断：修正后的参数未通过安全检查 ({current_args})。",
                    }
                if decision == PermissionLevel.CONFIRM and not pre_approved:
                    return {
                        "status": "denied",
                        "error": "需要人工二次审批的参数变更无法在自愈重试中自动放行。",
                    }

            error_msg = None
            tool_result = None
            try:
                tool_result = tool_def.func(**current_args)
                if isinstance(tool_result, dict) and "error" in tool_result:
                    error_msg = tool_result["error"]
            except Exception as e:
                error_msg = str(e)

            if error_msg is None:
                return tool_result

            if attempt < self.max_tool_retries:
                print(
                    f"🔄 [失败自愈反思] 工具【{func_name}】执行出错: {error_msg} "
                    f"(第 {attempt + 1}/{self.max_tool_retries} 次反思尝试)..."
                )
                reflection = self.reflector.reflect(tool_def, current_args, error_msg, user_query)
                print(f"   💡 反思结论: {reflection.get('reason')}")

                fixed_args = reflection.get("fixed_args")
                if (
                    reflection.get("can_fix_args")
                    and isinstance(fixed_args, dict)
                    and fixed_args
                    and fixed_args != current_args
                ):
                    print(f"   🔧 自动修正参数并重试: {current_args} -> {fixed_args}")
                    current_args = fixed_args
                    continue
                return {
                    "error": error_msg,
                    "reflection_analysis": reflection.get("reason", ""),
                    "next_step_suggestion": reflection.get("suggestion", ""),
                }
            return {"error": f"经过 {self.max_tool_retries} 次反思重试后仍失败: {error_msg}"}

        return {"error": "工具执行未返回有效结果"}

    def _maybe_compress_history(self, state: AgentState):
        history = state.history
        non_system = history[1:] if history and history[0].get("role") == "system" else history
        if len(non_system) <= self.compact_threshold:
            return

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
            return

        print(f"\n⚡ [上下文压缩] 触发压缩阈值 (当前 {len(history)} 条消息)，对齐到第 {split_idx} 条 User 消息切分...")
        messages_to_compress = history[1:split_idx]
        recent_messages = history[split_idx:]
        if not messages_to_compress:
            return

        summary = self._summarize_messages(messages_to_compress)
        new_history = []
        if history and history[0].get("role") == "system":
            new_history.append(history[0])
        new_history.append({"role": "system", "content": f"【前序对话与已查明事实摘要】：\n{summary}"})
        new_history.extend(recent_messages)
        print(f"⚡ [上下文压缩完成] 消息条数从 {len(history)} 压缩至 {len(new_history)}")
        state.history = new_history

    def _summarize_messages(self, messages_to_summarize: List[dict]) -> str:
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

        prompt = (
            "请将以下对话历史和工具查询结果高度提炼总结，保留关键实体与数据，客观简洁：\n\n"
            + "\n".join(formatted)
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
        except Exception as e:
            return f"（提炼异常: {e}）"
        return "（历史对话信息提炼）"


# ==================== 10. 交互式命令行运行 ====================
if __name__ == "__main__":
    agent = Agent()
    current_thread = "thread_demo_1"
    current_user = "user_zhangsan"

    print("=" * 72)
    print("🤖 Agent9 (SQLite 状态快照 + 异步 Pause/Resume 审批 + 向量长期记忆 RAG)")
    print(f"📌 当前会话线程: {current_thread} | 当前用户: {current_user}")
    print("指令说明:")
    print(" - 直接输入对话（支持断线后重连继续，以及跨会话记忆召回）")
    print(" - 输入 'thread <id>' 切换会话线程 (例: thread t2)")
    print(" - 输入 'threads' 查看所有持久化会话快照列表")
    print(" - 输入 'memories' 查看当前用户的向量长期记忆库")
    print(" - 输入 'mode' 切换权限模式 (normal / yolo)")
    print(" - 输入 'clear' 清空当前会话快照 | 'exit' 退出")
    print("=" * 72)

    # 启动时检查当前线程是否有未完成的挂起审批
    existing = agent.checkpoint_store.load_latest(current_thread)
    if existing and existing.status == "PAUSED_APPROVAL":
        print(f"\n⚠️ 检测到会话 '{current_thread}' 上次有未完成的待审批操作: {existing.pending_approval}")
        ans = input("👉 是否立即审批继续执行？(y 批准 / n 拒绝 / 其他跳过): ").strip().lower()
        if ans in ("y", "n"):
            res = agent.resume(current_thread, approved=(ans == "y"))
            print(f"\nAgent > {res.get('reply', res)}")

    while True:
        try:
            user_input = input(f"\n[{current_thread}] User > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 再见！所有状态快照与长期记忆已持久化保存。")
                break

            if user_input.lower() == "clear":
                agent.checkpoint_store.delete_thread(current_thread)
                print(f"🧹 会话 '{current_thread}' 的快照已清除！")
                continue

            if user_input.lower().startswith("thread "):
                current_thread = user_input[7:].strip() or "default"
                print(f"🔀 已切换至会话线程: {current_thread}")
                continue

            if user_input.lower() == "threads":
                rows = agent.checkpoint_store.list_threads()
                print("\n📂 [持久化会话快照列表]:")
                for r in rows:
                    print(f"  - {r['thread_id']} | user={r['user_id']} | status={r['status']} | {r['updated_at']}")
                continue

            if user_input.lower() == "memories":
                mems = agent.memory_store.list_memories(current_user)
                print(f"\n🧠 [用户 '{current_user}' 的向量记忆库 ({len(mems)} 条)]:")
                for m in mems:
                    print(f"  - [{m['category']}] {m['content']} ({m['created_at']})")
                continue

            if user_input.lower() == "mode":
                curr = agent.policy_engine.mode
                nxt = PermissionMode.YOLO if curr == PermissionMode.NORMAL else PermissionMode.NORMAL
                agent.policy_engine.mode = nxt
                print(f"🔄 [策略模式已切换]: 【{nxt.value.upper()}】")
                continue

            print("Agent 思考中...")
            result = agent.chat(user_input, thread_id=current_thread, user_id=current_user)

            # 如果触发异步审批挂起，进入外部审批响应循环
            while result.get("status") == "paused":
                pa = result["pending_approval"]
                print("\n" + "=" * 25 + " 🛡️ 异步安全审批通知 " + "=" * 25)
                print(f"📌 会话线程: {result['thread_id']} | 快照 ID: {result['checkpoint_id']}")
                print(f"⚠️  待审批高危工具: 【{pa['tool_name']}】")
                print(f"📋 执行参数: {json.dumps(pa['args'], ensure_ascii=False, indent=2)}")
                print("=" * 70)
                choice = input("👉 请审批 (y 批准 / n 拒绝 / exit 退出并保留快照稍后恢复): ").strip().lower()
                if choice == "exit":
                    print("💾 已保留挂起状态快照，下次启动可继续审批恢复！")
                    result = None
                    break
                result = agent.resume(thread_id=current_thread, approved=(choice in ("y", "yes")))

            if result is not None:
                print(f"\nAgent > {result.get('reply', result)}")

        except KeyboardInterrupt:
            print("\n👋 收到退出信号，再见！")
            break
        except Exception as e:
            print(f"\n❌ 运行时异常: {e}")
