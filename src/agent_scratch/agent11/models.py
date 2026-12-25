# -*- coding: utf-8 -*-
"""核心数据模型、状态机结构与权限枚举"""
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class PermissionLevel(str, Enum):
    """工具权限等级"""
    AUTO = "AUTO"        # 自动放行：只读、无副作用
    CONFIRM = "CONFIRM"  # 需要人工审批（触发异步 Pause 挂起）
    DENY = "DENY"        # 严格阻断


class PermissionMode(str, Enum):
    """Agent 全局运行模式"""
    NORMAL = "normal"
    YOLO = "yolo"


@dataclass
class ToolDefinition:
    """工具元数据载体"""
    name: str
    func: Callable
    schema: dict
    permission: PermissionLevel
    domain: str = "general"
    validator: Optional[Callable[[dict], Any]] = None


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


@dataclass
class AgentState:
    """完全可 JSON 序列化的 Agent 运行时状态快照"""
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
    recent_tool_signatures: List[str] = field(default_factory=list)
    turn_tokens: int = 0
    final_reply: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "AgentState":
        return cls(**json.loads(raw))
