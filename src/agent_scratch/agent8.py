# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/30/26
import json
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


# agent_loop + 上下文压缩 + 人机审批(PolicyEngine) + 动态工具路由(ToolRetriever) + 规划与自我反思(Planner / Self-Reflection / Critic)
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


# ==================== 6. 规划与自我反思组件 (Planner / Reflector / Critic) ====================
class TaskPlanner:
    """
    【模块 1：Plan-and-Solve 任务规划器】
    - 负责在复杂多步骤任务执行前进行显式拆解
    - 识别无需工具的简单对话，避免过度规划浪费 Token
    """
    PLANNER_PROMPT = """你是一个高级任务规划专家。请分析用户的最新提问以及对话历史，判断任务是否需要拆解为多个执行步骤。
如果只是普通闲聊、简单问候或单一简单问答，不需要拆解计划（needs_plan 为 false）。
如果包含多个子目标、需要跨领域或按依赖顺序调用工具（如“先查航班再查票价，顺便查天气和酒店”），请拆解为精简有序的子任务清单。

必须严格以纯 JSON 格式返回（不要包含任何其他解释文本）：
{
  "needs_plan": true,
  "steps": [
    {"id": 1, "task": "步骤1的具体目标描述", "status": "todo"},
    {"id": 2, "task": "步骤2的具体目标描述", "status": "todo"}
  ]
}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    def generate_plan(self, user_query: str, recent_context: List[Any]) -> List[dict]:
        # 提取简短近期上下文供规划参考
        ctx_lines = []
        for m in recent_context[-4:]:
            #getattr() 获取的是对象的属性
            role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)
            content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "")
            if role in ("user", "assistant") and content:
                ctx_lines.append(f"{role}: {content[:200]}")

        available_summary = [
            f"- {t.name} ({t.domain}): {t.schema['function']['description']}"
            for t in TOOL_REGISTRY.values()
        ]
        user_msg = (
            f"当前可用工具能力概览：\n" + "\n".join(available_summary) + "\n\n"
            + (f"近期对话上下文：\n" + "\n".join(ctx_lines) + "\n\n" if ctx_lines else "")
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
    """
    【模块 2：工具失败时的反思与自愈引擎】
    - 当工具抛出异常或返回业务 error 时，分析根因并尝试自我修正参数重试
    """
    REFLECT_PROMPT = """你是一个工具调用自愈专家。Agent 在调用工具时遇到了错误，请你分析错误原因并决定是否可以通过修改当前工具的入参来自动修复。
要求严格以 JSON 格式返回：
{
  "can_fix_args": true 或 false,
  "reason": "分析错误产生的根本原因",
  "fixed_args": {修正后的完整参数字典，若 can_fix_args 为 false 则为空对象 {}},
  "suggestion": "若无法通过改参自愈，给主 Agent 的下一步备选行动建议（如：应先调用某前置工具、或如实告知用户等）"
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
    """
    【模块 3：输出前 Critic 质检校验器】
    - 在最终答案返回给用户前，核查完整性（对照用户提问和 Plan）和真实性（对照工具真实返回数据防幻觉）
    """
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


# ==================== 7. Agent8 主类 ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 8,
        compact_threshold: int = 8,
        keep_recent_messages: int = 4,
        policy_mode: PermissionMode = PermissionMode.NORMAL,
        router_top_k: int = 5,
        max_tool_retries: int = 2,
        max_critic_retries: int = 2,
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages
        self.router_top_k = router_top_k
        self.max_tool_retries = max_tool_retries
        self.max_critic_retries = max_critic_retries

        # 1. 安全策略引擎
        self.policy_engine = PolicyEngine(mode=policy_mode)
        # 2. 动态工具检索路由
        self.tool_retriever = ToolRetriever(TOOL_REGISTRY)
        # 3. 规划、自愈反思与输出质检三大引擎
        self.planner = TaskPlanner(model=model)
        self.reflector = ToolReflector(model=model)
        self.critic = PreOutputCritic(model=model)

        self.history: List[Any] = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def chat(self, user_input: str) -> str:
        """接收用户输入：上下文压缩 -> 规划 -> 自驱执行(含自愈) -> 输出前 Critic 质检"""
        self._maybe_compress_history()

        # 1. Plan-and-Solve 任务规划
        plan_steps = self.planner.generate_plan(user_input, self.history)

        # 追加原始用户输入到历史
        self.history.append({"role": "user", "content": user_input})

        # 如果生成了多步计划，把计划指引作为临时执行提示注入（或在执行期间附加）
        plan_hint_added = False
        if plan_steps:
            plan_text = "\n".join([f"{s.get('id')}. {s.get('task')}" for s in plan_steps])
            self.history.append({
                "role": "system",
                "content": f"【本轮任务执行计划参考（请逐项完成并汇总结果）】：\n{plan_text}",
            })
            plan_hint_added = True

        try:
            answer = self._run_agent_loop(user_input, plan_steps)
            return answer
        except Exception as e:
            # 异常发生时回滚本轮注入的临时计划提示与 user 消息
            if plan_hint_added and self.history and self._is_system_msg(self.history[-1]):
                self.history.pop()
            if (
                self.history
                and (
                    getattr(self.history[-1], "role", None) == "user"
                    or (isinstance(self.history[-1], dict) and self.history[-1].get("role") == "user")
                )
            ):
                self.history.pop()
            raise e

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

    def _execute_tool_with_self_healing(
        self,
        tool_def: ToolDefinition,
        initial_args: dict,
        user_query: str,
    ) -> dict:
        """
        带安全策略校验与失败自愈反思的工具执行器
        - 安全拒绝/人工拒绝立即终止，绝不通过重试绕过安全门禁
        - 工具返回 error 或抛出异常时，触发 Reflector 分析根因并自动修正参数重试
        """
        current_args = initial_args
        func_name = tool_def.name

        for attempt in range(self.max_tool_retries + 1):
            # 每次实际执行前均经过安全策略校验（包括修正后的新参数）
            decision = self.policy_engine.evaluate(func_name, current_args)
            if decision == PermissionLevel.DENY:
                print(f"🚫 [策略引擎阻断] 工具调用被策略拒绝: 【{func_name}】 参数: {current_args}")
                return {
                    "status": "denied",
                    "error": f"系统安全策略阻断：工具 '{func_name}' 存在安全风险或参数不合规，禁止执行。",
                }
            elif decision == PermissionLevel.CONFIRM:
                approved = self.policy_engine.request_approval(func_name, current_args)
                if not approved:
                    return {
                        "status": "rejected",
                        "error": "用户拒绝了本次操作审批，未执行写操作或扣款。",
                    }

            # 执行真实工具调用
            error_msg = None
            tool_result = None
            try:
                tool_result = tool_def.func(**current_args)
                if isinstance(tool_result, dict) and "error" in tool_result:
                    error_msg = tool_result["error"]
            except Exception as e:
                error_msg = str(e)

            # 执行成功，直接返回结果
            if error_msg is None:
                return tool_result

            # 如果还有重试额度，触发自我反思与参数自愈
            if attempt < self.max_tool_retries:
                print(
                    f"🔄 [失败自愈反思] 工具【{func_name}】执行出错: {error_msg} "
                    f"(第 {attempt + 1}/{self.max_tool_retries} 次反思尝试)..."
                )
                reflection = self.reflector.reflect(tool_def, current_args, error_msg, user_query)
                print(f"   💡 反思结论: {reflection.get('reason')}")

                fixed_args = reflection.get("fixed_args")
                if reflection.get("can_fix_args") and isinstance(fixed_args, dict) and fixed_args and fixed_args != current_args:
                    print(f"   🔧 自动修正参数并重试: {current_args} -> {fixed_args}")
                    current_args = fixed_args
                    continue
                else:
                    # Reflector 认为改参数救不了（比如需要先调用前置工具），将建议一并回传给主 Agent
                    return {
                        "error": error_msg,
                        "reflection_analysis": reflection.get("reason", ""),
                        "next_step_suggestion": reflection.get("suggestion", ""),
                    }
            else:
                return {
                    "error": f"经过 {self.max_tool_retries} 次反思重试后仍失败: {error_msg}",
                }

        return {"error": "工具执行未返回有效结果"}

    def _run_agent_loop(self, current_user_query: str, plan_steps: List[dict]) -> str:
        """
        核心 ReAct 循环（集成：动态工具路由 + 策略引擎 + 反思自愈 + 输出前 Critic 质检）
        """
        # 将用户问题与计划子任务融合，确保跨领域多步计划所需的所有工具都能被检索出来
        retrieval_query = current_user_query
        if plan_steps:
            plan_keywords = " ".join([s.get("task", "") for s in plan_steps])
            retrieval_query = f"{current_user_query} {plan_keywords}"

        active_tools = self.tool_retriever.retrieve(
            query=retrieval_query,
            top_k=self.router_top_k,
        )

        tool_execution_records: List[dict] = []
        critic_retries = 0

        for step in range(self.max_steps):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.history,
                    tools=active_tools if active_tools else None,
                )
            except Exception as e:
                return f"❌ 调用模型 API 失败: {str(e)}"

            message, err = safe_extract_message(response)
            if err:
                return err

            self.history.append(message)

            # 场景 A：模型准备给出最终文本回复 -> 进入 Critic 输出前质检门禁
            if not message.tool_calls:
                proposed_answer = message.content or ""

                # 只有在生成了计划或实际调用过工具（或者非纯空回复）时触发 Critic 严格核查
                if (plan_steps or tool_execution_records) and critic_retries < self.max_critic_retries:
                    print("\n🧐 [Critic 质检] 正在对拟输出答案进行完整性与真实性核查...")
                    critic_res = self.critic.evaluate(
                        user_query=current_user_query,
                        plan_steps=plan_steps,
                        tool_records=tool_execution_records,
                        proposed_answer=proposed_answer,
                    )
                    if critic_res.get("approved", True):
                        print(f"✅ [Critic 通过] {critic_res.get('reason', '校验通过，准予输出')}")
                        return proposed_answer
                    else:
                        critic_retries += 1
                        feedback = critic_res.get("feedback") or critic_res.get("reason")
                        print(f"❌ [Critic 驳回] 第 {critic_retries} 次质检未通过: {feedback}")
                        # 将质检反馈作为纠错指令推入上下文，强制 Agent 补齐漏项或纠正幻觉
                        self.history.append({
                            "role": "user",
                            "content": f"【系统质检 Critic 驳回，请修正或补充后再回答】：{feedback}",
                        })
                        continue

                return proposed_answer

            # 场景 B：模型发起了工具调用 -> 策略评估 + 自愈重试执行
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                tool_def = TOOL_REGISTRY.get(func_name)

                if not tool_def:
                    tool_result = {"error": f"工具 '{func_name}' 未在系统中注册"}
                else:
                    try:
                        args = json.loads(tool_call.function.arguments)
                        tool_result = self._execute_tool_with_self_healing(
                            tool_def=tool_def,
                            initial_args=args,
                            user_query=current_user_query,
                        )
                        tool_execution_records.append({
                            "tool": func_name,
                            "args": args,
                            "result": tool_result,
                        })
                    except Exception as e:
                        tool_result = {"error": f"参数 JSON 解析或调用异常: {str(e)}"}

                self.history.append(
                    {
                        "role": "tool",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                        "tool_call_id": tool_call.id,
                    }
                )

        return "已达到最大推理步数限制，未能完成全部任务。"

    @staticmethod
    def _is_system_msg(msg: Any) -> bool:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        return role == "system"

    def clear_history(self):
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
    print("🤖 Agent8 (Plan-and-Solve 规划 + 失败自愈反思 + Critic 质检) 已启动！")
    print(f"📦 当前全局注册工具总数: {len(TOOL_REGISTRY)} 个")
    print(f"   工具列表: {list(TOOL_REGISTRY.keys())}")
    print("指令说明:")
    print(" - 直接输入复杂需求测试规划、自愈与质检能力")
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
