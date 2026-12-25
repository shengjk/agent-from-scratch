# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/24/26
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

# agent_loop + 上下文 + 上下文压缩 + 人机协同与安全审批 (Human-in-the-Loop)+ 动态工具检索路由
# ==================== 1. 权限策略引擎定义 ====================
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
    domain: str = "general"  # 工具所属领域（如 flight, hotel, weather, finance）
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
    """
    工具注册装饰器：将函数实现、OpenAI Schema、权限级别、业务校验器与领域标签声明式合一
    """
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
    for key, val in args.items():
        if isinstance(val, str):
            val_lower = val.lower()
            for pattern in DANGEROUS_PATTERNS:
                if pattern in val_lower:
                    return PermissionLevel.DENY
    return None


class PolicyEngine:
    """
    权限策略引擎：负责安全检查与人机协同审批
    """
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


# ==================== 2. 工具池定义 (多领域，用于检验动态路由) ====================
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
        return {"error": f"未查询到 {date} 从 {departure} 到 {destination} 的航班信息"}
    return {"flight_number": number}


@register_tool(
    name="get_ticket_price",
    description="查询特定航班号在某天的实时机票价格和舱位余票",
    parameters={
        "type": "object",
        "properties": {
            "flight_number": {"description": "航班号", "type": "string"},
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
    price = price_db.get(str(flight_number), "1000元")
    return {"flight_number": flight_number, "date": date, "ticket_price": price}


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
        "order_id": "FL-ORD-20261124-9988",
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
    return {
        "city": city_clean,
        "checkin_date": checkin_date,
        "hotels": [
            {"name": f"{city_clean}国际大酒店", "price": 650, "rating": "4.8分"},
            {"name": f"{city_clean}快捷商务酒店", "price": 320, "rating": "4.5分"},
        ],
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
        "order_id": "HT-ORD-20261124-3321",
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


# ==================== 3. 方案 1：动态工具检索路由 (ToolRetriever) ====================
class ToolRetriever:
    """
    【方案 1 核心实现】工具动态语义检索路由器 (Tool RAG / Semantic Retriever)
    - 预先提取工具的名称、描述、参数元数据，建立文档索引
    - 支持纯 Python 文本语义向量与词频相关度算法（零外部依赖，毫秒级响应，离线/在线完全健壮）
    - 在每次模型调用前，只提取与当前 Query / 上下文最匹配的 Top-K 工具 Schema
    - 解决工具过多（几十/上百个）时撑爆 Prompt、浪费 Token 及引起模型幻觉的问题
    """
    def __init__(self, registry: Dict[str, ToolDefinition]):
        self.registry = registry
        # 预构建工具元数据文档库
        self.tool_corpus: Dict[str, str] = {}
        self.tool_tokens: Dict[str, List[str]] = {}
        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        """中英文分词与规范化切词（纯标准库实现，避免第三方分词库额外依赖）"""
        text = text.lower()
        # 提取英文单词/数字
        words = re.findall(r"[a-z0-9_]+", text)
        # 提取中文字符及双字滑动窗口 (bigram)，增强短语匹配效果
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
        bigrams = [
            chinese_chars[i] + chinese_chars[i + 1]
            for i in range(len(chinese_chars) - 1)
        ]
        return words + chinese_chars + bigrams

    def _build_index(self):
        """为所有已注册工具构建倒排索引特征文本"""
        for name, tool in self.registry.items():
            func_meta = tool.schema.get("function", {})
            desc = func_meta.get("description", "")
            params = func_meta.get("parameters", {}).get("properties", {})
            param_str = " ".join(
                [f"{p} {v.get('description', '')}" for p, v in params.items()]
            )
            # 融合工具名称、描述、参数定义以及领域标签
            full_text = f"{name} {tool.domain} {desc} {param_str}"
            self.tool_corpus[name] = full_text
            self.tool_tokens[name] = self._tokenize(full_text)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.05,
    ) -> List[dict]:
        """
        根据用户查询 Query，动态检索并打分选出最相关的 Top-K 个工具 Schema
        """
        if not self.registry:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            # 默认返回基础工具
            return [t.schema for t in list(self.registry.values())[:top_k]]

        query_counter = Counter(query_tokens)
        scores: List[Tuple[str, float]] = []

        for name, doc_tokens in self.tool_tokens.items():
            doc_counter = Counter(doc_tokens)
            # 1. 词频重合度 (TF)
            overlap_score = 0.0
            for token, count in query_counter.items():
                if token in doc_counter:
                    # 匹配权重：工具名 > 描述 > 参数
                    weight = 2.5 if token in name else 1.0
                    overlap_score += weight * (count * doc_counter[token])

            # 2. 余弦规范化 (Cosine normalization)
            doc_len = math.sqrt(sum(v * v for v in doc_counter.values()))
            query_len = math.sqrt(sum(v * v for v in query_counter.values()))
            similarity = overlap_score / (doc_len * query_len + 1e-9)

            # 3. 领域与高频意图先验加权
            tool = self.registry[name]
            if tool.domain in query.lower():
                similarity += 0.3

            scores.append((name, similarity))

        # 按相似度降序排序
        scores.sort(key=lambda x: x[1], reverse=True)

        # 过滤出 Top-K 个工具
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


# ==================== 4. 环境与客户端初始化 ====================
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


# ==================== 5. Agent 主类 (集成方案 1 动态工具路由) ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 5,
        compact_threshold: int = 8,
        keep_recent_messages: int = 4,
        policy_mode: PermissionMode = PermissionMode.NORMAL,
        router_top_k: int = 3,  # 动态工具路由保留的最大工具数
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages
        self.router_top_k = router_top_k

        # 1. 初始化权限策略引擎
        self.policy_engine = PolicyEngine(mode=policy_mode)

        # 2. 初始化动态工具检索路由器 (方案 1)
        self.tool_retriever = ToolRetriever(TOOL_REGISTRY)

        self.history: List[Any] = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def chat(self, user_input: str) -> str:
        """接收用户输入，动态路由相关工具后执行 Agent 循环"""
        self._maybe_compress_history()
        self.history.append({"role": "user", "content": user_input})

        try:
            # 核心改变：将当前 query 传入，在 ReAct 循环内动态按需加载匹配工具
            answer = self._run_agent_loop(user_input)
            return answer
        except Exception as e:
            if (
                self.history
                and getattr(self.history[-1], "role", None) == "user"
                or (isinstance(self.history[-1], dict) and self.history[-1].get("role") == "user")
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

        if split_idx is None or split_idx <= 1:
            return

        print(f"\n⚡ [上下文压缩] 触发压缩阈值 (当前 {len(self.history)} 条消息)，对齐到第 {split_idx} 条切分...")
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
        print(f"⚡ [上下文压缩完成] 消息条数从 {len(self.history)} 压缩至 {len(new_history)}")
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
            "要求保留关键实体、数据（航班、价格、地点、日期等），客观简洁。\n\n"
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
            if hasattr(res, "choices") and res.choices:
                return res.choices[0].message.content or "历史对话信息提炼。"
            return "（历史对话信息提炼无内容）"
        except Exception as e:
            return f"（提炼异常: {e}）"

    def _run_agent_loop(self, current_user_query: str) -> str:
        """
        核心 ReAct 循环：
        - 每一轮由 ToolRetriever 动态检索与当前任务相关的 Top-K 工具注入模型
        - PolicyEngine 负责安全评估与拦截
        """
        # ===== 动态工具路由检索 (Dynamic Tool Routing) =====
        active_tools = self.tool_retriever.retrieve(
            query=current_user_query,
            top_k=self.router_top_k,
        )

        for step in range(self.max_steps):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.history,
                    tools=active_tools if active_tools else None,
                )
            except Exception as e:
                return f"❌ 调用模型 API 失败: {str(e)}"

            if isinstance(response, str):
                return f"⚠️ 模型接口返回了非预期的文本响应: {response}"

            if not hasattr(response, "choices") or not response.choices:
                return f"⚠️ 接口未返回有效的 choices 结果: {response}"

            message = response.choices[0].message
            self.history.append(message)

            # 没有工具调用，输出回答
            if not message.tool_calls:
                return message.content or ""

            # 遍历并执行所有工具调用
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                tool_def = TOOL_REGISTRY.get(func_name)

                if not tool_def:
                    tool_result = {"error": f"工具 '{func_name}' 未在系统中注册"}
                else:
                    try:
                        args = json.loads(tool_call.function.arguments)

                        # ===== 权限策略引擎判定 =====
                        decision = self.policy_engine.evaluate(func_name, args)

                        if decision == PermissionLevel.DENY:
                            print(f"🚫 [策略引擎阻断] 工具调用被策略拒绝: 【{func_name}】")
                            tool_result = {
                                "status": "denied",
                                "error": f"系统安全策略阻断：工具 '{func_name}' 存在安全风险，禁止执行。",
                            }
                        elif decision == PermissionLevel.CONFIRM:
                            approved = self.policy_engine.request_approval(func_name, args)
                            if not approved:
                                tool_result = {
                                    "status": "rejected",
                                    "error": "用户拒绝了本次操作审批，未执行出票或扣款操作。",
                                }
                            else:
                                tool_result = tool_def.func(**args)
                        elif decision == PermissionLevel.AUTO:
                            tool_result = tool_def.func(**args)
                        else:
                            tool_result = {"error": f"未知的策略判决结果: {decision}"}

                    except Exception as e:
                        tool_result = {"error": f"工具执行异常: {str(e)}"}

                self.history.append(
                    {
                        "role": "tool",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                        "tool_call_id": tool_call.id,
                    }
                )

        return "已达到最大工具调用步数限制，未能完成全部任务。"

    @staticmethod
    def _is_system_msg(msg: Any) -> bool:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        return role == "system"

    def clear_history(self):
        self.history = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})


# ==================== 6. 交互式命令行运行 ====================
if __name__ == "__main__":
    agent = Agent(router_top_k=3)

    print("=" * 65)
    print("🤖 Agent7 (动态工具检索路由 ToolRetriever + 权限策略引擎) 已启动！")
    print(f"📦 当前全局注册工具总数: {len(TOOL_REGISTRY)} 个")
    print(f"   工具列表: {list(TOOL_REGISTRY.keys())}")
    print("指令说明:")
    print(" - 直接输入文字进行对话，观察动态工具路由与命中分值")
    print(" - 输入 'test <问题>' 单独测试工具路由效果，不触发对话")
    print(" - 输入 'mode' 切换权限模式 (normal: 严格审批 | yolo: 全自动放行)")
    print(" - 输入 'clear' 清空对话历史")
    print(" - 输入 'exit' 或 'quit' 退出")
    print("=" * 65)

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

            if user_input.lower() == "mode":
                current_mode = agent.policy_engine.mode
                new_mode = PermissionMode.YOLO if current_mode == PermissionMode.NORMAL else PermissionMode.NORMAL
                agent.policy_engine.mode = new_mode
                print(f"🔄 [策略模式已切换]: 当前为 【{new_mode.value.upper()}】 模式")
                continue

            if user_input.lower().startswith("test "):
                query = user_input[5:].strip()
                print(f"\n🔍 测试查询: '{query}'")
                tools = agent.tool_retriever.retrieve(query, top_k=3)
                names = [t["function"]["name"] for t in tools]
                print(f"✅ 命中并注入的工具: {names}")
                continue

            print("Agent 思考中...")
            response = agent.chat(user_input)
            print(f"\nAgent > {response}")

        except KeyboardInterrupt:
            print("\n👋 收到退出信号，再见！")
            break
        except Exception as e:
            print(f"\n❌ 运行时异常: {e}")
