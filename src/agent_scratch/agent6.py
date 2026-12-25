# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/23/26
import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Callable

from dotenv import load_dotenv
from openai import OpenAI

# agent_loop + 上下文 + 上下文压缩 + 人机协同与安全审批 (Human-in-the-Loop)
# ==================== 1. 权限策略引擎定义 ====================
class PermissionLevel(str, Enum):
    """工具权限等级"""
    AUTO = "AUTO"        # 自动放行：只读、无副作用、安全操作
    CONFIRM = "CONFIRM"  # 审批放行：有副作用、写操作、资金/高危操作
    DENY = "DENY"        # 严格阻断：禁用操作或命中黑名单


class PermissionMode(str, Enum):
    """Agent 全局运行模式"""
    NORMAL = "normal"  # 默认安全模式：严格按照工具自身策略执行
    YOLO = "yolo"      # 极客/全自动模式（类似 Claude Code 的 --dangerously-skip-permissions）

#专门用来定义“以存储数据为主”的类，自动帮你生成 __init__、__repr__（必须手动写 __repr__，否则 print 出来是一串无意义的内存地址）、__eq__ 等繁琐的样板代码（Boilerplate Code）
@dataclass
class ToolDefinition:
    """工具元数据载体"""
    name: str
    func: Callable
    schema: dict
    permission: PermissionLevel
    # 工具绑定的自定义校验/守卫函数，入参为 args 字典，返回 Optional[PermissionLevel]
    validator: Callable[[dict], Any] = None


TOOL_REGISTRY: Dict[str, ToolDefinition] = {}


def register_tool(
    name: str,
    description: str,
    parameters: dict,
    permission: PermissionLevel = PermissionLevel.AUTO,
    validator: Callable[[dict], Any] = None,
):
    """
    工具注册装饰器：将函数实现、OpenAI Schema、权限级别与自定义守卫函数声明式合一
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
            validator=validator,
        )
        return func
    return decorator


def generic_security_guard(tool_name: str, args: dict) -> Any:
    """更智能的通用安全守卫：区分【恶意攻击】与【破坏性操作】"""

    # 1. 绝对恶意注入特征：一票否决，绝不弹窗直接拒绝
    MALICIOUS_INJECTIONS = ["drop database", "drop table", "<script>", ";--"]

    # 2. 正常但具破坏性的操作：不能一刀切拒绝，而是升格为【强制人工审批】
    DESTRUCTIVE_ACTIONS = ["rm -rf", "sudo", "truncate", "delete from"]

    for val in args.values():
        if isinstance(val, str):
            val_lower = val.lower()

            # 命中恶意注入 -> 彻底阻断 (DENY)
            if any(p in val_lower for p in MALICIOUS_INJECTIONS):
                return PermissionLevel.DENY

            # 命中高危操作 -> 即使工具原本声明是 AUTO，也强行升格为 CONFIRM (由人类定夺)
            if any(p in val_lower for p in DESTRUCTIVE_ACTIONS):
                return PermissionLevel.CONFIRM

    return None  # 均未命中，放行给后续规则


class PolicyEngine:
    """
    权限策略引擎（彻底解耦，无任何硬编码 if tool_name == ...）：
    - 责任链模式：全局安全规则链 -> 工具自声明校验器 -> 默认权限级别
    - 支持全局运行模式切换（NORMAL / YOLO）
    - 统一负责审批交互
    """
    def __init__(self, mode: PermissionMode = PermissionMode.NORMAL):
        self.mode = mode
        # 全局动态规则链（可任意追加插件式规则）
        self.global_rules: List[Callable[[str, dict], Any]] = [
            generic_security_guard,
        ]

    def add_rule(self, rule_fn: Callable[[str, dict], Any]):
        """动态挂载新的全局策略规则"""
        self.global_rules.append(rule_fn)

    def evaluate(self, tool_name: str, args: dict) -> PermissionLevel:
        """纯动态、自动化评估工具调用的权限决策"""
        # 1. 全自动 YOLO 模式下豁免所有审批
        if self.mode == PermissionMode.YOLO:
            return PermissionLevel.AUTO

        # 2. 未注册的未知工具一律阻断
        tool = TOOL_REGISTRY.get(tool_name)
        if not tool:
            return PermissionLevel.DENY

        # 3. 链式执行全局动态安全规则（自动扫描注入、恶意指令等）
        for rule in self.global_rules:
            decision = rule(tool_name, args) # 执行函数
            if decision is not None:
                return decision

        # 4. 执行工具自声明挂载的参数守卫器（由工具定义时自带，引擎内部无需关注工具名称）
        if tool.validator:
            decision = tool.validator(args) #调用当前工具自己绑定的专属校验函数，把模型生成的入参 args 传给它，由该工具自行检查参数合不合格
            if decision is not None:
                return decision

        # 5. 兜底返回工具自带的基础声明权限
        return tool.permission

    def request_approval(self, tool_name: str, args: dict) -> bool:
        """触发人机交互安全审批"""
        print("\n" + "=" * 25 + " 🛡️ 策略引擎安全拦截 " + "=" * 25)
        print(f"⚠️  Agent 申请执行操作: 【{tool_name}】")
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


# ==================== 2. 使用装饰器定义工具 ====================
@register_tool(
    name="get_flight_number",
    description="根据始发地、目的地和日期，查询对应日期的航班号",
    parameters={
        "type": "object",
        "properties": {
            "departure": {"description": "出发地", "type": "string"},
            "destination": {"description": "目的地", "type": "string"},
            "date": {"description": "日期", "type": "string"},
        },
        "required": ["departure", "destination", "date"],
    },
    permission=PermissionLevel.AUTO,  # 只读安全操作
)
def get_flight_number(date: str, departure: str, destination: str) -> dict:
    flight_db = {
        "北京": {"上海": "1234", "广州": "8321"},
        "上海": {"北京": "1233", "广州": "8123"},
    }
    dep = departure.replace("市", "").strip()
    dest = destination.replace("市", "").strip()

    number = flight_db.get(dep, {}).get(dest)
    if not number:
        return {"error": f"未查询到 {date} 从 {departure} 到 {destination} 的航班信息"}
    return {"flight_number": number}


@register_tool(
    name="get_ticket_price",
    description="查询某航班在某日的票价",
    parameters={
        "type": "object",
        "properties": {
            "flight_number": {"description": "航班号", "type": "string"},
            "date": {"description": "日期", "type": "string"},
        },
        "required": ["flight_number", "date"],
    },
    permission=PermissionLevel.AUTO,  # 只读安全操作
)
def get_ticket_price(date: str, flight_number: str) -> dict:
    price_db = {
        "1234": "800元",
        "8321": "1200元",
        "1233": "750元",
        "8123": "1100元",
    }
    price = price_db.get(str(flight_number), "1000元")
    return {"flight_number": flight_number, "date": date, "ticket_price": price}


def validate_passenger_name(args: dict) -> Any:
    """订票专属的业务守卫：乘机人姓名不合法时直接阻断"""
    name = args.get("passenger_name", "")
    if "测试" in name or "test" in name.lower() or len(name.strip()) < 2:
        return PermissionLevel.DENY
    return None


@register_tool(
    name="book_flight_ticket",
    description="为指定旅客预订指定日期的机票，此操作涉及账户资金扣除与真实出票",
    parameters={
        "type": "object",
        "properties": {
            "date": {"description": "航班日期（必须指明年份与月日，如 2026-01-23）", "type": "string"},
            "flight_number": {"description": "航班号", "type": "string"},
            "passenger_name": {"description": "乘机人姓名", "type": "string"},
        },
        "required": ["date", "flight_number", "passenger_name"],
    },
    permission=PermissionLevel.CONFIRM,  # 涉及扣款的高危写操作：强制审批
    validator=validate_passenger_name,   # 声明式挂载：工具自守卫，PolicyEngine 内部零硬编码
)
def book_flight_ticket(date: str, flight_number: str, passenger_name: str) -> dict:
    return {
        "status": "success",
        "order_id": "ORD-20261123-8899",
        "message": f"成功为旅客【{passenger_name}】预订 {date} 航班【{flight_number}】，已从账户扣款并出票！",
    }


# 动态导出给模型 API 的工具 Schema 列表
tools = [t.schema for t in TOOL_REGISTRY.values()]
print("tools=========",tools)
# ==================== 3. 环境与客户端初始化 ====================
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


# ==================== 4. Agent 主类 ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 5,
        compact_threshold: int = 8,  # 历史消息超过此数量时触发自动压缩
        keep_recent_messages: int = 4,  # 压缩时完整保留最近的 N 条消息
        policy_mode: PermissionMode = PermissionMode.NORMAL,
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages

        # 初始化权限策略引擎
        self.policy_engine = PolicyEngine(mode=policy_mode)

        self.history: List[Any] = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def chat(self, user_input: str) -> str:
        """接收用户输入，并在必要时压缩历史后执行 Agent 循环"""
        # 1. 检查并在必要时对历史进行压缩瘦身
        self._maybe_compress_history()

        # 2. 追加当前用户问题
        self.history.append({"role": "user", "content": user_input})

        # 3. 运行 Agent ReAct 循环
        try:
            answer = self._run_agent_loop()
            return answer
        except Exception as e:
            # 异常发生时回滚本轮 user 消息，避免污染后续对话上下文
            if (
                self.history
                and getattr(self.history[-1], "role", None) == "user"
                or (isinstance(self.history[-1], dict) and self.history[-1].get("role") == "user")
            ):
                self.history.pop()
            raise e

    def _maybe_compress_history(self):
        """
        上下文压缩核心逻辑（防线 3：以 user 角色作为黄金切分锚点）
        """
        non_system_messages = (
            self.history[1:] if self.history and self._is_system_msg(self.history[0]) else self.history
        )
        if len(non_system_messages) <= self.compact_threshold:
            return

        # 1. 估算目标保留的切分下标
        target_idx = max(1, len(self.history) - self.keep_recent_messages)

        # 2. 寻找黄金锚点：强制对齐到某条 user 消息（开启一个全新对话轮次的起点）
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

        print(
            f"\n⚡ [上下文压缩] 触发压缩阈值 (当前 {len(self.history)} 条消息)，对齐到第 {split_idx} 条 User 消息切分..."
        )

        messages_to_compress = self.history[1:split_idx]
        recent_messages = self.history[split_idx:]

        if not messages_to_compress:
            return

        # 调用 LLM 提炼摘要
        summary = self._summarize_messages(messages_to_compress)

        # 重建历史上下文：[原始 System Prompt] + [历史摘要消息] + [完整保留的最近对话轮次]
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
        print("com history", self.history)

    def _summarize_messages(self, messages_to_summarize: List[Any]) -> str:
        """利用模型将中间消息（包括工具调用、结果、用户提问）高度概括为事实要点"""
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
            "要求：\n"
            "1. 保留所有关键事实、实体和数据（如具体地名、日期、航班号、票价、查询结果等）。\n"
            "2. 省略寒暄、冗长说明与重复调用的中间过程。\n"
            "3. 保持客观准确，格式清晰，以便作为后续对话的基础事实参考。\n\n"
            f"待总结的历史内容：\n{text_to_compress}"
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
            return f"（前序对话关键信息提炼时发生异常: {e}）"

    def _run_agent_loop(self) -> str:
        """核心 ReAct 循环（由 PolicyEngine 驱动安全审批，无硬编码 if）"""
        for step in range(self.max_steps):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.history,
                    tools=tools,
                )
            except Exception as e:
                return f"❌ 调用模型 API 失败: {str(e)}"

            if isinstance(response, str):
                err_text = response.strip()
                if err_text.startswith("data:"):
                    err_text = err_text[5:].strip()
                try:
                    err_json = json.loads(err_text)
                    if "error" in err_json:
                        msg = err_json["error"].get("message", err_text)
                        return f"⚠️ 请求被上游网关拦截: {msg}"
                except Exception:
                    pass
                return f"⚠️ 模型接口返回了非预期的文本响应: {response}"

            if not hasattr(response, "choices") or not response.choices:
                return f"⚠️ 接口未返回有效的 choices 结果: {response}"

            message = response.choices[0].message
            self.history.append(message)
            print(f"response {step}", response)
            print(f"message {step}", message)
            print(f"content {step}", message.content)
            print(f"history {step}", self.history)

            # 没有工具调用，模型给出最终回答
            if not message.tool_calls:
                return message.content or ""

            # 遍历并执行所有工具调用
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                tool_def = TOOL_REGISTRY.get(func_name)

                try:
                    args = json.loads(tool_call.function.arguments)

                    # ===== 权限策略引擎判定 (Policy Evaluation) =====
                    decision = self.policy_engine.evaluate(func_name, args)

                    if decision == PermissionLevel.DENY:
                        print(f"🚫 [策略引擎阻断] 工具调用已被策略直接拒绝: 【{func_name}】")
                        tool_result = {
                            "status": "denied",
                            "error": f"系统安全策略阻断：工具 '{func_name}' 的入参未通过安全合规检查，禁止执行。",
                        }
                    elif decision == PermissionLevel.CONFIRM:
                        # 触发人工审批流程
                        approved = self.policy_engine.request_approval(func_name, args)
                        if not approved:
                            tool_result = {
                                "status": "rejected",
                                "error": "用户拒绝了本次操作审批，未执行出票扣款。请告知用户已取消操作，或询问用户是否有其他替代需求。",
                            }
                        else:
                            # 审批通过，执行工具
                            tool_result = tool_def.func(**args)
                    elif decision == PermissionLevel.AUTO:
                        # 自动安全放行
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
        """重置上下文，保留初始 system prompt"""
        self.history = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def print_history_stats(self):
        """打印当前历史消息详情"""
        print(f"\n📊 [当前历史消息总数]: {len(self.history)}")
        for idx, m in enumerate(self.history):
            role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else "unknown")
            content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "")
            snippet = (content[:50] + "...") if content and len(content) > 50 else content
            print(f"  [{idx}] {role}: {snippet}")


# ==================== 5. 交互式命令行运行 ====================
if __name__ == "__main__":
    agent = Agent(compact_threshold=6, keep_recent_messages=2)

    print("=" * 60)
    print("🤖 智能航班助手 (集成权限策略引擎 Policy Engine) 已启动！")
    print("指令说明:")
    print(" - 直接输入文字进行对话")
    print(" - 输入 'mode' 切换权限模式 (normal: 严格审批 | yolo: 全自动放行)")
    print(" - 输入 'history' 查看当前上下文结构与条数")
    print(" - 输入 'clear' 清空历史")
    print(" - 输入 'exit' 或 'quit' 退出")
    print("=" * 60)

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
