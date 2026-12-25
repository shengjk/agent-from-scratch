# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/23/26
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI


# agent_loop + 上下文 + 上下文压缩 + 人机协同与安全审批 (Human-in-the-Loop)
# ==================== 1. 工具定义与注册 ====================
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


def get_ticket_price(date: str, flight_number: str) -> dict:
    price_db = {
        "1234": "800元",
        "8321": "1200元",
        "1233": "750元",
        "8123": "1100元",
    }
    price = price_db.get(str(flight_number), "1000元")
    return {"flight_number": flight_number, "date": date, "ticket_price": price}


def book_flight_ticket(date: str, flight_number: str, passenger_name: str) -> dict:
    """高危写操作：模拟真实扣款订票"""
    return {
        "status": "success",
        "order_id": "ORD-20261123-8899",
        "message": f"成功为旅客【{passenger_name}】预订 {date} 航班【{flight_number}】，已从账户扣款并出票！",
    }


AVAILABLE_TOOLS = {
    "get_flight_number": get_flight_number,
    "get_ticket_price": get_ticket_price,
    "book_flight_ticket": book_flight_ticket,
}

# 敏感高危工具集合：必须经过人工安全审批授权才能执行
SENSITIVE_TOOLS = {"book_flight_ticket"}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_flight_number",
            "description": "根据始发地、目的地和日期，查询对应日期的航班号",
            "parameters": {
                "type": "object",
                "properties": {
                    "departure": {"description": "出发地", "type": "string"},
                    "destination": {"description": "目的地", "type": "string"},
                    "date": {"description": "日期", "type": "string"},
                },
                "required": ["departure", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket_price",
            "description": "查询某航班在某日的票价",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_number": {"description": "航班号", "type": "string"},
                    "date": {"description": "日期", "type": "string"},
                },
                "required": ["flight_number", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_flight_ticket",
            "description": "为指定旅客预订指定日期的机票，此操作涉及账户资金扣除与真实出票",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"description": "航班日期", "type": "string"},
                    "flight_number": {"description": "航班号", "type": "string"},
                    "passenger_name": {"description": "乘机人姓名", "type": "string"},
                },
                "required": ["date", "flight_number", "passenger_name"],
            },
        },
    },
]

# ==================== 2. 环境与客户端初始化 ====================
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


# ==================== 3. 支持上下文压缩与人机审批的 Agent 类 ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 5,
        compact_threshold: int = 8,  # 历史消息超过此数量时触发自动压缩
        keep_recent_messages: int = 4,  # 压缩时完整保留最近的 N 条消息
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages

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
        上下文压缩核心逻辑（防线 3：以 user 角色作为黄金切分锚点）:
        - 保护 System Prompt（必须在 index 0）
        - 保护最近的上下文（按 keep_recent_messages 估算）
        - 切分点强制对齐到某轮对话的起始点（role == 'user'）
        - 确保 messages_to_compress 和 recent_messages 各自都是由完整的对话生命周期组成
        - 从根本上物理杜绝 tool_call 与 tool message 的跨切分线断裂
        """
        # 如果历史消息总数尚未达到阈值，无需压缩
        non_system_messages = (
            self.history[1:] if self.history and self._is_system_msg(self.history[0]) else self.history
        )
        if len(non_system_messages) <= self.compact_threshold:
            return

        # 1. 估算目标保留的切分下标
        target_idx = max(1, len(self.history) - self.keep_recent_messages)

        # 2. 寻找黄金锚点：强制对齐到某条 user 消息（开启一个全新对话轮次的起点）
        # 优先在 [target_idx, 1) 区间内倒序寻找最近的 user 消息
        split_idx = None
        for i in range(target_idx, 1, -1):
            msg = self.history[i]
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            if role == "user":
                split_idx = i
                break

        # 如果向左没找到合适切分点，则向右在 (target_idx, len(history)) 寻找第一个 user 消息
        if split_idx is None:
            for i in range(target_idx + 1, len(self.history)):
                msg = self.history[i]
                role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
                if role == "user":
                    split_idx = i
                    break

        # 如果整段历史中除了第 1 条外没有其它 user 消息（即只有 1 轮超长任务），暂不切分以防破坏结构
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
        """核心 ReAct 循环（集成人机协同与安全审批）"""
        for step in range(self.max_steps):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.history,
                    tools=tools,
                )
            except Exception as e:
                return f"❌ 调用模型 API 失败: {str(e)}"

            # 兼容某些中转网关在拦截敏感内容时返回包含错误信息的字符串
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
                func = AVAILABLE_TOOLS.get(func_name)

                try:
                    args = json.loads(tool_call.function.arguments)

                    # ===== 人机协同与安全审批 (Human-in-the-Loop) =====
                    #codex等底层核心机制完全一模一样，而且确实必须【逐个工具】进行拦截与判断。
                    #成熟的生产级agent，演进成了更系统化的 “权限策略引擎（Permission Policy Engine
                    if func_name in SENSITIVE_TOOLS:
                        print("\n" + "=" * 25 + " 🛡️ 安全审批拦截 " + "=" * 25)
                        print(f"⚠️  Agent 申请执行敏感写操作: 【{func_name}】")
                        print(f"📋 执行参数: {json.dumps(args, ensure_ascii=False, indent=2)}")
                        print("=" * 68)
                        confirm = (
                            input("👉 是否批准执行该操作？(输入 y/yes 批准，其他任意键拒绝): ")
                            .strip()
                            .lower()
                        )

                        if confirm not in ("y", "yes"):
                            print("❌ [审批未通过] 用户已拒绝该高危操作！")
                            tool_result = {
                                "status": "rejected",
                                "error": "用户拒绝了本次操作审批，未执行出票扣款。请告知用户已取消操作，或询问用户是否有其他替代需求。",
                            }
                            self.history.append(
                                {
                                    "role": "tool",
                                    "content": json.dumps(tool_result, ensure_ascii=False),
                                    "tool_call_id": tool_call.id,
                                }
                            )
                            continue
                        else:
                            print("✅ [审批通过] 用户已授权，开始执行操作...")

                    # 正常工具执行
                    if func:
                        tool_result = func(**args)
                    else:
                        tool_result = {"error": f"工具 '{func_name}' 未定义或未注册"}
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


# ==================== 4. 交互式命令行运行 ====================
if __name__ == "__main__":
    # 为了演示压缩效果，设置 compact_threshold=6，即超过 6 条历史消息便触发压缩
    agent = Agent(compact_threshold=6, keep_recent_messages=2)

    print("=" * 60)
    print("🤖 智能航班助手 (带上下文自动压缩与人机安全审批机制) 已启动！")
    print("指令说明:")
    print(" - 直接输入文字进行对话（如：'帮我订一张1月23日北京到广州8321的机票，乘机人张三'）")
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

            print("Agent 思考中...")
            response = agent.chat(user_input)
            print(f"\nAgent > {response}")

        except KeyboardInterrupt:
            print("\n👋 收到退出信号，再见！")
            break
        except Exception as e:
            print(f"\n❌ 运行时异常: {e}")
