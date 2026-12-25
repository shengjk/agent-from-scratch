# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/23/26
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

# agent_loop + 上下文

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


AVAILABLE_TOOLS = {
    "get_flight_number": get_flight_number,
    "get_ticket_price": get_ticket_price,
}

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


# ==================== 3. 具备多轮历史管理的 Agent ====================
class Agent:
    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 5,
    ):
        self.model = model
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        # 维护完整的对话历史
        self.history: List[Dict[str, Any]] = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})

    def chat(self, user_input: str) -> str:
        """
        处理单轮用户输入，并在历史消息基础上执行 agent_loop
        """
        # 1. 记录用户输入到历史记录中
        self.history.append({"role": "user", "content": user_input})

        # 2. 进入 agent_loop 驱动模型与工具交互
        try:
            answer = self._run_agent_loop()
            return answer
        except Exception as e:
            # 如果本轮请求彻底失败（如触发敏感词被拦截），回滚最后一条 user 消息，避免污染后续对话
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()
            raise e

    def _run_agent_loop(self) -> str:
        """
        自驱循环：在共享的历史上下文 (self.history) 上进行推理与工具调用
        """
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
            # 将模型的回复（包括可能包含的 tool_calls）存入历史
            self.history.append(message)

            # 场景 A: 模型无需调用工具，直接返回文本答案
            if not message.tool_calls:
                return message.content or ""

            # 场景 B: 模型发起了工具调用
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func = AVAILABLE_TOOLS.get(func_name)

                try:
                    args = json.loads(tool_call.function.arguments)
                    if func:
                        tool_result = func(**args)
                    else:
                        tool_result = {"error": f"工具 '{func_name}' 未定义或未注册"}
                except Exception as e:
                    tool_result = {"error": f"工具执行异常: {str(e)}"}

                # 将工具执行结果存入历史
                self.history.append(
                    {
                        "role": "tool",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                        "tool_call_id": tool_call.id,
                    }
                )
                print(f"history {step} {func_name}", self.history)

        return "已达到最大工具调用步数限制，未能完成全部任务。"

    def clear_history(self):
        """重置历史对话，保留 system prompt"""
        self.history = []
        if self.system_prompt:
            self.history.append({"role": "system", "content": self.system_prompt})


# ==================== 4. 交互式命令行运行 ====================
if __name__ == "__main__":
    agent = Agent()
    print("=" * 50)
    print("🤖 智能航班助手已启动！")
    print("支持多轮对话与工具调用。输入 'exit' 或 'quit' 退出，输入 'clear' 清空对话历史。")
    print("=" * 50)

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
                print("🧹 对话历史已清空！")
                continue

            print("Agent 思考中...")
            response = agent.chat(user_input)
            print(f"\nAgent > {response}")

        except KeyboardInterrupt:
            print("\n👋 检测到退出信号，再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生异常: {e}")

