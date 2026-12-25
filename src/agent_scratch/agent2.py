# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/23/26
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# 最基本的 agent_loop
# 1. 工具实现（增加容错与地名处理）
def get_flight_number(date: str, departure: str, destination: str):
    flight_db = {
        "北京": {
            "上海": "1234",
            "广州": "8321",
        },
        "上海": {
            "北京": "1233",
            "广州": "8123",
        },
    }
    # 去除常见的“市”字后缀以增强容错
    dep = departure.replace("市", "").strip()
    dest = destination.replace("市", "").strip()

    number = flight_db.get(dep, {}).get(dest)
    if not number:
        return {"error": f"未查询到 {date} 从 {departure} 到 {destination} 的航班信息"}
    return {"flight_number": number}


def get_ticket_price(date: str, flight_number: str):
    price_db = {
        "1234": "800元",
        "8321": "1200元",
        "1233": "750元",
        "8123": "1100元",
    }
    price = price_db.get(str(flight_number), "1000元")
    return {"flight_number": flight_number, "date": date, "ticket_price": price}


# 2. 工具分发映射表（解耦 if-else）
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
                    "departure": {
                        "description": "出发地",
                        "type": "string",
                    },
                    "destination": {
                        "description": "目的地",
                        "type": "string",
                    },
                    "date": {
                        "description": "日期",
                        "type": "string",
                    },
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
                    "flight_number": {
                        "description": "航班号",
                        "type": "string",
                    },
                    "date": {
                        "description": "日期",
                        "type": "string",
                    },
                },
                "required": ["flight_number", "date"],
            },
        },
    },
]

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# 本机配置了 SOCKS 系统代理，直连该端点即可，避免 httpx 走代理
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


def run_agent(messages: list, max_steps: int = 5) -> str:
    """
    完整的 Agent 循环执行器：
    - 支持直接回复（不调用工具时正常返回，不报 NoneType 错误）
    - 支持单轮并行工具调用（Parallel Tool Calls）
    - 支持多轮依赖型工具调用链（如：查航班号 -> 查票价 -> 输出结果）
    - 设置 max_steps 防止异常死循环
    """
    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools, # tools 作为上下文，供模型回答问题
        )
        message = response.choices[0].message
        messages.append(message)
        print(f"response {step}", response)
        print(f"message {step}", message)
        print(f"content {step}", message.content)

        # 1. 如果模型没有发起工具调用，说明已得到最终答案或向用户追问，直接结束并返回文本
        if not message.tool_calls:
            return message.content or ""

        # 2. 如果模型发起了工具调用，遍历执行每一个工具并追加 tool message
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

            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(tool_result, ensure_ascii=False),
                    "tool_call_id": tool_call.id,
                }
            )

    return "已达到最大工具调用步数限制，未能完成全部任务。"


if __name__ == "__main__":
    messages = [
        {
            "role": "system",
            "content": "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        },
        # {
        #     "role": "user",
        #     "content": "帮我查询1月23日北京到广州航班的票价，以及1月24号上海到北京的航班号",
        # },
        {
            "role": "user",
            "content": "你好，介绍一下你自己",
        },
        {
            "role": "user",
            "content": "你好，介绍一下你自己，并查询一下今天天气",
        },
    ]

    print("=== 开始运行 Agent ===")
    answer = run_agent(messages)
    print("\n=== Agent 最终回复 ===")
    print(answer)