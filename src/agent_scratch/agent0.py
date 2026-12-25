# -*- coding: utf-8 -*-
# Create by shengjk1 on  11/23/26
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def get_flight_number(date:str , departure:str , destination:str):
    flight_number = {
        "北京":{
            "上海" : "1234",
            "广州" : "8321",
        },
        "上海":{
            "北京" : "1233",
            "广州" : "8123",
        }
    }
    return { "flight_number":flight_number[departure][destination] }
def get_ticket_price(date:str , flight_number:str):
    return {"ticket_price": "1000"}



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
                        "type": "string"
                    },
                    "destination": {
                        "description": "目的地",
                        "type": "string"
                    },
                    "date": {
                        "description": "日期",
                        "type": "string",
                    }
                },
                "required": [ "departure", "destination", "date" ]
            },
        }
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
                        "type": "string"
                    },
                    "date": {
                        "description": "日期",
                        "type": "string",
                    }
                },
                "required": [ "flight_number", "date"]
            },
        }
    },
]

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
#
# 本机配置了 SOCKS 系统代理，直连该端点即可，避免 httpx 走代理
for _key in ("http_proxy", "https_proxy", "all_proxy",
             "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_key, None)

BASE_URL = os.getenv("BASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# MODEL = os.getenv("MODEL_NAME", "glm-5.3")
# MODEL = os.getenv("MODEL_NAME", "Agents-A1")
MODEL = os.getenv("MODEL_NAME", "Atria-Dawn")

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=BASE_URL,
)



def parse_function_call(model_response,messages):
    # 处理函数调用结果，根据模型返回参数，调用对应的函数。
    # 调用函数返回结果后构造tool message，再次调用模型，将函数结果输入模型
    # 模型会将函数调用结果以自然语言格式返回给用户。

    if model_response.choices[0].message.tool_calls:
        tool_call= model_response.choices[0].message.tool_calls[0]
        args = tool_call.function.arguments
        function_result = {}
        if tool_call.function.name == "get_flight_number":
            function_result = get_flight_number(**json.loads(args))
        if tool_call.function.name == "get_ticket_price":
            function_result = get_ticket_price(**json.loads(args))
        messages.append({
            "role": "tool",
            "content": f"{json.dumps(function_result)}",
            "tool_call_id":tool_call.id
        })

        response = client.chat.completions.create(
            model="Atria-Dawn",  # 填写需要调用的模型名称
            messages=messages,
            tools=tools,
        )
        print("message1",response.choices[0].message)
        print("content1",response.choices[0].message.content)
        print("model_dump1",response.choices[0].message.model_dump())
        messages.append(response.choices[0].message.model_dump())

# 清空对话
messages = []

messages.append({"role": "system", "content": "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息"})
messages.append({"role": "user", "content": "帮我查询1月23日，北京到广州的航班，和1月24号上海到北京的航班"})

response = client.chat.completions.create(
    model="Atria-Dawn",  # 填写需要调用的模型名称
    messages=messages,
    tools=tools,
)
print("message",response.choices[0].message)
print("content",response.choices[0].message.content)
print("model_dump",response.choices[0].message.model_dump())
messages.append(response.choices[0].message.model_dump())

parse_function_call(response,messages)

# print(messages)