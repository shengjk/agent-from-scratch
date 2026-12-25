# -*- coding: utf-8 -*-
# Create by shengjk1 on  11/20/26
import os
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv
from pydantic import tools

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

tools = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get current temperature for a given location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City and country e.g. Bogotá, Colombia",
                }
            },
            "required": ["location"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# response=client.responses.create(
#     model=MODEL,
#     # instructions="You are a personal math tutor. When asked a math question, write and run code to answer the question.",
#     # tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
#     # input="I need to solve the equation 3x + 11 = 14. Can you help me?",
#     # input=[
#     #     {"role": "user", "content": "What is the weather like in Paris today?"},
#     # ],
#     input='What is the weather like in Paris today?',
#     tools=tools,
#     # stream=True,
#
#     # tools=[
#     #     {
#     #         "type": "mcp",
#     #         "server_label": "openai_docs",
#     #         "server_description": "Search and read the public OpenAI documentation.",
#     #         "server_url": "https://developers.openai.com/mcp",
#     #         "require_approval": "never",
#     #     },
#     # ],
#     # input="Search the OpenAI docs for Responses API streaming and return the relevant links.",
# )
#
# print(response)
# print("###########")
# print(response.output_text)
# print("###########")
# print(response.output[0].to_json())
# print("###########")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Determine weather in my location",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
            "additionalProperties": False,
        },
    },
}]

completion=client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "What is the weather like in Paris today?"}],
    tools=tools,
)
print(completion)
print("###########")
print(completion.choices[0].message)
print("###########")
print(completion.choices)



# response = client.chat.completions.create(
#     model=MODEL,
#     messages=[{"role": "user", "content": "你好，请介绍一下自己。"}],
# )

#
# print(response.choices[0].message.content)
#
# print("=== 流式输出 ===")
# stream = client.chat.completions.create(
#     model=MODEL,
#     messages=[{"role": "user", "content": "你好"}],
#     stream=True,
# )
#
# for chunk in stream:
#     if chunk.choices and chunk.choices[0].delta.content:
#         print(chunk.choices[0].delta.content, end="", flush=True)