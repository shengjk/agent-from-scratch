# -*- coding: utf-8 -*-
# Create by shengjk1 on 11/24/26
"""
【方案 2 样例】：前置路由智能体 (Router Agent / Dispatcher Pattern)

核心思想：
1. 工具按业务领域被组织为【工具包/工具组 (Toolsets)】。
2. 在主智能体介入之前，先由一个快速、轻量的小模型充当前置 Router Agent。
3. Router Agent 只需阅读各工具包的高层意图描述，快速输出本次任务应启用的工具包列表（如 ["flight", "hotel"]）。
4. 主智能体（Main Agent）根据路由决策，仅动态挂载对应工具包进行复杂的 ReAct 推理与执行。
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载环境变量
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

client = OpenAI(api_key=OPENAI_API_KEY, base_url=BASE_URL)


# ==================== 2. 按领域划分的工具包定义 ====================
TOOLSETS: Dict[str, Dict[str, Any]] = {
    "flight": {
        "description": "民航机票业务：查询航班号、查询机票价格、预订机票等出行服务",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_flight_number",
                    "description": "查询航班号",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "departure": {"type": "string"},
                            "destination": {"type": "string"},
                            "date": {"type": "string"},
                        },
                        "required": ["departure", "destination", "date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_ticket_price",
                    "description": "查询机票价格",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "flight_number": {"type": "string"},
                            "date": {"type": "string"},
                        },
                        "required": ["flight_number", "date"],
                    },
                },
            },
        ],
    },
    "hotel": {
        "description": "酒店与住宿业务：搜索酒店、查看房态房费、预订酒店客房",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_hotel",
                    "description": "搜索酒店列表",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "checkin_date": {"type": "string"},
                        },
                        "required": ["city", "checkin_date"],
                    },
                },
            }
        ],
    },
    "weather": {
        "description": "气象与生活指数：查询城市各日期的天气预报、温度与降雨情况",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询天气预报",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "date": {"type": "string"},
                        },
                        "required": ["city", "date"],
                    },
                },
            }
        ],
    },
    "finance": {
        "description": "金融与货币：查询法币汇率、外币兑换计算",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_currency_rate",
                    "description": "查询汇率",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "from_currency": {"type": "string"},
                            "to_currency": {"type": "string"},
                        },
                        "required": ["from_currency", "to_currency"],
                    },
                },
            }
        ],
    },
}


# ==================== 3. 方案 2 核心：前置路由智能体 (Router Agent) ====================
class RouterAgent:
    """
    专门负责前置意图分析与工具包分发的轻量级智能体
    """
    def __init__(self, model: str = MODEL):
        self.model = model

    def route(self, user_query: str) -> List[str]:
        """
        分析用户需求，返回需要激活的工具包 key 列表（例如 ['flight'] 或 ['flight', 'weather']）
        若仅为闲聊或通用问答，返回空列表 []
        """
        # 构建所有可选工具包的高层意图描述
        domains_desc = "\n".join(
            [f"- {domain}: {data['description']}" for domain, data in TOOLSETS.items()]
        )

        system_prompt = (
            "你是一个精准的任务路由器（Router Agent）。\n"
            "你的唯一职责是：根据用户的输入意图，从以下可选业务工具包中挑选出完成该任务所必需的工具包。\n"
            "【可选工具包】：\n"
            f"{domains_desc}\n\n"
            "【输出格式限制】：\n"
            "必须直接输出严格合法的 JSON 对象，格式如下：\n"
            "{\n"
            '  "domains": ["选中的domain名称1", "选中的domain名称2"],\n'
            '  "reason": "路由选择的简短原因"\n'
            "}\n"
            "如果用户的输入是日常闲聊、问候或不需要调用外部工具的常识问题，domains 返回空列表 []。\n"
            "禁止输出任何额外的 Markdown 解释或多余字符。"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query},
                ],
                temperature=0.0,
            )
            raw_text = response.choices[0].message.content.strip()

            # 清理可能的 markdown 标记
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]

            data = json.loads(raw_text.strip())
            selected_domains = [d for d in data.get("domains", []) if d in TOOLSETS]
            reason = data.get("reason", "")
            print(f"🚦 [Router Agent 决策]: 激活工具组 -> {selected_domains} (理由: {reason})")
            return selected_domains

        except Exception as e:
            print(f"⚠️ [Router Agent 路由异常，启用默认降级策略]: {e}")
            # 异常时可返回所有或核心工具包作为兜底
            return ["flight"]


# ==================== 4. 主执行 Agent 动态绑定示例 ====================
class MainAgent:
    def __init__(self, router: RouterAgent):
        self.router = router
        self.model = MODEL

    def run(self, user_query: str):
        print(f"\n{'=' * 20} 新会话 {'=' * 20}")
        print(f"👤 用户诉求: {user_query}")

        # 1. 由 Router Agent 前置做出工具包分流决策
        active_domains = self.router.route(user_query)

        # 2. 动态拼装挂载的工具 Schema
        active_tools = []
        for domain in active_domains:
            active_tools.extend(TOOLSETS[domain]["tools"])

        tool_names = [t["function"]["name"] for t in active_tools]
        print(f"🔧 [Main Agent] 最终动态挂载的工具列表: {tool_names} (共 {len(active_tools)} 个)")

        # 3. 此时再把 active_tools 传给实际的 ReAct Loop 执行...
        # response = client.chat.completions.create(..., tools=active_tools if active_tools else None)
        print("🤖 [Main Agent] 正在基于精准工具包执行任务推理...")


# ==================== 5. 演示测试 ====================
if __name__ == "__main__":
    router = RouterAgent()
    agent = MainAgent(router)

    test_queries = [
        "你好，请问你是谁？",
        "帮我查一下明天北京飞往广州的航班号是多少？",
        "我想去上海出差，帮我查一下明天上海的天气以及虹桥附近的酒店",
        "现在 100 美元能兑换多少人民币？",
    ]

    for q in test_queries:
        agent.run(q)
