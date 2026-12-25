# -*- coding: utf-8 -*-
"""认知闭环组件：Plan-and-Solve 规划器、工具自愈反思、输出前 Critic 质检"""
import json
from typing import List

from .config import MODEL, client
from .models import ToolDefinition
from .tools.registry import TOOL_REGISTRY
from .utils import extract_json_from_text, safe_extract_message


class TaskPlanner:
    PLANNER_PROMPT = """你是一个高级任务规划专家。判断任务是否需要拆解为多个执行步骤。
如果只是普通闲聊、简单问候或单一简单问答，不需要拆解（needs_plan 为 false）。
严格返回纯 JSON：
{"needs_plan": true/false, "steps": [{"id": 1, "task": "步骤描述", "status": "todo"}]}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def generate_plan(self, user_query: str, recent_context: List[dict]) -> List[dict]:
        ctx_lines = [
            f"{m.get('role')}: {m.get('content', '')[:200]}"
            for m in recent_context[-4:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        available_summary = [
            f"- {t.name} ({t.domain}): {t.schema['function']['description']}"
            for t in TOOL_REGISTRY.values()
        ]
        user_msg = (
            "当前可用工具：\n" + "\n".join(available_summary) + "\n\n"
            + ("近期上下文：\n" + "\n".join(ctx_lines) + "\n\n" if ctx_lines else "")
            + f"用户最新提问：{user_query}"
        )
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.PLANNER_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                parsed = extract_json_from_text(msg.content)
                if parsed and parsed.get("needs_plan") and isinstance(parsed.get("steps"), list):
                    return parsed["steps"]
        except Exception:
            pass
        return []


class ToolReflector:
    REFLECT_PROMPT = """你是工具调用自愈专家。分析工具失败根因并判断是否可通过修改参数修复。
严格返回纯 JSON：
{"can_fix_args": true/false, "reason": "根因", "fixed_args": {}, "suggestion": "备选建议"}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def reflect(self, tool_def: ToolDefinition, failed_args: dict, error_msg: str, user_query: str) -> dict:
        prompt = (
            f"用户需求：{user_query}\n失败工具：{tool_def.name}\n"
            f"Schema：{json.dumps(tool_def.schema['function'], ensure_ascii=False)}\n"
            f"失败入参：{json.dumps(failed_args, ensure_ascii=False)}\n错误信息：{error_msg}"
        )
        try:
            res = await client.chat.completions.create(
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
        except Exception:
            pass
        return {"can_fix_args": False, "reason": error_msg, "fixed_args": {}, "suggestion": "请向用户如实说明情况。"}


class PreOutputCritic:
    CRITIC_PROMPT = """你是严格的质量审查员（Critic）。对比【用户提问】【规划清单】【工具真实记录】【拟输出回复】，检查完整性、真实性（禁止编造未查到的数据）和合规性。
严格返回纯 JSON：
{"approved": true/false, "reason": "结论", "feedback": "若不通过给出具体修改指令"}"""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def evaluate(
        self,
        user_query: str,
        plan_steps: List[dict],
        tool_records: List[dict],
        proposed_answer: str,
    ) -> dict:
        critic_input = (
            f"【用户提问】：{user_query}\n"
            f"【规划清单】：{json.dumps(plan_steps, ensure_ascii=False) if plan_steps else '无'}\n"
            f"【工具记录】：{json.dumps(tool_records, ensure_ascii=False) if tool_records else '无'}\n"
            f"【拟输出回复】：\n{proposed_answer}"
        )
        try:
            res = await client.chat.completions.create(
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
        except Exception:
            pass
        return {"approved": True, "reason": "质检默认放行", "feedback": ""}
