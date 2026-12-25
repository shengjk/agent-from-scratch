# -*- coding: utf-8 -*-
"""Agent11 核心运行时引擎（Async 流式事件总线 + 并发工具调度 + 熔断护栏 + Pause/Resume）"""
import asyncio
import inspect
import json
import time
import uuid
from dataclasses import asdict
from typing import Any, AsyncIterator, Dict, List, Optional

from .checkpoint import BaseCheckpointStore, SQLiteCheckpointStore
from .cognition import PreOutputCritic, TaskPlanner, ToolReflector
from .config import MODEL, client
from .memory import MemoryExtractor, VectorMemoryStore
from .models import (
    AgentEvent,
    AgentState,
    PermissionLevel,
    PermissionMode,
    ToolDefinition,
    TraceRecord,
)
from .policy import PolicyEngine
from .tools import TOOL_REGISTRY, ToolRetriever
from .utils import estimate_tokens, safe_extract_message


class AgentHarness:
    """模块化生产级 Agent Runtime Harness"""

    def __init__(
        self,
        system_prompt: str = "不要假设或猜测传入函数的参数值。如果用户的描述不明确，请要求用户提供必要信息。",
        model: str = MODEL,
        max_steps: int = 20,
        token_budget: int = 30000,
        turn_timeout_seconds: float = 120.0,
        tool_timeout_seconds: float = 15.0,
        loop_detection_threshold: int = 3,
        compact_threshold: int = 10,
        keep_recent_messages: int = 4,
        policy_mode: PermissionMode = PermissionMode.NORMAL,
        router_top_k: int = 5,
        max_tool_retries: int = 2,
        max_critic_retries: int = 2,
        checkpoint_store: Optional[BaseCheckpointStore] = None,
        memory_store: Optional[VectorMemoryStore] = None,
    ):
        self.model = model
        self.max_steps = max_steps
        self.token_budget = token_budget
        self.turn_timeout_seconds = turn_timeout_seconds
        self.tool_timeout_seconds = tool_timeout_seconds
        self.loop_detection_threshold = loop_detection_threshold
        self.system_prompt = system_prompt
        self.compact_threshold = compact_threshold
        self.keep_recent_messages = keep_recent_messages
        self.router_top_k = router_top_k
        self.max_tool_retries = max_tool_retries
        self.max_critic_retries = max_critic_retries

        self.policy_engine = PolicyEngine(mode=policy_mode)
        self.tool_retriever = ToolRetriever(TOOL_REGISTRY)
        self.planner = TaskPlanner(model=model)
        self.reflector = ToolReflector(model=model)
        self.critic = PreOutputCritic(model=model)

        self.checkpoint_store = checkpoint_store or SQLiteCheckpointStore()
        self.memory_store = memory_store or VectorMemoryStore(model=model)
        self.memory_extractor = MemoryExtractor(model=model)

    def _get_or_init_state(self, thread_id: str, user_id: str) -> AgentState:
        state = self.checkpoint_store.load_latest(thread_id)
        if state is None:
            history = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
            state = AgentState(thread_id=thread_id, user_id=user_id, history=history)
        return state

    async def chat(self, user_input: str, thread_id: str = "default", user_id: str = "default_user") -> dict:
        final_data = {}
        async for ev in self.chat_stream(user_input, thread_id=thread_id, user_id=user_id):
            if ev.type in ("completed", "paused", "failed"):
                final_data = {"status": ev.type, **ev.data}
        return final_data

    async def resume(self, thread_id: str, approved: bool, reason: str = "") -> dict:
        final_data = {}
        async for ev in self.resume_stream(thread_id, approved=approved, reason=reason):
            if ev.type in ("completed", "paused", "failed"):
                final_data = {"status": ev.type, **ev.data}
        return final_data

    async def chat_stream(
        self,
        user_input: str,
        thread_id: str = "default",
        user_id: str = "default_user",
    ) -> AsyncIterator[AgentEvent]:
        state = self._get_or_init_state(thread_id, user_id)
        if state.status == "PAUSED_APPROVAL":
            yield AgentEvent(
                "paused",
                {
                    "thread_id": thread_id,
                    "pending_approval": state.pending_approval,
                    "message": "当前会话有待审批的高危操作，请先处理审批。",
                },
            )
            return

        compressed = await self._maybe_compress_history(state)
        if compressed:
            yield AgentEvent("context_compressed", compressed)

        recalled = await self.memory_store.search(user_id=user_id, query=user_input, top_k=3)
        if recalled:
            mem_lines = [f"- [{m['category']}] {m['content']} (相关度:{m['score']:.2f})" for m in recalled]
            state.memory_context = "【用户跨会话长期记忆参考（可直接使用其中的已知偏好或实体）】：\n" + "\n".join(mem_lines)
            yield AgentEvent("memory_recalled", {"count": len(recalled), "memories": recalled})
        else:
            state.memory_context = ""

        state.plan_steps = await self.planner.generate_plan(user_input, state.history)
        if state.plan_steps:
            yield AgentEvent("plan_created", {"steps": state.plan_steps})

        state.status = "RUNNING"
        state.current_user_query = user_input
        state.tool_execution_records = []
        state.pending_tool_calls = []
        state.pending_approval = None
        state.step = 0
        state.critic_retries = 0
        state.recent_tool_signatures = []
        state.turn_tokens = 0
        state.final_reply = ""
        state.history.append({"role": "user", "content": user_input})
        self.checkpoint_store.save(state)

        async for ev in self._run_agent_loop_stream(state):
            yield ev

    async def resume_stream(
        self,
        thread_id: str,
        approved: bool,
        reason: str = "",
    ) -> AsyncIterator[AgentEvent]:
        state = self.checkpoint_store.load_latest(thread_id)
        if not state or state.status != "PAUSED_APPROVAL" or not state.pending_tool_calls:
            yield AgentEvent(
                "failed",
                {"thread_id": thread_id, "reply": f"会话 '{thread_id}' 不存在或未处于待审批状态"},
            )
            return

        current_tc = state.pending_tool_calls.pop(0)
        func_name = current_tc["name"]
        tool_call_id = current_tc["id"]
        args = current_tc["arguments"]
        tool_def = TOOL_REGISTRY.get(func_name)

        if approved:
            yield AgentEvent("tool_start", {"tool": func_name, "args": args, "resumed": True})
            if not tool_def:
                tool_result = {"error": f"工具 '{func_name}' 未注册"}
            else:
                tool_result = await self._execute_tool_with_self_healing(
                    tool_def=tool_def,
                    initial_args=args,
                    user_query=state.current_user_query,
                    pre_approved=True,
                )
            yield AgentEvent("tool_end", {"tool": func_name, "result": tool_result})
        else:
            reject_note = f"原因：{reason}" if reason else ""
            tool_result = {
                "status": "rejected",
                "error": f"用户拒绝了本次操作审批，未执行写操作或扣款。{reject_note}".strip(),
            }
            yield AgentEvent("tool_end", {"tool": func_name, "result": tool_result, "rejected": True})

        state.tool_execution_records.append({"tool": func_name, "args": args, "result": tool_result})
        state.history.append(
            {
                "role": "tool",
                "content": json.dumps(tool_result, ensure_ascii=False),
                "tool_call_id": tool_call_id,
            }
        )
        state.pending_approval = None
        state.status = "RUNNING"
        self.checkpoint_store.save(state)

        async for ev in self._run_agent_loop_stream(state):
            yield ev

    def _build_llm_messages(self, state: AgentState) -> List[dict]:
        messages = list(state.history)
        injections = []
        if state.memory_context:
            injections.append({"role": "system", "content": state.memory_context})
        if state.plan_steps:
            plan_text = "\n".join([f"{s.get('id')}. {s.get('task')}" for s in state.plan_steps])
            injections.append(
                {
                    "role": "system",
                    "content": f"【本轮任务执行计划参考（请逐项完成并汇总结果）】：\n{plan_text}",
                }
            )
        if injections:
            insert_pos = 1 if messages and messages[0].get("role") == "system" else 0
            messages = messages[:insert_pos] + injections + messages[insert_pos:]
        return messages

    async def _stream_llm_call(
        self,
        messages: List[dict],
        active_tools: List[dict],
    ) -> AsyncIterator[AgentEvent]:
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=active_tools if active_tools else None,
            stream=True,
        )

        content_parts: List[str] = []
        tc_acc: Dict[int, dict] = {}
        prompt_tokens = 0
        completion_tokens = 0

        async for chunk in stream:
            if hasattr(chunk, "usage") and chunk.usage:
                prompt_tokens = getattr(chunk.usage, "prompt_tokens", 0) or prompt_tokens
                completion_tokens = getattr(chunk.usage, "completion_tokens", 0) or completion_tokens

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta

            r_chunk = getattr(delta, "reasoning_content", None)
            if r_chunk:
                yield AgentEvent("thinking_delta", {"delta": r_chunk})

            c_chunk = getattr(delta, "content", None)
            if c_chunk:
                content_parts.append(c_chunk)
                yield AgentEvent("token_delta", {"delta": c_chunk})

            tc_deltas = getattr(delta, "tool_calls", None)
            if tc_deltas:
                for tcd in tc_deltas:
                    idx = tcd.index
                    if idx not in tc_acc:
                        tc_acc[idx] = {
                            "id": tcd.id or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tcd.id:
                        tc_acc[idx]["id"] = tcd.id
                    if tcd.function:
                        if tcd.function.name:
                            tc_acc[idx]["function"]["name"] += tcd.function.name
                        if tcd.function.arguments:
                            tc_acc[idx]["function"]["arguments"] += tcd.function.arguments

        full_content = "".join(content_parts)
        tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys())]

        if prompt_tokens == 0:
            prompt_tokens = estimate_tokens(messages)
        if completion_tokens == 0:
            completion_tokens = estimate_tokens(full_content + json.dumps(tool_calls, ensure_ascii=False))

        msg_dict: Dict[str, Any] = {"role": "assistant", "content": full_content or None}
        if tool_calls:
            msg_dict["tool_calls"] = tool_calls

        yield AgentEvent(
            "_llm_done",
            {
                "message": msg_dict,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )

    async def _process_pending_tools_stream(
        self,
        state: AgentState,
        trace: TraceRecord,
    ) -> AsyncIterator[AgentEvent]:
        while state.pending_tool_calls:
            head_tc = state.pending_tool_calls[0]
            sig = f"{head_tc['name']}:{json.dumps(head_tc['arguments'], sort_keys=True, ensure_ascii=False)}"
            repeat_count = sum(1 for s in state.recent_tool_signatures[-self.loop_detection_threshold :] if s == sig)
            if repeat_count >= self.loop_detection_threshold - 1:
                msg = f"检测到死循环调用模式（连续重复调用 {head_tc['name']} 相同参数），已熔断拦截。"
                trace.guardrail_triggered = "LOOP_DETECTION"
                yield AgentEvent("guardrail_triggered", {"reason": "LOOP_DETECTION", "detail": msg})
                tool_result = {"status": "aborted", "error": msg}
                state.history.append(
                    {"role": "tool", "content": json.dumps(tool_result, ensure_ascii=False), "tool_call_id": head_tc["id"]}
                )
                state.pending_tool_calls.pop(0)
                self.checkpoint_store.save(state)
                continue

            auto_batch: List[dict] = []
            confirm_tc: Optional[dict] = None
            for tc in list(state.pending_tool_calls):
                tool_def = TOOL_REGISTRY.get(tc["name"])
                decision = self.policy_engine.evaluate(tc["name"], tc["arguments"]) if tool_def else PermissionLevel.DENY
                if decision == PermissionLevel.CONFIRM:
                    confirm_tc = tc
                    break
                auto_batch.append({"tc": tc, "decision": decision, "tool_def": tool_def})

            if auto_batch:
                async def _run_one(item: dict) -> dict:
                    tc = item["tc"]
                    decision = item["decision"]
                    tool_def = item["tool_def"]
                    fn = tc["name"]
                    args = tc["arguments"]
                    if not tool_def:
                        return {"error": f"工具 '{fn}' 未在系统中注册"}
                    if decision == PermissionLevel.DENY:
                        return {
                            "status": "denied",
                            "error": f"系统安全策略阻断：工具 '{fn}' 存在安全风险或参数不合规，禁止执行。",
                        }
                    return await self._execute_tool_with_self_healing(
                        tool_def=tool_def,
                        initial_args=args,
                        user_query=state.current_user_query,
                        pre_approved=True,
                    )

                for item in auto_batch:
                    tc = item["tc"]
                    yield AgentEvent("tool_start", {"tool": tc["name"], "args": tc["arguments"]})

                results = await asyncio.gather(*[_run_one(item) for item in auto_batch])

                for item, res in zip(auto_batch, results):
                    tc = item["tc"]
                    sig_item = f"{tc['name']}:{json.dumps(tc['arguments'], sort_keys=True, ensure_ascii=False)}"
                    state.recent_tool_signatures.append(sig_item)
                    trace.tool_calls_count += 1
                    state.tool_execution_records.append({"tool": tc["name"], "args": tc["arguments"], "result": res})
                    state.history.append(
                        {
                            "role": "tool",
                            "content": json.dumps(res, ensure_ascii=False),
                            "tool_call_id": tc["id"],
                        }
                    )
                    state.pending_tool_calls.pop(0)
                    yield AgentEvent("tool_end", {"tool": tc["name"], "result": res})

                self.checkpoint_store.save(state)

            if confirm_tc:
                state.status = "PAUSED_APPROVAL"
                state.pending_approval = {
                    "tool_call_id": confirm_tc["id"],
                    "tool_name": confirm_tc["name"],
                    "args": confirm_tc["arguments"],
                }
                ckpt_id = self.checkpoint_store.save(state)
                trace.status = "PAUSED_APPROVAL"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent(
                    "paused",
                    {
                        "thread_id": state.thread_id,
                        "checkpoint_id": ckpt_id,
                        "pending_approval": state.pending_approval,
                    },
                )
                return

    async def _run_agent_loop_stream(self, state: AgentState) -> AsyncIterator[AgentEvent]:
        trace = TraceRecord(
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            thread_id=state.thread_id,
            user_id=state.user_id,
        )

        retrieval_query = state.current_user_query
        if state.plan_steps:
            retrieval_query = f"{state.current_user_query} " + " ".join(s.get("task", "") for s in state.plan_steps)

        active_tools, routed_labels = self.tool_retriever.retrieve(query=retrieval_query, top_k=self.router_top_k)
        yield AgentEvent("tools_routed", {"total": len(TOOL_REGISTRY), "selected": routed_labels})

        if state.pending_tool_calls:
            paused = False
            async for ev in self._process_pending_tools_stream(state, trace):
                yield ev
                if ev.type == "paused":
                    paused = True
            if paused:
                return
            state.step += 1
            self.checkpoint_store.save(state)

        while state.step < self.max_steps:
            elapsed = time.monotonic() - trace.start_ts
            if elapsed > self.turn_timeout_seconds:
                trace.guardrail_triggered = "TURN_TIMEOUT"
                yield AgentEvent("guardrail_triggered", {"reason": "TURN_TIMEOUT", "elapsed_s": round(elapsed, 2)})
                break

            if state.turn_tokens >= self.token_budget:
                trace.guardrail_triggered = "TOKEN_BUDGET"
                yield AgentEvent("guardrail_triggered", {"reason": "TOKEN_BUDGET", "used_tokens": state.turn_tokens})
                break

            llm_messages = self._build_llm_messages(state)
            msg_dict = None
            try:
                async for ev in self._stream_llm_call(llm_messages, active_tools):
                    if ev.type == "_llm_done":
                        msg_dict = ev.data["message"]
                        pt = ev.data["prompt_tokens"]
                        ct = ev.data["completion_tokens"]
                        trace.prompt_tokens += pt
                        trace.completion_tokens += ct
                        trace.total_tokens += pt + ct
                        state.turn_tokens += pt + ct
                    else:
                        yield ev
            except Exception as e:
                state.status = "FAILED"
                self.checkpoint_store.save(state)
                trace.status = "FAILED"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent("failed", {"thread_id": state.thread_id, "reply": f"❌ 调用模型 API 失败: {e}"})
                return

            if not msg_dict:
                break

            state.history.append(msg_dict)
            trace.steps += 1
            self.checkpoint_store.save(state)

            if not msg_dict.get("tool_calls"):
                proposed_answer = msg_dict.get("content") or ""
                if (state.plan_steps or state.tool_execution_records) and state.critic_retries < self.max_critic_retries:
                    yield AgentEvent("critic_checking", {})
                    critic_res = await self.critic.evaluate(
                        user_query=state.current_user_query,
                        plan_steps=state.plan_steps,
                        tool_records=state.tool_execution_records,
                        proposed_answer=proposed_answer,
                    )
                    yield AgentEvent("critic_result", critic_res)
                    if not critic_res.get("approved", True):
                        state.critic_retries += 1
                        trace.critic_rejections += 1
                        feedback = critic_res.get("feedback") or critic_res.get("reason")
                        state.history.append(
                            {"role": "user", "content": f"【系统质检 Critic 驳回，请修正或补充后再回答】：{feedback}"}
                        )
                        state.step += 1
                        self.checkpoint_store.save(state)
                        continue

                extracted = await self.memory_extractor.extract(state.current_user_query, proposed_answer)
                saved_cnt = 0
                for mem in extracted:
                    if await self.memory_store.add_memory(
                        user_id=state.user_id,
                        content=mem.get("content", ""),
                        category=mem.get("category", "fact"),
                    ):
                        saved_cnt += 1
                if saved_cnt:
                    yield AgentEvent("memory_saved", {"count": saved_cnt, "user_id": state.user_id})

                state.status = "COMPLETED"
                state.final_reply = proposed_answer
                ckpt_id = self.checkpoint_store.save(state)
                trace.status = "COMPLETED"
                trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
                self.checkpoint_store.save_trace(trace)
                yield AgentEvent(
                    "completed",
                    {
                        "thread_id": state.thread_id,
                        "checkpoint_id": ckpt_id,
                        "reply": proposed_answer,
                        "trace": asdict(trace),
                    },
                )
                return

            pending_list = []
            for tc in msg_dict["tool_calls"]:
                try:
                    parsed_args = json.loads(tc["function"]["arguments"])
                except Exception:
                    parsed_args = {}
                pending_list.append(
                    {"id": tc["id"], "name": tc["function"]["name"], "arguments": parsed_args}
                )
            state.pending_tool_calls = pending_list
            self.checkpoint_store.save(state)

            paused = False
            async for ev in self._process_pending_tools_stream(state, trace):
                yield ev
                if ev.type == "paused":
                    paused = True
            if paused:
                return

            state.step += 1
            self.checkpoint_store.save(state)

        fallback_reply = (
            f"任务因触发安全熔断（{trace.guardrail_triggered}）或达到最大步数限制而提前结束，请查看已获取的信息。"
        )
        state.status = "COMPLETED"
        state.final_reply = fallback_reply
        ckpt_id = self.checkpoint_store.save(state)
        trace.status = "GUARDRAIL_STOPPED" if trace.guardrail_triggered else "MAX_STEPS"
        trace.duration_ms = int((time.monotonic() - trace.start_ts) * 1000)
        self.checkpoint_store.save_trace(trace)
        yield AgentEvent(
            "completed",
            {
                "thread_id": state.thread_id,
                "checkpoint_id": ckpt_id,
                "reply": fallback_reply,
                "trace": asdict(trace),
            },
        )

    async def _invoke_tool_with_timeout(self, tool_def: ToolDefinition, args: dict) -> Any:
        if inspect.iscoroutinefunction(tool_def.func):
            return await asyncio.wait_for(tool_def.func(**args), timeout=self.tool_timeout_seconds)
        return await asyncio.wait_for(
            asyncio.to_thread(tool_def.func, **args),
            timeout=self.tool_timeout_seconds,
        )

    async def _execute_tool_with_self_healing(
        self,
        tool_def: ToolDefinition,
        initial_args: dict,
        user_query: str,
        pre_approved: bool = False,
    ) -> dict:
        current_args = initial_args
        func_name = tool_def.name

        for attempt in range(self.max_tool_retries + 1):
            if attempt > 0 or not pre_approved:
                decision = self.policy_engine.evaluate(func_name, current_args)
                if decision == PermissionLevel.DENY:
                    return {
                        "status": "denied",
                        "error": f"系统安全策略阻断：修正后的参数未通过安全检查 ({current_args})。",
                    }
                if decision == PermissionLevel.CONFIRM and not pre_approved:
                    return {"status": "denied", "error": "需要人工二次审批的参数变更无法在自愈重试中自动放行。"}

            error_msg = None
            tool_result = None
            try:
                tool_result = await self._invoke_tool_with_timeout(tool_def, current_args)
                if isinstance(tool_result, dict) and "error" in tool_result:
                    error_msg = tool_result["error"]
            except asyncio.TimeoutError:
                error_msg = f"工具 '{func_name}' 执行超时（超过 {self.tool_timeout_seconds}s）"
            except Exception as e:
                error_msg = str(e)

            if error_msg is None:
                return tool_result

            if attempt < self.max_tool_retries:
                reflection = await self.reflector.reflect(tool_def, current_args, error_msg, user_query)
                fixed_args = reflection.get("fixed_args")
                if (
                    reflection.get("can_fix_args")
                    and isinstance(fixed_args, dict)
                    and fixed_args
                    and fixed_args != current_args
                ):
                    current_args = fixed_args
                    continue
                return {
                    "error": error_msg,
                    "reflection_analysis": reflection.get("reason", ""),
                    "next_step_suggestion": reflection.get("suggestion", ""),
                }
            return {"error": f"经过 {self.max_tool_retries} 次反思重试后仍失败: {error_msg}"}

        return {"error": "工具执行未返回有效结果"}

    async def _maybe_compress_history(self, state: AgentState) -> Optional[dict]:
        history = state.history
        non_system = history[1:] if history and history[0].get("role") == "system" else history
        if len(non_system) <= self.compact_threshold:
            return None

        target_idx = max(1, len(history) - self.keep_recent_messages)
        split_idx = None
        for i in range(target_idx, 1, -1):
            if history[i].get("role") == "user":
                split_idx = i
                break
        if split_idx is None:
            for i in range(target_idx + 1, len(history)):
                if history[i].get("role") == "user":
                    split_idx = i
                    break
        if split_idx is None or split_idx <= 1:
            return None

        messages_to_compress = history[1:split_idx]
        recent_messages = history[split_idx:]
        if not messages_to_compress:
            return None

        summary = await self._summarize_messages(messages_to_compress)
        new_history = []
        if history and history[0].get("role") == "system":
            new_history.append(history[0])
        new_history.append({"role": "system", "content": f"【前序对话与已查明事实摘要】：\n{summary}"})
        new_history.extend(recent_messages)
        old_len = len(history)
        state.history = new_history
        return {"before": old_len, "after": len(new_history)}

    async def _summarize_messages(self, messages_to_summarize: List[dict]) -> str:
        formatted = []
        for m in messages_to_summarize:
            role = m.get("role", "unknown")
            content = m.get("content", "")
            tool_calls = m.get("tool_calls")
            if tool_calls:
                calls = [f"{tc['function']['name']}({tc['function']['arguments']})" for tc in tool_calls]
                formatted.append(f"{role} (调用工具): {', '.join(calls)}")
            if content:
                formatted.append(f"{role}: {content}")

        prompt = "请将以下对话历史和工具查询结果高度提炼总结，保留关键实体与数据，客观简洁：\n\n" + "\n".join(formatted)
        try:
            res = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的对话上下文提炼助手。"},
                    {"role": "user", "content": prompt},
                ],
            )
            msg, err = safe_extract_message(res)
            if not err and msg and msg.content:
                return msg.content
        except Exception as e:
            return f"（提炼异常: {e}）"
        return "（历史对话信息提炼）"
