# -*- coding: utf-8 -*-
"""Agent11 异步流式交互终端入口"""
import asyncio
import json
from typing import AsyncIterator, Optional

from .harness import AgentHarness
from .models import AgentEvent, PermissionMode


async def render_event_stream(stream: AsyncIterator[AgentEvent]) -> Optional[dict]:
    """消费流式事件总线并实时渲染到终端"""
    final_payload = None
    printing_tokens = False

    async for ev in stream:
        t = ev.type
        d = ev.data
        if t == "context_compressed":
            print(f"\n⚡ [上下文压缩] {d['before']} -> {d['after']} 条消息")
        elif t == "memory_recalled":
            print(f"\n🧠 [向量记忆 RAG] 召回 {d['count']} 条跨会话记忆")
        elif t == "plan_created":
            print("\n📝 [Plan-and-Solve] 任务拆解:")
            for s in d["steps"]:
                print(f"   [{s.get('id', '-')}] {s.get('task', '')}")
        elif t == "tools_routed":
            print(f"🎯 [动态工具路由] 候选 {d['total']} 个 | 命中: {d['selected']}")
        elif t == "tool_start":
            if printing_tokens:
                print()
                printing_tokens = False
            tag = "(恢复执行)" if d.get("resumed") else ""
            print(f"🔧 [调用工具{tag}] {d['tool']} -> {json.dumps(d['args'], ensure_ascii=False)}")
        elif t == "tool_end":
            print(f"📦 [工具返回] {d['tool']} -> {json.dumps(d['result'], ensure_ascii=False)}")
        elif t == "token_delta":
            if not printing_tokens:
                print("\nAgent > ", end="", flush=True)
                printing_tokens = True
            print(d["delta"], end="", flush=True)
        elif t == "critic_checking":
            if printing_tokens:
                print()
                printing_tokens = False
            print("🧐 [Critic 质检] 核查完整性与真实性...")
        elif t == "critic_result":
            ok = "✅ 通过" if d.get("approved", True) else f"❌ 驳回: {d.get('feedback')}"
            print(f"   [{ok}] {d.get('reason', '')}")
        elif t == "guardrail_triggered":
            print(f"\n🛑 [安全熔断] {d.get('reason')}: {d.get('detail', '')}")
        elif t == "memory_saved":
            print(f"💾 [长期记忆] 自动提炼保存 {d['count']} 条向量记忆")
        elif t == "paused":
            if printing_tokens:
                print()
            final_payload = {"status": "paused", **d}
        elif t == "completed":
            if printing_tokens:
                print()
            tr = d.get("trace", {})
            print(
                f"\n📊 [Trace] id={tr.get('trace_id')} | 耗时={tr.get('duration_ms')}ms | "
                f"步数={tr.get('steps')} | Tokens={tr.get('total_tokens')} | 工具={tr.get('tool_calls_count')}"
            )
            final_payload = {"status": "completed", **d}
        elif t == "failed":
            if printing_tokens:
                print()
            print(f"\n❌ {d.get('reply')}")
            final_payload = {"status": "failed", **d}

    return final_payload


async def interactive_main():
    agent = AgentHarness()
    current_thread = "thread_demo_1"
    current_user = "user_zhangsan"

    print("=" * 74)
    print("🚀 Agent11 (工程化拆包版 Harness: 流式总线 + 并发工具 + 熔断 + 持久化 + RAG)")
    print(f"📌 会话线程: {current_thread} | 用户: {current_user}")
    print("指令: 直接对话 | 'thread <id>' | 'threads' | 'traces' | 'memories' | 'mode' | 'clear' | 'exit'")
    print("=" * 74)

    while True:
        try:
            user_input = await asyncio.to_thread(input, f"\n[{current_thread}] User > ")
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 再见！")
                break
            if user_input.lower() == "clear":
                agent.checkpoint_store.delete_thread(current_thread)
                print(f"🧹 已清除 '{current_thread}' 快照！")
                continue
            if user_input.lower().startswith("thread "):
                current_thread = user_input[7:].strip() or "default"
                print(f"🔀 已切换会话线程: {current_thread}")
                continue
            if user_input.lower() == "threads":
                for r in agent.checkpoint_store.list_threads():
                    print(f"  - {r['thread_id']} | status={r['status']} | {r['updated_at']}")
                continue
            if user_input.lower() == "traces":
                for tr in agent.checkpoint_store.list_traces(limit=10):
                    print(
                        f"  - {tr['trace_id']} | {tr['thread_id']} | {tr['status']} | "
                        f"{tr['duration_ms']}ms | tokens={tr['total_tokens']} | guardrail={tr['guardrail_triggered']}"
                    )
                continue
            if user_input.lower() == "memories":
                for m in agent.memory_store.list_memories(current_user):
                    print(f"  - [{m['category']}] {m['content']}")
                continue
            if user_input.lower() == "mode":
                nxt = PermissionMode.YOLO if agent.policy_engine.mode == PermissionMode.NORMAL else PermissionMode.NORMAL
                agent.policy_engine.mode = nxt
                print(f"🔄 [模式切换]: {nxt.value.upper()}")
                continue

            result = await render_event_stream(
                agent.chat_stream(user_input, thread_id=current_thread, user_id=current_user)
            )
            while result and result.get("status") == "paused":
                pa = result["pending_approval"]
                print(f"\n🛡️ [异步审批] 工具【{pa['tool_name']}】 参数: {json.dumps(pa['args'], ensure_ascii=False)}")
                choice = (await asyncio.to_thread(input, "👉 审批 (y 批准 / n 拒绝 / exit 挂起退出): ")).strip().lower()
                if choice == "exit":
                    print("💾 快照已保存，可随时恢复。")
                    break
                result = await render_event_stream(
                    agent.resume_stream(current_thread, approved=(choice in ("y", "yes")))
                )
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 异常: {e}")


if __name__ == "__main__":
    asyncio.run(interactive_main())
