<div align="center">

# Agent from Scratch · 从零手写生产级 LLM Agent

**不依赖 LangChain / LangGraph / AutoGen，用纯 Python 把「会调工具的 Demo」一步步打磨成「带安全审批、断点续跑、长期记忆、流式可观测的 Agent Runtime」**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-none%20(no%20LangChain)-ff6b6b)](#为什么值得一看)
[![Dependencies](https://img.shields.io/badge/deps-openai%20%2B%20python--dotenv-2ea44f)](pyproject.toml)
[![Code](https://img.shields.io/badge/code-~11k%20lines%20%C2%B7%2015%20stages-8a63d2)](#15-个版本的演进路线)
[![Status](https://img.shields.io/badge/status-actively%20evolving-success)](#路线图)

**[English](README.md) | 简体中文**

</div>

---

> **一句话定位**：市面上教你写 Agent 的文章很多，但大多停在 `while True: tool_call()`。
> 这个仓库做的是另一件事——把生产环境里真正会遇到的 10 个硬问题（上下文爆炸、工具误触发、模型乱调高危接口、任务跑一半中断、跨会话失忆、死循环烧钱、出错后没人看见……），**一个一个从零实现出来，并且每一步都能单独运行、逐版对比**。

---

## 目录

- [这个项目是什么](#这个项目是什么)
- [为什么值得一看](#为什么值得一看)
- [能力全景](#能力全景)
- [15 个版本的演进路线](#15-个版本的演进路线)
- [架构总览](#架构总览)
- [快速开始](#快速开始)
- [终端演示（Agent11）](#终端演示agent11)
- [项目结构](#项目结构)
- [核心设计细节](#核心设计细节)
- [路线图](#路线图)
- [适合谁读 & 如何参与](#适合谁读--如何参与)
- [许可证](#许可证)

---

## 这个项目是什么

这是一个 **渐进式手写 LLM Agent 的学习型开源项目**。整个仓库只有 15 个阶段，从 `agent-1.py` 的第一行 `client.chat.completions.create` 开始，到 `agent11/` 一个 11 模块、近 2000 行的 `AgentHarness` 结束，**每一版都是上一版的「最小可行增量」**：

- 想学 Agent 循环？看 `agent2.py`（190 行）。
- 想学上下文压缩怎么切、怎么摘要？看 `agent4.py`。
- 想学权限审批和 PolicyEngine？看 `agent5.py` → `agent6.py`。
- 想学工具太多时怎么动态路由？看 `agent7.py`。
- 想学规划 / 反思 / 输出质检？看 `agent8.py` 和 `agent8_1.py`。
- 想学断点续跑 + 长期记忆 + 流式事件 + 熔断 + Trace？看 `agent9.py` → `agent10.py` → `agent11/`。

没有抽象框架、没有魔法注解、没有几百层依赖传递——**全部逻辑都在你能直接读完的 Python 代码里**，适合拿来做：

1. **系统学习 Agent 工程化**：按版本顺序读，或者逐版 `git diff`，看一个真实 Agent 运行时是怎么长出来的。
2. **面试 / 技术分享素材**：每个阶段对应一个高频面试题（「Agent 怎么防止死循环？」「上下文超长怎么处理？」「工具太多模型选错怎么办？」）。
3. **自己项目的起点**：把 `agent11/` 当轻量级 Runtime 骨架，替换 `tools/builtin.py` 里的业务工具就能直接用。

---

## 为什么值得一看

| 大多数 Demo | 这个项目 |
| --- | --- |
| 一个 `while` 循环调工具就结束 | 15 个阶段，覆盖 Agent Runtime 完整生命周期 |
| 依赖框架，出问题只能翻源码 | 零框架，每一行都是自己写的、可解释的 |
| 只演示「成功路径」 | 专门处理失败：工具报错自愈、参数校验、熔断、拒批不执行 |
| 上下文无限拼接直到超限 | 超阈值自动摘要压缩，以 user 消息为锚点切分 |
| 高危操作直接执行 | 三级权限 + 全局规则链 + 工具专属校验器 + 异步人工审批 |
| 状态只存在内存里 | SQLite / Redis 快照，随时 Pause / Resume 跨进程续跑 |
| 黑盒，出问题无从排查 | 结构化 Trace 落库 + 流式事件总线实时渲染每一步 |
| 无法验证 | 含严格 Schema 单元测试，`unittest` 直接跑 |

> **设计原则**：每个版本只引入一个新概念，保持单文件可读（直到 `agent11` 才拆包），并且**每一版都能独立运行**。

---

## 能力全景

| 能力 | 首次出现 | 说明 |
| --- | --- | --- |
| 🔁 Agent Loop | `agent2.py` | 多步推理、并行工具调用、`max_steps` 防死循环、异常兜底 |
| 💬 多轮上下文 | `agent3.py` | `Agent` 类维护完整 `history`，支持 `clear`、失败回滚 |
| 🗜️ 上下文自动压缩 | `agent4.py` | 超阈值时按 user 消息锚点切分，保留最近 N 条 + LLM 摘要前文 |
| 🛡️ 人机协同审批 | `agent5.py` | 高危写操作（订票 / 订房）执行前必须人工确认 |
| ⚖️ 权限策略引擎 | `agent6.py` | `AUTO / CONFIRM / DENY` 三级 + `NORMAL / YOLO` 模式 + 规则链 + 校验器 |
| 🎯 动态工具路由 | `agent7.py` | 多领域工具池，按 query 与工具描述的 TF + 中文 bigram 余弦相似度只挂载 top-k |
| 🧠 规划与反思 | `agent8.py` | `TaskPlanner` 拆解任务、`ToolReflector` 失败自愈、`PreOutputCritic` 输出前质检 |
| 📋 按需计划 + 严格 Schema | `agent8_1.py` | `update_plan` 工具、strict JSON Schema、参数强校验（含单测） |
| 💾 状态快照 / 断点续跑 | `agent9.py` | `AgentState` 序列化，SQLite / Redis 持久化，Pause / Resume 恢复现场 |
| 📚 长期记忆 RAG | `agent9.py` | 向量记忆库（无 embedding 模型时退化为本地稀疏向量）+ 自动记忆提炼 |
| 🌊 异步流式事件总线 | `agent10.py` | `AgentEvent` 事件流：token、工具、计划、质检、护栏、审批全覆盖 |
| ⚡ 并发工具 + 超时 | `agent10.py` | 只读工具 `asyncio.gather` 并发执行，工具级超时保护 |
| 🚧 熔断护栏 | `agent10.py` | Token 预算、回合超时、工具超时、重复调用死循环检测、最大步数 |
| 📊 可观测性 Trace | `agent10.py` | `trace_id` / 耗时 / 步数 / tokens / 工具数 / 护栏状态全部落库可查 |
| 📦 工程化拆包 | `agent11/` | 1700 行单文件拆成 11 个模块：harness / policy / tools / memory / checkpoint / cognition … |

---

## 15 个版本的演进路线

| 阶段 | 文件 | 行数 | 新增能力 | 核心看点 |
| :--: | --- | --: | --- | --- |
| 0 | `agent-1.py` | 121 | 首次调用 OpenAI 兼容接口 | 原始 function calling 长什么样 |
| 1 | `agent0.py` / `agent1.py` | 143 | 单次工具调用 → 结果回填 → 再调模型 | 还没形成循环的「手工 Agent」 |
| 2 | `agent2.py` | 193 | **完整 Agent Loop** | 并行工具调用、未注册工具、异常兜底、`max_steps` |
| 3 | `agent3.py` | 238 | **多轮对话 Agent 类** | `history` 持久化、失败回滚不污染上下文 |
| 4 | `agent4.py` | 373 | **上下文自动压缩** | user 消息作「黄金切分锚点」，摘要 + 保留最近消息 |
| 5 | `agent5.py` | 447 | **Human-in-the-Loop 审批** | 订票前拦截，拒绝后把拒绝原因回填给模型 |
| 6 | `agent6.py` | 576 | **权限策略引擎** | 装饰器注册工具、`PolicyEngine`、YOLO 模式、安全守卫规则 |
| 7 | `agent7.py` | 729 | **动态工具检索路由** | 四领域工具池；TF + bigram 余弦打分，工具不再全量塞给模型 |
| 8 | `agent8.py` | 1070 | **规划 / 反思 / Critic** | 失败自愈重试、输出前质检驳回重写 |
| 8.5 | `agent8_1.py` | 857 | **按需计划 + strict Schema** | `update_plan`、`additionalProperties:false`、参数校验、5 个单元测试 |
| 9 | `agent9.py` | 1587 | **快照 + Pause/Resume + 向量记忆** | SQLite/Redis 双存储、异步审批挂起、RAG 召回 |
| 10 | `agent10.py` | 1769 | **Async 流式 Harness** | 事件总线、并发工具、预算/超时/死循环熔断、Trace |
| 11 | `agent11/` | ~1950 | **工程化拆包** | 11 个模块各司其职，`AgentHarness` 成为可复用 Runtime |
| 12 | `agent12/` | 🚧 WIP | **Evals / MCP Client / Sandbox** | 已建目录骨架，欢迎一起完成（见 [路线图](#路线图)） |

> 阅读建议：**不要跳过 `agent2 → agent3 → agent4`**，这三步是从「能跑」到「能聊」再到「能长对话」的关键分水岭。

---

## 架构总览

`agent11/` 的模块关系（也是整套 Runtime 的最终形态）：

```mermaid
flowchart TB
    U["👤 用户输入"] --> H["AgentHarness<br/>异步主循环 · 流式事件总线"]

    H -->|"yield AgentEvent"| E["事件流<br/>token_delta · tool_start · tool_end<br/>plan_created · critic_result<br/>guardrail_triggered · paused · completed"]

    H --> R["ToolRetriever<br/>TF + 中文 bigram 余弦路由"]
    R --> T["TOOL_REGISTRY<br/>机票 / 酒店 / 天气 / 汇率"]

    H --> P["PolicyEngine<br/>AUTO / CONFIRM / DENY"]
    P -->|"CONFIRM"| PA["⏸ Pause 挂起<br/>等待人工审批"]
    PA -->|"resume(approved)"| H
    P -->|"DENY"| X["拒绝并回填原因"]

    H --> C["认知组件<br/>TaskPlanner · ToolReflector · PreOutputCritic"]
    H --> M["长期记忆<br/>VectorMemoryStore · MemoryExtractor"]
    H --> CK["持久化<br/>SQLite / Redis CheckpointStore + Trace"]
    H --> G["护栏<br/>Token 预算 · 回合/工具超时 · 死循环检测"]
```

---

## 快速开始

### 环境要求

- Python **3.11+**（开发环境为 3.13）
- 任意 **OpenAI 兼容 API**：OpenAI、DeepSeek、通义千问、Moonshot、本地 vLLM / Ollama 均可
- 推荐使用 [uv](https://docs.astral.sh/uv/) 管理环境

### 安装

```bash
git clone https://github.com/shengjk/agent-from-scratch.git
cd agent-scratch

uv sync                      # 安装依赖（仅 openai + python-dotenv）

cp .env.example .env         # 填入你的配置
```

`.env` 说明：

| 变量 | 必填 | 说明 |
| --- | :--: | --- |
| `OPENAI_API_KEY` | ✅ | 你的 API Key |
| `BASE_URL` | ✅ | 网关地址，如 `https://api.openai.com/v1`、`https://api.deepseek.com/v1` |
| `MODEL_NAME` | ✅ | 对话模型名，如 `gpt-4o-mini`、`deepseek-chat`、`qwen-plus`（代码里的默认值是作者网关的占位名，务必改成你自己的模型） |
| `EMBEDDING_MODEL` | ⬜ | 向量模型，用于 `agent9+` 的长期记忆；**留空会自动退化为本地稀疏向量，无需联网** |

### 运行

**最终形态（推荐先跑这个）**——模块化的 `agent11`：

```bash
uv run python -m agent_scratch.agent11.main
```

**任意单文件版本**（每个都能独立运行，按阶段体验能力变化）：

```bash
uv run python src/agent_scratch/agent2.py     # 最简 Agent Loop
uv run python src/agent_scratch/agent4.py     # + 上下文压缩
uv run python src/agent_scratch/agent6.py     # + 权限策略引擎
uv run python src/agent_scratch/agent7.py     # + 动态工具路由
uv run python src/agent_scratch/agent8.py     # + 规划 / 反思 / Critic
uv run python src/agent_scratch/agent9.py     # + 快照 / 断点续跑 / 长期记忆
uv run python src/agent_scratch/agent10.py    # + 异步流式 Harness（与 agent11 等价）
```

> 不想用 uv？也可以：`python -m venv .venv && source .venv/bin/activate && pip install -e .`，然后 `python -m agent_scratch.agent11.main`。

### 跑测试

```bash
uv run python -m unittest discover -s tests -v
```

`tests/test_agent8_1.py` 覆盖：strict JSON Schema 校验、非法参数拒绝、可选参数 `null` 回退默认值、按需计划每轮重置、被拒绝的工具绝不执行。

---

## 终端演示（Agent11）

启动后可用的指令：直接对话、`thread <id>` 切换会话、`threads` 查看所有线程、`traces` 查看最近 Trace、`memories` 查看长期记忆、`mode` 切换 `NORMAL / YOLO`、`clear` 清空当前线程、`exit` 退出。

一次带高危操作的真实交互流程（输出为示意，实际措辞取决于模型）：

```text
🚀 Agent11 (工程化拆包版 Harness: 流式总线 + 并发工具 + 熔断 + 持久化 + RAG)
📌 会话线程: thread_demo_1 | 用户: user_zhangsan

[thread_demo_1] User > 帮我查 12 月 26 日北京到广州的航班票价，然后帮张三订票

🧠 [向量记忆 RAG] 召回 1 条跨会话记忆
📝 [Plan-and-Solve] 任务拆解:
   [1] 查询北京→广州航班号
   [2] 查询该航班票价
   [3] 为张三预订该航班机票
🎯 [动态工具路由] 候选 6 个 | 命中: ['get_flight_number', 'get_ticket_price', 'book_flight_ticket']
🔧 [调用工具] get_flight_number -> {"date": "2026-12-26", "departure": "北京", "destination": "广州"}
📦 [工具返回] get_flight_number -> {"flight_number": "CZ8321", "departure": "北京", "destination": "广州", "date": "2026-12-26"}
🔧 [调用工具] get_ticket_price -> {"date": "2026-12-26", "flight_number": "CZ8321"}
📦 [工具返回] get_ticket_price -> {"flight_number": "CZ8321", "date": "2026-12-26", "ticket_price": "1250元"}

🛡️ [异步审批] 工具【book_flight_ticket】 参数: {"date": "2026-12-26", "flight_number": "CZ8321", "passenger_name": "张三"}
👉 审批 (y 批准 / n 拒绝 / exit 挂起退出): y

🔧 [调用工具(恢复执行)] book_flight_ticket -> {"date": "2026-12-26", "flight_number": "CZ8321", "passenger_name": "张三"}
📦 [工具返回] book_flight_ticket -> {"status": "success", "order_id": "FL-ORD-20261223-9988", "message": "成功为旅客【张三】预订 2026-12-26 航班【CZ8321】，已扣款出票！"}
🧐 [Critic 质检] 核查完整性与真实性...
   [✅ 通过] 回复覆盖航班、票价与订单结果

Agent > 已为张三成功预订 12 月 26 日北京→广州的 CZ8321 航班（1250 元），订单号 FL-ORD-20261223-9988。

📊 [Trace] id=3f9c… | 耗时=8420ms | 步数=4 | Tokens=5231 | 工具=3
💾 [长期记忆] 自动提炼保存 1 条向量记忆
```

> 输入 `exit` 挂起审批时会打印「快照已保存」——下次重启进程仍可恢复现场，这就是「断点续跑」。

---

## 项目结构

```text
agent-scratch/
├── README.md                  # English README（默认展示）
├── README_ZH.md               # 中文说明（你正在看的）
├── pyproject.toml             # 仅 2 个运行时依赖：openai + python-dotenv
├── .env.example               # 环境变量模板
├── tests/
│   └── test_agent8_1.py       # strict schema / 参数校验 / 计划 / 审批拒绝 单测
├── data/                      # 本地运行产生的 SQLite 快照与向量记忆（已 gitignore）
└── src/agent_scratch/
    ├── agent-1.py             # 阶段 0：第一次调用
    ├── agent0.py / agent1.py  # 阶段 1：单次 tool call
    ├── agent2.py              # 阶段 2：Agent Loop
    ├── agent3.py              # 阶段 3：多轮上下文
    ├── agent4.py              # 阶段 4：上下文压缩
    ├── agent5.py              # 阶段 5：人工审批
    ├── agent6.py              # 阶段 6：权限策略引擎
    ├── agent7.py              # 阶段 7：动态工具路由
    ├── agent8.py              # 阶段 8：规划 / 反思 / Critic
    ├── agent8_1.py            # 阶段 8.5：按需计划 + strict schema
    ├── agent9.py              # 阶段 9：快照 + 断点续跑 + 向量记忆
    ├── agent10.py             # 阶段 10：异步流式 Harness
    ├── sample_router_agent.py # 方案 2 样例：前置 Router Agent 路由工具包
    ├── agent11/               # 阶段 11：工程化拆包（当前推荐版本）
    │   ├── main.py            #   CLI 入口 + 事件流渲染
    │   ├── harness.py         #   AgentHarness 核心引擎
    │   ├── policy.py          #   权限策略引擎
    │   ├── tools/
    │   │   ├── registry.py    #   TOOL_REGISTRY + ToolRetriever
    │   │   └── builtin.py     #   内置工具（机票 / 酒店 / 天气 / 汇率）
    │   ├── memory.py          #   向量记忆 + 记忆提炼
    │   ├── checkpoint.py      #   SQLite / Redis 快照 + Trace
    │   ├── cognition.py       #   TaskPlanner / ToolReflector / PreOutputCritic
    │   ├── models.py          #   AgentState / AgentEvent / TraceRecord / 权限枚举
    │   ├── config.py          #   环境变量与 AsyncOpenAI 客户端
    │   └── utils.py           #   token 估算 / JSON 稳健提取
    └── agent12/               # 阶段 12：🚧 WIP（evals / mcp_client / sandbox 待实现）
```

---

## 核心设计细节

挑几个「写起来才知道有多坑」的点：

**1. 上下文压缩为什么以 user 消息为锚点？**
不能从中间切——切在 `assistant(tool_calls)` 和 `tool` 之间，消息序列直接非法。`agent4.py` 向前对齐到最近的 `user` 消息作为切分点，把更早的部分交给 LLM 摘要成一条「前序对话与已查明事实摘要」，最近 N 条原样保留。

**2. 工具太多，模型会选错——用检索而不是全塞。**
`agent7.py` 的 `ToolRetriever` 给每个工具描述建立 TF 词频索引（含中文单字 + 双字 bigram 滑窗），对 query 做余弦归一化打分，只把 top-k 工具的 schema 挂给模型。`sample_router_agent.py` 给了另一种思路：先用便宜的小模型做前置 Router，选出要挂载的工具包。

**3. 安全不是一个 `if`，是三层防线。**
`PolicyEngine` 先跑全局规则链（`rm -rf` / `drop database` / `sudo` 等危险模式直接 DENY），再跑工具自带 `validator`（如乘客姓名含「测试」直接拒绝），最后落到工具声明的权限等级：`AUTO` 直接执行、`CONFIRM` 触发异步挂起等人工审批、`DENY` 拦截。**被拒绝的工具绝不执行，拒绝原因回填给模型让它换方案**——这点有单测兜底。

**4. 工具失败要「自愈」而不是把异常抛给用户。**
`ToolReflector` 拿到失败参数、错误信息与用户原始意图，让模型修正参数后重试（有 `max_tool_retries` 上限），重试仍失败才如实回报。`PreOutputCritic` 在最终回复前审查完整性与真实性，不通过则带反馈重写（有 `max_critic_retries` 上限）。

**5. 状态机 + 快照 = 随时挂起、跨进程恢复。**
`AgentState` 把 history、plan、pending_approval、pending_tool_calls、step、tokens 等全量序列化进 SQLite（也提供 Redis 实现）。审批挂起时状态落盘，`resume_stream(thread_id, approved=...)` 从快照恢复并继续执行**未完成的工具调用**，不会重复跑已经完成的步骤。

**6. 护栏必须能踩刹车。**
`agent10/11` 同时设了五道闸：单回合 Token 预算、回合总超时、单工具超时、重复工具调用签名检测（默认连续 3 次相同调用即判定死循环）、最大步数。任一触发都会 `yield guardrail_triggered` 事件、把 Trace 标记为 `GUARDRAIL_STOPPED`，并让模型基于已有信息给出收尾回复，而不是直接报错。

**7. 记忆要能「自己长出来」。**
每轮对话结束后 `MemoryExtractor` 从「用户问题 + 助手回复」中提炼值得长期记住的事实/偏好，写入向量库；下一轮（甚至换一个会话线程）先按语义召回 top-3 注入上下文。没有配置 embedding 模型时自动退化为本地稀疏向量（TF），零成本可用。

**8. 严格 Schema 不是写着好看的。**
`agent8_1.py` 给每个工具生成 `strict: true` 的 schema：`additionalProperties: false`、所有属性进 `required`、可选参数用 `["type", "null"]` 表达，并在执行前做递归参数校验——模型幻觉出来的多余字段会被直接拒绝，而不是悄悄传进函数。

---

## 路线图

- [x] 阶段 0–11：从单次调用到模块化 `AgentHarness`
- [ ] **`agent12/` 补全**（目录已建，等待实现）：
  - [ ] `evals/`：任务级评测集与回归指标（工具选择准确率、任务完成率、护栏触发率、平均步数 / tokens）
  - [ ] `mcp_client/`：接入 MCP 协议，把外部 MCP Server 的工具动态注册进 `TOOL_REGISTRY`
  - [ ] `sandbox/`：工具执行沙箱（子进程 / 资源限制 / 超时隔离）
- [ ] 更多内置工具与真实 API 适配（替换当前内存模拟数据）
- [ ] 轻量 Web UI / 事件流 SSE 可视化面板
- [ ] 英文文档与更多中文设计笔记（每个阶段一篇「为什么这样设计」）

> 如果你想认领其中任何一项，欢迎开 Issue 讨论或直接提 PR。

---

## 适合谁读 & 如何参与

**适合你，如果：**
- 你会用 OpenAI SDK 调接口，但想搞明白「一个真正能用的 Agent 到底需要哪些零件」；
- 你在准备 Agent 相关岗位面试，需要能讲清楚每个设计取舍；
- 你受够了框架的黑盒，想要一份能逐行读完、可改造的 Runtime 参考实现。

**参与方式：**
- ⭐ **Star** 这个仓库，让更多正在从零学 Agent 的人看到它；
- 🐛 发现 bug / 设计漏洞，直接提 Issue（带上版本号与复现输入）；
- 🔧 认领 [路线图](#路线图) 里的条目，或新增一个阶段 `agent13` 并写清它解决什么问题；
- 📝 分享你的阅读笔记，链接可以提 PR 加到 README。

**如果这个项目帮你省下了翻框架源码的时间，点个 Star 就是最好的支持 ⭐**

---

## 许可证

[MIT](LICENSE) © shengjk1

---

<div align="center">
<sub>Built step by step, one agent at a time. · 用最朴素的方式，把 Agent 讲清楚。</sub>
</div>
