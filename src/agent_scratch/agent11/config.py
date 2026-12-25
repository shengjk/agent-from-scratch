# -*- coding: utf-8 -*-
"""环境配置与异步 LLM 客户端初始化"""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

# 项目根目录: src/agent_scratch/agent11/config.py -> parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "agent11_state.db"

load_dotenv(PROJECT_ROOT / ".env")

# 本机若配置了 SOCKS 系统代理，直连端点避免 httpx 走代理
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
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

client = AsyncOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=BASE_URL,
)
