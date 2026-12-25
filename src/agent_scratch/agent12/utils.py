# -*- coding: utf-8 -*-
"""公共纯工具函数（零内部依赖）"""
import json
import re
from typing import Any, List, Optional, Tuple


def extract_json_from_text(text: str) -> Optional[dict]:
    """从模型输出中稳健提取 JSON 对象（兼容 ```json 代码块包裹与思考模型输出）"""
    if not text:
        return None
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


def safe_extract_message(response: Any) -> Tuple[Optional[Any], Optional[str]]:
    """安全解析非流式 OpenAI 兼容网关返回结果，兼容异常错误字符串"""
    if isinstance(response, str):
        err_text = response.strip()
        if err_text.startswith("data:"):
            err_text = err_text[5:].strip()
        try:
            err_json = json.loads(err_text)
            if "error" in err_json:
                msg = err_json["error"].get("message", err_text)
                return None, f"⚠️ 请求被上游网关拦截: {msg}"
        except Exception:
            pass
        return None, f"⚠️ 模型接口返回了非预期的文本响应: {response}"

    if not hasattr(response, "choices") or not response.choices:
        return None, f"⚠️ 接口未返回有效的 choices 结果: {response}"

    return response.choices[0].message, None


def tokenize_text(text: str) -> List[str]:
    """中英文分词与双字窗口切分（纯标准库实现）"""
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = [
        chinese_chars[i] + chinese_chars[i + 1]
        for i in range(len(chinese_chars) - 1)
    ]
    return words + chinese_chars + bigrams


def estimate_tokens(text_or_messages: Any) -> int:
    """当网关未返回 usage 时的 Token 兜底估算"""
    if isinstance(text_or_messages, str):
        return max(1, len(text_or_messages) // 2)
    raw = json.dumps(text_or_messages, ensure_ascii=False)
    return max(1, len(raw) // 2)
