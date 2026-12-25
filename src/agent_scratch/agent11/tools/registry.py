# -*- coding: utf-8 -*-
"""工具注册中心与动态语义检索路由"""
import math
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple, Any

from ..models import PermissionLevel, ToolDefinition
from ..utils import tokenize_text

TOOL_REGISTRY: Dict[str, ToolDefinition] = {}


def register_tool(
    name: str,
    description: str,
    parameters: dict,
    permission: PermissionLevel = PermissionLevel.AUTO,
    domain: str = "general",
    validator: Optional[Callable[[dict], Any]] = None,
):
    """工具注册装饰器：绑定函数实现、OpenAI Schema、权限级别、领域与业务校验器"""
    def decorator(func: Callable):
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        TOOL_REGISTRY[name] = ToolDefinition(
            name=name,
            func=func,
            schema=schema,
            permission=permission,
            domain=domain,
            validator=validator,
        )
        return func
    return decorator


class ToolRetriever:
    """基于 TF 与字符 Bigram 余弦相似度的动态工具检索路由器"""

    def __init__(self, registry: Dict[str, ToolDefinition]):
        self.registry = registry
        self.tool_tokens: Dict[str, List[str]] = {}
        self._build_index()

    def _build_index(self):
        for name, tool in self.registry.items():
            func_meta = tool.schema.get("function", {})
            desc = func_meta.get("description", "")
            params = func_meta.get("parameters", {}).get("properties", {})
            param_str = " ".join([f"{p} {v.get('description', '')}" for p, v in params.items()])
            full_text = f"{name} {tool.domain} {desc} {param_str}"
            self.tool_tokens[name] = tokenize_text(full_text)

    def retrieve(self, query: str, top_k: int = 5, threshold: float = 0.05) -> Tuple[List[dict], List[str]]:
        if not self.registry:
            return [], []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            selected = [t.schema for t in list(self.registry.values())[:top_k]]
            return selected, [t["function"]["name"] for t in selected]

        query_counter = Counter(query_tokens)
        scores: List[Tuple[str, float]] = []

        for name, doc_tokens in self.tool_tokens.items():
            doc_counter = Counter(doc_tokens)
            overlap_score = 0.0
            for token, count in query_counter.items():
                if token in doc_counter:
                    weight = 2.5 if token in name else 1.0
                    overlap_score += weight * (count * doc_counter[token])

            doc_len = math.sqrt(sum(v * v for v in doc_counter.values()))
            query_len = math.sqrt(sum(v * v for v in query_counter.values()))
            similarity = overlap_score / (doc_len * query_len + 1e-9)

            tool = self.registry[name]
            if tool.domain in query.lower():
                similarity += 0.3

            scores.append((name, similarity))

        scores.sort(key=lambda x: x[1], reverse=True)
        selected_tools = []
        routed_labels = []
        for name, score in scores[:top_k]:
            if score >= threshold or len(selected_tools) == 0:
                selected_tools.append(self.registry[name].schema)
                routed_labels.append(f"{name}({score:.2f})")

        return selected_tools, routed_labels
