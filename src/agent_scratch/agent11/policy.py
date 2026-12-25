# -*- coding: utf-8 -*-
"""权限策略引擎（责任链模式 + 工具自声明校验器）"""
from typing import Any, Callable, List

from .models import PermissionLevel, PermissionMode
from .tools.registry import TOOL_REGISTRY


def generic_security_guard(tool_name: str, args: dict) -> Any:
    """通用自动化安全检查规则"""
    DANGEROUS_PATTERNS = ["rm -rf", "drop database", "<script>", "sudo", ";--"]
    for _, val in args.items():
        if isinstance(val, str):
            val_lower = val.lower()
            for pattern in DANGEROUS_PATTERNS:
                if pattern in val_lower:
                    return PermissionLevel.DENY
    return None


class PolicyEngine:
    """权限策略引擎：支持全局规则链、工具专属校验器与模式切换"""

    def __init__(self, mode: PermissionMode = PermissionMode.NORMAL):
        self.mode = mode
        self.global_rules: List[Callable[[str, dict], Any]] = [generic_security_guard]

    def add_rule(self, rule_fn: Callable[[str, dict], Any]):
        self.global_rules.append(rule_fn)

    def evaluate(self, tool_name: str, args: dict) -> PermissionLevel:
        if self.mode == PermissionMode.YOLO:
            return PermissionLevel.AUTO

        tool = TOOL_REGISTRY.get(tool_name)
        if not tool:
            return PermissionLevel.DENY

        for rule in self.global_rules:
            decision = rule(tool_name, args)
            if decision is not None:
                return decision

        if tool.validator:
            decision = tool.validator(args)
            if decision is not None:
                return decision

        return tool.permission
