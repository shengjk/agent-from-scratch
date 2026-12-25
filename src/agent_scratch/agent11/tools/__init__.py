# -*- coding: utf-8 -*-
"""工具包导出入口（自动加载内置工具完成声明式注册）"""
from .registry import TOOL_REGISTRY, ToolRetriever, register_tool
from . import builtin as _builtin  # noqa: F401  确保内置工具完成注册

__all__ = ["TOOL_REGISTRY", "ToolRetriever", "register_tool"]
