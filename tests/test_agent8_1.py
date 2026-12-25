import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / "src/agent_scratch/agent8_1.py"


def load_agent():
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *args, **kwargs: None
    openai = types.ModuleType("openai")
    openai.OpenAI = lambda **kwargs: None
    with patch.dict(sys.modules, {"dotenv": dotenv, "openai": openai}):
        spec = importlib.util.spec_from_file_location("agent8_1_test", PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


def message(content=None, calls=None):
    return types.SimpleNamespace(role="assistant", content=content, tool_calls=calls)


def call(name, args):
    return types.SimpleNamespace(id="call-1", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))


class Agent81Tests(unittest.TestCase):
    def test_all_tools_use_strict_schema_and_allow_null_for_optional_arguments(self):
        module = load_agent()
        def check_schema(schema):
            if schema.get("type") == "object":
                self.assertFalse(schema["additionalProperties"])
                self.assertEqual(set(schema["required"]), set(schema["properties"]))
                for value in schema["properties"].values():
                    check_schema(value)
            if schema.get("type") == "array":
                check_schema(schema["items"])
        for tool in module.TOOL_REGISTRY.values():
            self.assertIs(tool.schema["function"]["strict"], True)
            check_schema(tool.schema["function"]["parameters"])
        price = module.TOOL_REGISTRY["search_hotel"].schema["function"]["parameters"]["properties"]["max_price"]
        self.assertIn("null", price["type"])

    def test_invalid_arguments_rejected_and_optional_null_uses_default(self):
        module = load_agent()
        agent = module.Agent()
        plan = module.TOOL_REGISTRY["update_plan"]
        self.assertIn("error", agent._execute_tool(plan, {"steps": [{"task": "a", "status": "todo", "extra": 1}]}))
        hotel = module.TOOL_REGISTRY["search_hotel"]
        self.assertIn("error", agent._execute_tool(hotel, {"city": "上海", "checkin_date": "x", "max_price": "bad"}))
        result = agent._execute_tool(hotel, {"city": "上海", "checkin_date": "x", "max_price": None})
        self.assertEqual(len(result["hotels"]), 2)

    def test_agent_module_exists(self):
        self.assertTrue(PATH.is_file(), "agent8_1.py should exist")

    @unittest.skipUnless(PATH.is_file(), "agent8_1.py not implemented")
    def test_model_selects_plan_and_receives_tool_errors(self):
        module = load_agent()
        responses = iter([
            message(calls=[call("get_ticket_price", {"date": "2026-12-10", "flight_number": "BAD"})]),
            message(content="航班号无效"),
        ])
        requests = []
        def create(**kwargs):
            requests.append({**kwargs, "messages": list(kwargs["messages"])})
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=next(responses))])
        module.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        agent = module.Agent()
        self.assertEqual(agent.chat("查询 BAD 航班票价"), "航班号无效")
        self.assertEqual(len(requests), 2)
        self.assertIn("update_plan", [t["function"]["name"] for t in requests[0]["tools"]])
        self.assertIn("error", json.loads(requests[1]["messages"][-1]["content"]))

    @unittest.skipUnless(PATH.is_file(), "agent8_1.py not implemented")
    def test_plan_is_per_agent_and_reset_each_turn(self):
        module = load_agent()
        responses = iter([
            message(calls=[call("update_plan", {"steps": [{"task": "查天气", "status": "in_progress"}]})]),
            message(content="已完成"), message(content="你好"),
        ])
        module.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **kwargs: types.SimpleNamespace(choices=[types.SimpleNamespace(message=next(responses))]))))
        agent = module.Agent()
        agent.chat("查天气")
        self.assertEqual(agent.plan[0]["task"], "查天气")
        self.assertEqual(module.Agent().plan, [])
        agent.chat("你好")
        self.assertEqual(agent.plan, [])

    @unittest.skipUnless(PATH.is_file(), "agent8_1.py not implemented")
    def test_rejected_tool_is_not_executed(self):
        module = load_agent()
        agent = module.Agent()
        tool = module.TOOL_REGISTRY["book_hotel_room"]
        with patch.object(agent.policy_engine, "request_approval", return_value=False), patch.object(tool, "func") as func:
            result = agent._execute_tool(tool, {"hotel_name": "酒店", "guest_name": "张三", "checkin_date": "2026-12-10"})
        self.assertEqual(result["status"], "rejected")
        func.assert_not_called()


if __name__ == "__main__":
    unittest.main()
