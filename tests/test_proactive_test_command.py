import ast
import asyncio
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

from core.proactive import ProactivePolicy
from core.utils import timeline_item_at
from tests.test_policy import plan


def command_harness_class():
    source = ast.parse(Path("main.py").read_text(encoding="utf-8"))
    plugin = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "ProactiveVirtualDailyPlugin")
    methods = []
    method_names = {"test_proactive", "_attempt_unsolicited", "_deliver", "_send_text"}
    for node in plugin.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name in method_names:
            node.decorator_list = []
            methods.append(node)
    if len(methods) != len(method_names):
        raise AssertionError("proactive test command or delivery method missing")
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            ast.ClassDef(name="CommandHarness", bases=[], keywords=[], body=methods, decorator_list=[]),
        ],
        type_ignores=[],
    )
    class MessageChain:
        def message(self, text):
            self.text = text
            return self

    namespace = {
        "asyncio": asyncio,
        "timeline_item_at": timeline_item_at,
        "logger": Mock(),
        "MessageChain": MessageChain,
        "session_lock_manager": SimpleNamespace(acquire_lock=lambda _umo: asyncio.Lock()),
    }
    exec(compile(ast.fix_missing_locations(module), "main.py", "exec"), namespace)
    return namespace["CommandHarness"]


class ProactiveTestCommandTests(unittest.IsolatedAsyncioTestCase):
    def test_command_is_registered_as_admin_only(self):
        source = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        plugin = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "ProactiveVirtualDailyPlugin")
        method = next(node for node in plugin.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "test_proactive")
        decorators = [ast.unparse(decorator) for decorator in method.decorator_list]
        self.assertIn("proactive_group.command('测试')", decorators)
        self.assertIn("filter.permission_type(filter.PermissionType.ADMIN)", decorators)

    def setUp(self):
        self.umo = "test:FriendMessage:42"
        self.now = datetime(2026, 7, 14, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        self.persona = SimpleNamespace(id="alice")
        self.plan = plan(availability="high")
        self.config = {
            "friend_settings": {
                "enable": True, "session_list": [self.umo], "daily_budget_min": 3,
                "daily_budget_max": 3, "daily_hard_max": 3, "cooldown_minutes": 120,
            },
            "group_settings": {
                "enable": True, "session_list": ["test:GroupMessage:42"],
                "daily_budget_min": 2, "daily_budget_max": 2, "daily_hard_max": 2,
            },
            "delivery_settings": {
                "max_unanswered": 3,
                "availability_probabilities": {"high": 1.0, "blocked": 0.0},
            },
        }
        self.plugin = command_harness_class()()
        self.plugin.storage = SimpleNamespace(sessions={}, save_sessions=AsyncMock())
        self.plugin.policy = ProactivePolicy(self.config, self.plugin.storage, self.now.tzinfo)
        self.plugin.delivery_locks = {}
        self.plugin._now = lambda: self.now
        self.plugin._agent_is_active = Mock(return_value=False)
        self.plugin._conversation_generation = Mock(return_value=4)
        self.plugin._ensure_plan_for_umo = AsyncMock(return_value=(self.persona, self.plan))
        self.plugin._deliver = AsyncMock(return_value=True)

    async def invoke(self, umo=None):
        event = SimpleNamespace(unified_msg_origin=umo or self.umo, plain_result=lambda value: value)
        return [item async for item in self.plugin.test_proactive(event)]

    async def test_subscribed_session_sends_and_consumes_real_budget(self):
        result = await self.invoke()
        self.assertIn("已发送", result[0])
        state = self.plugin.storage.sessions[self.umo]
        self.assertEqual((state.sent_count, state.unanswered_count), (1, 1))
        self.assertEqual(state.last_proactive_at, self.now.isoformat())
        self.plugin._deliver.assert_awaited_once_with(
            self.umo, self.persona, self.plan, "会话已经沉默了一段时间，想自然地重新联系", 0, 4,
        )
        self.plugin.storage.save_sessions.assert_awaited_once()
        self.assertIn("冷却", (await self.invoke())[0])
        self.assertEqual(state.sent_count, 1)

    async def test_group_uses_group_subscription_and_state(self):
        group = "test:GroupMessage:42"
        self.assertIn("已发送", (await self.invoke(group))[0])
        self.plugin._deliver.assert_awaited_once()
        self.assertEqual(self.plugin._deliver.await_args.args[0], group)
        self.assertEqual(self.plugin.storage.sessions[group].sent_count, 1)
        self.assertNotIn(self.umo, self.plugin.storage.sessions)

    async def test_unsubscribed_or_disabled_does_not_generate_plan(self):
        for umo in ("test:FriendMessage:99", "test:GroupMessage:99"):
            self.assertIn("订阅会话", (await self.invoke(umo))[0])
        self.config["friend_settings"]["enable"] = False
        self.assertIn("订阅会话", (await self.invoke())[0])
        self.plugin._ensure_plan_for_umo.assert_not_awaited()
        self.plugin._deliver.assert_not_awaited()

    async def test_real_delivery_targets_only_the_command_session(self):
        del self.plugin._deliver
        self.plugin.config = {"delivery_settings": {"proactive_timeline_context": False}}
        self.plugin._record_completed_personal_network_events = AsyncMock()
        self.plugin._personal_network_context = AsyncMock(return_value="")
        self.plugin._proactive_context_is_current = Mock(return_value=True)
        self.plugin.message_generator = SimpleNamespace(
            generate=AsyncMock(return_value="你好呀"), record_conversation=AsyncMock(return_value=True),
        )
        self.plugin.message_segmenter = SimpleNamespace(
            split=Mock(return_value=SimpleNamespace(
                segments=["你好", "呀"], mode="words", source_length=3, threshold=150, skipped_reason="",
            )),
            interval_for=Mock(return_value=0),
        )
        self.plugin.context = SimpleNamespace(send_message=AsyncMock(return_value=True))
        group = "test:GroupMessage:42"
        for target in (self.umo, group):
            self.plugin.context.send_message.reset_mock()
            self.plugin.message_generator.generate.reset_mock()
            self.plugin.message_generator.record_conversation.reset_mock()
            self.assertIn("已发送", (await self.invoke(target))[0])
            self.assertEqual(self.plugin.context.send_message.await_count, 2)
            self.assertEqual(
                [call.args[0] for call in self.plugin.context.send_message.await_args_list],
                [target, target],
            )
            self.plugin.message_generator.generate.assert_awaited_once()
            self.plugin.message_generator.record_conversation.assert_awaited_once()
            self.assertEqual(self.plugin.message_generator.generate.await_args.kwargs["umo"], target)
            self.assertEqual(self.plugin.message_generator.record_conversation.await_args.kwargs["umo"], target)

    async def test_only_command_session_is_attempted_and_other_states_unchanged(self):
        group = "test:GroupMessage:42"
        other_friend = "test:FriendMessage:77"
        other_group = "test:GroupMessage:88"
        self.config["friend_settings"]["session_list"].append(other_friend)
        self.config["group_settings"]["session_list"].append(other_group)
        for umo in (self.umo, group, other_friend, other_group):
            state = self.plugin.policy.ensure_state(umo, "alice", self.plan, self.now)
            state.unanswered_count = 1
        for target in (self.umo, group):
            before = {umo: state.to_dict() for umo, state in self.plugin.storage.sessions.items()}
            self.plugin._deliver.reset_mock()
            self.plugin._ensure_plan_for_umo.reset_mock()
            result = await self.invoke(target)
            self.assertIn("已发送", result[0])
            self.plugin._ensure_plan_for_umo.assert_awaited_once_with(target)
            self.plugin._deliver.assert_awaited_once()
            self.assertEqual(self.plugin._deliver.await_args.args[0], target)
            for umo, state in self.plugin.storage.sessions.items():
                if umo != target:
                    self.assertEqual(state.to_dict(), before[umo])
            self.assertEqual(self.plugin.storage.sessions[target].sent_count, before[target]["sent_count"] + 1)
            self.assertEqual(self.plugin.storage.sessions[target].unanswered_count, before[target]["unanswered_count"] + 1)

    async def test_budget_and_unanswered_limit_are_enforced(self):
        state = self.plugin.policy.ensure_state(self.umo, "alice", self.plan, self.now)
        state.sent_count = state.daily_budget
        self.assertIn("预算", (await self.invoke())[0])
        state.sent_count = 0
        state.unanswered_count = 3
        self.assertIn("未回复", (await self.invoke())[0])
        self.plugin._deliver.assert_not_awaited()

    async def test_sleep_and_unavailable_probability_are_enforced(self):
        self.plugin._ensure_plan_for_umo.return_value = (self.persona, plan(state="sleep", availability="high"))
        self.assertIn("睡眠", (await self.invoke())[0])
        self.plugin._ensure_plan_for_umo.return_value = (self.persona, plan(availability="blocked"))
        self.assertIn("可打扰概率", (await self.invoke())[0])
        self.plugin._deliver.assert_not_awaited()

    async def test_missing_schedule_and_active_agent_are_reported(self):
        self.plugin._ensure_plan_for_umo.return_value = (self.persona, replace(self.plan, timeline=()))
        self.assertIn("没有有效日程", (await self.invoke())[0])
        self.plugin._ensure_plan_for_umo.return_value = (self.persona, self.plan)
        self.plugin._agent_is_active.return_value = True
        self.assertIn("Agent", (await self.invoke())[0])
        self.plugin._deliver.assert_not_awaited()

    async def test_failed_or_discarded_delivery_does_not_consume_budget(self):
        self.plugin._deliver.return_value = False
        self.assertIn("会话状态发生变化", (await self.invoke())[0])
        state = self.plugin.storage.sessions[self.umo]
        self.assertEqual((state.sent_count, state.unanswered_count), (0, 0))
        self.plugin._deliver.side_effect = RuntimeError("delivery failed")
        self.assertIn("消息可能已经发出", (await self.invoke())[0])
        self.assertEqual((state.sent_count, state.unanswered_count), (0, 0))

    async def test_save_failure_reports_that_message_may_have_been_sent(self):
        self.plugin.storage.save_sessions.side_effect = OSError("save failed")
        self.assertIn("消息可能已经发出", (await self.invoke())[0])
        self.plugin._deliver.assert_awaited_once()
        state = self.plugin.storage.sessions[self.umo]
        self.assertEqual((state.sent_count, state.unanswered_count), (1, 1))

    async def test_concurrent_tests_are_serialized(self):
        results = await asyncio.gather(self.invoke(), self.invoke())
        self.assertEqual(sum("已发送" in result[0] for result in results), 1)
        self.assertEqual(sum("冷却" in result[0] for result in results), 1)
        self.assertEqual(self.plugin.storage.sessions[self.umo].sent_count, 1)

    async def test_cooldown_can_expire(self):
        state = self.plugin.policy.ensure_state(self.umo, "alice", self.plan, self.now)
        state.last_proactive_at = (self.now - timedelta(minutes=121)).isoformat()
        self.assertIn("已发送", (await self.invoke())[0])


if __name__ == "__main__":
    unittest.main()
