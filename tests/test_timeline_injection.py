import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from core.context_injection import SmartContextInjector
from core.timeline_injection import TimelineInjectionTracker, injection_probability, should_inject_timeline
from tests.test_context_injection import injection_settings, long_term, plan


class TimelineInjectionPolicyTests(unittest.TestCase):
    def test_modes_and_probability_boundaries(self):
        never = lambda: 0.0
        high = lambda: 0.999999
        self.assertTrue(should_inject_timeline("总是注入", 0, True, never))
        self.assertTrue(should_inject_timeline("仅第一次注入", 0, False, never))
        self.assertFalse(should_inject_timeline("仅第一次注入", 1, True, never))
        self.assertFalse(should_inject_timeline("随机注入", 0, False, never))
        self.assertTrue(should_inject_timeline("随机注入", 1, True, high))
        self.assertTrue(should_inject_timeline("随机注入", 0.25, True, lambda: 0.2499))
        self.assertFalse(should_inject_timeline("随机注入", 0.25, True, lambda: 0.25))
        self.assertTrue(should_inject_timeline("第一次+随机注入", 0, False, never))
        self.assertFalse(should_inject_timeline("第一次+随机注入", 0, True, never))
        self.assertTrue(should_inject_timeline("第一次+随机注入", 1, True, high))

    def test_invalid_probability_and_mode_are_rejected(self):
        for value in (-0.01, 1.01, 0.123, "nan", "inf", "invalid", None, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                injection_probability(value)
        with self.assertRaises(ValueError):
            should_inject_timeline("invalid", 0.5, False)
        with self.assertRaises(ValueError):
            should_inject_timeline("第一次+随机注入", 0.123, False)

    def test_settings_offer_four_modes_and_cent_precision(self):
        schema = json.loads(Path("_conf_schema.json").read_text(encoding="utf-8"))
        settings = schema["smart_context_injection"]["items"]
        self.assertEqual(settings["injection_mode"]["options"], [
            "总是注入", "仅第一次注入", "随机注入", "第一次+随机注入",
        ])
        self.assertEqual(settings["injection_mode"]["default"], "总是注入")
        self.assertEqual(settings["random_probability"]["slider"], {
            "min": 0, "max": 1, "step": 0.01,
        })
        self.assertEqual(settings["random_probability"]["default"], 0.5)


class TimelineInjectionTrackerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tracker = TimelineInjectionTracker(Path(self.temp.name))
        self.now = datetime(2026, 7, 15, 9, 30)
        self.plan = plan()
        self.long_term = long_term()
        self.umo = "test:GroupMessage:42"
        self.errors = Mock()
        self.injector = SmartContextInjector(injection_settings(injection_mode="仅第一次注入"))

    async def build(self, umo=None, now=None, user_text="你好", decisions=None, participant_context="", tracker=None, current_plan=None):
        return await (tracker or self.tracker).build(
            self.injector, umo or self.umo, current_plan or self.plan, now or self.now,
            self.long_term, user_text, participant_context,
            {} if decisions is None else decisions, self.errors,
        )

    async def test_group_shared_private_isolated_new_period_and_restart(self):
        first, _, _ = await self.build()
        second, _, _ = await self.build()
        self.assertIn("当前活动：自习", first)
        self.assertNotIn("当前活动", second)
        for umo in ("test:GroupMessage:43", "test:FriendMessage:1", "test:FriendMessage:2"):
            text, _, _ = await self.build(umo=umo)
            self.assertIn("当前活动：自习", text)
        next_period, _, _ = await self.build(now=datetime(2026, 7, 15, 13))
        self.assertIn("当前活动：午后安排", next_period)
        restored = TimelineInjectionTracker(Path(self.temp.name))
        await restored.load()
        after_restart, _, _ = await self.build(tracker=restored)
        self.assertNotIn("当前活动", after_restart)
        other_persona, _, _ = await self.build(current_plan=replace(self.plan, persona_id="bob"))
        self.assertIn("当前活动：自习", other_persona)
        other_date, _, _ = await self.build(current_plan=replace(self.plan, date="2026-07-16"), now=datetime(2026, 7, 16, 9, 30))
        self.assertIn("当前活动：自习", other_date)

    async def test_concurrent_group_messages_only_inject_once(self):
        results = await asyncio.gather(*(self.build() for _ in range(10)))
        self.assertEqual(sum("当前活动：自习" in text for text, _, _ in results), 1)

    async def test_other_modules_and_full_query_remain_available(self):
        await self.build()
        text, modules, _ = await self.build(user_text="完整日程 在干嘛 上课 穿什么", participant_context="参与人物：小明")
        self.assertNotIn("当前活动：自习", text)
        self.assertIn("参与人物：小明", text)
        self.assertIn("今日穿搭", text)
        self.assertIn("当前大时间表阶段", text)
        self.assertIn("get_virtual_daily_schedule", text)
        self.assertNotIn("base", modules)
        self.assertNotIn("schedule", modules)

    async def test_first_not_consumed_without_timeline_or_if_truncated(self):
        self.injector.settings["base_module_enable"] = False
        text, _, _ = await self.build(user_text="穿什么")
        self.assertIn("今日穿搭", text)
        self.assertFalse(self.tracker.contains(self.umo, self.plan, self.plan.timeline[1]))
        self.injector.settings["base_module_enable"] = True
        self.injector.settings["max_chars"] = 400
        truncated, _, _ = await self.build(participant_context="a" * 365)
        self.assertNotIn("时间：", truncated)
        self.assertFalse(self.tracker.contains(self.umo, self.plan, self.plan.timeline[1]))
        text, _, _ = await self.build()
        self.assertIn("当前活动：自习", text)

    async def test_same_event_reuses_decision_but_other_event_does_not(self):
        decisions = {}
        first, _, _ = await self.build(decisions=decisions)
        repeated, _, _ = await self.build(decisions=decisions)
        other, _, _ = await self.build()
        self.assertIn("当前活动", first)
        self.assertIn("当前活动", repeated)
        self.assertNotIn("当前活动", other)

    async def test_random_and_first_plus_random(self):
        self.injector.settings.update(injection_mode="随机注入", random_probability=0)
        text, _, _ = await self.build(user_text="穿什么")
        self.assertNotIn("当前活动", text)
        self.assertIn("今日穿搭", text)
        self.injector.settings["random_probability"] = 1
        text, _, _ = await self.build()
        self.assertIn("当前活动", text)
        self.injector.settings.update(injection_mode="第一次+随机注入", random_probability=0)
        fresh_umo = "test:GroupMessage:99"
        first, _, _ = await self.build(umo=fresh_umo)
        second, _, _ = await self.build(umo=fresh_umo)
        self.assertIn("当前活动", first)
        self.assertNotIn("当前活动", second)

    async def test_random_decision_is_reused_when_no_timeline_was_emitted(self):
        self.injector.settings.update(injection_mode="随机注入", random_probability=0.5, base_module_enable=False)
        decisions = {}
        with patch("core.timeline_injection.should_inject_timeline", return_value=True) as decide:
            first, _, _ = await self.build(user_text="你好", decisions=decisions)
            second, _, _ = await self.build(user_text="你好", decisions=decisions)
        self.assertEqual((first, second), ("", ""))
        decide.assert_called_once()
        self.assertFalse(self.tracker.contains(self.umo, self.plan, self.plan.timeline[1]))

    async def test_invalid_configuration_reported_and_other_modules_continue(self):
        self.injector.settings.update(injection_mode="随机注入", random_probability=0.123)
        text, _, _ = await self.build(user_text="穿什么")
        self.assertNotIn("当前活动", text)
        self.assertIn("今日穿搭", text)
        self.errors.assert_called_once()
        self.assertFalse(self.tracker.contains(self.umo, self.plan, self.plan.timeline[1]))

    async def test_save_failure_does_not_record_success(self):
        with patch.object(self.tracker.repo, "save", new=AsyncMock(side_effect=OSError("disk error"))):
            with self.assertRaises(OSError):
                await self.build()
        self.assertFalse(self.tracker.contains(self.umo, self.plan, self.plan.timeline[1]))
        text, _, _ = await self.build()
        self.assertIn("当前活动", text)

    async def test_corrupt_records_raise(self):
        self.tracker.repo.path.write_text(json.dumps({"records": {"session": {"alice": {"items": "bad"}}}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            await self.tracker.load()
