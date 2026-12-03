from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, TypedDict

from .context_injection import SmartContextInjector
from .models import DailyPlan, TimelineItem
from .storage import JsonRepository
from .utils import timeline_item_at


class TimelineRecord(TypedDict):
    date: str
    items: list[str]


class TimelineInjectionTracker:
    def __init__(self, data_dir: Path) -> None:
        self.repo = JsonRepository(data_dir / "timeline_injections.json", {})
        self.lock = asyncio.Lock()
        self.records: dict[str, dict[str, TimelineRecord]] = {}

    async def load(self) -> None:
        if not self.repo.path.exists():
            return
        content = await asyncio.to_thread(self.repo.path.read_text, encoding="utf-8")
        value = json.loads(content)
        if not isinstance(value, dict) or not isinstance(value.get("records"), dict):
            raise ValueError("invalid timeline injection records")
        records: dict[str, dict[str, TimelineRecord]] = {}
        for umo, personas in value["records"].items():
            if not isinstance(umo, str) or not isinstance(personas, dict):
                raise ValueError("invalid timeline injection session")
            records[umo] = {}
            for persona, record in personas.items():
                if (
                    not isinstance(persona, str)
                    or not isinstance(record, dict)
                    or not isinstance(record.get("date"), str)
                    or not isinstance(record.get("items"), list)
                    or not all(isinstance(item, str) for item in record["items"])
                ):
                    raise ValueError("invalid timeline injection record")
                records[umo][persona] = {"date": record["date"], "items": record["items"]}
        self.records = records

    @staticmethod
    def item_key(item: TimelineItem) -> str:
        return json.dumps([item.id, item.start, item.end], ensure_ascii=False)

    def contains(self, umo: str, plan: DailyPlan, item: TimelineItem) -> bool:
        record = self.records.get(umo, {}).get(plan.persona_id)
        return bool(record and record["date"] == plan.date and self.item_key(item) in record["items"])

    async def record(self, umo: str, plan: DailyPlan, item: TimelineItem) -> None:
        if self.contains(umo, plan, item):
            return
        sessions = {key: dict(value) for key, value in self.records.items()}
        personas = sessions.setdefault(umo, {})
        previous = personas.get(plan.persona_id)
        items = list(previous["items"]) if previous and previous["date"] == plan.date else []
        items.append(self.item_key(item))
        personas[plan.persona_id] = {"date": plan.date, "items": items}
        await self.repo.save({"schema_version": 1, "records": sessions})
        self.records = sessions

    async def build(
        self,
        injector: SmartContextInjector,
        umo: str,
        plan: DailyPlan,
        now: datetime,
        long_term: Any,
        user_text: str,
        participant_context: str,
        decisions: dict[tuple[str, ...], bool],
        report_error: Callable[[str], None],
    ) -> tuple[str, tuple[str, ...], int]:
        async with self.lock:
            current = timeline_item_at(plan, now)
            mode = injector.settings.get("injection_mode", "总是注入")
            include_timeline = True
            decision_key = None
            cache_without_timeline = False
            if current:
                probability = injector.settings.get("random_probability", 0.5)
                decision_key = (
                    plan.persona_id, plan.date, self.item_key(current),
                    str(mode), str(probability),
                )
                if decision_key in decisions:
                    include_timeline = decisions[decision_key]
                else:
                    already_injected = self.contains(umo, plan, current)
                    cache_without_timeline = mode == "随机注入" or (
                        mode == "第一次+随机注入" and already_injected
                    )
                    try:
                        include_timeline = should_inject_timeline(
                            mode, probability, already_injected,
                        )
                    except ValueError as exc:
                        report_error(str(exc))
                        include_timeline = False
            injection, modules, limit = injector.build_details(
                plan, now, long_term, user_text,
                participant_context=participant_context,
                include_timeline=include_timeline,
            )
            timeline_injected = bool(
                current
                and include_timeline
                and ("base" in modules or "schedule" in modules)
                and injector._base_section(plan, now, current) in injection
            )
            if (
                current and include_timeline and not timeline_injected
                and ("base" in modules or "schedule" in modules)
                and mode in ("仅第一次注入", "第一次+随机注入")
            ):
                injection, modules, limit = injector.build_details(
                    plan, now, long_term, user_text,
                    participant_context=participant_context,
                    include_timeline=False,
                )
            if timeline_injected:
                await self.record(umo, plan, current)
            if decision_key is not None and (
                not include_timeline or timeline_injected or cache_without_timeline
            ):
                decisions[decision_key] = include_timeline
            return injection, modules, limit


def injection_probability(value: object) -> float:
    try:
        probability = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("随机注入概率必须是 0 到 1 之间、最多两位小数的数字") from None
    if not probability.is_finite() or not 0 <= probability <= 1 or probability.as_tuple().exponent < -2:
        raise ValueError("随机注入概率必须是 0 到 1 之间、最多两位小数的数字")
    return float(probability)


def should_inject_timeline(
    mode: str,
    probability: object,
    already_injected: bool,
    random_value: Callable[[], float] = random.random,
) -> bool:
    if mode == "总是注入":
        return True
    if mode == "仅第一次注入":
        return not already_injected
    if mode in ("随机注入", "第一次+随机注入"):
        chance = injection_probability(probability)
        if mode == "第一次+随机注入" and not already_injected:
            return True
        return random_value() < chance
    raise ValueError(f"未知智能注入方式：{mode}")
