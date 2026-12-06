from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

from ai_client import AIClient, AIError
from database import Database
from event_log import log_event


WEEKDAY_NAMES = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]


def week_start_for(day: date) -> date:
    return day - timedelta(days=day.weekday())


def normalize(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def local_similarity(a: str, b: str) -> float:
    """A conservative lexical fallback; AI matching is preferred for semantic overlap."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    return max(seq, jac)


class Planner:
    def __init__(self, db: Database):
        self.db = db

    def _client(self) -> AIClient:
        return AIClient(self.db.get_settings())

    def _settings(self) -> dict[str, Any]:
        return self.db.get_settings()

    def generate_weekly(self, week_start: date, force: bool = False) -> dict[str, Any]:
        key = week_start.isoformat()
        existing = self.db.weekly_plan(key)
        if existing and not force:
            return existing

        settings = self._settings()
        days = max(1, min(7, int(settings.get("days_per_week", 7))))
        hours_per_day = max(0.25, float(settings.get("hours_per_day", 2.0)))
        budget = hours_per_day * days
        threshold = float(settings.get("covered_threshold", 90))
        # Re-evaluate the global coverage before selecting the next week's topics.
        coverage_result = self.refresh_global_coverage()
        completed_materials = self.db.completed_materials(limit=120)
        open_global = [x for x in self.db.global_tasks() if float(x["coverage_pct"]) < threshold][:40]
        if not open_global:
            if existing:
                return existing
            self.db.replace_weekly_plan(key, [])
            return self.db.weekly_plan(key) or {"week_start": key, "tasks": []}

        tasks_payload = [
            {"id": x["id"], "topic": x["text"], "already_covered_percent": round(float(x["coverage_pct"]), 1)}
            for x in open_global
        ]
        generated: list[dict[str, Any]] = []
        ai_error = None
        try:
            result = self._client().chat_json(
                """Ты составляешь реалистичный учебный план. Верни только JSON-объект, без Markdown.
Нельзя выдумывать global_id: используй только ID из входного списка. Планируй небольшую часть глобального плана, а не весь список.
Разбивай крупные темы на последовательные понятные подтемы. Не включай то, что уже покрыто почти полностью.
Обязательно учитывай completed_materials: не создавай повторно уже выполненные частичные действия. Для частично покрытой большой темы продолжай только с ещё не изученной части.
Суммарная оценка часов не должна превышать бюджет. Распредели темы по дням недели равномерно, day_slot: 0=понедельник, 1=вторник, ... .
Формат: {"items":[{"global_id":"точный ID","text":"короткая подтема","day_slot":0,"estimated_hours":0.5}]}.
Текст каждой подтемы должен быть самостоятельным и понятным.""",
                "Параметры недели:\n"
                f"Старт недели: {key}\nДней планирования: {days}\nЧасов в день: {hours_per_day}\n"
                f"Общий лимит часов: {budget}\nГлобальные темы по порядку:\n"
                + self._json(tasks_payload)
                + "\nУже выполненные учебные действия (не повторять):\n"
                + self._json([x["text"] for x in completed_materials]),
            )
            raw_items = result.get("items", []) if isinstance(result, dict) else result
            valid_ids = {x["id"] for x in open_global}
            used_hours = 0.0
            day_loads = [0.0] * days
            for row in raw_items if isinstance(raw_items, list) else []:
                if not isinstance(row, dict):
                    continue
                gid = str(row.get("global_id", ""))
                text = str(row.get("text", "")).strip()
                if gid not in valid_ids or not text:
                    continue
                try:
                    hours = max(0.1, min(hours_per_day, float(row.get("estimated_hours", 0.5))))
                    requested_slot = max(0, min(days - 1, int(row.get("day_slot", 0))))
                except (TypeError, ValueError):
                    continue
                if used_hours + hours > budget + 0.001:
                    break
                # Correct uneven model allocations so no day exceeds its hour limit.
                slots = sorted(range(days), key=lambda x: (x != requested_slot, day_loads[x]))
                slot = next((x for x in slots if day_loads[x] + hours <= hours_per_day + 0.001), None)
                if slot is None:
                    continue
                generated.append({"global_id": gid, "text": text, "day_slot": slot, "estimated_hours": hours})
                day_loads[slot] += hours
                used_hours += hours
        except Exception as exc:  # fallback keeps the application usable without a model
            ai_error = str(exc)

        if not generated:
            generated = self._fallback_week(open_global, days, budget, hours_per_day)
        self.db.replace_weekly_plan(key, generated)
        plan = self.db.weekly_plan(key) or {"week_start": key, "tasks": []}
        plan["ai_error"] = ai_error or coverage_result.get("ai_error")
        return plan

    def _fallback_week(self, open_global: list[dict[str, Any]], days: int, budget: float, hours_per_day: float) -> list[dict[str, Any]]:
        per_item = min(0.75, hours_per_day)
        daily_loads = [0.0] * days
        result = []
        for task in open_global:
            if sum(daily_loads) + per_item > budget + 0.001:
                break
            slot = next((i for i in sorted(range(days), key=lambda x: daily_loads[x])
                         if daily_loads[i] + per_item <= hours_per_day + 0.001), None)
            if slot is None:
                break
            result.append({
                "global_id": task["id"],
                "text": task["text"],
                "day_slot": slot,
                "estimated_hours": per_item,
            })
            daily_loads[slot] += per_item
        return result

    @staticmethod
    def _topic_prefix(parent_text: str) -> str:
        """Extract the recognizable subject from a global-plan row."""
        raw = str(parent_text).strip()
        parts = [part.strip() for part in re.split(r"[·|]", raw) if part.strip()]
        if len(parts) >= 3 and re.match(r"^\d{1,4}(?:\.\d{1,4})*$", parts[0]):
            return parts[1][:100]
        if len(parts) >= 2 and re.match(r"^\d{1,4}(?:\.\d{1,4})*$", parts[0]):
            return parts[1][:100]
        # Unnumbered rows often start with the language/system name.
        first = re.split(r"[.!?;]", raw, maxsplit=1)[0].strip()
        return (first or raw)[:100]

    def _hours_for_weekday(self, target_day: date, settings: dict[str, Any]) -> float:
        """Resolve an independent hour budget for Monday..Sunday."""
        default_hours = max(0.25, float(settings.get("hours_per_day", 2.0)))
        configured = settings.get("weekday_hours", [])
        try:
            if isinstance(configured, dict):
                value = configured.get(str(target_day.weekday()), configured.get(target_day.weekday(), default_hours))
            elif isinstance(configured, (list, tuple)) and len(configured) > target_day.weekday():
                value = configured[target_day.weekday()]
            else:
                value = default_hours
            return max(0.25, min(16.0, float(value)))
        except (TypeError, ValueError):
            return default_hours

    def generate_daily(
        self, target_day: date, force: bool = False, progress=None, recalculate: bool = False
    ) -> dict[str, Any]:
        """Analyze a small slice of global topics and decompose within strict daily limits."""
        day_key = target_day.isoformat()
        settings = self._settings()
        hours_per_day = self._hours_for_weekday(target_day, settings)
        threshold = float(settings.get("covered_threshold", 90))
        max_daily_tasks = max(4, min(100, int(settings.get("daily_min_tasks", 24))))
        max_subtasks_per_global = max(1, min(12, int(settings.get("daily_steps_per_global", 8))))
        source_limit = max(1, min(100, int(settings.get("daily_source_limit", 4))))

        existing = self.db.daily_plan(day_key)
        if existing is None or not existing.get("tasks"):
            overdue = self.db.overdue_daily_tasks(day_key)
            carried = [
                {"id": x["id"], "weekly_task_id": x.get("weekly_task_id"),
                 "global_task_id": x.get("global_task_id"), "text": x["text"],
                 "estimated_hours": x["estimated_hours"]}
                for x in overdue
            ]
            self.db.ensure_daily_plan_row(day_key)
            self.db.append_daily_tasks(day_key, carried)
            self.db.mark_rolled_forward([int(x["id"]) for x in overdue])
            existing = self.db.daily_plan(day_key) or {"tasks": []}

        trim_result = {
            "removed_count": 0, "removed_tasks": [], "remaining_count": len(existing.get("tasks", [])),
            "remaining_hours": 0.0, "completed_tasks_prevent_limit": False,
        }
        if recalculate:
            trim_result = self.db.trim_daily_plan_to_limits(day_key, max_daily_tasks, hours_per_day)
            existing = self.db.daily_plan(day_key) or {"date": day_key, "tasks": []}
            if trim_result["removed_count"]:
                log_event(
                    "manual daily recalculation removed excess tasks", date=day_key,
                    removed_count=trim_result["removed_count"], removed_tasks=trim_result["removed_tasks"],
                    remaining_count=trim_result["remaining_count"], remaining_hours=trim_result["remaining_hours"],
                    daily_task_limit=max_daily_tasks, daily_hours_limit=hours_per_day,
                )
                if progress:
                    progress(
                        f"Перерасчёт дня · удалено лишних невыполненных задач {trim_result['removed_count']} · "
                        f"осталось {trim_result['remaining_count']} задач · {trim_result['remaining_hours']:.2f} ч"
                    )
        current_tasks = existing.get("tasks", [])
        used_hours = sum(max(0.05, float(x.get("estimated_hours", 0.25))) for x in current_tasks)
        remaining_hours = max(0.0, hours_per_day - used_hours)
        remaining_slots = max(0, max_daily_tasks - len(current_tasks))
        # A forced scheduled cycle may append work, but never bypasses the hard caps.
        if remaining_slots <= 0 or remaining_hours < 0.05:
            if progress:
                progress(
                    f"Дневной лимит достигнут · задач {len(current_tasks)}/{max_daily_tasks} · "
                    f"часы {used_hours:.2f}/{hours_per_day:.2f} · новые действия не добавлены"
                )
            existing["added"] = 0
            existing["source_topics_checked"] = 0
            existing["source_topics_selected"] = 0
            existing["source_analysis"] = []
            existing["daily_hours_limit"] = hours_per_day
            existing["daily_task_limit"] = max_daily_tasks
            existing["remaining_hours"] = remaining_hours
            existing["remaining_slots"] = remaining_slots
            existing["calculation_status"] = (
                "daily_task_limit_reached" if remaining_slots <= 0 else "daily_hours_limit_reached"
            )
            existing["calculation_message"] = (
                f"Лимит задач достигнут: {len(current_tasks)}/{max_daily_tasks}."
                if remaining_slots <= 0 else
                f"Лимит часов исчерпан: занято {used_hours:.2f}/{hours_per_day:.2f} ч."
            )
            if trim_result["completed_tasks_prevent_limit"]:
                existing["calculation_message"] += " Выполненные задачи сохранены и не удалялись."
            existing["removed_excess_count"] = trim_result["removed_count"]
            log_event("daily calculation skipped: limits reached", date=day_key,
                      reason=existing["calculation_status"], task_count=len(current_tasks),
                      task_limit=max_daily_tasks, used_hours=round(used_hours, 3),
                      hours_limit=hours_per_day, remaining_hours=round(remaining_hours, 3))
            return existing

        parents_in_day = {str(x.get("global_task_id")) for x in current_tasks if x.get("global_task_id")}
        # SQL applies ORDER BY/LIMIT so the whole 600+ row list is not loaded or traversed.
        selected_sources = self.db.eligible_global_tasks(threshold, parents_in_day, source_limit)
        if not selected_sources:
            status = "no_eligible_global_topics"
            message = "Нет доступных глобальных тем ниже порога покрытия для добавления в день."
            if progress:
                progress(message)
            log_event("daily calculation skipped: no eligible topics", date=day_key,
                      coverage_threshold=threshold, excluded_parent_ids=sorted(parents_in_day),
                      source_limit=source_limit)
            existing.update({
                "added": 0, "source_topics_checked": 0, "source_topics_selected": 0,
                "daily_hours_limit": hours_per_day, "daily_task_limit": max_daily_tasks,
                "remaining_hours": remaining_hours, "remaining_slots": remaining_slots,
                "removed_excess_count": trim_result["removed_count"],
                "removed_excess_tasks": trim_result["removed_tasks"],
                "calculation_status": status, "calculation_message": message,
            })
            return existing
        generated: list[dict[str, Any]] = []
        ai_errors: list[str] = []
        completed_texts = [x["text"] for x in self.db.completed_materials(limit=150)]
        source_analysis: list[dict[str, Any]] = []
        client = self._client()
        topics_processed = 0

        log_event(
            "daily decomposition settings", date=day_key, weekday=target_day.weekday(),
            daily_hours_limit=hours_per_day, daily_task_limit=max_daily_tasks,
            daily_tasks_existing=len(current_tasks), existing_hours=round(used_hours, 2),
            remaining_hours=round(remaining_hours, 2), remaining_slots=remaining_slots,
            source_limit=source_limit, selected_sources=len(selected_sources),
            max_subtasks_per_global=max_subtasks_per_global,
            selected_global_ids=[str(x["id"]) for x in selected_sources],
        )
        if progress:
            progress(
                f"Дневной план · задач {len(current_tasks)}/{max_daily_tasks} · "
                f"занято {used_hours:.2f}/{hours_per_day:.2f} ч · доступно {remaining_hours:.2f} ч · "
                f"выбрано источников {len(selected_sources)} (не менее 4, если доступны)"
            )

        system_prompt = """Ты анализируешь одну глобальную учебную задачу и планируешь её освоение.
Сначала оцени всю задачу:
- difficulty (целое 1..5): 1 — простой знакомый материал и прямое действие; 2 — небольшая тема с парой связанных понятий;
  3 — несколько механизмов и самостоятельная практика; 4 — сложная тема с взаимосвязями, отладкой или несколькими этапами;
  5 — большая/абстрактная тема, интеграция нескольких систем или полноценный практический проект.
- estimated_total_hours — полные часы на освоение с чтением, практикой и проверкой понимания;
- subtasks_count — сколько небольших действий всего необходимо для полного освоения.
Оценивай реалистично, не занижай часы ради заполнения дневного списка.
Затем составь только ту часть конкретных действий, которую реально выполнить СЕГОДНЯ в переданном
лимите часов и свободных слотах списка. Количество daily_tasks выбери самостоятельно: не превышай
max_daily_tasks_available и max_subtasks_per_global. Сумма estimated_hours у daily_tasks не должна
превышать available_hours_today. Если полное освоение требует больше времени, верни только первые
логичные действия для сегодняшней сессии, не пытайся уместить весь материал в один день.
Каждое действие должно быть конкретным и проверяемым: изучить конкретный механизм, написать пример,
запустить код, измерить результат, сравнить поведение или ответить на контрольные вопросы.
Каждый text начинай с названия исходной темы и двоеточия. Не повторяй existing_child_steps и completed_materials.
Верни только JSON:
{"difficulty":3,"estimated_total_hours":6.5,"subtasks_count":9,
 "daily_tasks":[{"text":"ТЕМА: конкретное действие","estimated_hours":0.5}]}.
Не добавляй Markdown и никаких дополнительных ключей."""

        for parent_index, parent in enumerate(selected_sources, start=1):
            remaining_slots = max_daily_tasks - len(current_tasks) - len(generated)
            remaining_hours = hours_per_day - used_hours - sum(float(x["estimated_hours"]) for x in generated)
            if remaining_slots <= 0 or remaining_hours < 0.05:
                break
            topics_processed += 1
            topic = self._topic_prefix(parent["text"])
            prior_children = self.db.global_child_materials(str(parent["id"]))
            prior_texts = [x["text"] for x in prior_children]
            allowed_today = min(max_subtasks_per_global, remaining_slots)
            if progress:
                progress(
                    f"AI анализирует тему {parent_index}/{len(selected_sources)} · {topic} · "
                    f"задач {len(current_tasks) + len(generated)}/{max_daily_tasks} · "
                    f"свободно {remaining_hours:.2f} ч · слотов до {allowed_today}"
                )
            weekday_name = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"][target_day.weekday()]
            prompt = (
                f"Глобальная задача: {parent['text']}\n"
                f"ID глобальной задачи: {parent['id']}\n"
                f"Короткое название темы для начала дневных действий: {topic}\n"
                f"Сегодня: {target_day.isoformat()} ({weekday_name}).\n"
                f"Лимит часов на сегодня: {hours_per_day:.2f}; осталось: {remaining_hours:.2f}.\n"
                f"Свободных мест в дневном списке: {remaining_slots}. Максимум действий от этой темы сегодня: {allowed_today}.\n"
                "Предыдущий анализ этой глобальной темы (если есть):\n"
                + self._json({"difficulty": parent.get("difficulty"), "estimated_total_hours": parent.get("estimated_hours"),
                              "subtasks_count": parent.get("planned_subtasks")})
                + "\nСуществующие дочерние действия (не повторять):\n" + self._json(prior_texts)
                + "\nРанее изученные действия (не повторять):\n" + self._json(completed_texts[-80:])
            )
            added_for_parent = 0
            analysis_saved = False
            request_settings = {
                "provider": settings.get("provider"), "base_url": settings.get("base_url"),
                "model": settings.get("model"), "temperature": settings.get("temperature"),
                "thinking": settings.get("thinking"), "timeout": settings.get("timeout"),
                "max_tokens": settings.get("daily_max_tokens"), "weekday": weekday_name,
                "daily_hours_limit": hours_per_day, "remaining_hours": remaining_hours,
                "daily_task_limit": max_daily_tasks, "remaining_slots": remaining_slots,
                "max_subtasks_per_global": max_subtasks_per_global, "source_limit": source_limit,
            }
            log_event("daily AI prompt sent", date=day_key, parent_id=str(parent["id"]),
                      topic=topic, settings=request_settings,
                      system_prompt=system_prompt, user_prompt=prompt)
            if progress:
                progress(f"Отправлен AI-запрос · {topic} · настройки {self._json(request_settings)}")
            try:
                result = client.chat_json(system_prompt, prompt)
                if not isinstance(result, dict):
                    raise ValueError("AI вернул не JSON-объект анализа глобальной задачи")
                difficulty = max(1, min(5, int(result.get("difficulty", 3))))
                estimated_total = max(0.1, min(1000.0, float(result.get("estimated_total_hours", 1.0))))
                planned_subtasks = max(1, min(100, int(result.get("subtasks_count", 1))))
                self.db.update_global_task_analysis(str(parent["id"]), difficulty, estimated_total, planned_subtasks)
                analysis_saved = True
                source_analysis.append({
                    "global_id": str(parent["id"]), "topic": topic, "difficulty": difficulty,
                    "estimated_total_hours": estimated_total, "planned_subtasks": planned_subtasks,
                })
                daily_rows = result.get("daily_tasks", [])
                if not isinstance(daily_rows, list):
                    raise ValueError("Поле daily_tasks должно быть массивом")
                log_event(
                    "daily decomposition AI analysis", date=day_key, parent_id=str(parent["id"]),
                    topic=topic, difficulty=difficulty, estimated_total_hours=estimated_total,
                    planned_subtasks=planned_subtasks, returned_daily_tasks=len(daily_rows),
                    available_hours=round(remaining_hours, 2), available_slots=remaining_slots,
                    answer=self._json(result)[:5000],
                )
                if progress:
                    progress(
                        f"AI оценка · {topic} · сложность {difficulty}/5 · всего {estimated_total:.1f} ч · "
                        f"примерно {planned_subtasks} подзадач · сегодня предложено {len(daily_rows)} · "
                        f"ответ: {self._json(result)[:700]}"
                    )
                for row in daily_rows[:allowed_today]:
                    if not isinstance(row, dict):
                        continue
                    raw_text = str(row.get("text", "")).strip()
                    if not raw_text:
                        continue
                    text = raw_text if raw_text.casefold().startswith(topic.casefold()) else f"{topic}: {raw_text}"
                    same_parent = [
                        x["text"] for x in generated if str(x.get("global_task_id")) == str(parent["id"])
                    ]
                    if any(local_similarity(text, old) >= 0.9 for old in prior_texts + same_parent):
                        continue
                    free_hours = hours_per_day - used_hours - sum(float(x["estimated_hours"]) for x in generated)
                    if free_hours < 0.05 or len(current_tasks) + len(generated) >= max_daily_tasks:
                        break
                    try:
                        estimate = float(row.get("estimated_hours", estimated_total / planned_subtasks))
                    except (TypeError, ValueError):
                        estimate = estimated_total / planned_subtasks
                    estimate = max(0.05, estimate)
                    # Reject an action that does not fit; never silently exceed today's budget.
                    if estimate > free_hours + 0.001:
                        continue
                    generated.append({
                        "global_task_id": str(parent["id"]), "text": text,
                        "estimated_hours": estimate,
                    })
                    added_for_parent += 1
                if added_for_parent == 0:
                    if not daily_rows:
                        ai_errors.append(f"AI вернул пустой список дневных действий для темы: {topic}")
                    else:
                        ai_errors.append(f"AI не предложил действия, помещающиеся в текущие лимиты: {topic}")
                    free_hours = hours_per_day - used_hours - sum(float(x["estimated_hours"]) for x in generated)
                    fallback_text = f"{topic}: разобрать основные понятия и выполнить один небольшой практический пример"
                    if (free_hours >= 0.05 and len(current_tasks) + len(generated) < max_daily_tasks
                            and not any(local_similarity(fallback_text, old) >= 0.9 for old in prior_texts)):
                        generated.append({
                            "global_task_id": str(parent["id"]),
                            "text": fallback_text,
                            "estimated_hours": min(0.25, free_hours),
                        })
                        added_for_parent = 1
            except Exception as exc:
                ai_errors.append(str(exc))
                log_event("daily decomposition AI error", date=day_key, parent_id=str(parent["id"]), error=str(exc))
                if progress:
                    progress(f"Ошибка AI · {topic} · {exc}")
                # Conservative local fallback; still respects both task and time caps.
                free_hours = hours_per_day - used_hours - sum(float(x["estimated_hours"]) for x in generated)
                if free_hours >= 0.05 and len(current_tasks) + len(generated) < max_daily_tasks:
                    generated.append({
                        "global_task_id": str(parent["id"]),
                        "text": f"{topic}: разобрать основные понятия и выполнить один небольшой практический пример",
                        "estimated_hours": min(0.25, free_hours),
                    })
                if not analysis_saved:
                    self.db.update_global_task_analysis(str(parent["id"]), 3, 1.0, 4)
                    source_analysis.append({
                        "global_id": str(parent["id"]), "topic": topic, "difficulty": 3,
                        "estimated_total_hours": 1.0, "planned_subtasks": 4,
                    })
            if progress:
                done_count = len(current_tasks) + len(generated)
                done_hours = used_hours + sum(float(x["estimated_hours"]) for x in generated)
                progress(
                    f"Тема {parent_index}/{len(selected_sources)} завершена · добавлено по теме {added_for_parent} · "
                    f"дневной список {done_count}/{max_daily_tasks} · {done_hours:.2f}/{hours_per_day:.2f} ч"
                )

        if generated:
            self.db.append_daily_tasks(day_key, generated)
        self.db.refresh_child_coverage()
        plan = self.db.daily_plan(day_key) or {"date": day_key, "tasks": []}
        plan["ai_error"] = "; ".join(ai_errors) if ai_errors else None
        plan["added"] = len(generated)
        plan["source_topics_checked"] = topics_processed
        plan["source_topics_selected"] = len(selected_sources)
        plan["source_analysis"] = source_analysis
        plan["daily_hours_limit"] = hours_per_day
        plan["daily_task_limit"] = max_daily_tasks
        plan["remaining_hours"] = max(0.0, hours_per_day - used_hours - sum(float(x["estimated_hours"]) for x in generated))
        plan["remaining_slots"] = max(0, max_daily_tasks - len(current_tasks) - len(generated))
        plan["removed_excess_count"] = trim_result["removed_count"]
        plan["removed_excess_tasks"] = trim_result["removed_tasks"]
        plan["calculation_status"] = "tasks_added" if generated else "no_tasks_fit_remaining_limits"
        plan["calculation_message"] = (
            f"Добавлено {len(generated)} задач. Остаток: {plan['remaining_slots']} слотов и "
            f"{plan['remaining_hours']:.2f} ч."
            if generated else
            f"AI не предложил действия в остатке {remaining_hours:.2f} ч / {remaining_slots} слотов; "
            "дневные ограничения не превышены."
        )
        return plan

    def _weekly_task_ids_with_daily_history(self, weekly_tasks: list[dict[str, Any]]) -> set[int]:
        ids = [int(x["id"]) for x in weekly_tasks]
        if not ids:
            return set()
        placeholders = ",".join("?" for _ in ids)
        with self.db.connection() as con:
            rows = con.execute(
                f"SELECT DISTINCT weekly_task_id FROM daily_tasks WHERE weekly_task_id IN ({placeholders})",
                ids,
            ).fetchall()
        return {int(x[0]) for x in rows if x[0] is not None}

    @staticmethod
    def _fallback_day(tasks: list[dict[str, Any]], budget: float) -> list[dict[str, Any]]:
        if not tasks:
            return []
        result = []
        used = 0.0
        for item in tasks:
            if used >= budget:
                break
            hours = min(max(0.25, float(item.get("estimated_hours", 0.5))), budget - used)
            result.append({
                "weekly_task_id": int(item["id"]),
                "text": str(item["text"]),
                "estimated_hours": max(0.05, hours),
            })
            used += hours
        return result

    def intelligent_import(self, tasks: list[str], progress=None) -> dict[str, Any]:
        """Local lexical shortlist + batched, optionally parallel semantic AI comparison."""
        incoming = [str(value).strip() for value in tasks if str(value).strip()]
        existing = self.db.global_tasks()
        added = duplicates = processed = comparisons = 0
        ai_error = None
        total = len(incoming)
        settings = self._settings()
        mode = str(settings.get("compare_mode", "balanced"))
        configured_candidates = max(5, min(50, int(settings.get("compare_candidates", 10))))
        candidate_limit = configured_candidates
        batch_size = max(1, min(10, int(settings.get("compare_batch_size", 3))))
        parallel = max(1, min(4, int(settings.get("compare_parallel", 2))))
        max_tokens = max(128, min(2048, int(settings.get("compare_max_tokens", 384))))
        thinking = bool(settings.get("compare_thinking", False))
        ai_settings = dict(settings)
        compare_timeout = max(30, min(300, int(settings.get("compare_timeout", 120))))
        ai_settings.update({"thinking": thinking, "max_tokens": max_tokens, "timeout": compare_timeout})
        client = self._client()
        if isinstance(client, AIClient):
            client.settings = ai_settings
            client.max_tokens = max_tokens
            client.timeout = int(ai_settings["timeout"])
        system_prompt = """Ты сравниваешь одну новую учебную задачу с набором существующих. Сравнивай смысл, не только слова.
Считай пересечением дублирующее содержание, если одна задача уже покрывает другую или они описывают один и тот же конкретный материал/навык.
Разные дополняющие разделы одной большой темы не являются пересечением. Верни только JSON:
{"overlap_ids":["ID существующей задачи"],"reasons":[{"id":"ID","reason":"кратко"}]}.
В overlap_ids включай только реальные ID из кандидатов. Если совпадений нет, верни пустой массив."""
        log_event("intelligent import settings", mode=mode, candidates=candidate_limit,
                  batch_size=batch_size, parallel=parallel, thinking=thinking, max_tokens=max_tokens,
                  timeout=compare_timeout,
                  model=settings.get("model"), temperature=settings.get("temperature"))

        def compare_batch(candidate: str, incoming_index: int, batch_index: int, batch: list[dict[str, Any]]):
            payload = [{"id": str(row["id"]), "text": str(row["text"]),
                        "local_similarity": round(local_similarity(candidate, str(row["text"])), 3)}
                       for row in batch]
            prompt = (
                f"Новая задача CSV ({incoming_index}/{total}):\n{candidate}\n\n"
                f"Пакет кандидатов {batch_index}:\n{self._json(payload)}\n"
                "Проверь пересечение новой задачи с каждым кандидатом."
            )
            result = client.chat_json(system_prompt, prompt)
            if not isinstance(result, dict):
                raise ValueError("Модель вернула не JSON-объект при сравнении")
            overlaps = result.get("overlap_ids", [])
            if not isinstance(overlaps, list):
                raise ValueError("В ответе AI поле overlap_ids должно быть массивом")
            allowed = {str(row["id"]) for row in batch}
            overlap_ids = {str(x) for x in overlaps if str(x) in allowed}
            log_event("intelligent comparison response", csv_index=incoming_index, batch=batch_index,
                      candidates=[str(x["id"]) for x in batch], overlap_ids=sorted(overlap_ids),
                      answer=self._json(result)[:1800])
            return overlap_ids, result

        try:
            for incoming_index, candidate in enumerate(incoming, start=1):
                if not existing:
                    self.db.import_global_tasks([candidate], replace=False)
                    existing = self.db.global_tasks()
                    added += 1
                    processed += 1
                    continue
                # Keep only the most promising local candidates; AI still decides overlap.
                ranked = sorted(existing, key=lambda row: local_similarity(candidate, str(row["text"])), reverse=True)
                shortlist = ranked[:candidate_limit]
                batches = [shortlist[i:i + batch_size] for i in range(0, len(shortlist), batch_size)]
                if progress:
                    progress(
                        f"AI-сравнение · режим {mode} · CSV {incoming_index}/{total} · "
                        f"кандидатов {len(shortlist)}/{len(existing)} · пакетов {len(batches)} · "
                        f"параллельно {parallel} · thinking {'вкл' if thinking else 'выкл'}"
                    )
                overlaps: set[str] = set()
                with ThreadPoolExecutor(max_workers=parallel) as pool:
                    futures = {
                        pool.submit(compare_batch, candidate, incoming_index, batch_index, batch): (batch_index, batch)
                        for batch_index, batch in enumerate(batches, start=1)
                    }
                    completed_batches = 0
                    for future in as_completed(futures):
                        batch_index, batch = futures[future]
                        found, answer = future.result()
                        overlaps.update(found)
                        comparisons += len(batch)
                        completed_batches += 1
                        if progress:
                            response_summary = self._json(answer)[:320]
                            progress(
                                f"CSV {incoming_index}/{total} · пакет {completed_batches}/{len(batches)} · "
                                f"проверено кандидатов {comparisons} · совпадений {len(overlaps)} · "
                                f"ответ AI: {response_summary}"
                            )
                if overlaps:
                    duplicates += 1
                    log_event("intelligent import skipped", csv_index=incoming_index,
                              overlap_ids=sorted(overlaps), candidate=candidate[:500])
                else:
                    inserted = self.db.import_global_tasks([candidate], replace=False)
                    if inserted:
                        added += inserted
                        existing = self.db.global_tasks()
                    else:
                        duplicates += 1
                processed += 1
                if progress:
                    progress(
                        f"Импорт CSV · добавлено {added} · пропущено {duplicates} · "
                        f"обработано {processed}/{total} · осталось {total - processed}"
                    )
        except Exception as exc:
            ai_error = str(exc)
            log_event("intelligent import stopped", processed=processed, remaining=total - processed, error=ai_error)
        return {
            "added": added, "duplicates": duplicates, "processed": processed,
            "remaining": total - processed, "comparisons": comparisons, "ai_error": ai_error,
            "settings": {"mode": mode, "candidates": candidate_limit, "batch_size": batch_size,
                         "parallel": parallel, "thinking": thinking, "max_tokens": max_tokens,
                         "timeout": compare_timeout},
        }

    def refresh_global_coverage(self) -> dict[str, Any]:
        self.db.refresh_child_coverage()
        # Once a topic has decomposed children, their explicit completion IDs are
        # the source of truth. Semantic AI coverage is used for not-yet-decomposed rows.
        settings = self._settings()
        if not bool(settings.get("ai_task_check_enabled", True)):
            return {"updated": 0, "ai_error": None, "ai_disabled": True}
        global_tasks = [x for x in self.db.global_tasks() if not str(x.get("child_task_ids") or "").strip()]
        completed = self.db.completed_materials(limit=150)
        if not global_tasks or not completed:
            return {"updated": 0, "ai_error": None}
        updates: dict[str, float] = {}
        ai_error = None
        # Keep prompts bounded while allowing many global rows.
        for start in range(0, len(global_tasks), 12):
            batch = global_tasks[start:start + 12]
            try:
                result = self._client().chat_json(
                    """Ты оцениваешь покрытие учебного плана. Сравнивай смысл, а не только одинаковые слова.
Материалы в completed_materials действительно изучены. Для каждой глобальной темы оцени процент покрытия от 0 до 100.
0 = почти не изучено, 50 = изучена значимая часть, 90-100 = тема практически полностью покрыта.
Не делай вывод о покрытии только по похожему названию. Верни только JSON: {"coverage":[{"global_id":"ID","coverage_pct":0}]}.
Используй только переданные ID.""",
                    "Глобальные темы:\n" + self._json([{"global_id": x["id"], "topic": x["text"]} for x in batch])
                    + "\nВыполненные учебные материалы:\n"
                    + self._json([x["text"] for x in completed]),
                )
                rows = result.get("coverage", []) if isinstance(result, dict) else result
                for row in rows if isinstance(rows, list) else []:
                    if isinstance(row, dict) and str(row.get("global_id")) in {x["id"] for x in batch}:
                        try:
                            updates[str(row["global_id"])] = max(0, min(100, float(row.get("coverage_pct", 0))))
                        except (TypeError, ValueError):
                            pass
            except Exception as exc:
                ai_error = str(exc)
                for item in batch:
                    best = max((local_similarity(item["text"], x["text"]) for x in completed), default=0.0)
                    # Lexical fallback is intentionally cautious.
                    updates[item["id"]] = max(float(item["coverage_pct"]), min(85.0, best * 100.0))
        self.db.update_global_coverage(updates)
        return {"updated": len(updates), "ai_error": ai_error}

    def refresh_penalties(self, count_uncompleted: bool = True) -> dict[str, Any]:
        """Update penalty counters (optionally) and immediately re-check mastered penalties.

        Daily scheduled runs count unfinished tasks. A live task toggle must only
        re-evaluate readiness; it must not penalize all the other tasks still in
        progress for the current day.
        """
        count_date = date.today().isoformat()
        missed = self.db.uncompleted_daily_tasks_for_date(count_date) if count_uncompleted else []
        existing_all = self.db.penalty_tasks(include_ready=True)
        match_threshold = float(self._settings().get("semantic_match_threshold", 75)) / 100.0
        updated_count = 0
        for item in missed:
            match = next((x for x in existing_all if local_similarity(item["text"], x["text"]) >= match_threshold), None)
            if match:
                if self.db.increment_penalty_for_day(int(match["id"]), int(item["id"]), count_date):
                    updated_count += 1
            else:
                pid = self.db.add_or_refresh_penalty(item["text"], int(item["id"]), count_date)
                if pid:
                    updated_count += 1
                    existing_all.append({"id": pid, "text": item["text"], "not_completed_count": 1,
                                         "not_completed_ready": 0})

        pending_penalties = self.db.penalty_tasks(include_ready=False)
        if not pending_penalties:
            return {"updated": updated_count, "ready": 0, "ai_error": None,
                    "counted_uncompleted": count_uncompleted}
        if not bool(self._settings().get("ai_task_check_enabled", True)):
            return {"updated": updated_count, "ready": 0, "ai_error": None, "ai_disabled": True}
        completed = self.db.completed_materials(limit=250)
        ready_ids: set[int] = set()
        ai_error = None
        try:
            result = self._client().chat_json(
                """Ты проверяешь, не было ли содержание штрафной задачи уже освоено.
Для каждого penalty_id оцени смысловое покрытие материалами completed_materials.
Если покрытие не менее заданного порога — добавь ID в ready с оценкой coverage_pct.
Не отмечай ready по одной лишь тематической близости. Счётчики повторения здесь не меняй:
они уже увеличены по факту невыполнения дневной задачи за конкретный день.
Верни только JSON: {"ready":[{"penalty_id":1,"coverage_pct":95}]}.
""",
                f"Порог готовности: {float(self._settings().get('covered_threshold', 90))}%\n"
                "Список штрафных задач:\n"
                + self._json([{"penalty_id": x["id"], "text": x["text"],
                               "not_completed_count": x["not_completed_count"]} for x in pending_penalties])
                + "\nУже изученные материалы:\n" + self._json([x["text"] for x in completed]),
            )
            if isinstance(result, dict):
                for row in result.get("ready", []):
                    if isinstance(row, dict):
                        try:
                            if float(row.get("coverage_pct", 0)) >= float(self._settings().get("covered_threshold", 90)):
                                ready_ids.add(int(row["penalty_id"]))
                        except (TypeError, ValueError, KeyError):
                            continue
        except Exception as exc:
            ai_error = str(exc)
            ready_threshold = float(self._settings().get("covered_threshold", 90)) / 100.0
            for penalty in pending_penalties:
                if any(local_similarity(penalty["text"], item["text"]) >= ready_threshold for item in completed):
                    ready_ids.add(int(penalty["id"]))

        for pid in ready_ids:
            self.db.set_penalty_ready(pid, True)
        return {"updated": updated_count, "ready": len(ready_ids), "ai_error": ai_error,
                "counted_uncompleted": count_uncompleted}

    @staticmethod
    def _json(value: Any) -> str:
        import json
        return json.dumps(value, ensure_ascii=False, indent=2)
