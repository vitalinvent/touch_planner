from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import json
from difflib import SequenceMatcher
from typing import Any

from ai_client import AIClient, AIError
from database import Database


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

    def generate_daily(self, target_day: date, force: bool = False, progress=None) -> dict[str, Any]:
        """Append AI-decomposed children to the daily plan without replacing marks."""
        day_key = target_day.isoformat()
        settings = self._settings()
        hours_per_day = max(0.25, float(settings.get("hours_per_day", 2.0)))
        threshold = float(settings.get("covered_threshold", 90))
        minimum = max(1, int(settings.get("daily_min_tasks", 24)))
        steps_per_global = max(1, min(8, int(settings.get("daily_steps_per_global", 2))))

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

        current_tasks = existing.get("tasks", [])
        if len(current_tasks) >= minimum and not force:
            return existing
        used_hours = sum(max(0.05, float(x.get("estimated_hours", 0.25))) for x in current_tasks)
        available_hours = max(0.0, hours_per_day - used_hours)
        if len(current_tasks) >= minimum or available_hours <= 0.001:
            return existing

        parents_in_day = {str(x.get("global_task_id")) for x in current_tasks if x.get("global_task_id")}
        global_tasks = [
            x for x in self.db.global_tasks()
            if float(x.get("coverage_pct", 0)) < threshold and str(x["id"]) not in parents_in_day
        ]
        generated: list[dict[str, Any]] = []
        ai_errors: list[str] = []
        completed_texts = [x["text"] for x in self.db.completed_materials(limit=150)]
        needed = max(0, minimum - len(current_tasks))

        # Query the model once per global topic, not with a large undifferentiated batch.
        for parent_index, parent in enumerate(global_tasks, start=1):
            if len(generated) >= needed or available_hours - sum(x["estimated_hours"] for x in generated) <= 0.001:
                break
            if progress:
                progress(
                    f"Декомпозиция дня: добавлено {len(generated)}/{needed} · "
                    f"глобальная тема {parent_index}/{len(global_tasks)}"
                )
            parent_generated_before = len(generated)
            prior_children = self.db.global_child_materials(str(parent["id"]))
            prior_texts = [x["text"] for x in prior_children]
            remaining = needed - len(generated)
            requested_steps = min(steps_per_global, remaining)
            per_step_budget = max(0.05, available_hours / max(1, remaining))
            prompt = (
                f"Глобальная задача: {parent['text']}\n"
                f"ID глобальной задачи: {parent['id']}\n"
                f"Создай {requested_steps} отдельных небольших дневных шага.\n"
                f"Остаток времени на день: {available_hours:.2f} часа.\n"
                f"Ориентир на один шаг: до {per_step_budget:.2f} часа.\n"
                "Уже созданные дочерние шаги (не повторять):\n"
                + self._json(prior_texts)
                + "\nУже изученные материалы (не повторять):\n"
                + self._json(completed_texts[-80:])
            )
            try:
                result = self._client().chat_json(
                    """Ты декомпозируешь ОДНУ глобальную учебную задачу на конкретные действия.
Верни только JSON без Markdown: {"tasks":[{"text":"короткий конкретный шаг","estimated_hours":0.1}]}.
Создай указанное число небольших, проверяемых шагов: прочитать небольшой раздел, разобраться с конкретным механизмом, написать или запустить пример, проверить результат, ответить на контрольные вопросы.
Не пиши общие формулировки вроде «изучить тему». Не повторяй существующие дочерние шаги и изученные материалы. Все шаги должны относиться только к переданной глобальной задаче. Учитывай доступные часы и оценивай короткие действия реалистично.""",
                    prompt,
                )
                rows = result.get("tasks", []) if isinstance(result, dict) else result
                accepted = 0
                for row in rows if isinstance(rows, list) else []:
                    if not isinstance(row, dict):
                        continue
                    text = str(row.get("text", "")).strip()
                    if not text:
                        continue
                    try:
                        estimate = float(row.get("estimated_hours", per_step_budget))
                    except (TypeError, ValueError):
                        estimate = per_step_budget
                    estimate = max(0.05, min(1.0, estimate, per_step_budget * 1.5))
                    if any(local_similarity(text, x) >= 0.88 for x in prior_texts + [y["text"] for y in generated]):
                        continue
                    free = available_hours - sum(x["estimated_hours"] for x in generated)
                    if free < 0.05:
                        break
                    estimate = min(estimate, free)
                    generated.append({"global_task_id": str(parent["id"]), "text": text, "estimated_hours": estimate})
                    accepted += 1
                    if accepted >= requested_steps or len(generated) >= needed:
                        break
            except Exception as exc:
                ai_errors.append(str(exc))

            # Fill any missing steps with distinct local actions if the model returns too few.
            created_for_parent = len(generated) - parent_generated_before
            if created_for_parent < requested_steps:
                fallback_steps = [
                    f"Разобрать основные понятия и определения: {parent['text']}",
                    f"Выполнить практический пример и проверить результат: {parent['text']}",
                    f"Составить краткий конспект и ответить на контрольные вопросы: {parent['text']}",
                    f"Найти типичные ошибки и объяснить, как их избежать: {parent['text']}",
                    f"Ответить без подсказок на вопросы по теме: {parent['text']}",
                    f"Повторить ключевой механизм по собственной схеме: {parent['text']}",
                ]
                for text in fallback_steps:
                    if created_for_parent >= requested_steps or len(generated) >= needed:
                        break
                    free = available_hours - sum(x["estimated_hours"] for x in generated)
                    if free < 0.05:
                        break
                    if any(local_similarity(text, x) >= 0.88 for x in prior_texts + [y["text"] for y in generated]):
                        continue
                    estimate = min(per_step_budget, free)
                    generated.append({"global_task_id": str(parent["id"]), "text": text, "estimated_hours": estimate})
                    created_for_parent += 1
            if progress:
                progress(
                    f"Декомпозиция дня: добавлено {len(generated)}/{needed} · "
                    f"завершена тема {parent_index}/{len(global_tasks)}"
                )

        if generated:
            self.db.append_daily_tasks(day_key, generated)
        self.db.refresh_child_coverage()
        plan = self.db.daily_plan(day_key) or {"date": day_key, "tasks": []}
        plan["ai_error"] = "; ".join(ai_errors) if ai_errors else None
        plan["added"] = len(generated)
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
        """Append CSV tasks not semantically covered by existing or earlier CSV rows.

        Candidate retrieval is local and inexpensive. The model makes the final
        semantic decision for a batch of incoming rows. Independent batches may
        be evaluated concurrently; rows are inserted in original CSV order.
        """
        incoming = [str(value).strip() for value in tasks if str(value).strip()]
        settings = self._settings()
        mode = str(settings.get("compare_mode", "balanced")).lower()
        mode_defaults = {
            "exact": (30, 1, 1),
            "balanced": (10, 3, 1),
            "fast": (5, 5, 2),
        }
        default_candidates, default_batch, default_parallel = mode_defaults.get(
            mode, mode_defaults["balanced"]
        )
        candidate_limit = max(1, min(50, int(settings.get("compare_candidates", default_candidates))))
        batch_size = max(1, min(10, int(settings.get("compare_batch_size", default_batch))))
        parallelism = max(1, min(4, int(settings.get("compare_parallelism", default_parallel))))
        total = len(incoming)
        if not incoming:
            return {"added": 0, "duplicates": 0, "processed": 0, "remaining": 0,
                    "comparisons": 0, "ai_error": None, "mode": mode}

        base_existing = self.db.global_tasks()

        def ranked_candidates(query: str, rows: list[dict[str, Any]], limit: int,
                              source: str) -> list[dict[str, Any]]:
            ranked = []
            for row in rows:
                text = str(row.get("text", ""))
                score = local_similarity(query, text)
                ranked.append((score, row, text))
            ranked.sort(key=lambda x: (-x[0], str(x[1].get("id", ""))))
            return [
                {"id": str(row.get("id", "")), "source": source, "text": text,
                 "local_score": round(score, 4)}
                for score, row, text in ranked[:limit]
            ]

        batches: list[list[dict[str, Any]]] = []
        for offset in range(0, total, batch_size):
            batch_items = []
            for index in range(offset, min(total, offset + batch_size)):
                candidate = incoming[index]
                global_pool = ranked_candidates(candidate, base_existing, candidate_limit, "global")
                prior_rows = [
                    {"id": str(prior_index), "text": incoming[prior_index]}
                    for prior_index in range(index)
                ]
                prior_pool = ranked_candidates(candidate, prior_rows, candidate_limit, "earlier_csv")
                combined = sorted(
                    global_pool + prior_pool,
                    key=lambda x: (-float(x["local_score"]), x["source"], x["id"]),
                )[:candidate_limit]
                batch_items.append({"csv_index": index + 1, "task": candidate,
                                    "candidates": combined})
            batches.append(batch_items)

        compare_settings = dict(settings)
        compare_settings.update({
            "thinking": bool(settings.get("compare_thinking", False)),
            "timeout": max(30, min(300, int(settings.get("compare_timeout", settings.get("timeout", 180))))),
            "max_output_tokens": max(128, min(4096, int(settings.get("compare_max_tokens", 512)))),
        })
        client = self._client()
        if isinstance(client, AIClient):
            client = AIClient(compare_settings)

        system_prompt = """Ты выполняешь смысловое сопоставление нескольких новых учебных задач со списками кандидатов.
Для КАЖДОЙ новой задачи сравнивай только с кандидатами, приложенными именно к ней.
Считай overlap=true, если содержание по существу дублируется, одна задача уже покрывает содержание другой,
или описан тот же конкретный навык/материал. Если это разные, дополняющие разделы одной широкой темы,
overlap=false. Совпадение только названия широкой темы не означает дубль.
Если candidates пуст, overlap=false. Возвращай ровно один результат на каждый csv_index.
Верни только JSON формата: {"results":[{"csv_index":1,"overlap":true,"matched_id":"id или null","reason":"кратко"}]}.
Не пропускай индексы и не добавляй другие поля верхнего уровня."""

        def evaluate_batch(batch_index: int, items: list[dict[str, Any]]) -> dict[str, Any]:
            if not any(item["candidates"] for item in items):
                return {"results": [
                    {"csv_index": item["csv_index"], "overlap": False,
                     "matched_id": None, "reason": "Нет кандидатов для сравнения"}
                    for item in items
                ]}
            if progress:
                first = items[0]["csv_index"]
                last = items[-1]["csv_index"]
                progress(
                    f"AI-сравнение: CSV {first}–{last}/{total} · пакет {batch_index + 1}/{len(batches)} "
                    f"· кандидатов до {candidate_limit} · параллельно {parallelism}"
                )
            user_prompt = "Данные для сравнения (JSON):\n" + json.dumps(
                {"items": items}, ensure_ascii=False
            )
            result = client.chat_json(system_prompt, user_prompt)
            if not isinstance(result, dict) or not isinstance(result.get("results"), list):
                raise ValueError("Модель вернула некорректный пакет сравнения: отсутствует results")
            by_index: dict[int, dict[str, Any]] = {}
            for row in result["results"]:
                if not isinstance(row, dict):
                    raise ValueError("Модель вернула элемент сравнения неверного типа")
                try:
                    row_index = int(row.get("csv_index"))
                except (TypeError, ValueError):
                    raise ValueError("Модель вернула результат без корректного csv_index")
                if row_index in by_index:
                    raise ValueError(f"Модель повторила csv_index={row_index}")
                overlap = row.get("overlap")
                if isinstance(overlap, str):
                    norm = overlap.strip().casefold()
                    if norm in {"true", "1", "yes", "да"}:
                        overlap = True
                    elif norm in {"false", "0", "no", "нет"}:
                        overlap = False
                    else:
                        raise ValueError(f"Неоднозначное overlap для CSV {row_index}: {overlap!r}")
                elif isinstance(overlap, (int, float)) and overlap in (0, 1):
                    overlap = bool(overlap)
                if not isinstance(overlap, bool):
                    raise ValueError(f"Некорректное overlap для CSV {row_index}")
                by_index[row_index] = {**row, "overlap": overlap}
            expected = {int(item["csv_index"]) for item in items}
            if set(by_index) != expected:
                missing = sorted(expected - set(by_index))
                raise ValueError(f"Модель не вернула результаты для CSV строк: {missing}")
            return {"results": [by_index[int(item["csv_index"])] for item in items]}

        evaluated: list[dict[str, Any] | Exception] = []
        with ThreadPoolExecutor(max_workers=parallelism, thread_name_prefix="csv-ai-compare") as pool:
            futures = [pool.submit(evaluate_batch, idx, batch) for idx, batch in enumerate(batches)]
            # Collect in input order so a failure never causes later rows to be
            # inserted ahead of an unprocessed earlier CSV segment.
            for future in futures:
                try:
                    evaluated.append(future.result())
                except Exception as exc:
                    evaluated.append(exc)

        added = duplicates = processed = comparisons = 0
        ai_error = None
        for batch_index, (batch, evaluation) in enumerate(zip(batches, evaluated)):
            if isinstance(evaluation, Exception):
                ai_error = str(evaluation)
                if progress:
                    progress(f"AI-сравнение остановлено на пакете {batch_index + 1}/{len(batches)}: {ai_error}")
                break
            results_by_index = {int(x["csv_index"]): x for x in evaluation["results"]}
            for item in batch:
                index = int(item["csv_index"])
                row_result = results_by_index[index]
                comparisons += len(item["candidates"])
                if row_result["overlap"]:
                    duplicates += 1
                else:
                    inserted = self.db.import_global_tasks([item["task"]], replace=False)
                    if inserted:
                        added += inserted
                    else:
                        duplicates += 1
                processed += 1
                if progress:
                    verdict = "пересечение — пропуск" if row_result["overlap"] else "добавлено/проверено"
                    progress(
                        f"Интеллектуальный импорт: добавлено {added} · пропущено {duplicates} · "
                        f"обработано {processed}/{total} · осталось {total - processed} · "
                        f"CSV {index}/{total}: {verdict}"
                    )
        return {
            "added": added,
            "duplicates": duplicates,
            "processed": processed,
            "remaining": total - processed,
            "comparisons": comparisons,
            "ai_error": ai_error,
            "mode": mode,
            "candidate_limit": candidate_limit,
            "batch_size": batch_size,
            "parallelism": parallelism,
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

    def refresh_penalties(self) -> dict[str, Any]:
        """Count the current day's unfinished actions and mark mastered penalties ready."""
        count_date = date.today().isoformat()
        missed = self.db.uncompleted_daily_tasks_for_date(count_date)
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
            return {"updated": updated_count, "ready": 0, "ai_error": None}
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
        return {"updated": updated_count, "ready": len(ready_ids), "ai_error": ai_error}

    @staticmethod
    def _json(value: Any) -> str:
        import json
        return json.dumps(value, ensure_ascii=False, indent=2)
