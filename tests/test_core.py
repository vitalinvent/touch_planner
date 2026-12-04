import tempfile
import unittest
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from database import Database
from planner import Planner, week_start_for


class FakeAI:
    def chat_json(self, system_prompt, user_prompt):
        if 'Ты составляешь реалистичный учебный план' in system_prompt:
            tasks = __import__('json').loads(user_prompt.split('Глобальные темы по порядку:\n', 1)[1])
            return {"items": [
                {"global_id": task["id"], "text": f"Подтема: {task['topic']}", "day_slot": index % 7, "estimated_hours": 0.5}
                for index, task in enumerate(tasks[:3])
            ]}
        if 'Ты разбиваешь недельные подтемы' in system_prompt:
            import re
            ids = [int(x) for x in re.findall(r'"weekly_task_id":\s*(\d+)', user_prompt)]
            return {"tasks": [
                {"weekly_task_id": task_id, "text": f"Практика по теме {task_id}", "estimated_hours": 0.5}
                for task_id in ids
            ]}
        if 'Ты декомпозируешь ОДНУ глобальную учебную задачу' in system_prompt:
            import re
            match = re.search(r'Глобальная задача: (.+)', user_prompt)
            topic = match.group(1).strip() if match else 'учебная тема'
            return {"tasks": [
                {"text": f"Прочитать и разобрать ключевые понятия: {topic}", "estimated_hours": 0.1},
                {"text": f"Выполнить маленький практический пример: {topic}", "estimated_hours": 0.1},
            ]}
        if 'Ты оцениваешь покрытие учебного плана' in system_prompt:
            import re
            ids = re.findall(r'"global_id":\s*"([^"]+)"', user_prompt)
            return {"coverage": [{"global_id": task_id, "coverage_pct": 95} for task_id in ids]}
        if 'Ты выполняешь смысловое сопоставление' in system_prompt:
            return {"repeated_ids": [], "ready": []}
        return {}


class SemanticImportFakeAI:
    def __init__(self):
        self.calls = []

    def chat_json(self, system_prompt, user_prompt):
        self.calls.append(user_prompt)
        import json, re
        candidate = user_prompt.split("Новая задача CSV (", 1)[1].split("):", 1)[1].split("\n\nПакет кандидатов", 1)[0].casefold()
        match = re.search(r"Пакет кандидатов \d+:\n(\[.*?\])\nПроверь", user_prompt, re.S)
        rows = json.loads(match.group(1)) if match else []
        overlap_ids = [row["id"] for row in rows if "threading" in candidate and "threading" in row["text"].casefold()]
        return {"overlap_ids": overlap_ids, "reasons": []}


class DecompositionTrackingAI(FakeAI):
    def __init__(self):
        self.decomposition_prompts = []

    def chat_json(self, system_prompt, user_prompt):
        if 'Ты декомпозируешь ОДНУ глобальную учебную задачу' in system_prompt:
            self.decomposition_prompts.append(user_prompt)
        return super().chat_json(system_prompt, user_prompt)


class PlannerCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.temp.name) / "test.sqlite3")
        self.db.set_settings({"hours_per_day": 2.0, "days_per_week": 7})
        self.db.import_global_tasks(["Python threading", "Python multiprocessing", "Asyncio basics"], replace=True)
        self.planner = Planner(self.db)
        self.planner._client = lambda: FakeAI()

    def tearDown(self):
        self.temp.cleanup()

    def test_week_and_day_generation(self):
        today = date(2026, 11, 30)  # Monday
        weekly = self.planner.generate_weekly(week_start_for(today))
        self.assertGreaterEqual(len(weekly["tasks"]), 1)
        daily = self.planner.generate_daily(today)
        self.assertGreaterEqual(len(daily["tasks"]), 1)
        self.assertFalse(daily["tasks"][0]["completed"])

    def test_task_can_be_toggled_both_ways(self):
        today = date(2026, 11, 30)
        self.planner.generate_weekly(week_start_for(today))
        daily = self.planner.generate_daily(today)
        task_id = daily["tasks"][0]["id"]
        self.assertTrue(self.db.toggle_daily_task(task_id))
        self.assertFalse(self.db.toggle_daily_task(task_id))
        fresh = self.db.daily_plan(today.isoformat())
        self.assertFalse(fresh["tasks"][0]["completed"])

    def test_unfinished_task_is_carried_to_next_day(self):
        first_day = date(2026, 11, 30)
        next_day = first_day + timedelta(days=1)
        self.planner.generate_weekly(week_start_for(first_day))
        first = self.planner.generate_daily(first_day)
        self.assertTrue(first["tasks"])
        original_text = first["tasks"][0]["text"]
        second = self.planner.generate_daily(next_day)
        carried = [x for x in second["tasks"] if x["text"] == original_text]
        self.assertTrue(carried)
        self.assertEqual(carried[0]["source_daily_id"], first["tasks"][0]["id"])

    def test_carried_child_completion_updates_global_child_ids(self):
        first_day = date(2026, 11, 30)
        next_day = first_day + timedelta(days=1)
        self.planner.generate_weekly(week_start_for(first_day))
        first = self.planner.generate_daily(first_day)
        original = first["tasks"][0]
        second = self.planner.generate_daily(next_day)
        carried = next(x for x in second["tasks"] if x["text"] == original["text"])
        self.db.toggle_daily_task(carried["id"])
        parent = next(x for x in self.db.global_tasks() if x["id"] == original["global_task_id"])
        all_ids = parent["child_task_ids"].split(",")
        done_ids = parent["completed_child_task_ids"].split(",")
        self.assertIn(str(carried["id"]), all_ids)
        self.assertNotIn(str(original["id"]), all_ids)
        self.assertIn(str(carried["id"]), done_ids)
        self.assertGreater(parent["coverage_pct"], 0)
        self.db.toggle_daily_task(carried["id"])
        parent_after_undo = next(x for x in self.db.global_tasks() if x["id"] == original["global_task_id"])
        self.assertNotIn(str(carried["id"]), parent_after_undo["completed_child_task_ids"].split(","))

    def test_existing_empty_day_is_filled(self):
        today = date(2026, 11, 30)
        self.db.ensure_daily_plan_row(today.isoformat())
        daily = self.planner.generate_daily(today)
        self.assertGreaterEqual(len(daily["tasks"]), 1)
        self.assertTrue(all(x["global_task_id"] for x in daily["tasks"]))

    def test_daily_minimum_and_parent_links(self):
        today = date(2026, 11, 30)
        self.db.set_settings({"daily_min_tasks": 6, "daily_steps_per_global": 2})
        daily = self.planner.generate_daily(today)
        self.assertEqual(len(daily["tasks"]), 6)
        for task in daily["tasks"]:
            parent = next(x for x in self.db.global_tasks() if x["id"] == task["global_task_id"])
            self.assertIn(str(task["id"]), parent["child_task_ids"].split(","))

    def test_daily_decomposition_only_uses_first_twelve_available_global_topics(self):
        db = Database(Path(self.temp.name) / "daily-first-twelve.sqlite3")
        db.set_settings({"daily_min_tasks": 24, "daily_steps_per_global": 2,
                         "daily_source_limit": 12, "hours_per_day": 8.0})
        db.import_global_tasks([f"Topic {i:02d} · Description of topic {i:02d}" for i in range(1, 21)], replace=True)
        planner = Planner(db)
        planner._client = lambda: DecompositionTrackingAI()
        daily = planner.generate_daily(date(2026, 12, 4))
        self.assertEqual(daily["added"], 24)
        self.assertEqual(daily["source_topics_checked"], 12)
        allowed = {str(x["id"]) for x in db.global_tasks()[:12]}
        self.assertEqual({str(x["global_task_id"]) for x in daily["tasks"]}, allowed)
        self.assertTrue(all(":" in x["text"] and x["text"].split(":", 1)[0].startswith("Topic") for x in daily["tasks"]))

    def test_daily_decomposition_progress_reports_source_slice_not_whole_global_count(self):
        db = Database(Path(self.temp.name) / "daily-progress.sqlite3")
        db.set_settings({"daily_min_tasks": 2, "daily_steps_per_global": 2, "daily_source_limit": 12})
        db.import_global_tasks([f"Topic {i}" for i in range(1, 40)], replace=True)
        planner = Planner(db)
        planner._client = lambda: DecompositionTrackingAI()
        updates = []
        daily = planner.generate_daily(date(2026, 12, 4), progress=updates.append)
        self.assertTrue(any("источников выбрано 12" in item for item in updates))
        self.assertTrue(any("источник 1/12" in item for item in updates))
        self.assertEqual(daily["source_topics_checked"], 1)
        self.assertEqual(daily["source_topics_selected"], 12)

    def test_penalty_count_is_incremented_once_for_previous_day(self):
        today = date.today().isoformat()
        self.db.ensure_daily_plan_row(today)
        self.db.append_daily_tasks(today, [{"text": "Повторить asyncio", "global_task_id": None, "estimated_hours": 0.1}])
        self.planner.refresh_penalties()
        first = self.db.penalty_tasks(include_ready=True)
        self.assertEqual(first[0]["not_completed_count"], 1)
        self.planner.refresh_penalties()
        second = self.db.penalty_tasks(include_ready=True)
        self.assertEqual(second[0]["not_completed_count"], 1)

    def test_weekly_hour_limits_are_respected(self):
        today = date(2026, 11, 30)
        self.db.set_settings({"hours_per_day": 1.0, "days_per_week": 3})
        weekly = self.planner.generate_weekly(week_start_for(today))
        loads = {}
        for item in weekly["tasks"]:
            loads[item["day_slot"]] = loads.get(item["day_slot"], 0.0) + item["estimated_hours"]
        self.assertTrue(all(value <= 1.001 for value in loads.values()))

    def test_penalty_source_keeps_old_unfinished_rows(self):
        first_day = date(2026, 11, 30)
        next_day = first_day + timedelta(days=1)
        self.planner.generate_weekly(week_start_for(first_day))
        first = self.planner.generate_daily(first_day)
        self.planner.generate_daily(next_day)
        history = self.db.historical_uncompleted_daily_tasks((next_day + timedelta(days=1)).isoformat())
        self.assertTrue(any(x["id"] == first["tasks"][0]["id"] for x in history))

    def test_completed_material_can_update_global_coverage(self):
        today = date(2026, 11, 30)
        self.planner.generate_weekly(week_start_for(today))
        daily = self.planner.generate_daily(today)
        self.db.toggle_daily_task(daily["tasks"][0]["id"])
        result = self.planner.refresh_global_coverage()
        # Decomposed topics use their explicit child-ID completion ratio.
        self.assertGreater(self.db.global_progress(), 0)

    def test_updated_csv_inserts_subversion_after_matching_topic(self):
        db = Database(Path(self.temp.name) / "updated.sqlite3")
        parent = "0017 · Python — базовый и продвинутый язык [исходный пункт 1] · Освоить декораторы функций, functools.wraps и декораторы с параметрами"
        incoming = "0001 · Python — базовый и продвинутый язык [исходный пункт 1] · Разобрать контекстные менеджеры, with, __enter__, __exit__ и contextlib"
        db.import_global_tasks([parent], replace=True)
        result = db.merge_updated_global_tasks([incoming])
        rows = db.global_tasks()
        self.assertEqual(result["added"], 1)
        self.assertEqual(result["matched_anchors"], 1)
        self.assertEqual(rows[0]["text"], parent)
        self.assertEqual(rows[1]["text"], "0017.0001 · Python — базовый и продвинутый язык [исходный пункт 1] · Разобрать контекстные менеджеры, with, __enter__, __exit__ и contextlib")
        self.assertEqual(rows[1]["parent_id"], rows[0]["id"])
        self.assertEqual(rows[1]["display_code"], "0017.0001")

    def test_updated_csv_skips_duplicates_and_numbers_siblings(self):
        db = Database(Path(self.temp.name) / "siblings.sqlite3")
        parent = "0017 · Python — базовый и продвинутый язык [исходный пункт 1] · Освоить декораторы функций"
        row_a = "0001 · Python — базовый и продвинутый язык [исходный пункт 1] · Разобрать контекстные менеджеры with"
        row_b = "0002 · Python — базовый и продвинутый язык [исходный пункт 1] · Изучить генераторы и yield"
        db.import_global_tasks([parent], replace=True)
        first = db.merge_updated_global_tasks([row_a, row_b])
        second = db.merge_updated_global_tasks([row_a, row_b])
        rows = db.global_tasks()
        self.assertEqual(first["added"], 2)
        self.assertEqual(second["added"], 0)
        self.assertEqual(second["duplicates"], 2)
        self.assertEqual(rows[1]["display_code"], "0017.0001")
        self.assertEqual(rows[2]["display_code"], "0017.0002")
        self.assertEqual([x["position"] for x in rows], list(range(3)))

    def test_updated_csv_matches_stable_source_marker_when_topic_title_changes(self):
        db = Database(Path(self.temp.name) / "source-marker.sqlite3")
        parent = "0017 · Python — базовый язык [исходный пункт 1] · Декораторы"
        incoming = "0001 · Python — полный курс и практика [исходный пункт 1] · Контекстные менеджеры"
        db.import_global_tasks([parent], replace=True)
        result = db.merge_updated_global_tasks([incoming])
        rows = db.global_tasks()
        self.assertEqual(result["added"], 1)
        self.assertTrue(rows[1]["text"].startswith("0017.0001 · Python — полный курс и практика"))
        self.assertEqual(rows[1]["parent_id"], rows[0]["id"])

    def test_updated_csv_appends_after_existing_numbered_children(self):
        db = Database(Path(self.temp.name) / "existing-children.sqlite3")
        parent = "0017 · Python — базовый и продвинутый язык [исходный пункт 1] · Основы Python"
        old_child = "0017.0001 · Python — базовый и продвинутый язык [исходный пункт 1] · Освоить декораторы"
        new_child = "0002 · Python — базовый и продвинутый язык [исходный пункт 1] · Разобрать генераторы"
        db.import_global_tasks([parent, old_child], replace=True)
        db.merge_updated_global_tasks([new_child])
        rows = db.global_tasks()
        self.assertEqual([x["display_code"] for x in rows], ["0017", "0017.0001", "0017.0002"])
        self.assertEqual(rows[2]["parent_id"], rows[0]["id"])

    def test_updated_csv_can_use_plain_matched_anchor_then_append_details(self):
        db = Database(Path(self.temp.name) / "plain-anchor.sqlite3")
        db.import_global_tasks(["Тема: Kubernetes networking"], replace=True)
        result = db.merge_updated_global_tasks([
            "Тема: Kubernetes networking",
            "Разобрать ClusterIP и Service discovery",
        ])
        rows = db.global_tasks()
        self.assertEqual(result["added"], 1)
        self.assertIn("Разобрать ClusterIP", rows[1]["text"])
        self.assertEqual(rows[1]["parent_id"], rows[0]["id"])

    def test_ai_task_checks_can_be_disabled(self):
        self.db.set_settings({"ai_task_check_enabled": False})
        # Coverage still synchronizes explicitly marked daily child IDs without calling AI.
        result = self.planner.refresh_global_coverage()
        self.assertTrue(result.get("ai_disabled"))
        self.assertIsNone(result["ai_error"])

    def test_intelligent_import_adds_only_semantically_distinct_rows_and_reports_progress(self):
        db = Database(Path(self.temp.name) / "intelligent.sqlite3")
        db.import_global_tasks(["Python threading and concurrency", "Docker containers"], replace=True)
        planner = Planner(db)
        fake = SemanticImportFakeAI()
        planner._client = lambda: fake
        updates = []
        result = planner.intelligent_import(
            ["Разобрать Python threading", "Практика Kubernetes networking"],
            progress=updates.append,
        )
        rows = db.global_tasks()
        self.assertEqual(result["added"], 1)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["remaining"], 0)
        self.assertEqual(rows[-1]["text"], "Практика Kubernetes networking")
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(any("кандидатов 2/2" in text for text in updates))
        self.assertEqual(result["settings"]["mode"], "balanced")

    def test_intelligent_import_uses_configured_candidate_batch_and_speed_settings(self):
        db = Database(Path(self.temp.name) / "intelligent-speed.sqlite3")
        db.set_settings({"compare_mode": "fast", "compare_candidates": 5,
                         "compare_batch_size": 2, "compare_parallel": 3,
                         "compare_thinking": False, "compare_max_tokens": 256,
                         "compare_timeout": 55})
        db.import_global_tasks([f"Existing topic {i}" for i in range(8)], replace=True)
        planner = Planner(db)
        fake = SemanticImportFakeAI()
        planner._client = lambda: fake
        result = planner.intelligent_import(["A new and distinct incoming topic"])
        self.assertEqual(result["settings"]["mode"], "fast")
        self.assertEqual(result["settings"]["candidates"], 5)
        self.assertEqual(result["settings"]["batch_size"], 2)
        self.assertEqual(result["settings"]["parallel"], 3)
        self.assertEqual(result["settings"]["timeout"], 55)
        self.assertEqual(len(fake.calls), 3)  # five candidates split into 2+2+1

    def test_intelligent_import_stops_safely_if_model_fails(self):
        db = Database(Path(self.temp.name) / "intelligent-fail.sqlite3")
        db.import_global_tasks(["Existing topic"], replace=True)
        planner = Planner(db)
        class FailingAI:
            def chat_json(self, system_prompt, user_prompt):
                raise RuntimeError("model offline")
        planner._client = lambda: FailingAI()
        result = planner.intelligent_import(["First new", "Second new"])
        self.assertEqual(result["added"], 0)
        self.assertEqual(result["processed"], 0)
        self.assertEqual(result["remaining"], 2)
        self.assertIn("model offline", result["ai_error"])
        self.assertEqual(len(db.global_tasks()), 1)

    def test_daily_ai_decomposes_each_global_task_into_multiple_linked_steps(self):
        db = Database(Path(self.temp.name) / "decomposition.sqlite3")
        db.set_settings({"daily_min_tasks": 6, "daily_steps_per_global": 2, "hours_per_day": 2.0})
        db.import_global_tasks(["Python threading", "Docker images", "Kubernetes services"], replace=True)
        planner = Planner(db)
        fake = DecompositionTrackingAI()
        planner._client = lambda: fake
        day = date(2026, 12, 2)
        daily = planner.generate_daily(day)
        counts = Counter(str(item["global_task_id"]) for item in daily["tasks"])
        self.assertEqual(len(fake.decomposition_prompts), 3)
        self.assertEqual(len(daily["tasks"]), 6)
        self.assertEqual(sorted(counts.values()), [2, 2, 2])
        self.assertTrue(all(item["global_task_id"] for item in daily["tasks"]))
        self.assertTrue(all("Прочитать и разобрать ключевые понятия" in item["text"] or
                            "Выполнить маленький практический пример" in item["text"]
                            for item in daily["tasks"]))

    def test_clear_all_learning_data_removes_all_lists_but_preserves_settings(self):
        self.db.set_settings({"hours_per_day": 3.5})
        today = date.today().isoformat()
        self.db.ensure_daily_plan_row(today)
        self.db.append_daily_tasks(today, [{"text": "unfinished", "estimated_hours": 0.1}])
        self.db.add_or_refresh_penalty("unfinished", 1, today)
        self.db.clear_all_learning_data()
        self.assertEqual(self.db.global_tasks(), [])
        self.assertIsNone(self.db.daily_plan(today))
        self.assertEqual(self.db.penalty_tasks(include_ready=True), [])
        self.assertEqual(self.db.get_settings()["hours_per_day"], 3.5)
        with self.db.connection() as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM weekly_plans").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM daily_tasks").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
