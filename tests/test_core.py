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
        import json
        self.calls.append(user_prompt)
        payload = json.loads(user_prompt.split("Данные для сравнения (JSON):\n", 1)[1])
        results = []
        for item in payload["items"]:
            candidate = item["task"].casefold()
            match = next((row for row in item["candidates"]
                          if "threading" in candidate and "threading" in row["text"].casefold()), None)
            results.append({
                "csv_index": item["csv_index"],
                "overlap": bool(match),
                "matched_id": match["id"] if match else None,
                "reason": "same subject" if match else "different material",
            })
        return {"results": results}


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
        db.set_settings({"compare_batch_size": 1, "compare_parallelism": 1})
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
        self.assertTrue(any("CSV 1/2" in text for text in updates))
        self.assertTrue(any("обработано 2/2" in text for text in updates))

    def test_intelligent_import_batches_csv_rows_and_limits_candidate_pool(self):
        import json
        db = Database(Path(self.temp.name) / "intelligent-batch.sqlite3")
        db.import_global_tasks([f"Existing subject {i}" for i in range(18)], replace=True)
        db.set_settings({"compare_batch_size": 2, "compare_candidates": 4, "compare_parallelism": 1})
        planner = Planner(db)
        fake = SemanticImportFakeAI()
        planner._client = lambda: fake
        result = planner.intelligent_import([f"New unique task {i}" for i in range(5)])
        self.assertEqual(result["added"], 5)
        self.assertEqual(len(fake.calls), 3)  # ceil(5 / batch-size 2)
        first_payload = json.loads(fake.calls[0].split("Данные для сравнения (JSON):\n", 1)[1])
        self.assertLessEqual(len(first_payload["items"][0]["candidates"]), 4)
        self.assertEqual(result["candidate_limit"], 4)
        self.assertEqual(result["batch_size"], 2)

    def test_intelligent_import_mode_defaults_and_parallelism_settings(self):
        import json
        import threading
        import time

        db = Database(Path(self.temp.name) / "intelligent-parallel.sqlite3")
        db.import_global_tasks(["Existing reference"], replace=True)
        db.set_settings({"compare_mode": "fast", "compare_candidates": 5,
                         "compare_batch_size": 1, "compare_parallelism": 3})
        planner = Planner(db)

        class ParallelAI:
            def __init__(self):
                self.lock = threading.Lock()
                self.active = 0
                self.maximum = 0

            def chat_json(self, system_prompt, user_prompt):
                payload = json.loads(user_prompt.split("Данные для сравнения (JSON):\n", 1)[1])
                with self.lock:
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                time.sleep(0.04)
                with self.lock:
                    self.active -= 1
                return {"results": [{"csv_index": item["csv_index"], "overlap": False}
                                     for item in payload["items"]]}

        fake = ParallelAI()
        planner._client = lambda: fake
        result = planner.intelligent_import([f"Parallel new task {i}" for i in range(6)])
        self.assertEqual(result["added"], 6)
        self.assertGreaterEqual(fake.maximum, 2)
        self.assertEqual(result["mode"], "fast")
        self.assertEqual(result["parallelism"], 3)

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
