from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import date
from http.client import HTTPConnection
from pathlib import Path

from database import Database
from planner import Planner
from web_server import HTML, _global_window, build_state, create_server, parse_csv_text


class WebPlannerTests(unittest.TestCase):
    def test_web_task_area_is_vertical_full_width_and_touch_scrollable(self):
        # Keep the task list as the only flexible scrolling region. The penalty
        # footer must be a full-width sibling below it, not a side column.
        self.assertIn("#content{display:flex;flex:1 1 auto;flex-direction:column", HTML)
        self.assertIn("overflow-y:auto;flex:1 1 auto;min-width:0;min-height:0;width:100%", HTML)
        self.assertIn("-webkit-overflow-scrolling:touch;overscroll-behavior-y:contain;touch-action:pan-y", HTML)
        self.assertIn(".footer{flex:0 0 auto;width:100%;max-width:100%", HTML)
        self.assertIn(".item{display:block;flex:0 0 auto;width:100%;max-width:100%", HTML)

    def test_logs_are_inside_web_settings_and_not_top_navigation(self):
        nav = HTML.split('<nav class="top">', 1)[1].split('</nav>', 1)[0]
        self.assertNotIn("ЛОГИ", nav)
        self.assertIn('id="logsDetails"', HTML)
        self.assertIn("if(name==='settings'){fillSettings();loadLogs()}", HTML)

    def test_web_settings_include_penalty_visibility_and_min_one_source(self):
        self.assertIn('id="showPenalty"', HTML)
        self.assertIn('for="sourceLimit">Глобальных тем за цикл (минимум 1)', HTML)

    def test_global_window_shows_ten_before_and_thirty_after_first_incomplete(self):
        tasks = [
            {"id": str(i), "text": f"task {i}", "coverage_pct": 100.0 if i < 15 else 0.0}
            for i in range(60)
        ]
        visible, focus = _global_window(tasks, 90)
        self.assertEqual(len(visible), 41)
        self.assertEqual(visible[0]["id"], "5")
        self.assertEqual(focus, "15")
        self.assertEqual(visible[-1]["id"], "45")

    def test_global_window_near_beginning_has_at_most_thirty_following(self):
        tasks = [{"id": str(i), "coverage_pct": 100.0 if i < 5 else 0.0} for i in range(60)]
        visible, focus = _global_window(tasks, 90)
        self.assertEqual(visible[0]["id"], "0")
        self.assertEqual(visible[-1]["id"], "35")
        self.assertEqual(focus, "5")

    def test_global_window_when_all_complete_shows_last_slice(self):
        tasks = [{"id": str(i), "coverage_pct": 100.0} for i in range(60)]
        visible, focus = _global_window(tasks, 90)
        self.assertEqual(len(visible), 41)
        self.assertEqual(visible[0]["id"], "19")
        self.assertEqual(focus, "59")

    def test_csv_parser_handles_header_semicolon_and_duplicates(self):
        tasks = parse_csv_text("\ufeffЗадача;Комментарий\nPython;one\nLinux;two\nPython;duplicate\n")
        self.assertEqual(tasks, ["Python", "Linux"])

    def test_password_rotation_changes_next_login_without_killing_existing_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.sqlite3")
            server = create_server(db, Planner(db), 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                headers = {"Content-Type": "application/json"}
                conn.request("POST", "/auth", json.dumps({"username": "admin", "password": "planner123"}), headers)
                first_login = conn.getresponse()
                self.assertEqual(first_login.status, 200)
                cookie = first_login.getheader("Set-Cookie").split(";", 1)[0]
                first_login.read()

                # The UI writes the new password to the same SQLite settings table.
                db.set_settings({"web_password": "newsecret123"})

                # Active browser session remains valid; new login uses the rotated password.
                conn.request("GET", "/api/state", headers={"Cookie": cookie})
                existing_session = conn.getresponse()
                self.assertEqual(existing_session.status, 200)
                existing_session.read()

                conn.request("POST", "/auth", json.dumps({"username": "admin", "password": "planner123"}), headers)
                old_login = conn.getresponse()
                self.assertEqual(old_login.status, 401)
                old_login.read()

                conn.request("POST", "/auth", json.dumps({"username": "admin", "password": "newsecret123"}), headers)
                new_login = conn.getresponse()
                self.assertEqual(new_login.status, 200)
                new_login.read()
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_http_state_and_toggle_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.sqlite3")
            db.import_global_tasks(["Основы Python"])
            today = date.today().isoformat()
            db.ensure_daily_plan_row(today)
            db.append_daily_tasks(today, [{"global_task_id": db.global_tasks()[0]["id"], "text": "Прочитать раздел"}])
            task_id = db.daily_plan(today)["tasks"][0]["id"]
            planner = Planner(db)
            recheck_done = threading.Event()
            recheck_arguments = []
            def fake_penalty_recheck(count_uncompleted=True):
                recheck_arguments.append(count_uncompleted)
                recheck_done.set()
                return {"updated": 0, "ready": 0, "ai_error": None}
            planner.refresh_penalties = fake_penalty_recheck
            server = create_server(db, planner, 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                conn.request("GET", "/api/state")
                unauthorized = conn.getresponse()
                self.assertEqual(unauthorized.status, 401)
                unauthorized.read()
                conn.request("POST", "/auth", json.dumps({"username": "admin", "password": "planner123"}), {"Content-Type": "application/json"})
                login = conn.getresponse()
                self.assertEqual(login.status, 200)
                login.read()
                cookie = login.getheader("Set-Cookie").split(";", 1)[0]
                conn.request("GET", "/api/state", headers={"Cookie": cookie})
                response = conn.getresponse()
                state = json.loads(response.read().decode("utf-8"))
                self.assertEqual(response.status, 200)
                self.assertEqual(state["daily_tasks"][0]["text"], "Прочитать раздел")
                self.assertNotIn("api_key", state["settings"])
                conn.request("POST", "/api/toggle", json.dumps({"task_id": task_id}), {"Content-Type": "application/json", "Cookie": cookie})
                toggle = conn.getresponse()
                result = json.loads(toggle.read().decode("utf-8"))
                self.assertEqual(toggle.status, 200)
                self.assertTrue(result["ok"])
                self.assertTrue(db.daily_plan(today)["tasks"][0]["completed"])
                self.assertTrue(recheck_done.wait(2))
                self.assertEqual(recheck_arguments, [False])
                conn.request("POST", "/api/settings", json.dumps({
                    "search_prefix": "разбери ", "web_port": 8765,
                    "task_search_enabled": False, "ai_task_check_enabled": False,
                    "daily_source_limit": 1, "daily_steps_per_global": 8,
                    "show_penalty_tasks": False,
                    "weekday_hours": [1.0, 1.5, 2.0, 2.5, 3.0, 0.5, 0.75],
                }), {"Content-Type": "application/json", "Cookie": cookie})
                settings_response = conn.getresponse()
                settings_result = json.loads(settings_response.read().decode("utf-8"))
                self.assertEqual(settings_response.status, 200)
                self.assertTrue(settings_result["ok"])
                self.assertEqual(db.get_settings()["search_prefix"], "разбери ")
                self.assertFalse(db.get_settings()["task_search_enabled"])
                self.assertFalse(db.get_settings()["ai_task_check_enabled"])
                self.assertEqual(db.get_settings()["weekday_hours"], [1.0, 1.5, 2.0, 2.5, 3.0, 0.5, 0.75])
                self.assertEqual(db.get_settings()["daily_source_limit"], 1)
                self.assertFalse(db.get_settings()["show_penalty_tasks"])
                conn.request("POST", "/api/import", "{}", {"Content-Type": "application/json", "Cookie": cookie})
                removed_upload = conn.getresponse()
                self.assertEqual(removed_upload.status, 404)
                removed_upload.read()
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
