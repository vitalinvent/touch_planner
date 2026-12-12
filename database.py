from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SETTINGS: dict[str, Any] = {
    # Workload and plan layout
    "hours_per_day": 2.0,
    "days_per_week": 7,
    "global_height": 20,
    "penalty_height": 5,
    "daily_height": 45,
    "task_font_size": 20,
    "top_button_height": 72,
    "global_item_height": 35,
    "daily_item_height": 35,
    "penalty_item_height": 58,
    "search_prefix": "",
    "task_search_enabled": True,
    "ai_task_check_enabled": True,
    "web_enabled": True,
    "web_port": 8765,
    # LAN web login defaults; change these values before exposing the server.
    "web_username": "admin",
    "web_password": "planner123",
    "daily_min_tasks": 24,  # legacy key; now used as the maximum task count per day
    "daily_steps_per_global": 8,  # maximum accepted subtasks; AI chooses the actual number
    "daily_source_limit": 4,
    "show_penalty_tasks": True,
    # Spaced insertion for CSV uploads: 1-based first target row and count of
    # existing rows to leave between consecutive imported rows.
    "csv_insert_start_row": 1,
    "csv_insert_skip_rows": 3,
    "daily_max_tokens": 2048,
    "weekday_hours": [],  # empty means inherit the common hours_per_day value
    # Intelligent CSV comparison performance controls
    "compare_mode": "balanced",
    "compare_candidates": 10,
    "compare_batch_size": 3,
    "compare_parallel": 2,
    "compare_thinking": False,
    "compare_max_tokens": 384,
    "compare_timeout": 120,
    "covered_threshold": 90,
    "semantic_match_threshold": 75,
    # AI connection
    "provider": "ollama",
    "base_url": "http://127.0.0.1:11434",
    "model": "qwen3:8b",
    "api_key": "",
    "temperature": 0.25,
    "timeout": 180,
    "thinking": False,
    # Scheduler (local computer time)
    "weekly_day": 6,
    "weekly_time": "21:00",
    "daily_time": "00:10",
    "penalty_time": "23:30",
    # Misc
    "auto_fullscreen": True,
}


_NUMBERED_TASK_RE = re.compile(r"^\s*(\d{1,4}(?:\.\d{1,4})*)\s*[·|]\s*(.+?)\s*[·|]\s*(.+?)\s*$")


def _parse_structured_task(text: str) -> tuple[str, str, str] | None:
    match = _NUMBERED_TASK_RE.match(str(text))
    if not match:
        return None
    return match.group(1), match.group(2).strip(), match.group(3).strip()


def _normalize_topic(text: str) -> str:
    return re.sub(r"[^\w]+", " ", str(text).casefold(), flags=re.UNICODE).strip()


def _normalize_import_text(text: str) -> str:
    value = str(text).strip()
    parsed = _parse_structured_task(value)
    if parsed:
        value = parsed[1] + " " + parsed[2]
    else:
        value = re.sub(r"^\s*\d{1,4}(?:\.\d{1,4})*\s*[·|]\s*", "", value)
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE).strip()


def _source_marker(text: str) -> str:
    match = re.search(r"\[\s*исходный\s+пункт\s+([^\]]+)\]", str(text).casefold())
    return _normalize_topic(match.group(1)) if match else ""


def _topics_match(left: str, right: str) -> bool:
    left_marker, right_marker = _source_marker(left), _source_marker(right)
    if left_marker and right_marker and left_marker == right_marker:
        return True
    left_tokens = set(_normalize_topic(left).split())
    right_tokens = set(_normalize_topic(right).split())
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens)
    return overlap / min(len(left_tokens), len(right_tokens)) >= 0.85


def _near_duplicate(left: str, right: str) -> bool:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, left, right).ratio() >= 0.93


class Database:
    """Small SQLite repository. Each operation gets its own connection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connection(self):
        con = sqlite3.connect(str(self.path), timeout=20)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _initialize(self) -> None:
        with self.connection() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS global_tasks (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    coverage_pct REAL NOT NULL DEFAULT 0,
                    child_task_ids TEXT NOT NULL DEFAULT '',
                    completed_child_task_ids TEXT NOT NULL DEFAULT '',
                    display_code TEXT NOT NULL DEFAULT '',
                    parent_id TEXT,
                    difficulty INTEGER NOT NULL DEFAULT 0,
                    estimated_hours REAL NOT NULL DEFAULT 0,
                    planned_subtasks INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS weekly_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    week_start TEXT NOT NULL UNIQUE,
                    generated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS weekly_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL REFERENCES weekly_plans(id) ON DELETE CASCADE,
                    global_task_id TEXT,
                    text TEXT NOT NULL,
                    day_slot INTEGER NOT NULL DEFAULT 0,
                    estimated_hours REAL NOT NULL DEFAULT 0.5,
                    position INTEGER NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS daily_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_date TEXT NOT NULL UNIQUE,
                    generated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL REFERENCES daily_plans(id) ON DELETE CASCADE,
                    weekly_task_id INTEGER,
                    global_task_id TEXT,
                    text TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    estimated_hours REAL NOT NULL DEFAULT 0.25,
                    completed INTEGER NOT NULL DEFAULT 0,
                    completed_at TEXT,
                    rolled_forward INTEGER NOT NULL DEFAULT 0,
                    source_daily_id INTEGER
                );

                CREATE TABLE IF NOT EXISTS penalty_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source_daily_id INTEGER,
                    not_completed_count INTEGER NOT NULL DEFAULT 0,
                    not_completed_ready INTEGER NOT NULL DEFAULT 0,
                    last_seen TEXT NOT NULL,
                    last_counted_date TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS ix_global_position ON global_tasks(position);
                CREATE INDEX IF NOT EXISTS ix_weekly_plan ON weekly_tasks(plan_id, position);
                CREATE INDEX IF NOT EXISTS ix_daily_plan ON daily_tasks(plan_id, position);
                CREATE INDEX IF NOT EXISTS ix_daily_date ON daily_plans(plan_date);
                CREATE INDEX IF NOT EXISTS ix_penalty_count ON penalty_tasks(not_completed_ready, not_completed_count DESC);
                """
            )
            self._ensure_column(con, "global_tasks", "child_task_ids", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(con, "global_tasks", "completed_child_task_ids", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(con, "global_tasks", "display_code", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(con, "global_tasks", "parent_id", "TEXT")
            self._ensure_column(con, "global_tasks", "difficulty", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(con, "global_tasks", "estimated_hours", "REAL NOT NULL DEFAULT 0")
            self._ensure_column(con, "global_tasks", "planned_subtasks", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(con, "daily_tasks", "global_task_id", "TEXT")
            self._ensure_column(con, "penalty_tasks", "last_counted_date", "TEXT NOT NULL DEFAULT ''")
            existing_setting_rows = {
                row["key"]: row["value"] for row in con.execute("SELECT key, value FROM settings")
            }
            # v9 defaults were 12 source topics and 2 fixed subtasks. Turn those
            # defaults into 4 source topics and an AI-selected cap of 8 steps.
            if existing_setting_rows.get("daily_source_limit") == "12":
                con.execute("UPDATE settings SET value=? WHERE key='daily_source_limit'", (json.dumps(4),))
            if existing_setting_rows.get("daily_steps_per_global") == "2":
                con.execute("UPDATE settings SET value=? WHERE key='daily_steps_per_global'", (json.dumps(8),))
            for key, value in DEFAULT_SETTINGS.items():
                con.execute(
                    "INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)",
                    (key, json.dumps(value, ensure_ascii=False)),
                )

    @staticmethod
    def _ensure_column(con: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        existing = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    # Settings -------------------------------------------------------------
    def get_settings(self) -> dict[str, Any]:
        values = dict(DEFAULT_SETTINGS)
        with self.connection() as con:
            for row in con.execute("SELECT key, value FROM settings"):
                try:
                    values[row["key"]] = json.loads(row["value"])
                except (TypeError, json.JSONDecodeError):
                    values[row["key"]] = row["value"]
        return values

    def set_settings(self, values: dict[str, Any]) -> None:
        with self.connection() as con:
            for key, value in values.items():
                con.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, json.dumps(value, ensure_ascii=False)),
                )

    def clear_all_learning_data(self) -> None:
        """Clear global, weekly, daily and penalty records while preserving settings."""
        with self.connection() as con:
            # Delete children explicitly as a safeguard for databases created by
            # earlier versions that may not have had all FK cascade constraints.
            con.execute("DELETE FROM daily_tasks")
            con.execute("DELETE FROM daily_plans")
            con.execute("DELETE FROM weekly_tasks")
            con.execute("DELETE FROM weekly_plans")
            con.execute("DELETE FROM penalty_tasks")
            con.execute("DELETE FROM global_tasks")
            for key in ("last_weekly_run", "last_daily_run", "last_penalty_run"):
                con.execute("DELETE FROM settings WHERE key=?", (key,))

    # Global plan ----------------------------------------------------------
    def import_global_tasks(self, tasks: Iterable[str], replace: bool = False) -> int:
        clean = [str(x).strip() for x in tasks if str(x).strip()]
        if not clean:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        with self.connection() as con:
            if replace:
                con.execute("DELETE FROM global_tasks")
                con.execute("DELETE FROM weekly_tasks")
                con.execute("DELETE FROM weekly_plans")
                con.execute("DELETE FROM daily_plans")
                con.execute("DELETE FROM penalty_tasks")
            existing = {
                _normalize_import_text(row[0])
                for row in con.execute("SELECT text FROM global_tasks")
            }
            position = int(con.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM global_tasks").fetchone()[0])
            inserted = 0
            code_to_id: dict[str, str] = {}
            import uuid
            for text in clean:
                parsed = _parse_structured_task(text)
                normalized = _normalize_import_text(text)
                if normalized in existing:
                    continue
                task_id = uuid.uuid4().hex
                display_code = parsed[0] if parsed else ""
                parent_id = None
                if display_code and "." in display_code:
                    parent_code = display_code.rsplit(".", 1)[0]
                    parent_id = code_to_id.get(parent_code)
                    if parent_id is None:
                        row = con.execute("SELECT id FROM global_tasks WHERE display_code=?", (parent_code,)).fetchone()
                        parent_id = str(row[0]) if row else None
                con.execute(
                    "INSERT INTO global_tasks(id, text, position, coverage_pct, display_code, parent_id, created_at) "
                    "VALUES(?, ?, ?, 0, ?, ?, ?)",
                    (task_id, text, position, display_code, parent_id, now),
                )
                if display_code:
                    code_to_id[display_code] = task_id
                existing.add(normalized)
                position += 1
                inserted += 1
        return inserted

    def insert_global_tasks_spaced(
        self, tasks: Iterable[str], start_row: int = 1, skip_rows: int = 3
    ) -> dict[str, int]:
        """Insert every non-empty imported row at regular intervals in the global list.

        ``start_row`` is 1-based and identifies the position of the first imported
        row. ``skip_rows`` is the number of existing rows left between two imported
        rows. For example start=2, skip=2 yields: existing-1, imported-1,
        existing-2, existing-3, imported-2, ...
        """
        incoming = [str(x).strip() for x in tasks if str(x).strip()]
        if not incoming:
            return {"added": 0, "start_row": max(1, int(start_row)),
                    "skip_rows": max(0, int(skip_rows))}
        import uuid
        now = datetime.now().isoformat(timespec="seconds")
        start = max(1, int(start_row))
        skip = max(0, int(skip_rows))
        with self.connection() as con:
            rows = [dict(row) for row in con.execute(
                "SELECT id, text, position FROM global_tasks ORDER BY position, id"
            ).fetchall()]
            insert_at = min(start - 1, len(rows))
            for raw in incoming:
                task_id = uuid.uuid4().hex
                parsed = _parse_structured_task(raw)
                new_row = {"id": task_id, "text": raw,
                           "position": insert_at,
                           "display_code": parsed[0] if parsed else "",
                           "parent_id": None}
                rows.insert(insert_at, new_row)
                insert_at += skip + 1
            for position, row in enumerate(rows):
                con.execute(
                    "INSERT INTO global_tasks(id,text,position,coverage_pct,display_code,parent_id,created_at) "
                    "VALUES(?,?,?,0,?,?,?) ON CONFLICT(id) DO UPDATE SET position=excluded.position",
                    (row["id"], row["text"], position, row.get("display_code", ""),
                     row.get("parent_id"), now),
                )
        return {"added": len(incoming), "start_row": start, "skip_rows": skip}

    def merge_updated_global_tasks(self, tasks: Iterable[str]) -> dict[str, int]:
        """Merge an updated CSV, placing unseen detailed rows under matching source topics.

        A CSV row such as ``0001 · Topic [source 1] · New detail`` is matched to an
        existing root row by its topic segment. A new child is stored as
        ``0017.0001 · Topic [source 1] · New detail`` directly after its parent /
        previous siblings. Existing text is never duplicated.
        """
        incoming = [str(x).strip() for x in tasks if str(x).strip()]
        if not incoming:
            return {"added": 0, "duplicates": 0, "matched_anchors": 0}
        import uuid
        now = datetime.now().isoformat(timespec="seconds")
        added = duplicates = 0
        matched_anchor_ids: set[str] = set()
        with self.connection() as con:
            rows = [dict(row) for row in con.execute(
                "SELECT id, text, position, display_code, parent_id FROM global_tasks ORDER BY position, id"
            ).fetchall()]

            # Backfill a display code for rows created by previous app versions.
            for row in rows:
                if not row.get("display_code"):
                    parsed = _parse_structured_task(row["text"])
                    if parsed:
                        row["display_code"] = parsed[0]
                        con.execute("UPDATE global_tasks SET display_code=? WHERE id=?", (parsed[0], row["id"]))

            # Reconstruct hierarchy for previously imported numbered rows, whose
            # internal parent_id may not have existed before this schema version.
            rows_by_code = {str(x.get("display_code")): x for x in rows if x.get("display_code")}
            for row in rows:
                code = str(row.get("display_code") or "")
                if "." not in code or row.get("parent_id"):
                    continue
                parent = rows_by_code.get(code.rsplit(".", 1)[0])
                if parent:
                    row["parent_id"] = parent["id"]
                    con.execute("UPDATE global_tasks SET parent_id=? WHERE id=?", (parent["id"], row["id"]))

            by_text: dict[str, dict[str, Any]] = {}
            roots_by_topic: dict[str, dict[str, Any]] = {}
            by_code: dict[str, dict[str, Any]] = {}
            for row in rows:
                by_text[_normalize_import_text(row["text"])] = row
                code = str(row.get("display_code") or "")
                if code:
                    by_code[code] = row
                parsed = _parse_structured_task(row["text"])
                if parsed and "." not in (code or parsed[0]):
                    roots_by_topic.setdefault(_normalize_topic(parsed[1]), row)

            # Also recognize root topics where code is stored separately but the
            # text was edited/normalized in a prior version.
            for row in rows:
                parsed = _parse_structured_task(row["text"])
                if parsed and "." not in parsed[0]:
                    roots_by_topic.setdefault(_normalize_topic(parsed[1]), row)

            def row_code(row: dict[str, Any]) -> str:
                code = str(row.get("display_code") or "")
                if not code:
                    parsed = _parse_structured_task(row["text"])
                    code = parsed[0] if parsed else ""
                return code

            # Reuse the last source-topic anchor for simple CSVs that list a
            # matched anchor first and then its new details.
            last_anchor: dict[str, Any] | None = None
            last_child_count: dict[str, int] = {}

            for raw in incoming:
                parsed = _parse_structured_task(raw)
                normalized = _normalize_import_text(raw)
                existing_match = by_text.get(normalized)
                if existing_match is None:
                    existing_match = next(
                        (row for existing_key, row in by_text.items() if _near_duplicate(normalized, existing_key)),
                        None,
                    )
                if existing_match:
                    last_anchor = existing_match
                    duplicates += 1
                    matched_anchor_ids.add(str(existing_match.get("parent_id") or existing_match["id"]))
                    continue

                anchor: dict[str, Any] | None = None
                if parsed:
                    topic_key = _normalize_topic(parsed[1])
                    anchor = roots_by_topic.get(topic_key)
                    if anchor is None:
                        # Existing plans may have been imported without numbered
                        # topic fields; recognize a sufficiently close topic phrase.
                        candidates = []
                        for candidate in rows:
                            if candidate.get("parent_id"):
                                continue
                            candidate_parsed = _parse_structured_task(candidate["text"])
                            candidate_topic = candidate_parsed[1] if candidate_parsed else candidate["text"]
                            if _topics_match(parsed[1], candidate_topic):
                                candidates.append(candidate)
                        if len(candidates) == 1:
                            anchor = candidates[0]
                if anchor is None and last_anchor is not None:
                    anchor = last_anchor
                if anchor is None:
                    # No reliable anchor: append as a regular global task, rather
                    # than guessing a potentially incorrect parent relationship.
                    task_id = uuid.uuid4().hex
                    code = parsed[0] if parsed else ""
                    insert_pos = len(rows)
                    text = raw
                    con.execute(
                        "INSERT INTO global_tasks(id,text,position,coverage_pct,display_code,parent_id,created_at) "
                        "VALUES(?,?,?,0,?,NULL,?)",
                        (task_id, text, insert_pos, code, now),
                    )
                    new_row = {"id": task_id, "text": text, "position": insert_pos,
                               "display_code": code, "parent_id": None}
                    rows.append(new_row)
                    by_text[normalized] = new_row
                    if parsed and "." not in parsed[0]:
                        roots_by_topic.setdefault(_normalize_topic(parsed[1]), new_row)
                    if code:
                        by_code[code] = new_row
                    added += 1
                    last_anchor = new_row
                    continue

                # Resolve nested anchors to their top-level parent.
                root = anchor
                if anchor.get("parent_id"):
                    root = next((x for x in rows if x["id"] == anchor["parent_id"]), anchor)
                matched_anchor_ids.add(str(root["id"]))
                base_code = row_code(root)
                if not base_code:
                    # Assign a stable 4-digit root code for a previously unnumbered
                    # anchor before adding its first child.
                    base_code = f"{int(root['position']) + 1:04d}"
                    root["display_code"] = base_code
                    con.execute("UPDATE global_tasks SET display_code=? WHERE id=?", (base_code, root["id"]))
                    parsed_root = _parse_structured_task(root["text"])
                    if parsed_root is None:
                        root["text"] = f"{base_code} · {root['text']}"
                        con.execute("UPDATE global_tasks SET text=? WHERE id=?", (root["text"], root["id"]))
                        by_text[_normalize_import_text(root["text"])] = root
                    by_code[base_code] = root

                # A repeated imported detail is a duplicate even if its CSV code differs.
                incoming_payload = _normalize_import_text(raw)
                if incoming_payload in by_text:
                    duplicates += 1
                    last_anchor = by_text[incoming_payload]
                    continue

                child_number = last_child_count.get(root["id"], 0)
                if child_number == 0:
                    prefix = base_code + "."
                    child_number = max(
                        (int(str(x.get("display_code") or "").rsplit(".", 1)[-1])
                         for x in rows if str(x.get("display_code") or "").startswith(prefix)
                         and str(x.get("display_code") or "").count(".") == base_code.count(".") + 1
                         and str(x.get("display_code") or "").rsplit(".", 1)[-1].isdigit()),
                        default=0,
                    )
                child_number += 1
                last_child_count[root["id"]] = child_number
                child_code = f"{base_code}.{child_number:04d}"

                if parsed:
                    topic, detail = parsed[1], parsed[2]
                else:
                    # Preserve a plain incoming row verbatim after the generated ID.
                    topic, detail = "Дополнение", raw
                child_text = f"{child_code} · {topic} · {detail}"
                child_norm = _normalize_import_text(child_text)
                if child_norm in by_text:
                    duplicates += 1
                    last_anchor = by_text[child_norm]
                    continue

                # Keep children together immediately after the root's existing children.
                root_position = next(i for i, x in enumerate(rows) if x["id"] == root["id"])
                child_indices = [i for i, x in enumerate(rows) if x.get("parent_id") == root["id"]]
                insert_index = max([root_position, *child_indices]) + 1
                task_id = uuid.uuid4().hex
                new_row = {"id": task_id, "text": child_text, "position": insert_index,
                           "display_code": child_code, "parent_id": root["id"]}
                rows.insert(insert_index, new_row)
                for pos, row in enumerate(rows):
                    row["position"] = pos
                con.execute(
                    "INSERT INTO global_tasks(id,text,position,coverage_pct,display_code,parent_id,created_at) "
                    "VALUES(?,?,?,0,?,?,?)",
                    (task_id, child_text, insert_index, child_code, root["id"], now),
                )
                for pos, row in enumerate(rows):
                    if row["id"] != task_id:
                        con.execute("UPDATE global_tasks SET position=? WHERE id=?", (pos, row["id"]))
                by_text[child_norm] = new_row
                by_code[child_code] = new_row
                added += 1
                last_anchor = root

            # Keep positions contiguous and deterministic after mixed inserts.
            for pos, row in enumerate(rows):
                con.execute("UPDATE global_tasks SET position=? WHERE id=?", (pos, row["id"]))
        return {"added": added, "duplicates": duplicates, "matched_anchors": len(matched_anchor_ids)}

    def global_tasks(self) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                "SELECT id, text, position, coverage_pct, child_task_ids, completed_child_task_ids, "
                "display_code, parent_id, difficulty, estimated_hours, planned_subtasks "
                "FROM global_tasks ORDER BY position, id"
            ).fetchall()
        return [dict(row) for row in rows]

    def eligible_global_tasks(self, coverage_threshold: float, exclude_ids: Iterable[str], limit: int) -> list[dict[str, Any]]:
        """Fetch only the first requested number of unfinished global topics."""
        excluded = [str(x) for x in exclude_ids if str(x)]
        query = (
            "SELECT id, text, position, coverage_pct, child_task_ids, completed_child_task_ids, "
            "display_code, parent_id, difficulty, estimated_hours, planned_subtasks "
            "FROM global_tasks WHERE coverage_pct < ?"
        )
        params: list[Any] = [float(coverage_threshold)]
        if excluded:
            query += " AND id NOT IN (" + ",".join("?" for _ in excluded) + ")"
            params.extend(excluded)
        query += " ORDER BY position, id LIMIT ?"
        params.append(max(1, min(100, int(limit))))
        with self.connection() as con:
            rows = con.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_global_task_analysis(
        self, global_id: str, difficulty: int, estimated_hours: float, planned_subtasks: int
    ) -> None:
        """Persist AI analysis of the complete global topic."""
        with self.connection() as con:
            con.execute(
                "UPDATE global_tasks SET difficulty=?, estimated_hours=?, planned_subtasks=? WHERE id=?",
                (max(1, min(5, int(difficulty))), max(0.1, float(estimated_hours)),
                 max(1, int(planned_subtasks)), str(global_id)),
            )

    def last_completed_global_task_id(self) -> str | None:
        with self.connection() as con:
            row = con.execute(
                """SELECT global_task_id FROM daily_tasks
                   WHERE global_task_id IS NOT NULL AND completed=1
                   ORDER BY completed_at DESC, id DESC LIMIT 1"""
            ).fetchone()
        return str(row[0]) if row else None

    def refresh_child_coverage(self) -> dict[str, float]:
        updates: dict[str, float] = {}
        with self.connection() as con:
            rows = con.execute(
                "SELECT id, child_task_ids, completed_child_task_ids FROM global_tasks"
            ).fetchall()
            for row in rows:
                all_ids = [x for x in str(row["child_task_ids"] or "").split(",") if x.strip()]
                done_ids = {x for x in str(row["completed_child_task_ids"] or "").split(",") if x.strip()}
                if all_ids:
                    pct = len(done_ids.intersection(all_ids)) * 100.0 / len(all_ids)
                    con.execute("UPDATE global_tasks SET coverage_pct=? WHERE id=?", (pct, row["id"]))
                    updates[str(row["id"])] = pct
        return updates

    def update_global_coverage(self, updates: dict[str, float]) -> None:
        with self.connection() as con:
            for task_id, coverage in updates.items():
                con.execute(
                    "UPDATE global_tasks SET coverage_pct=? WHERE id=?",
                    (max(0.0, min(100.0, float(coverage))), task_id),
                )

    def global_progress(self) -> float:
        with self.connection() as con:
            row = con.execute(
                "SELECT COALESCE(AVG(coverage_pct), 0) AS p FROM global_tasks"
            ).fetchone()
        return float(row["p"] or 0)

    # Weekly plan ----------------------------------------------------------
    def replace_weekly_plan(self, week_start: str, items: list[dict[str, Any]]) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connection() as con:
            old = con.execute("SELECT id FROM weekly_plans WHERE week_start=?", (week_start,)).fetchone()
            if old:
                con.execute("DELETE FROM weekly_plans WHERE id=?", (old["id"],))
            cur = con.execute(
                "INSERT INTO weekly_plans(week_start, generated_at) VALUES(?, ?)",
                (week_start, now),
            )
            plan_id = int(cur.lastrowid)
            for pos, item in enumerate(items):
                con.execute(
                    """INSERT INTO weekly_tasks
                       (plan_id, global_task_id, text, day_slot, estimated_hours, position)
                       VALUES(?, ?, ?, ?, ?, ?)""",
                    (
                        plan_id,
                        item.get("global_id"),
                        str(item["text"]).strip(),
                        int(item.get("day_slot", 0)),
                        max(0.05, float(item.get("estimated_hours", 0.5))),
                        pos,
                    ),
                )
        return plan_id

    def weekly_plan(self, week_start: str) -> dict[str, Any] | None:
        with self.connection() as con:
            plan = con.execute(
                "SELECT id, week_start, generated_at FROM weekly_plans WHERE week_start=?",
                (week_start,),
            ).fetchone()
            if not plan:
                return None
            tasks = con.execute(
                """SELECT id, global_task_id, text, day_slot, estimated_hours, position, completed
                   FROM weekly_tasks WHERE plan_id=? ORDER BY position, id""",
                (plan["id"],),
            ).fetchall()
        return {"id": plan["id"], "week_start": plan["week_start"], "tasks": [dict(x) for x in tasks]}

    def weekly_progress(self, week_start: str) -> float:
        plan = self.weekly_plan(week_start)
        if not plan or not plan["tasks"]:
            return 0.0
        return sum(1 for x in plan["tasks"] if x["completed"]) * 100.0 / len(plan["tasks"])

    def set_weekly_task_completion(self, task_id: int, completed: bool) -> None:
        with self.connection() as con:
            con.execute(
                "UPDATE weekly_tasks SET completed=?, completed_at=? WHERE id=?",
                (int(completed), datetime.now().isoformat(timespec="seconds") if completed else None, task_id),
            )

    # Daily plan -----------------------------------------------------------
    def daily_plan(self, plan_date: str) -> dict[str, Any] | None:
        with self.connection() as con:
            plan = con.execute(
                "SELECT id, plan_date, generated_at FROM daily_plans WHERE plan_date=?",
                (plan_date,),
            ).fetchone()
            if not plan:
                return None
            tasks = con.execute(
                """SELECT id, weekly_task_id, global_task_id, text, position, estimated_hours, completed,
                          completed_at, rolled_forward, source_daily_id
                   FROM daily_tasks WHERE plan_id=? ORDER BY position, id""",
                (plan["id"],),
            ).fetchall()
        return {"id": plan["id"], "date": plan["plan_date"], "tasks": [dict(x) for x in tasks]}

    @staticmethod
    def _daily_trim_selection(
        tasks: list[dict[str, Any]], max_tasks: int, max_hours: float
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        """Choose unfinished tail rows to remove until count and hours fit."""
        max_tasks = max(1, int(max_tasks))
        max_hours = max(0.0, float(max_hours))
        kept = list(tasks)
        removed: list[dict[str, Any]] = []
        total_hours = sum(max(0.05, float(x.get("estimated_hours", 0.25))) for x in kept)
        for task in reversed(tasks):
            if len(kept) <= max_tasks and total_hours <= max_hours + 0.001:
                break
            if bool(task.get("completed")):
                continue
            kept.remove(task)
            removed.append(task)
            total_hours -= max(0.05, float(task.get("estimated_hours", 0.25)))
        return kept, removed, max(0.0, total_hours)

    def preview_daily_trim(self, plan_date: str, max_tasks: int, max_hours: float) -> dict[str, Any]:
        """Read-only preview for the confirmation dialog before manual recalculation."""
        plan = self.daily_plan(plan_date) or {"tasks": []}
        kept, removed, remaining_hours = self._daily_trim_selection(plan.get("tasks", []), max_tasks, max_hours)
        kept_hours = sum(max(0.05, float(x.get("estimated_hours", 0.25))) for x in kept)
        completed_block = len(kept) > max_tasks or kept_hours > float(max_hours) + 0.001
        return {
            "removed_count": len(removed),
            "removed_tasks": [{"id": int(x["id"]), "text": str(x["text"]),
                               "estimated_hours": float(x.get("estimated_hours", 0.25))} for x in removed],
            "remaining_count": len(kept),
            "remaining_hours": remaining_hours,
            "completed_tasks_prevent_limit": completed_block,
            "max_tasks": int(max_tasks),
            "max_hours": float(max_hours),
        }

    def trim_daily_plan_to_limits(self, plan_date: str, max_tasks: int, max_hours: float) -> dict[str, Any]:
        """Remove only unfinished tail tasks until the current day fits both limits.

        Completed work is immutable and is never deleted. Removed task IDs are
        detached from their global topic's child/completed ID lists so progress
        percentages remain internally consistent.
        """
        with self.connection() as con:
            plan = con.execute("SELECT id FROM daily_plans WHERE plan_date=?", (plan_date,)).fetchone()
            if not plan:
                return {"removed_count": 0, "removed_tasks": [], "remaining_count": 0,
                        "remaining_hours": 0.0, "completed_tasks_prevent_limit": False}
            rows = con.execute(
                """SELECT id, global_task_id, weekly_task_id, text, position, estimated_hours,
                          completed, completed_at, rolled_forward, source_daily_id
                   FROM daily_tasks WHERE plan_id=? ORDER BY position, id""",
                (int(plan["id"]),),
            ).fetchall()
            tasks = [dict(x) for x in rows]
            kept, removed, remaining_hours = self._daily_trim_selection(tasks, max_tasks, max_hours)
            if not removed:
                return {
                    "removed_count": 0, "removed_tasks": [], "remaining_count": len(kept),
                    "remaining_hours": remaining_hours,
                    "completed_tasks_prevent_limit": (
                        len(kept) > int(max_tasks) or remaining_hours > float(max_hours) + 0.001
                    ),
                }

            removed_ids = [int(x["id"]) for x in removed]
            by_global: dict[str, list[str]] = {}
            for row in removed:
                if row.get("global_task_id"):
                    by_global.setdefault(str(row["global_task_id"]), []).append(str(row["id"]))
            for global_id, ids_to_remove in by_global.items():
                parent = con.execute(
                    "SELECT child_task_ids, completed_child_task_ids FROM global_tasks WHERE id=?",
                    (global_id,),
                ).fetchone()
                if not parent:
                    continue
                removed_set = set(ids_to_remove)
                all_ids = [x for x in str(parent["child_task_ids"] or "").split(",") if x and x not in removed_set]
                done_ids = [x for x in str(parent["completed_child_task_ids"] or "").split(",")
                            if x and x in set(all_ids)]
                coverage = len(set(done_ids).intersection(all_ids)) * 100.0 / len(all_ids) if all_ids else 0.0
                con.execute(
                    "UPDATE global_tasks SET child_task_ids=?, completed_child_task_ids=?, coverage_pct=? WHERE id=?",
                    (",".join(all_ids), ",".join(done_ids), coverage, global_id),
                )
            con.executemany("DELETE FROM daily_tasks WHERE id=?", [(x,) for x in removed_ids])
            for position, row in enumerate(kept):
                con.execute("UPDATE daily_tasks SET position=? WHERE id=?", (position, int(row["id"])))

            kept_hours = sum(max(0.05, float(x.get("estimated_hours", 0.25))) for x in kept)
            blocked = len(kept) > int(max_tasks) or kept_hours > float(max_hours) + 0.001
            return {
                "removed_count": len(removed),
                "removed_tasks": [{"id": int(x["id"]), "text": str(x["text"]),
                                    "estimated_hours": float(x.get("estimated_hours", 0.25))} for x in removed],
                "remaining_count": len(kept),
                "remaining_hours": kept_hours,
                "completed_tasks_prevent_limit": blocked,
                "max_tasks": int(max_tasks),
                "max_hours": float(max_hours),
            }

    def overdue_daily_tasks(self, before_date: str) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                """SELECT dt.id, dt.weekly_task_id, dt.global_task_id, dt.text, dt.estimated_hours, dp.plan_date
                   FROM daily_tasks dt JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dp.plan_date < ? AND dt.completed=0 AND dt.rolled_forward=0
                   ORDER BY dp.plan_date, dt.position""",
                (before_date,),
            ).fetchall()
        return [dict(x) for x in rows]

    def mark_rolled_forward(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if not ids:
            return
        with self.connection() as con:
            con.executemany("UPDATE daily_tasks SET rolled_forward=1 WHERE id=?", [(x,) for x in ids])

    def historical_uncompleted_daily_tasks(self, before_date: str) -> list[dict[str, Any]]:
        """All missed historical rows, including source rows already rolled to another day."""
        with self.connection() as con:
            rows = con.execute(
                """SELECT dt.id, dt.weekly_task_id, dt.global_task_id, dt.text, dt.estimated_hours, dp.plan_date
                   FROM daily_tasks dt JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dp.plan_date < ? AND dt.completed=0
                   ORDER BY dp.plan_date, dt.position""",
                (before_date,),
            ).fetchall()
        return [dict(x) for x in rows]

    def uncompleted_daily_tasks_for_date(self, plan_date: str) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                """SELECT dt.id, dt.global_task_id, dt.text, dt.estimated_hours
                   FROM daily_tasks dt JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dp.plan_date=? AND dt.completed=0
                   ORDER BY dt.position, dt.id""",
                (plan_date,),
            ).fetchall()
        return [dict(x) for x in rows]

    def global_child_materials(self, global_id: str) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                "SELECT id, text, completed FROM daily_tasks WHERE global_task_id=? ORDER BY id",
                (global_id,),
            ).fetchall()
        return [dict(x) for x in rows]

    def replace_daily_plan(
        self,
        plan_date: str,
        carried: list[dict[str, Any]],
        generated: list[dict[str, Any]],
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connection() as con:
            old = con.execute("SELECT id FROM daily_plans WHERE plan_date=?", (plan_date,)).fetchone()
            if old:
                con.execute("DELETE FROM daily_plans WHERE id=?", (old["id"],))
            cur = con.execute(
                "INSERT INTO daily_plans(plan_date, generated_at) VALUES(?, ?)",
                (plan_date, now),
            )
            plan_id = int(cur.lastrowid)
            position = 0
            for item in carried:
                con.execute(
                    """INSERT INTO daily_tasks
                       (plan_id, weekly_task_id, global_task_id, text, position, estimated_hours, source_daily_id)
                       VALUES(?, ?, ?, ?, ?, ?, ?)""",
                    (
                        plan_id,
                        item.get("weekly_task_id"),
                        item.get("global_task_id"),
                        str(item["text"]).strip(),
                        position,
                        max(0.05, float(item.get("estimated_hours", 0.25))),
                        item.get("id"),
                    ),
                )
                position += 1
            for item in generated:
                con.execute(
                    """INSERT INTO daily_tasks
                       (plan_id, weekly_task_id, global_task_id, text, position, estimated_hours)
                       VALUES(?, ?, ?, ?, ?, ?)""",
                    (
                        plan_id,
                        item.get("weekly_task_id"),
                        item.get("global_task_id"),
                        str(item["text"]).strip(),
                        position,
                        max(0.05, float(item.get("estimated_hours", 0.25))),
                    ),
                )
                position += 1
            child_rows = con.execute(
                "SELECT id, global_task_id FROM daily_tasks WHERE plan_id=? AND global_task_id IS NOT NULL",
                (plan_id,),
            ).fetchall()
            for child in child_rows:
                row = con.execute("SELECT child_task_ids FROM global_tasks WHERE id=?", (child["global_task_id"],)).fetchone()
                if not row:
                    continue
                ids = [x for x in str(row[0] or "").split(",") if x]
                child_id = str(child["id"])
                if child_id not in ids:
                    ids.append(child_id)
                    con.execute("UPDATE global_tasks SET child_task_ids=? WHERE id=?", (",".join(ids), child["global_task_id"]))
        return plan_id

    def ensure_daily_plan_row(self, plan_date: str) -> int:
        with self.connection() as con:
            row = con.execute("SELECT id FROM daily_plans WHERE plan_date=?", (plan_date,)).fetchone()
            if row:
                return int(row[0])
            cur = con.execute(
                "INSERT INTO daily_plans(plan_date, generated_at) VALUES(?, ?)",
                (plan_date, datetime.now().isoformat(timespec="seconds")),
            )
            return int(cur.lastrowid)

    def append_daily_tasks(self, plan_date: str, generated: list[dict[str, Any]]) -> int:
        if not generated:
            self.ensure_daily_plan_row(plan_date)
            return 0
        with self.connection() as con:
            plan = con.execute("SELECT id FROM daily_plans WHERE plan_date=?", (plan_date,)).fetchone()
            if not plan:
                cur = con.execute(
                    "INSERT INTO daily_plans(plan_date, generated_at) VALUES(?, ?)",
                    (plan_date, datetime.now().isoformat(timespec="seconds")),
                )
                plan_id = int(cur.lastrowid)
            else:
                plan_id = int(plan[0])
            position = int(con.execute(
                "SELECT COALESCE(MAX(position), -1)+1 FROM daily_tasks WHERE plan_id=?", (plan_id,)
            ).fetchone()[0])
            inserted = 0
            for item in generated:
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                cur = con.execute(
                    """INSERT INTO daily_tasks
                       (plan_id, weekly_task_id, global_task_id, text, position, estimated_hours, source_daily_id)
                       VALUES(?, ?, ?, ?, ?, ?, ?)""",
                    (plan_id, item.get("weekly_task_id"), item.get("global_task_id"), text,
                     position, max(0.05, float(item.get("estimated_hours", 0.25))), item.get("id")),
                )
                child_id = str(cur.lastrowid)
                global_id = item.get("global_task_id")
                if global_id:
                    row = con.execute(
                        "SELECT child_task_ids, completed_child_task_ids FROM global_tasks WHERE id=?", (global_id,)
                    ).fetchone()
                    if row:
                        ids = [x for x in str(row[0] or "").split(",") if x]
                        completed_ids = [x for x in str(row[1] or "").split(",") if x]
                        # A carried row is a replacement for its old daily ID, not
                        # an additional child action in the global progress ratio.
                        source_id = str(item.get("id", ""))
                        if source_id:
                            ids = [x for x in ids if x != source_id]
                            completed_ids = [x for x in completed_ids if x != source_id]
                        if child_id not in ids:
                            ids.append(child_id)
                        con.execute(
                            "UPDATE global_tasks SET child_task_ids=?, completed_child_task_ids=? WHERE id=?",
                            (",".join(ids), ",".join(completed_ids), global_id),
                        )
                inserted += 1
                position += 1
        return inserted

    def toggle_daily_task(self, task_id: int) -> bool:
        with self.connection() as con:
            row = con.execute("SELECT completed, global_task_id FROM daily_tasks WHERE id=?", (task_id,)).fetchone()
            if not row:
                return False
            completed = not bool(row["completed"])
            con.execute(
                "UPDATE daily_tasks SET completed=?, completed_at=? WHERE id=?",
                (int(completed), datetime.now().isoformat(timespec="seconds") if completed else None, task_id),
            )
            global_id = row["global_task_id"]
            if global_id:
                parent = con.execute(
                    "SELECT child_task_ids, completed_child_task_ids FROM global_tasks WHERE id=?", (global_id,)
                ).fetchone()
                if parent:
                    all_ids = [x for x in str(parent["child_task_ids"] or "").split(",") if x]
                    done_ids = [x for x in str(parent["completed_child_task_ids"] or "").split(",") if x]
                    child_id = str(task_id)
                    if completed and child_id not in done_ids:
                        done_ids.append(child_id)
                    elif not completed:
                        done_ids = [x for x in done_ids if x != child_id]
                    pct = len(set(done_ids).intersection(all_ids)) * 100.0 / len(all_ids) if all_ids else 0.0
                    con.execute(
                        "UPDATE global_tasks SET completed_child_task_ids=?, coverage_pct=? WHERE id=?",
                        (",".join(done_ids), pct, global_id),
                    )
            weekly_id = con.execute(
                "SELECT weekly_task_id FROM daily_tasks WHERE id=?", (task_id,)
            ).fetchone()[0]
            if weekly_id is not None:
                linked = con.execute(
                    "SELECT COUNT(*) AS n, SUM(CASE WHEN completed=1 THEN 1 ELSE 0 END) AS done "
                    "FROM daily_tasks WHERE weekly_task_id=? AND rolled_forward=0",
                    (weekly_id,),
                ).fetchone()
                is_done = linked["n"] > 0 and linked["done"] == linked["n"]
                con.execute(
                    "UPDATE weekly_tasks SET completed=?, completed_at=? WHERE id=?",
                    (
                        int(is_done),
                        datetime.now().isoformat(timespec="seconds") if is_done else None,
                        weekly_id,
                    ),
                )
        return completed

    def completed_materials(self, limit: int = 300) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                """SELECT dt.text, dp.plan_date
                   FROM daily_tasks dt JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dt.completed=1 ORDER BY dp.plan_date DESC, dt.id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(x) for x in rows]

    def pending_daily_materials(self, limit: int = 300) -> list[dict[str, Any]]:
        with self.connection() as con:
            rows = con.execute(
                """SELECT dt.id, dt.text, dp.plan_date
                   FROM daily_tasks dt JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dt.completed=0 ORDER BY dp.plan_date DESC, dt.id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(x) for x in rows]

    def daily_progress(self, plan_date: str) -> float:
        plan = self.daily_plan(plan_date)
        if not plan or not plan["tasks"]:
            return 0.0
        return sum(1 for x in plan["tasks"] if x["completed"]) * 100.0 / len(plan["tasks"])

    # Not-completed / penalty list ----------------------------------------
    def penalty_tasks(self, include_ready: bool = False) -> list[dict[str, Any]]:
        query = "SELECT id, text, source_daily_id, not_completed_count, not_completed_ready, last_seen FROM penalty_tasks"
        if not include_ready:
            query += " WHERE not_completed_ready=0"
        query += " ORDER BY not_completed_ready ASC, not_completed_count DESC, last_seen DESC"
        with self.connection() as con:
            rows = con.execute(query).fetchall()
        return [dict(x) for x in rows]

    def add_or_refresh_penalty(self, text: str, source_daily_id: int | None = None, count_date: str | None = None) -> int:
        text = text.strip()
        if not text:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        count_date = count_date or now[:10]
        with self.connection() as con:
            cur = con.execute(
                "INSERT INTO penalty_tasks(text, source_daily_id, not_completed_count, not_completed_ready, last_seen, last_counted_date, created_at) "
                "VALUES(?, ?, 1, 0, ?, ?, ?)",
                (text, source_daily_id, now, count_date, now),
            )
            return int(cur.lastrowid)

    def increment_penalty_for_day(self, penalty_id: int, source_daily_id: int, day_key: str) -> bool:
        with self.connection() as con:
            cur = con.execute(
                """UPDATE penalty_tasks
                   SET not_completed_count=not_completed_count+1, last_seen=?,
                       last_counted_date=?, source_daily_id=?
                   WHERE id=? AND not_completed_ready=0 AND last_counted_date<>?""",
                (datetime.now().isoformat(timespec="seconds"), day_key, source_daily_id, penalty_id, day_key),
            )
            return cur.rowcount > 0

    def increment_penalty(self, penalty_id: int, amount: int = 1) -> None:
        with self.connection() as con:
            con.execute(
                "UPDATE penalty_tasks SET not_completed_count=not_completed_count+?, last_seen=? WHERE id=? AND not_completed_ready=0",
                (amount, datetime.now().isoformat(timespec="seconds"), penalty_id),
            )

    def set_penalty_ready(self, penalty_id: int, ready: bool = True) -> None:
        with self.connection() as con:
            con.execute(
                "UPDATE penalty_tasks SET not_completed_ready=? WHERE id=?",
                (int(ready), penalty_id),
            )

    def summary_counts(self) -> dict[str, int]:
        with self.connection() as con:
            global_count = con.execute("SELECT COUNT(*) FROM global_tasks").fetchone()[0]
            penalty_count = con.execute(
                "SELECT COUNT(*) FROM penalty_tasks WHERE not_completed_ready=0"
            ).fetchone()[0]
            daily_count = con.execute(
                """SELECT COUNT(*) FROM daily_tasks dt
                   JOIN daily_plans dp ON dp.id=dt.plan_id
                   WHERE dp.plan_date=date('now','localtime') AND dt.completed=0"""
            ).fetchone()[0]
        return {"global": int(global_count), "penalty": int(penalty_count), "pending": int(daily_count)}
