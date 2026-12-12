from __future__ import annotations

import unittest
from pathlib import Path

UI_SOURCE = (Path(__file__).resolve().parents[1] / "ui.py").read_text(encoding="utf-8")


class DesktopSettingsSourceTests(unittest.TestCase):
    def test_numeric_controls_have_explicit_wide_arrows_and_right_gutter(self):
        self.assertIn("control.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)", UI_SOURCE)
        self.assertIn("control.setMinimumWidth(190)", UI_SOURCE)
        self.assertIn("page.setContentsMargins(18, 12, 86, 16)", UI_SOURCE)
        self.assertIn("width:58px; height:27px", UI_SOURCE)

    def test_immediate_day_calculation_is_available_inside_settings(self):
        self.assertIn("РАССЧИТАТЬ ДЕНЬ СЕЙЧАС", UI_SOURCE)
        self.assertIn("self.calculate_day_requested = True", UI_SOURCE)
        self.assertIn("self.planner.generate_daily(today, force=True, progress=report, recalculate=True)", UI_SOURCE)
        self.assertIn("self.db.preview_daily_trim(today.isoformat(), task_limit, hour_limit)", UI_SOURCE)
        self.assertIn("Выполненные задачи не удаляются.", UI_SOURCE)

    def test_spaced_csv_import_uses_saved_start_row_and_skip_settings(self):
        self.assertIn("Загрузить CSV: вставить равномерно через N строк", UI_SOURCE)
        self.assertIn('"csv_insert_start_row": self.csv_insert_start_row.value()', UI_SOURCE)
        self.assertIn('"csv_insert_skip_rows": self.csv_insert_skip_rows.value()', UI_SOURCE)
        self.assertIn('self.db.insert_global_tasks_spaced(tasks, start_row=start, skip_rows=skip)', UI_SOURCE)

    def test_logs_are_a_settings_tab_and_refresh_while_open(self):
        self.assertIn('tabs.addTab(self._scroll_page(logs_page), "Логи")', UI_SOURCE)
        self.assertIn("self.logs_timer.setInterval(2500)", UI_SOURCE)
        self.assertIn("read_recent_events(500)", UI_SOURCE)

    def test_penalty_visibility_and_live_recheck_are_in_desktop_settings(self):
        self.assertIn("Показывать штрафные задачи в нижней строке", UI_SOURCE)
        self.assertIn("refresh_penalties(count_uncompleted=False)", UI_SOURCE)


if __name__ == "__main__":
    unittest.main()
