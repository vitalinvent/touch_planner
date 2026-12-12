from __future__ import annotations

import csv
import os
import sys
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QTime, QObject, QEvent
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPalette, QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QMenu, QScroller,
    QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QProgressBar, QScrollArea, QSizePolicy,
    QSpinBox, QStackedWidget, QTabWidget, QTimeEdit, QVBoxLayout, QWidget,
    QStyle, QStyleOptionButton, QStylePainter, QPlainTextEdit, QAbstractSpinBox,
)
from PySide6.QtCore import QUrl

from database import Database
from planner import Planner, WEEKDAY_NAMES
from event_log import log_event, read_recent_events
from web_server import create_server, local_lan_ip

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("TOUCH_PLANNER_DB", str(APP_DIR / "data" / "planner.sqlite3")))


class JobWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, func: Callable[..., Any], with_progress: bool = False):
        super().__init__()
        self.func = func
        self.with_progress = with_progress

    def run(self) -> None:
        try:
            result = self.func(self.progress.emit) if self.with_progress else self.func()
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class SettingsDialog(QDialog):
    """Touch-first full-screen settings dialog."""

    def __init__(self, settings: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.clear_all_requested = False
        self.calculate_day_requested = False
        self.setWindowTitle("Настройки")
        self.setMinimumSize(720, 520)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        general = QWidget()
        form = QFormLayout(general)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.hours = self._double(settings, "hours_per_day", 0.25, 16, 0.25, 2)
        self.font_size = self._spin(settings, "task_font_size", 10, 42, 20)
        self.covered = self._spin(settings, "covered_threshold", 50, 100, 90)
        self.match = self._spin(settings, "semantic_match_threshold", 40, 100, 75)
        self.minimum = self._spin(settings, "daily_min_tasks", 4, 100, 24)
        self.steps = self._spin(settings, "daily_steps_per_global", 1, 12, 8)
        self.daily_sources = self._spin(settings, "daily_source_limit", 1, 100, 4)
        self.csv_insert_start_row = self._spin(settings, "csv_insert_start_row", 1, 1000000, 1)
        self.csv_insert_skip_rows = self._spin(settings, "csv_insert_skip_rows", 0, 1000000, 3)
        self.top_height = self._spin(settings, "top_button_height", 44, 180, 72)
        self.global_item_height = self._spin(settings, "global_item_height", 25, 180, 35)
        self.daily_item_height = self._spin(settings, "daily_item_height", 25, 180, 35)
        self.penalty_height = self._spin(settings, "penalty_item_height", 30, 180, 58)
        self.search_prefix = QLineEdit(str(settings.get("search_prefix", "")))
        self.search_enabled = QCheckBox("Включить кнопку поиска задач Google")
        self.search_enabled.setToolTip("Показывать кнопку поиска, открывающую Google с текстом выбранной дневной задачи")
        self.search_enabled.setChecked(bool(settings.get("task_search_enabled", True)))
        self.ai_task_check = QCheckBox("Разрешить нейросети проверять покрытие и штрафные задачи")
        self.ai_task_check.setChecked(bool(settings.get("ai_task_check_enabled", True)))
        self.show_penalty_tasks = QCheckBox("Показывать штрафные задачи в нижней строке")
        self.show_penalty_tasks.setToolTip("Скрывать штрафную задачу, когда настройка выключена; прогресс длительных операций всё равно будет показан")
        self.show_penalty_tasks.setChecked(bool(settings.get("show_penalty_tasks", True)))
        fields = [
            ("Часов по умолчанию в день", self.hours),
            ("Размер текста задач", self.font_size),
            ("Порог покрытия глобальной темы, %", self.covered),
            ("Порог смыслового совпадения, %", self.match),
            ("Максимум задач в дневном списке", self.minimum),
            ("Максимум дневных шагов от одной глобальной темы (AI выбирает количество)", self.steps),
            ("Глобальных тем для дневной декомпозиции (минимум 1)", self.daily_sources),
            ("CSV: номер строки для первой вставки (с 1)", self.csv_insert_start_row),
            ("CSV: пропускать существующих строк между вставками", self.csv_insert_skip_rows),
            ("Высота верхних кнопок, px", self.top_height),
            ("Высота строк общего списка, px", self.global_item_height),
            ("Высота строк дневного списка, px", self.daily_item_height),
            ("Высота нижней информационной строки, px", self.penalty_height),
            ("Строка перед текстом поиска Google", self.search_prefix),
        ]
        for label, control in fields:
            form.addRow(label, control)
        form.addRow("Поиск", self.search_enabled)
        form.addRow("AI-проверка задач", self.ai_task_check)
        form.addRow("Штрафные задачи", self.show_penalty_tasks)
        note = QLabel(
            "Нейросеть оценивает каждую исходную тему: сложность 1–5, полные часы на освоение "
            "и общее число подзадач. Затем выбирает конкретные дневные действия в пределах "
            "лимита часов для выбранного дня и максимального числа задач. Если лимит задач или "
            "часов достигнут, новые действия не добавляются."
        )
        note.setWordWrap(True)
        note.setObjectName("settingsNote")
        form.addRow(note)
        self.calculate_day_button = QPushButton("РАССЧИТАТЬ ДЕНЬ СЕЙЧАС")
        self.calculate_day_button.setMinimumHeight(64)
        self.calculate_day_button.setToolTip(
            "Сразу запустить AI-анализ следующих доступных глобальных тем и добавить дневные шаги, "
            "не превышая дневной лимит часов и максимальное число задач"
        )
        self.calculate_day_button.clicked.connect(self._request_day_calculation)
        form.addRow(self.calculate_day_button)
        tabs.addTab(self._scroll_page(general), "Экран и план")

        ai = QWidget()
        ai_form = QFormLayout(ai)
        ai_form.setVerticalSpacing(12)
        self.provider = QComboBox()
        self.provider.addItem("Ollama", "ollama")
        self.provider.addItem("OpenAI-совместимый API", "openai")
        self.provider.setCurrentIndex(max(0, self.provider.findData(settings.get("provider", "ollama"))))
        self.base_url = QLineEdit(str(settings.get("base_url", "http://127.0.0.1:11434")))
        self.model = QLineEdit(str(settings.get("model", "qwen3:8b")))
        self.api_key = QLineEdit(str(settings.get("api_key", "")))
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.temp = self._double(settings, "temperature", 0, 2, 0.05, 0.25)
        self.timeout = self._spin(settings, "timeout", 20, 900, 180)
        self.daily_tokens = self._spin(settings, "daily_max_tokens", 256, 8192, 2048)
        self.thinking = QCheckBox("Включить thinking для обычных AI-задач")
        self.thinking.setChecked(bool(settings.get("thinking", False)))
        self.compare_mode = QComboBox()
        self.compare_mode.addItem("Точный", "exact")
        self.compare_mode.addItem("Сбалансированный", "balanced")
        self.compare_mode.addItem("Быстрый", "fast")
        self.compare_mode.setCurrentIndex(max(0, self.compare_mode.findData(settings.get("compare_mode", "balanced"))))
        self.compare_candidates = self._spin(settings, "compare_candidates", 5, 50, 10)
        self.compare_batch = self._spin(settings, "compare_batch_size", 1, 10, 3)
        self.compare_parallel = self._spin(settings, "compare_parallel", 1, 4, 2)
        self.compare_thinking = QCheckBox("Thinking при сравнении CSV")
        self.compare_thinking.setChecked(bool(settings.get("compare_thinking", False)))
        self.compare_tokens = self._spin(settings, "compare_max_tokens", 128, 2048, 384)
        self.compare_timeout = self._spin(settings, "compare_timeout", 30, 300, 120)
        self.compare_mode.currentIndexChanged.connect(self._apply_compare_preset)
        for label, control in [
            ("Провайдер", self.provider), ("Base URL", self.base_url),
            ("Модель", self.model), ("API key", self.api_key),
            ("Temperature", self.temp), ("Тайм-аут, сек.", self.timeout),
            ("Максимум токенов ответа для дневного AI-планирования", self.daily_tokens),
            ("Режим рассуждения", self.thinking),
            ("Режим интеллектуального сравнения", self.compare_mode),
            ("Кандидатов после локального поиска", self.compare_candidates),
            ("Задач в одном запросе сравнения", self.compare_batch),
            ("Параллельных запросов сравнения", self.compare_parallel),
            ("Максимум токенов ответа сравнения", self.compare_tokens),
            ("Тайм-аут сравнения, сек.", self.compare_timeout),
            ("Рассуждение при сравнении", self.compare_thinking),
        ]:
            ai_form.addRow(label, control)
        ai_note = QLabel(
            "Ollama: например http://127.0.0.1:11434. Для OpenAI-compatible укажите сервер с /v1. "
            "Интеллектуальный импорт сначала локально отбирает наиболее похожие строки, затем AI проверяет их пакетами. "
            "Быстрый режим сокращает число кандидатов; точный расширяет проверку. Пакетность и параллелизм "
            "ускоряют обработку, но повышают нагрузку на модель. Thinking и токены сравнения настраиваются отдельно."
        )
        ai_note.setWordWrap(True)
        ai_note.setObjectName("settingsNote")
        ai_form.addRow(ai_note)
        tabs.addTab(self._scroll_page(ai), "Нейросеть")

        schedule = QWidget()
        schedule_form = QFormLayout(schedule)
        schedule_form.setVerticalSpacing(12)
        self.day_time = self._time(settings.get("daily_time", "00:10"))
        self.penalty_time = self._time(settings.get("penalty_time", "23:30"))
        configured_weekday_hours = settings.get("weekday_hours", [settings.get("hours_per_day", 2.0)] * 7)
        if not isinstance(configured_weekday_hours, (list, tuple)) or len(configured_weekday_hours) != 7:
            configured_weekday_hours = [settings.get("hours_per_day", 2.0)] * 7
        self.weekday_hour_controls: list[QDoubleSpinBox] = []
        for day_index, day_name in enumerate(WEEKDAY_NAMES):
            control = self._double(
                {"value": configured_weekday_hours[day_index]}, "value", 0.25, 16, 0.25, 2.0
            )
            self.weekday_hour_controls.append(control)
            schedule_form.addRow(f"Часов на {day_name.lower()}", control)
        schedule_form.addRow("Ежедневное время декомпозиции общего плана в дневной", self.day_time)
        schedule_form.addRow("Время проверки покрытия и штрафов", self.penalty_time)
        sched_note = QLabel("Для каждого дня недели задаётся свой бюджет часов. Недельная генерация не используется: "
                            "ежедневный план строится напрямую из общего списка. Циклы выполняются, пока приложение запущено.")
        sched_note.setWordWrap(True)
        sched_note.setObjectName("settingsNote")
        schedule_form.addRow(sched_note)
        tabs.addTab(self._scroll_page(schedule), "Расписание")

        web_page = QWidget()
        web_form = QFormLayout(web_page)
        web_form.setVerticalSpacing(12)
        self.web_enabled = QCheckBox("Запустить веб-интерфейс в локальной сети")
        self.web_enabled.setToolTip("Разрешить доступ к планировщику из браузера в локальной сети")
        self.web_enabled.setChecked(bool(settings.get("web_enabled", True)))
        self.web_port = self._spin(settings, "web_port", 1024, 65535, 8765)
        self.web_password = QLineEdit()
        self.web_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.web_password.setPlaceholderText("Оставьте пустым, чтобы не менять пароль")
        self.web_password.setClearButtonEnabled(True)
        self.web_password_confirm = QLineEdit()
        self.web_password_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        self.web_password_confirm.setPlaceholderText("Повторите новый пароль")
        self.web_password_confirm.setClearButtonEnabled(True)
        web_form.addRow(self.web_enabled)
        web_form.addRow("Порт веб-интерфейса", self.web_port)
        web_form.addRow("Новый пароль веб-доступа", self.web_password)
        web_form.addRow("Подтверждение нового пароля", self.web_password_confirm)
        web_note = QLabel("Открывайте http://IP_ЭТОГО_КОМПЬЮТЕРА:ПОРТ с другого устройства в той же сети. "
                          "Для входа используются логин и пароль из настроек приложения. "
                          "Оставьте оба поля пароля пустыми, чтобы сохранить текущий пароль. "
                          "Новый пароль должен содержать не менее 8 символов. Не публикуйте HTTP-порт в интернете.")
        web_note.setWordWrap(True)
        web_note.setObjectName("settingsNote")
        web_form.addRow(web_note)
        tabs.addTab(self._scroll_page(web_page), "Веб-доступ")

        logs_page = QWidget()
        logs_layout = QVBoxLayout(logs_page)
        logs_layout.setContentsMargins(16, 12, 72, 12)
        logs_layout.setSpacing(10)
        logs_note = QLabel("Журнал действий программы, параметров AI-запросов, отправленных промптов и ответов модели. API-ключи и пароли не записываются.")
        logs_note.setWordWrap(True)
        logs_note.setObjectName("settingsNote")
        logs_layout.addWidget(logs_note)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.log_view.setFont(QFont("Consolas", 10))
        logs_layout.addWidget(self.log_view, 1)
        self.refresh_logs_button = QPushButton("ОБНОВИТЬ ЖУРНАЛ")
        self.refresh_logs_button.setMinimumHeight(58)
        self.refresh_logs_button.setToolTip("Перечитать журнал действий, AI-запросов, настроек и ответов")
        self.refresh_logs_button.clicked.connect(self.refresh_logs)
        logs_layout.addWidget(self.refresh_logs_button)
        tabs.addTab(self._scroll_page(logs_page), "Логи")
        tabs.currentChanged.connect(lambda index: self.refresh_logs() if tabs.tabText(index) == "Логи" else None)
        self.logs_timer = QTimer(self)
        self.logs_timer.setInterval(2500)
        self.logs_timer.timeout.connect(self.refresh_logs)
        self.logs_timer.start()
        self.refresh_logs()

        data_page = QWidget()
        data_form = QVBoxLayout(data_page)
        data_form.setSpacing(14)
        data_note = QLabel(
            "Очистка удалит весь глобальный план, недельные и дневные планы, историю "
            "выполнения и штрафные задачи. Настройки подключения и интерфейса сохранятся."
        )
        data_note.setWordWrap(True)
        data_note.setObjectName("settingsNote")
        data_form.addWidget(data_note)
        self.clear_data_button = QPushButton("ОЧИСТИТЬ ВСЕ СПИСКИ И ПРОГРЕСС")
        self.clear_data_button.setMinimumHeight(68)
        self.clear_data_button.setStyleSheet(
            "QPushButton { background:#794c43; border:2px solid #a66b5c; color:#fff1ed; "
            "font-weight:700; border-radius:8px; padding:8px; } "
            "QPushButton:pressed { background:#985e50; }"
        )
        self.clear_data_button.setToolTip("Удалить весь общий и дневной список, историю выполнения и штрафные задачи после подтверждения")
        self.clear_data_button.clicked.connect(self._confirm_clear_all)
        data_form.addWidget(self.clear_data_button)
        data_form.addStretch(1)
        tabs.addTab(self._scroll_page(data_page), "Данные")

        footer = QHBoxLayout()
        footer.setSpacing(12)
        self.cancel_button = QPushButton("ОТМЕНА")
        self.save_button = QPushButton("СОХРАНИТЬ")
        for button in (self.cancel_button, self.save_button):
            button.setMinimumHeight(64)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cancel_button.setToolTip("Закрыть настройки без сохранения изменений")
        self.save_button.setToolTip("Сохранить все настройки и применить их")
        self.cancel_button.clicked.connect(self.reject)
        self.save_button.clicked.connect(self._validate_and_accept)
        footer.addWidget(self.cancel_button, 1)
        footer.addWidget(self.save_button, 1)
        root.addLayout(footer)
        self.setStyleSheet(DIALOG_STYLE)

    def _request_day_calculation(self) -> None:
        self.calculate_day_requested = True
        self._validate_and_accept()

    def refresh_logs(self) -> None:
        lines = read_recent_events(500)
        self.log_view.setPlainText("\n".join(lines) if lines else "Журнал пока пуст.")
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_view.setTextCursor(cursor)

    def _apply_compare_preset(self) -> None:
        presets = {
            "exact": (30, 1, 1, True, 768),
            "balanced": (10, 3, 2, False, 384),
            "fast": (5, 6, 4, False, 192),
        }
        values = presets.get(self.compare_mode.currentData())
        if values:
            self.compare_candidates.setValue(values[0])
            self.compare_batch.setValue(values[1])
            self.compare_parallel.setValue(values[2])
            self.compare_thinking.setChecked(values[3])
            self.compare_tokens.setValue(values[4])

    def _validate_and_accept(self) -> None:
        password = self.web_password.text()
        confirmation = self.web_password_confirm.text()
        if bool(password) != bool(confirmation):
            QMessageBox.warning(self, "Веб-доступ", "Заполните оба поля нового пароля или оставьте оба пустыми.")
            return
        if password and len(password) < 8:
            QMessageBox.warning(self, "Веб-доступ", "Новый пароль должен содержать не менее 8 символов.")
            return
        if password and password != confirmation:
            QMessageBox.warning(self, "Веб-доступ", "Пароли не совпадают.")
            self.web_password_confirm.clear()
            self.web_password_confirm.setFocus()
            return
        self.accept()

    @staticmethod
    def _scroll_page(page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Reserve a generous right-side gutter so spin-box arrow controls never
        # sit under/behind the thick touchscreen scrollbar.
        page.setContentsMargins(18, 12, 86, 16)
        scroll.setWidget(page)
        return scroll

    def _confirm_clear_all(self) -> None:
        answer = QMessageBox.question(
            self,
            "Подтверждение очистки",
            "Удалить ВСЕ глобальные задачи, недельные и дневные планы, историю выполнения "
            "и штрафные задачи? Это действие нельзя отменить.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.clear_all_requested = True
            self.clear_data_button.setText("ОЧИСТКА БУДЕТ ВЫПОЛНЕНА ПРИ СОХРАНЕНИИ")
            self.clear_data_button.setEnabled(False)

    @staticmethod
    def _spin(settings: dict[str, Any], key: str, minimum: int, maximum: int, default: int) -> QSpinBox:
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(int(settings.get(key, default)))
        control.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        control.setAccelerated(True)
        control.setMinimumWidth(190)
        control.setMinimumHeight(58)
        return control

    @staticmethod
    def _double(settings: dict[str, Any], key: str, minimum: float, maximum: float,
                step: float, default: float) -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setRange(minimum, maximum)
        control.setSingleStep(step)
        control.setDecimals(2)
        control.setValue(float(settings.get(key, default)))
        control.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        control.setAccelerated(True)
        control.setMinimumWidth(190)
        control.setMinimumHeight(58)
        return control

    @staticmethod
    def _time(value: Any) -> QTimeEdit:
        control = QTimeEdit(QTime.fromString(str(value), "HH:mm"))
        control.setDisplayFormat("HH:mm")
        control.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        control.setMinimumWidth(190)
        control.setMinimumHeight(58)
        return control

    def values(self) -> dict[str, Any]:
        values = {
            "hours_per_day": self.hours.value(),
            "weekday_hours": [control.value() for control in self.weekday_hour_controls],
            "task_font_size": self.font_size.value(), "covered_threshold": self.covered.value(),
            "semantic_match_threshold": self.match.value(), "daily_min_tasks": self.minimum.value(),
            "daily_steps_per_global": self.steps.value(), "daily_source_limit": self.daily_sources.value(),
            "csv_insert_start_row": self.csv_insert_start_row.value(),
            "csv_insert_skip_rows": self.csv_insert_skip_rows.value(),
            "compare_mode": self.compare_mode.currentData(), "compare_candidates": self.compare_candidates.value(),
            "compare_batch_size": self.compare_batch.value(), "compare_parallel": self.compare_parallel.value(),
            "compare_thinking": self.compare_thinking.isChecked(), "compare_max_tokens": self.compare_tokens.value(),
            "compare_timeout": self.compare_timeout.value(),
            "top_button_height": self.top_height.value(),
            "global_item_height": self.global_item_height.value(), "daily_item_height": self.daily_item_height.value(),
            "penalty_item_height": self.penalty_height.value(), "search_prefix": self.search_prefix.text(),
            "task_search_enabled": self.search_enabled.isChecked(),
            "ai_task_check_enabled": self.ai_task_check.isChecked(),
            "show_penalty_tasks": self.show_penalty_tasks.isChecked(),
            "web_enabled": self.web_enabled.isChecked(), "web_port": self.web_port.value(),
            "provider": self.provider.currentData(),
            "base_url": self.base_url.text().strip(), "model": self.model.text().strip(),
            "api_key": self.api_key.text().strip(), "temperature": self.temp.value(),
            "timeout": self.timeout.value(), "daily_max_tokens": self.daily_tokens.value(),
            "thinking": self.thinking.isChecked(),
            "daily_time": self.day_time.time().toString("HH:mm"),
            "penalty_time": self.penalty_time.time().toString("HH:mm"),
        }
        new_password = self.web_password.text()
        if new_password:
            values["web_password"] = new_password
        return values


class TouchScrollArea(QScrollArea):
    """Scroll area tuned for finger dragging on touchscreen Qt desktop builds."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        # QScroller supports native touch input. Use one gesture per target;
        # synthesized mouse drags are handled by DragScrollFilter below.
        gesture_type = getattr(QScroller, "ScrollerGestureType", None)
        touch_gesture = getattr(gesture_type, "TouchGesture", None) if gesture_type else getattr(QScroller, "TouchGesture", None)
        if touch_gesture is not None:
            try:
                QScroller.grabGesture(self.viewport(), touch_gesture)
            except (TypeError, RuntimeError):
                pass


class DragScrollFilter(QObject):
    """Fallback for touch drivers that deliver native touch or synthesized mouse events."""

    def __init__(self, scroll_area: QScrollArea):
        super().__init__(scroll_area)
        self.scroll_area = scroll_area
        self.start_y: int | None = None
        self.current_y: int | None = None
        self.start_value = 0
        self.dragged = False
        self.start_distance = 12
        self.touch_target: QWidget | None = None

    @staticmethod
    def _global_y(event: Any) -> int:
        if hasattr(event, "globalPosition"):
            return int(event.globalPosition().y())
        return int(event.globalPos().y())

    @staticmethod
    def _touch_global_y(event: Any) -> int | None:
        try:
            points = event.points()
            return int(points[0].globalPosition().y()) if points else None
        except (AttributeError, IndexError, TypeError):
            return None

    def _reset_touch(self) -> None:
        self.start_y = None
        self.current_y = None
        self.start_value = self.scroll_area.verticalScrollBar().value()
        self.dragged = False
        self.touch_target = None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        event_type = event.type()
        if event_type == QEvent.Type.TouchBegin:
            y = self._touch_global_y(event)
            if y is not None:
                self.start_y = self.current_y = y
                self.start_value = self.scroll_area.verticalScrollBar().value()
                self.dragged = False
                self.touch_target = watched if isinstance(watched, QWidget) else None
                return True

        if event_type == QEvent.Type.TouchUpdate and self.start_y is not None:
            y = self._touch_global_y(event)
            if y is not None:
                self.current_y = y
                delta = y - self.start_y
                if abs(delta) >= self.start_distance:
                    self.dragged = True
                if self.dragged:
                    if self.touch_target is not None and hasattr(self.touch_target, "setDown"):
                        self.touch_target.setDown(False)
                    self.scroll_area.verticalScrollBar().setValue(self.start_value - delta)
            return True

        if event_type in (QEvent.Type.TouchEnd, QEvent.Type.TouchCancel) and self.start_y is not None:
            was_dragged = self.dragged
            target = self.touch_target
            if event_type == QEvent.Type.TouchEnd and not was_dragged and target is not None:
                # QPushButton does not turn accepted native touch events into clicks.
                # Reproduce a tap explicitly; a swipe never toggles the task.
                if hasattr(target, "click"):
                    target.click()
            if was_dragged and target is not None and hasattr(target, "setDown"):
                target.setDown(False)
            self._reset_touch()
            return True

        if event_type == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self.start_y = self._global_y(event)
            self.current_y = self.start_y
            self.start_value = self.scroll_area.verticalScrollBar().value()
            self.dragged = False
            return False

        if event_type == QEvent.Type.MouseMove and self.start_y is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                y = self._global_y(event)
                delta = y - self.start_y
                if self.dragged or abs(delta) >= self.start_distance:
                    self.dragged = True
                    if hasattr(watched, "setDown"):
                        watched.setDown(False)
                    self.scroll_area.verticalScrollBar().setValue(self.start_value - delta)
                    return True
            return False

        if event_type == QEvent.Type.MouseButtonRelease and self.start_y is not None:
            was_dragged = self.dragged
            if was_dragged and hasattr(watched, "setDown"):
                watched.setDown(False)
            self.start_y = None
            self.current_y = None
            self.dragged = False
            return was_dragged
        return False


class WrapButton(QPushButton):
    """Push button with real height-for-width support for multiline task text."""

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(text, parent)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.base_item_height = 35
        self.text_padding_x = 34
        self.text_padding_y = 12

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        usable = max(30, int(width) - self.text_padding_x)
        bounds = self.fontMetrics().boundingRect(
            0, 0, usable, 10000, Qt.TextFlag.TextWordWrap, self.text()
        )
        return max(int(self.base_item_height), bounds.height() + self.text_padding_y)

    def sizeHint(self):  # noqa: N802 - Qt API
        hint = super().sizeHint()
        hint.setHeight(self.heightForWidth(max(180, hint.width())))
        return hint

    def minimumSizeHint(self):  # noqa: N802 - Qt API
        from PySide6.QtCore import QSize
        return QSize(80, int(self.base_item_height))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        painter.drawControl(QStyle.ControlElement.CE_PushButtonBevel, option)
        rect = self.rect().adjusted(14, 3, -14, -3)
        painter.setPen(self.palette().color(QPalette.ColorRole.ButtonText))
        painter.setFont(self.font())
        flags = int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap)
        painter.drawText(rect, flags, self.text())


class GlobalPlanView(QFrame):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(5, 3, 5, 3)
        root.setSpacing(3)
        header = QHBoxLayout()
        self.progress_label = QLabel("0%")
        self.progress_label.setObjectName("tinyMeta")
        header.addStretch(1)
        header.addWidget(self.progress_label)
        root.addLayout(header)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        root.addWidget(self.bar)
        self.scroll = TouchScrollArea()
        self.drag_filter = DragScrollFilter(self.scroll)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.container = QWidget()
        self.container.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.container.installEventFilter(self.drag_filter)
        self.items_layout = QVBoxLayout(self.container)
        self.items_layout.setContentsMargins(2, 3, 2, 3)
        self.items_layout.setSpacing(4)
        self.scroll.setWidget(self.container)
        root.addWidget(self.scroll, 1)

    def set_content(self, items: list[dict[str, Any]], progress: float, font_size: int,
                    item_height: int, focus_id: str | None) -> None:
        self.progress_label.setText(f"{progress:.0f}%")
        self.bar.setValue(max(0, min(100, int(progress))))
        while self.items_layout.count():
            item = self.items_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        focus_widget = None
        for row in items:
            text = str(row.get("text", ""))
            label = QLabel(text)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            label.setMinimumHeight(max(25, int(item_height)))
            label_policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            label_policy.setHeightForWidth(True)
            label.setSizePolicy(label_policy)
            label.setFont(QFont("Sans Serif", max(9, int(font_size * 0.82))))
            pct = float(row.get("coverage_pct", 0))
            border = "2px solid #c0b49a" if focus_id and str(row.get("id")) == focus_id else "1px solid #45534a"
            label.setStyleSheet(
                f"background:{coverage_color(pct)}; color:#f2f4ef; border:{border}; "
                "border-radius:6px; padding:5px 9px;"
            )
            detail_parts = [text]
            if int(row.get("difficulty", 0) or 0) > 0:
                detail_parts.append(
                    f"AI-оценка: сложность {int(row['difficulty'])}/5 · "
                    f"полное освоение ~{float(row.get('estimated_hours', 0)):.1f} ч · "
                    f"подзадач {int(row.get('planned_subtasks', 0) or 0)}"
                )
            label.setToolTip("\n".join(detail_parts))
            label.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
            label.installEventFilter(self.drag_filter)
            self.items_layout.addWidget(label)
            if focus_id and str(row.get("id")) == focus_id:
                focus_widget = label
        self.items_layout.addStretch(1)
        if not items:
            empty = QLabel("Загрузите CSV с глобальными задачами")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setObjectName("emptyHint")
            self.items_layout.insertWidget(0, empty)
        if focus_widget:
            QTimer.singleShot(0, lambda w=focus_widget: self._center_widget(w))
        else:
            self.scroll.verticalScrollBar().setValue(0)

    def _center_widget(self, widget: QWidget) -> None:
        bar = self.scroll.verticalScrollBar()
        top = widget.mapTo(self.container, widget.rect().topLeft()).y()
        target = top - max(0, (self.scroll.viewport().height() - widget.height()) // 2)
        bar.setValue(max(bar.minimum(), min(bar.maximum(), target)))


class DailyPlanView(QFrame):
    task_toggled = Signal(int)
    task_search_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(5, 3, 5, 3)
        root.setSpacing(3)
        header = QHBoxLayout()
        self.progress = QLabel("0%")
        self.progress.setObjectName("tinyMeta")
        header.addStretch(1)
        header.addWidget(self.progress)
        root.addLayout(header)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        root.addWidget(self.bar)
        self.scroll = TouchScrollArea()
        self.drag_filter = DragScrollFilter(self.scroll)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.container = QWidget()
        self.container.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.container.installEventFilter(self.drag_filter)
        self.items_layout = QVBoxLayout(self.container)
        self.items_layout.setContentsMargins(2, 3, 2, 3)
        self.items_layout.setSpacing(4)
        self.scroll.setWidget(self.container)
        root.addWidget(self.scroll, 1)

    def set_tasks(self, tasks: list[dict[str, Any]], font_size: int, item_height: int, search_mode: bool = False) -> None:
        done = sum(1 for x in tasks if bool(x.get("completed")))
        pct = done * 100 / len(tasks) if tasks else 0
        self.progress.setText(f"{pct:.0f}%")
        self.bar.setValue(int(pct))
        while self.items_layout.count():
            item = self.items_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        if not tasks:
            empty = QLabel("Нет задач. Нажмите «ДЕНЬ» для заполнения списка.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setObjectName("emptyHint")
            self.items_layout.addWidget(empty)
            return
        for task in tasks:
            btn = WrapButton(str(task["text"]))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.base_item_height = max(25, int(item_height))
            btn.setMinimumHeight(btn.base_item_height)
            btn.setFont(QFont("Sans Serif", max(9, int(font_size * 0.82)), QFont.Weight.Medium))
            if search_mode:
                btn.setToolTip("Нажмите, чтобы открыть Google с поиском по этой задаче.\n" + str(task["text"]))
            else:
                btn.setToolTip("Нажмите, чтобы отметить задачу выполненной или снять отметку.\n" + str(task["text"]))
            btn.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
            btn.installEventFilter(self.drag_filter)
            if bool(task.get("completed")):
                btn.setStyleSheet(
                    "QPushButton { background:#687f70; color:#f0f4ef; border:1px solid #829889; "
                    "border-radius:8px; padding:4px 8px; text-align:left; } "
                    "QPushButton:pressed { background:#789181; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background:#8b715a; color:#fff5e9; border:1px solid #a48a71; "
                    "border-radius:8px; padding:4px 8px; text-align:left; } "
                    "QPushButton:pressed { background:#a18162; }"
                )
            if search_mode:
                btn.clicked.connect(lambda checked=False, text=str(task["text"]): self.task_search_requested.emit(text))
            else:
                btn.clicked.connect(lambda checked=False, task_id=int(task["id"]): self.task_toggled.emit(task_id))
            self.items_layout.addWidget(btn)


class PenaltyFooter(QFrame):
    """Single-line status area: penalty summary when idle, operation progress while busy."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("penaltyFooter")
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 3, 8, 3)
        self.task = QLabel("Штрафных задач нет · готово")
        self.task.setWordWrap(True)
        self.task.setObjectName("penaltyText")
        self.task.setMinimumWidth(0)
        self.task.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self.task, 1)

    def set_penalty(self, item: dict[str, Any] | None, font_size: int) -> None:
        if item:
            text = f"{item['text']} · штраф ×{int(item['not_completed_count'])}"
        else:
            text = "Штрафных задач нет · готово"
        self.task.setText(text)
        self.task.setToolTip(text)
        self.task.setFont(QFont("Sans Serif", max(10, int(font_size * 0.7))))

    def set_status(self, text: str) -> None:
        value = str(text)
        # Keep long operation details readable: move the tail onto a new line.
        if len(value) > 105 and "\n" not in value:
            split_at = value.rfind(" · ", 0, 105)
            if split_at > 25:
                value = value[:split_at] + "\n" + value[split_at + 3:]
        self.task.setText(value)
        self.task.setToolTip(str(text))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.db = Database(DB_PATH)
        self.planner = Planner(self.db)
        self.worker: JobWorker | None = None
        self._running_jobs = False
        self.operation_lock = threading.Lock()
        self.web_server = None
        self.web_thread: Any = None
        self.setWindowTitle("")
        self.resize(1024, 600)
        self.setMinimumSize(640, 420)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.csv_btn = self._top_button("ЗАГРУЗКА")
        self.global_btn = self._top_button("ОБЩИЕ", checkable=True)
        self.daily_btn = self._top_button("ДЕНЬ", checkable=True)
        self.search_btn = self._top_button("ПОИСК", checkable=True)
        self.settings_btn = self._top_button("НАСТРОЙКИ")
        self.sync_btn = self._top_button("ПРОВЕРКА")
        self.web_btn = self._top_button("ВЕБ")
        self.exit_btn = self._top_button("ВЫХОД")
        for btn in (self.csv_btn, self.global_btn, self.daily_btn, self.search_btn, self.settings_btn, self.sync_btn, self.web_btn, self.exit_btn):
            top.addWidget(btn, 1)
        root.addLayout(top)

        self.stack = QStackedWidget()
        self.global_view = GlobalPlanView()
        daily_page = QWidget()
        daily_layout = QVBoxLayout(daily_page)
        daily_layout.setContentsMargins(0, 0, 0, 0)
        daily_layout.setSpacing(4)
        self.daily_view = DailyPlanView()
        self.penalty_footer = PenaltyFooter()
        daily_layout.addWidget(self.daily_view, 1)
        self.search_view = DailyPlanView()
        self.stack.addWidget(self.global_view)
        self.stack.addWidget(daily_page)
        self.stack.addWidget(self.search_view)
        root.addWidget(self.stack, 1)
        root.addWidget(self.penalty_footer, 0)

        self.csv_btn.setText("ЗАГРУЗКА ▾")
        self.csv_menu = QMenu(self.csv_btn)
        self.csv_menu.addAction("Загрузить CSV: заменить / добавить", self.import_csv)
        self.csv_menu.addAction("Загрузить обновлённый список: вставить подпункты", self.import_updated_csv)
        self.csv_menu.addAction("Загрузить CSV: вставить равномерно через N строк", self.import_spaced_csv)
        self.csv_menu.addAction("Интеллектуальная загрузка: только непересекающиеся задачи", self.import_intelligent_csv)
        self.csv_menu.addSeparator()
        self.csv_menu.addAction("Выгрузить общий список в CSV…", self.export_global_csv)
        for action in self.csv_menu.actions():
            action.setToolTip(action.text())
        self.csv_btn.setMenu(self.csv_menu)
        self.csv_btn.setToolTip("Импорт CSV, интеллектуальное добавление, обновление подпунктов и экспорт общего списка")
        self.global_btn.setToolTip("Показать ограниченный фрагмент глобального учебного плана")
        self.daily_btn.setToolTip("Показать задачи на сегодня; автоматическое первичное заполнение при пустом списке")
        self.settings_btn.setToolTip("Параметры экрана, AI, расписания, журнал событий и немедленный расчёт дня")
        self.sync_btn.setToolTip("Проверить покрытие выполненных задач и обновить штрафные задачи")
        self.web_btn.setToolTip("Открыть веб-интерфейс Touch Planner в браузере")
        self.exit_btn.setToolTip("Закрыть Touch Planner")
        self.global_btn.clicked.connect(self.show_global_view)
        self.daily_btn.clicked.connect(self.show_daily_view)
        self.search_btn.clicked.connect(self.show_search_view)
        self.settings_btn.clicked.connect(self.open_settings)
        self.sync_btn.clicked.connect(self.refresh_checks)
        self.web_btn.clicked.connect(self.open_web_interface)
        self.exit_btn.clicked.connect(self.close)
        self.daily_view.task_toggled.connect(self.toggle_task)
        self.search_view.task_search_requested.connect(self.search_task)
        self.setStyleSheet(APP_STYLE)

        self.scheduler = QTimer(self)
        self.scheduler.setInterval(30_000)
        self.scheduler.timeout.connect(self.check_schedule)
        self.scheduler.start()
        self.refresh()
        self.show_daily_view(run_fill=False)
        self.configure_web_server()
        log_event("application started", db=str(DB_PATH))
        if bool(self.db.get_settings().get("auto_fullscreen", True)):
            QTimer.singleShot(100, self.showFullScreen)
        QTimer.singleShot(900, self.ensure_initial_plans)

    @staticmethod
    def _top_button(text: str, checkable: bool = False) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.setMinimumWidth(0)
        return btn

    def _apply_layout_settings(self, settings: dict[str, Any]) -> None:
        height = max(44, int(settings.get("top_button_height", 72)))
        for btn in (self.csv_btn, self.global_btn, self.daily_btn, self.search_btn, self.settings_btn, self.sync_btn, self.web_btn, self.exit_btn):
            btn.setFixedHeight(height)
            btn.setFont(QFont("Sans Serif", max(11, min(20, int(height * 0.22))), QFont.Weight.DemiBold))
        footer_height = max(42, int(settings.get("penalty_item_height", 58)))
        self.penalty_footer.setMinimumHeight(footer_height)
        self.penalty_footer.setMaximumHeight(max(footer_height, min(120, footer_height * 2)))
        search_enabled = bool(settings.get("task_search_enabled", True))
        self.search_btn.setEnabled(search_enabled)
        self.search_btn.setToolTip("Открыть Google по тексту задачи" if search_enabled else "Поиск отключён в настройках")
        if not search_enabled and self.stack.currentIndex() == 2:
            self.stack.setCurrentIndex(1)
            self.global_btn.setChecked(False)
            self.daily_btn.setChecked(True)
            self.search_btn.setChecked(False)

    def refresh(self) -> None:
        settings = self.db.get_settings()
        all_tasks = self.db.global_tasks()
        visible_tasks, focus_id = self._global_window(all_tasks, float(settings.get("covered_threshold", 90)))
        self.global_view.set_content(
            visible_tasks, self.db.global_progress(), int(settings.get("task_font_size", 20)),
            int(settings.get("global_item_height", 35)), focus_id,
        )
        daily = self.db.daily_plan(date.today().isoformat()) or {"tasks": []}
        self.daily_view.set_tasks(
            daily.get("tasks", []), int(settings.get("task_font_size", 20)),
            int(settings.get("daily_item_height", 35)),
        )
        self.search_view.set_tasks(
            daily.get("tasks", []), int(settings.get("task_font_size", 20)),
            int(settings.get("daily_item_height", 35)), search_mode=True,
        )
        penalties = self.db.penalty_tasks(include_ready=False)
        self.penalty_footer.set_penalty(penalties[0] if penalties else None, int(settings.get("task_font_size", 20)))
        if bool(settings.get("show_penalty_tasks", True)) or self._running_jobs:
            self.penalty_footer.show()
        else:
            self.penalty_footer.hide()
        self._apply_layout_settings(settings)

    @staticmethod
    def _global_window(tasks: list[dict[str, Any]], threshold: float) -> tuple[list[dict[str, Any]], str | None]:
        if not tasks:
            return [], None
        first_incomplete = next((i for i, t in enumerate(tasks) if float(t.get("coverage_pct", 0)) < threshold), None)
        if first_incomplete is None:
            start = max(0, len(tasks) - 41)
            focus_id = str(tasks[-1]["id"])
            return tasks[start:], focus_id
        start = max(0, first_incomplete - 10)
        focus_id = str(tasks[first_incomplete]["id"])
        return tasks[start:min(len(tasks), first_incomplete + 31)], focus_id

    def _select_screen(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.global_btn.setChecked(index == 0)
        self.daily_btn.setChecked(index == 1)
        self.search_btn.setChecked(index == 2)
        self.refresh()

    def show_global_view(self) -> None:
        self._select_screen(0)
        log_event("screen selected", screen="global")

    def show_daily_view(self, checked: bool = False, run_fill: bool = True) -> None:
        self._select_screen(1)
        log_event("screen selected", screen="daily")
        if run_fill:
            self.ensure_day_filled()

    def show_search_view(self, checked: bool = False) -> None:
        if not bool(self.db.get_settings().get("task_search_enabled", True)):
            return
        self._select_screen(2)
        log_event("screen selected", screen="search")
        self.ensure_day_filled()

    def search_task(self, text: str) -> None:
        settings = self.db.get_settings()
        if not bool(settings.get("task_search_enabled", True)):
            return
        prefix = str(settings.get("search_prefix", ""))
        from urllib.parse import quote_plus
        query = quote_plus(prefix + str(text))
        url = QUrl("https://www.google.com/search?q=" + query)
        QDesktopServices.openUrl(url)
        log_event("task searched", task=text, prefix=prefix)

    def open_web_interface(self) -> None:
        settings = self.db.get_settings()
        port = int(settings.get("web_port", 8765))
        QDesktopServices.openUrl(QUrl(f"http://127.0.0.1:{port}/"))
        log_event("web interface opened locally", port=port)

    def configure_web_server(self) -> None:
        settings = self.db.get_settings()
        enabled = bool(settings.get("web_enabled", True))
        port = int(settings.get("web_port", 8765))
        if self.web_server and enabled:
            current_port = int(self.web_server.server_address[1])
            if current_port == port:
                # Settings are read from SQLite for every login/request. Keep the
                # running server (and current browser sessions) when only values
                # such as the web password have changed.
                log_event("web server kept running", port=port)
                return
        if self.web_server:
            try:
                self.web_server.shutdown()
                self.web_server.server_close()
            except Exception as exc:
                log_event("web server stop failed", error=str(exc))
            self.web_server = None
        if not enabled:
            self.web_btn.setEnabled(False)
            self.web_btn.setToolTip("Веб-интерфейс отключён в настройках")
            log_event("web server disabled")
            return
        try:
            self.web_server = create_server(self.db, self.planner, port, self.operation_lock)
            from threading import Thread
            self.web_thread = Thread(target=self.web_server.serve_forever, name="touch-planner-web", daemon=True)
            self.web_thread.start()
            address = local_lan_ip()
            self.web_btn.setEnabled(True)
            self.web_btn.setToolTip(f"Локально: http://127.0.0.1:{port} | В сети: http://{address}:{port}")
            log_event("web server started", host="0.0.0.0", port=port, lan_url=f"http://{address}:{port}")
        except OSError as exc:
            self.web_server = None
            self.web_btn.setEnabled(False)
            self.web_btn.setToolTip(f"Не удалось запустить веб-сервер: {exc}")
            log_event("web server start failed", port=port, error=str(exc))

    def ensure_day_filled(self) -> None:
        if self._running_jobs or not self.db.global_tasks():
            return
        today = date.today()
        current = self.db.daily_plan(today.isoformat())
        if current and current.get("tasks"):
            return
        def create_initial(report):
            result = self.planner.generate_daily(today, force=False, progress=report)
            if result.get("tasks"):
                self.db.set_settings({"last_daily_run": today.isoformat()})
            return result
        self._start_job(
            "Первичное заполнение дневного списка…", create_initial, with_progress=True,
        )

    def calculate_day_now(self) -> None:
        if self._running_jobs:
            QMessageBox.information(self, "Расчёт дня", "Дождитесь завершения текущей операции.")
            return
        today = date.today()
        if not self.db.global_tasks():
            QMessageBox.information(self, "Расчёт дня", "Сначала загрузите общий список задач.")
            return
        settings = self.db.get_settings()
        task_limit = max(4, min(100, int(settings.get("daily_min_tasks", 24))))
        hour_limit = self.planner._hours_for_weekday(today, settings)
        preview = self.db.preview_daily_trim(today.isoformat(), task_limit, hour_limit)
        if preview["removed_count"]:
            examples = "\n".join(
                f"• {item['text'][:100]} ({float(item['estimated_hours']):.2f} ч)"
                for item in preview["removed_tasks"][:5]
            )
            if preview["removed_count"] > 5:
                examples += f"\n… и ещё {preview['removed_count'] - 5}"
            completed_warning = (
                "\nВНИМАНИЕ: даже после удаления невыполненных пунктов выполненные задачи всё ещё могут "
                "превышать один из лимитов. Они сохраняются и не удаляются.\n"
                if preview["completed_tasks_prevent_limit"] else ""
            )
            answer = QMessageBox.question(
                self, "Перерасчёт дневного списка",
                f"Дневной список превышает настройки.\n\n"
                f"Будет удалено невыполненных задач: {preview['removed_count']}.\n"
                f"Останется: {preview['remaining_count']} задач, {preview['remaining_hours']:.2f} ч.\n\n"
                f"Удаляемые задачи (с конца списка):\n{examples}\n"
                f"{completed_warning}\nВыполненные задачи не удаляются. Продолжить перерасчёт?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                log_event("manual daily recalculation cancelled by user", date=today.isoformat(),
                          proposed_remove=preview["removed_count"])
                return
        log_event("manual daily calculation requested", date=today.isoformat(),
                  daily_task_limit=task_limit, weekday_hours=settings.get("weekday_hours"),
                  hours_per_day=settings.get("hours_per_day"), effective_hours=hour_limit,
                  source_limit=settings.get("daily_source_limit"), steps_cap=settings.get("daily_steps_per_global"),
                  proposed_remove=preview["removed_count"])
        def run(report):
            result = self.planner.generate_daily(today, force=True, progress=report, recalculate=True)
            result["manual_trigger"] = True
            return result
        self.show_daily_view(run_fill=False)
        self._start_job("Немедленный расчёт дневного плана…", run, with_progress=True)

    def _start_job(self, label: str, func: Callable[..., Any], refresh: bool = True, with_progress: bool = False) -> None:
        if self._running_jobs or not self.operation_lock.acquire(blocking=False):
            return
        self._running_jobs = True
        log_event("background job started", label=label)
        self.penalty_footer.set_status(label + "…")
        self.penalty_footer.show()
        worker = JobWorker(func, with_progress=with_progress)
        self.worker = worker
        worker.progress.connect(self.penalty_footer.set_status)
        worker.succeeded.connect(lambda result: self._job_done(label, result, refresh))
        worker.failed.connect(self._job_failed)
        worker.start()

    def _job_done(self, label: str, result: Any, refresh: bool) -> None:
        self._running_jobs = False
        if self.operation_lock.locked():
            self.operation_lock.release()
        log_event("background job completed", label=label)
        if refresh:
            self.refresh()
        if isinstance(result, dict) and result.get("ai_error"):
            self.daily_btn.setToolTip("AI недоступен/частично ответил: " + str(result["ai_error"]))
            self.penalty_footer.set_status(f"{label} · ошибка AI: {result['ai_error']}")
        else:
            self.daily_btn.setToolTip(label)
            if isinstance(result, dict) and "source_topics_checked" in result:
                scores = result.get("source_analysis", [])
                score_summary = "; ".join(
                    f"{x.get('topic', 'тема')}: сл. {x.get('difficulty', 0)}/5, "
                    f"~{float(x.get('estimated_total_hours', 0)):.1f} ч, "
                    f"{x.get('planned_subtasks', 0)} шагов"
                    for x in scores
                )
                plan_tasks = result.get("tasks", [])
                plan_hours = sum(float(x.get("estimated_hours", 0.25)) for x in plan_tasks)
                self.penalty_footer.set_status(
                    f"Дневной план · удалено лишних {result.get('removed_excess_count', 0)} · "
                    f"добавлено {result.get('added', 0)} · "
                    f"источников {result.get('source_topics_checked', 0)}/{result.get('source_topics_selected', 0)} · "
                    f"задач {len(plan_tasks)}/{result.get('daily_task_limit', 0)} · "
                    f"{plan_hours:.2f}/{float(result.get('daily_hours_limit', 0)):.2f} ч · "
                    f"{result.get('calculation_message', '')} · AI: {score_summary or 'оценок нет'}"
                )
        if label == "Интеллектуальная загрузка CSV":
            summary = (
                f"Добавлено: {result.get('added', 0)}\n"
                f"Пропущено по смысловому пересечению: {result.get('duplicates', 0)}\n"
                f"Сравнений выполнено: {result.get('comparisons', 0)}\n"
                f"Обработано: {result.get('processed', 0)}; осталось: {result.get('remaining', 0)}\n"
                f"Настройки: {result.get('settings', {})}"
            )
            if result.get("ai_error"):
                summary += "\n\nОстановлено из-за ошибки нейросети: " + str(result["ai_error"])
            QMessageBox.information(self, "Интеллектуальный импорт", summary)
            if result.get("added"):
                self.ensure_initial_plans()
        if not bool(self.db.get_settings().get("show_penalty_tasks", True)):
            self.penalty_footer.hide()

    def _job_failed(self, error: str) -> None:
        self._running_jobs = False
        if self.operation_lock.locked():
            self.operation_lock.release()
        log_event("background job failed", error=error)
        self.refresh()
        if not bool(self.db.get_settings().get("show_penalty_tasks", True)):
            self.penalty_footer.hide()
        QMessageBox.warning(self, "Ошибка", error)

    def ensure_initial_plans(self) -> None:
        """Create the first daily list immediately; later additions are scheduled once per day."""
        if self._running_jobs or not self.db.global_tasks():
            return
        today = date.today()
        existing = self.db.daily_plan(today.isoformat())
        if existing and existing.get("tasks"):
            return
        def create_initial(report):
            result = self.planner.generate_daily(today, force=False, progress=report)
            if result.get("tasks"):
                self.db.set_settings({"last_daily_run": today.isoformat()})
            return result
        self._start_job(
            "Первичное заполнение дневного списка…", create_initial, with_progress=True,
        )

    def import_csv(self) -> None:
        if self._running_jobs:
            QMessageBox.information(self, "Планировщик", "Дождитесь завершения текущей фоновой операции.")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Импорт глобального плана", "", "CSV (*.csv);;Все файлы (*)")
        if not path:
            return
        try:
            tasks = read_tasks_csv(path)
        except Exception as exc:
            QMessageBox.warning(self, "CSV", f"Не удалось прочитать файл:\n{exc}")
            return
        if not tasks:
            QMessageBox.information(self, "CSV", "В файле не найдены строки задач.")
            return
        choice = QMessageBox(self)
        choice.setWindowTitle("Импорт CSV")
        choice.setText(f"Найдено задач: {len(tasks)}. Как добавить их в глобальный план?")
        replace_btn = choice.addButton("ЗАМЕНИТЬ", QMessageBox.ButtonRole.DestructiveRole)
        append_btn = choice.addButton("ДОБАВИТЬ", QMessageBox.ButtonRole.AcceptRole)
        choice.addButton("ОТМЕНА", QMessageBox.ButtonRole.RejectRole)
        choice.setStyleSheet(DIALOG_STYLE)
        choice.exec()
        clicked = choice.clickedButton()
        if clicked not in (replace_btn, append_btn):
            return
        added = self.db.import_global_tasks(tasks, replace=(clicked == replace_btn))
        log_event("CSV imported", path=path, rows=len(tasks), added=added, replace=(clicked == replace_btn))
        self.show_global_view()
        QMessageBox.information(self, "Импорт завершён", f"Добавлено задач: {added}")
        self.ensure_initial_plans()

    def import_intelligent_csv(self) -> None:
        if self._running_jobs:
            QMessageBox.information(self, "Планировщик", "Дождитесь завершения текущей фоновой операции.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Интеллектуальная загрузка глобального плана", "", "CSV (*.csv);;Все файлы (*)"
        )
        if not path:
            return
        try:
            tasks = read_tasks_csv(path)
        except Exception as exc:
            QMessageBox.warning(self, "CSV", f"Не удалось прочитать файл:\n{exc}")
            return
        if not tasks:
            QMessageBox.information(self, "CSV", "В файле не найдены строки задач.")
            return
        answer = QMessageBox.question(
            self,
            "Интеллектуальная загрузка",
            f"Задач в CSV: {len(tasks)}.\n\nКаждая строка будет последовательно сравнена нейросетью "
            "со всеми существующими общими задачами. В конец списка попадут только задачи без "
            "смыслового пересечения. Процесс может занять длительное время. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        log_event("intelligent CSV import started", path=path, rows=len(tasks))
        self._start_job(
            "Интеллектуальная загрузка CSV",
            lambda report: self.planner.intelligent_import(tasks, progress=report),
            refresh=True,
            with_progress=True,
        )

    def export_global_csv(self) -> None:
        if self._running_jobs:
            QMessageBox.information(self, "Выгрузка", "Дождитесь завершения текущей фоновой операции.")
            return
        rows = self.db.global_tasks()
        if not rows:
            QMessageBox.information(self, "Выгрузка", "Общий список пуст.")
            return
        default_name = f"global_plan_{date.today().isoformat()}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Выгрузить общий список", default_name, "CSV (*.csv)"
        )
        if not path:
            return
        if not path.casefold().endswith(".csv"):
            path += ".csv"
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(["task"])
                for row in rows:
                    writer.writerow([row["text"]])
            log_event("global CSV exported", path=path, rows=len(rows))
            QMessageBox.information(self, "Выгрузка завершена", f"Выгружено задач: {len(rows)}\n{path}")
        except OSError as exc:
            log_event("global CSV export failed", path=path, error=str(exc))
            QMessageBox.warning(self, "Ошибка выгрузки", str(exc))

    def import_spaced_csv(self) -> None:
        """Insert each CSV row at a configurable interval in the global list."""
        if self._running_jobs:
            QMessageBox.information(self, "Планировщик", "Дождитесь завершения текущей фоновой операции.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Вставить CSV через заданное число строк", "", "CSV (*.csv);;Все файлы (*)"
        )
        if not path:
            return
        try:
            tasks = read_tasks_csv(path)
        except Exception as exc:
            QMessageBox.warning(self, "CSV", f"Не удалось прочитать файл:\n{exc}")
            return
        if not tasks:
            QMessageBox.information(self, "CSV", "В файле не найдены строки задач.")
            return
        settings = self.db.get_settings()
        start = max(1, int(settings.get("csv_insert_start_row", 1)))
        skip = max(0, int(settings.get("csv_insert_skip_rows", 3)))
        try:
            result = self.db.insert_global_tasks_spaced(tasks, start_row=start, skip_rows=skip)
        except Exception as exc:
            log_event("CSV spaced insertion failed", path=path, error=str(exc))
            QMessageBox.warning(self, "Вставка CSV", f"Ошибка вставки:\n{exc}")
            return
        log_event("CSV spaced insertion from file", path=path, rows=len(tasks), **result)
        self.show_global_view()
        QMessageBox.information(
            self, "Вставка завершена",
            f"Добавлено строк: {result['added']}\n"
            f"Первая вставка: позиция {result['start_row']}\n"
            f"Пропуск существующих строк между вставками: {result['skip_rows']}"
        )
        self.ensure_initial_plans()

    def import_updated_csv(self) -> None:
        """Insert new details from an updated CSV after the matching root topic."""
        if self._running_jobs:
            QMessageBox.information(self, "Планировщик", "Дождитесь завершения текущей фоновой операции.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить обновлённый список задач", "", "CSV (*.csv);;Все файлы (*)"
        )
        if not path:
            return
        try:
            tasks = read_tasks_csv(path)
        except Exception as exc:
            QMessageBox.warning(self, "CSV", f"Не удалось прочитать файл:\n{exc}")
            return
        if not tasks:
            QMessageBox.information(self, "CSV", "В файле не найдены строки задач.")
            return
        try:
            result = self.db.merge_updated_global_tasks(tasks)
        except Exception as exc:
            log_event("updated CSV merge failed", path=path, error=str(exc))
            QMessageBox.warning(self, "Обновление списка", f"Ошибка вставки обновлений:\n{exc}")
            return
        log_event("updated CSV merged", path=path, rows=len(tasks), **result)
        self.show_global_view()
        QMessageBox.information(
            self, "Обновление завершено",
            f"Добавлено новых подпунктов/задач: {result['added']}\n"
            f"Совпадений пропущено: {result['duplicates']}\n"
            f"Найдено строк-якорей: {result['matched_anchors']}"
        )
        self.ensure_initial_plans()

    def open_settings(self) -> None:
        log_event("settings dialog opened")
        dlg = SettingsDialog(self.db.get_settings(), self)
        if self._running_jobs:
            dlg.clear_data_button.setEnabled(False)
            dlg.clear_data_button.setToolTip("Очистка недоступна во время фоновой операции")
            dlg.calculate_day_button.setEnabled(False)
            dlg.calculate_day_button.setToolTip("Расчёт недоступен во время другой фоновой операции")
        dlg.showFullScreen()
        if dlg.exec() == QDialog.DialogCode.Accepted:
            values = dlg.values()
            self.db.set_settings(values)
            if dlg.clear_all_requested:
                self.db.clear_all_learning_data()
                log_event("all learning data cleared by user")
                QMessageBox.information(
                    self, "Очистка завершена",
                    "Глобальный список, недельные и дневные планы, история выполнения и штрафные задачи очищены."
                )
            self.configure_web_server()
            self.refresh()
            safe_values = dict(values)
            for secret_key in ("api_key", "web_password", "web_password_confirm"):
                if secret_key in safe_values:
                    safe_values[secret_key] = "<set>" if safe_values[secret_key] else "<empty>"
            log_event("settings saved", settings=safe_values, cleared_data=dlg.clear_all_requested)
            if dlg.calculate_day_requested:
                self.calculate_day_now()

    def refresh_checks(self) -> None:
        def run() -> dict[str, Any]:
            self.db.refresh_child_coverage()
            coverage = self.planner.refresh_global_coverage()
            penalties = self.planner.refresh_penalties()
            return {"coverage": coverage, "penalties": penalties,
                    "ai_error": coverage.get("ai_error") or penalties.get("ai_error")}
        self._start_job("Проверка покрытия…", run)

    def toggle_task(self, task_id: int) -> None:
        changed = self.db.toggle_daily_task(task_id)
        log_event("daily task toggled", task_id=task_id, completed=changed)
        self.refresh()
        settings = self.db.get_settings()
        if bool(settings.get("show_penalty_tasks", True)) and not self._running_jobs:
            def refresh_penalties(report):
                report("Задача отмечена · немедленная проверка штрафных записей и их покрытия…")
                result = self.planner.refresh_penalties(count_uncompleted=False)
                log_event("penalties checked after daily toggle", task_id=task_id,
                          completed=changed, updated=result.get("updated", 0), ready=result.get("ready", 0),
                          ai_error=result.get("ai_error"))
                return result
            self._start_job("Обновление штрафных задач…", refresh_penalties, with_progress=True)

    def check_schedule(self) -> None:
        if self._running_jobs:
            return
        settings = self.db.get_settings()
        now = datetime.now()
        today = now.date()
        today_key = today.isoformat()
        current_hm = now.strftime("%H:%M")
        jobs: list[Callable[[Callable[[str], None]], Any]] = []
        if current_hm >= str(settings.get("daily_time", "00:10")):
            if settings.get("last_daily_run") != today_key and self.db.global_tasks():
                def daily_job(report):
                    report(f"Ежедневное пополнение · дата {today_key} · прямой выбор из общего списка")
                    result = self.planner.generate_daily(today, force=True, progress=report)
                    self.db.set_settings({"last_daily_run": today_key})
                    return result
                jobs.append(daily_job)
        if current_hm >= str(settings.get("penalty_time", "23:30")):
            if settings.get("last_penalty_run") != today_key:
                def penalty_job(report):
                    report("Проверка выполнения дочерних задач и глобального покрытия…")
                    self.db.refresh_child_coverage()
                    coverage = self.planner.refresh_global_coverage()
                    report("Обновление штрафных задач…")
                    penalties = self.planner.refresh_penalties()
                    self.db.set_settings({"last_penalty_run": today_key})
                    return {"coverage": coverage, "penalties": penalties,
                            "ai_error": coverage.get("ai_error") or penalties.get("ai_error")}
                jobs.append(penalty_job)
        if jobs:
            log_event("scheduled jobs due", count=len(jobs))
            def run_all(report):
                result = None
                for fn in jobs:
                    result = fn(report)
                return result
            self._start_job("Фоновая обработка…", run_all, with_progress=True)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.web_server:
            try:
                self.web_server.shutdown()
                self.web_server.server_close()
                log_event("web server stopped")
            except Exception as exc:
                log_event("web server stop failed", error=str(exc))
        log_event("application closed")
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
            return
        if event.key() == Qt.Key.Key_Escape:
            return
        if event.key() == Qt.Key.Key_Q and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.close()
            return
        super().keyPressEvent(event)


def read_tasks_csv(path: str) -> list[str]:
    raw = Path(path).read_bytes()
    text = None
    for encoding in ("utf-8-sig", "cp1251", "utf-8", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Неизвестная кодировка")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=";,\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(text.splitlines(), dialect) if any(str(c).strip() for c in r)]
    if not rows:
        return []
    headers = [str(x).strip().casefold() for x in rows[0]]
    aliases = {"task", "tasks", "topic", "topics", "title", "text", "задача", "задачи", "тема", "темы", "название"}
    col = next((i for i, h in enumerate(headers) if h in aliases), 0)
    start = 1 if any(h in aliases for h in headers) else 0
    result, seen = [], set()
    for row in rows[start:]:
        if col >= len(row):
            continue
        value = str(row[col]).strip().strip("\ufeff")
        if value and value.casefold() not in seen:
            result.append(value)
            seen.add(value.casefold())
    return result


def coverage_color(percent: float) -> str:
    start, end = QColor("#806e5d"), QColor("#6e8976")
    t = max(0.0, min(1.0, percent / 100.0))
    c = QColor(
        int(start.red() + (end.red() - start.red()) * t),
        int(start.green() + (end.green() - start.green()) * t),
        int(start.blue() + (end.blue() - start.blue()) * t),
    )
    return c.name()


APP_STYLE = """
QMainWindow, QWidget { background:#202825; color:#e5ebe6; font-family:'Segoe UI', sans-serif; }
QProgressBar { background:#3b4740; border:0px; border-radius:2px; }
QProgressBar::chunk { background:#8ca58f; border-radius:2px; }
QScrollArea { background:transparent; border:0px; }
QScrollBar:vertical { background:#26302b; width:48px; margin:0; border-radius:8px; }
QScrollBar::handle:vertical { background:#829889; min-height:64px; border:5px solid #26302b; border-radius:12px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QMenu { background:#303b35; color:#e7ece8; border:1px solid #68796e; }
QMenu::item { padding:18px 24px; min-height:42px; }
QMenu::item:selected { background:#607866; }
QPushButton { background:#3a4540; color:#e7ece8; border:1px solid #56635b; border-radius:8px; padding:5px 8px; }
QPushButton:checked { background:#607866; border:2px solid #a0b7a3; color:#ffffff; }
QPushButton:pressed { background:#536257; }
QPushButton:disabled { color:#748078; background:#303a35; }
QLabel#tinyMeta { color:#9ba99f; font-size:11px; }
QLabel#emptyHint { color:#a0ada4; font-size:16px; padding:18px; }
QFrame#penaltyFooter { background:#57483d; border:1px solid #806c59; border-radius:8px; }
QLabel#penaltyText { color:#fff1e2; padding:2px 6px; }
QLabel#penaltyAmount { color:#ffd7b6; padding:2px 8px; }
"""

DIALOG_STYLE = """
QDialog, QWidget { background:#252e29; color:#e5ebe6; font-family:'Segoe UI', sans-serif; font-size:16px; }
QTabWidget::pane { border:1px solid #4a5750; border-radius:6px; }
QTabBar::tab { background:#303b35; color:#bdc8c0; padding:16px 22px; min-height:42px; border-top-left-radius:5px; border-top-right-radius:5px; }
QTabBar::tab:selected { background:#526557; color:#fff; }
QLineEdit, QComboBox { background:#1d2521; color:#eef3ef; border:1px solid #526158; border-radius:7px; padding:8px 12px; min-height:54px; font-size:18px; }
QSpinBox, QDoubleSpinBox, QTimeEdit { background:#1d2521; color:#eef3ef; border:1px solid #526158; border-radius:7px; padding:8px 76px 8px 12px; min-height:54px; font-size:18px; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QTimeEdit::up-button { subcontrol-origin:border; subcontrol-position:top right; width:58px; height:27px; margin:2px; border-left:1px solid #526158; border-bottom:1px solid #526158; border-top-right-radius:6px; }
QSpinBox::down-button, QDoubleSpinBox::down-button, QTimeEdit::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:58px; height:27px; margin:2px; border-left:1px solid #526158; border-bottom-right-radius:6px; }
QScrollBar:vertical { background:#202825; width:28px; margin:2px; }
QScrollBar::handle:vertical { background:#829889; min-height:48px; border-radius:10px; margin:2px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0px; }
QCheckBox { spacing:12px; min-height:48px; font-size:17px; }
QPushButton { background:#566e5c; color:white; border:1px solid #708878; border-radius:8px; padding:12px 20px; min-height:44px; font-size:18px; font-weight:700; }
QPushButton:pressed { background:#718a76; }
QLabel { color:#e5ebe6; }
QLabel#settingsNote { color:#aebbb2; font-size:14px; padding:8px; }
"""


def run_app() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Touch Planner")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
