from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtGui import QCloseEvent

from app.core.config import AppConfig
from app.services.pipeline import AnalysisPipeline, PipelineResult
from app.services.reporting import ReportExporter


TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "window_title": "Master's Thesis - Voitkiv Dmytro",
        "title": "Decision Support System for ML Portfolio Optimization",
        "subtitle": "Portfolio DSS program",
        "analysis_parameters": "Analysis Parameters",
        "symbols": "Tickers",
        "benchmark": "Benchmark",
        "period": "Period",
        "interval": "Interval",
        "lookback": "Lookback",
        "risk_free": "Risk-free rate (annual)",
        "max_weight": "Max asset weight",
        "run": "Run analysis",
        "running": "Running...",
        "export": "Export report",
        "summary_pending": "Run analysis to see portfolio recommendations.",
        "weights_section": "Portfolio Structure",
        "metrics_section": "Model Comparison",
        "details_section": "Forecast Details",
        "results_tab": "Analysis & Tables",
        "charts_tab": "Charts",
        "error_title": "Error",
        "export_done": "Export completed",
        "choose_folder": "Choose a folder for saving the report",
        "report_saved": "File saved: {name}",
        "need_symbols": "Please select at least two tickers.",
        "portfolio_created": "Portfolio created.",
        "exp_return": "Expected annual return: {value:.2%}",
        "volatility": "Annual volatility: {value:.2%}",
        "sharpe": "Sharpe ratio: {value:.3f}",
        "cash_reco": "System recommendation: temporarily allocate capital to CASH / risk-free asset.",
        "negative_warning": "Warning: expected return is negative. Consider a defensive strategy.",
        "weights_asset": "Asset",
        "weights_weight": "Weight",
        "metric_asset": "Asset",
        "metric_model": "Model",
        "metric_mae": "MAE",
        "metric_rmse": "RMSE",
        "metric_dir": "Dir. Acc.",
        "metric_forecast": "Forecast",
        "detail_asset": "Asset",
        "detail_daily": "Daily forecast",
        "detail_annual": "Annual forecast",
        "detail_weight": "Weight",
        "chart_top": "Normalized Asset Dynamics",
        "chart_bottom": "Recommended Portfolio Weights",
        "chart_top2": "Forecasted Annual Returns",
        "chart_ylabel_top": "Base = 1.0 (log scale)",
        "chart_ylabel_bottom": "Weight",
        "chart_ylabel_return": "Annual Return",
        "chart_date": "Date",
        "theme_dark": "Dark",
        "theme_light": "Light",
        "lang_uk": "Ukrainian",
        "lang_en": "English",
        "ticker_placeholder": "Select tickers",
        "ticker_count": "{count} selected",
        "toolbar_language": "Language",
        "toolbar_theme": "Theme",
        "toolbar_toggle_params_show": "Show parameters",
        "toolbar_toggle_params_hide": "Hide parameters",
        "status_ready": "Ready.",
        "status_running": "Analysis in progress...",
        "status_done": "Analysis completed.",
    },
    "uk": {
        "window_title": "Магістерська робота - Войтків Дмитро",
        "title": "Система підтримки прийняття рішень для ML-оптимізації портфеля",
        "subtitle": "Програма DSS",
        "analysis_parameters": "Параметри аналізу",
        "symbols": "Тікери",
        "benchmark": "Бенчмарк",
        "period": "Період",
        "interval": "Інтервал",
        "lookback": "Вікно lookback",
        "risk_free": "Безризикова ставка (річна)",
        "max_weight": "Макс. вага активу",
        "run": "Запустити аналіз",
        "running": "Виконується...",
        "export": "Експортувати звіт",
        "summary_pending": "Запустіть аналіз, щоб побачити рекомендації портфеля.",
        "weights_section": "Структура портфеля",
        "metrics_section": "Порівняння моделей",
        "details_section": "Деталі прогнозу",
        "results_tab": "Аналіз і таблиці",
        "charts_tab": "Графіки",
        "error_title": "Помилка",
        "export_done": "Експорт завершено",
        "choose_folder": "Оберіть папку для збереження звіту",
        "report_saved": "Файл збережено: {name}",
        "need_symbols": "Потрібно вибрати щонайменше два тікери.",
        "portfolio_created": "Портфель сформовано.",
        "exp_return": "Очікувана річна дохідність: {value:.2%}",
        "volatility": "Річна волатильність: {value:.2%}",
        "sharpe": "Коефіцієнт Шарпа: {value:.3f}",
        "cash_reco": "Рекомендація системи: тимчасово тримати капітал у CASH / безризиковому активі.",
        "negative_warning": "УВАГА: прогнозована дохідність від'ємна. Розгляньте захисну стратегію.",
        "weights_asset": "Актив",
        "weights_weight": "Вага",
        "metric_asset": "Актив",
        "metric_model": "Модель",
        "metric_mae": "MAE",
        "metric_rmse": "RMSE",
        "metric_dir": "Напр. точн.",
        "metric_forecast": "Прогноз",
        "detail_asset": "Актив",
        "detail_daily": "Денний прогноз",
        "detail_annual": "Річний прогноз",
        "detail_weight": "Вага",
        "chart_top": "Нормалізована динаміка активів",
        "chart_bottom": "Рекомендовані ваги портфеля",
        "chart_top2": "Прогнозована річна дохідність",
        "chart_ylabel_top": "База = 1.0 (лог. шкала)",
        "chart_ylabel_bottom": "Вага",
        "chart_ylabel_return": "Річна дохідність",
        "chart_date": "Дата",
        "theme_dark": "Темна",
        "theme_light": "Світла",
        "lang_uk": "Українська",
        "lang_en": "English",
        "ticker_placeholder": "Оберіть тікери",
        "ticker_count": "Вибрано: {count}",
        "toolbar_language": "Мова",
        "toolbar_theme": "Тема",
        "toolbar_toggle_params_show": "Показати параметри",
        "toolbar_toggle_params_hide": "Сховати параметри",
        "status_ready": "Готово.",
        "status_running": "Виконується аналіз...",
        "status_done": "Аналіз завершено.",
    },
}


@dataclass(frozen=True)
class ThemePalette:
    bg: str
    card: str
    card2: str
    text: str
    muted: str
    border: str
    button: str
    button_hover: str
    primary: str
    primary_hover: str
    header: str
    selection: str
    table_alt: str
    success: str
    danger: str


@dataclass(frozen=True)
class TableSpec:
    column_count: int
    min_height: int
    max_height: int | None
    resize_modes: tuple[QHeaderView.ResizeMode, ...]


class AnalysisWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        symbols: list[str],
        benchmark_symbol: str,
        period: str,
        interval: str,
    ) -> None:
        super().__init__()
        self._config = config
        self._symbols = symbols
        self._benchmark_symbol = benchmark_symbol
        self._period = period
        self._interval = interval

    @Slot()
    def run(self) -> None:
        try:
            result = AnalysisPipeline(self._config).run(
                symbols=self._symbols,
                benchmark_symbol=self._benchmark_symbol,
                period=self._period,
                interval=self._interval,
            )
        except Exception as exc:  # pragma: no cover - UI boundary
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)


class CheckableComboBox(QComboBox):
    selection_changed = Signal()

    def __init__(
        self,
        items: list[str],
        checked_items: list[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self.lineEdit().setCursorPosition(0)
        self._menu = QMenu(self)
        self._actions: list[QAction] = []
        self._placeholder = "Select tickers"
        self._count_template = "{count} selected"
        checked = set(checked_items or [])

        for item in items:
            action = QAction(item, self._menu)
            action.setCheckable(True)
            action.setChecked(item in checked)
            action.toggled.connect(self._handle_toggle)
            self._menu.addAction(action)
            self._actions.append(action)

        self.installEventFilter(self)
        self._update_text()

    def set_translations(self, placeholder: str, count_template: str) -> None:
        self._placeholder = placeholder
        self._count_template = count_template
        self._update_text()

    def selected_items(self) -> list[str]:
        return [action.text() for action in self._actions if action.isChecked()]

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self and event.type() == QEvent.Type.MouseButtonPress:
            self.showPopup()
            return True
        return super().eventFilter(obj, event)

    def showPopup(self) -> None:
        self._menu.exec(self.mapToGlobal(self.rect().bottomLeft()))

    def hidePopup(self) -> None:
        return

    def _handle_toggle(self) -> None:
        self._update_text()
        self.selection_changed.emit()

    def _update_text(self) -> None:
        selected = self.selected_items()
        if not selected:
            text = self._placeholder
        elif len(selected) <= 3:
            text = ", ".join(selected)
        else:
            text = self._count_template.format(count=len(selected))
        self.lineEdit().setText(text)
        self.lineEdit().setToolTip(", ".join(selected) if selected else self._placeholder)


class MainWindow(QMainWindow):
    TABLE_SPECS: dict[str, TableSpec] = {
        "weights": TableSpec(
            column_count=2,
            min_height=180,
            max_height=260,
            resize_modes=(
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
            ),
        ),
        "metrics": TableSpec(
            column_count=6,
            min_height=260,
            max_height=420,
            resize_modes=(
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ),
        ),
        "details": TableSpec(
            column_count=4,
            min_height=420,
            max_height=None,
            resize_modes=(
                QHeaderView.ResizeMode.Stretch,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
                QHeaderView.ResizeMode.ResizeToContents,
            ),
        ),
    }

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.exporter = ReportExporter()
        self.last_result: PipelineResult | None = None
        self.current_language = "uk"
        self.current_theme = "dark"
        self.params_visible = True
        self._palette = self._theme_palette(self.current_theme)
        self._analysis_thread: QThread | None = None
        self._analysis_worker: AnalysisWorker | None = None

        self.setWindowTitle(self.t("window_title"))
        self.resize(1680, 960)
        self.setMinimumSize(1280, 760)

        self._build_ui()
        self._apply_theme()
        self._apply_language()
        self._sync_run_button_state()

    def t(self, key: str) -> str:
        return TRANSLATIONS.get(self.current_language, TRANSLATIONS["en"]).get(key, key)

    def _build_ui(self) -> None:
        self._build_toolbar()

        central = QWidget(self)
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.header = QLabel(objectName="titleLabel")
        self.subtitle = QLabel(objectName="subtitleLabel")
        root.addWidget(self.header)
        root.addWidget(self.subtitle)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs, 1)

        self._build_results_tab()
        self._build_charts_tab()
        self.setStatusBar(QStatusBar(self))

    def _build_toolbar(self) -> None:
        self.toolbar = QToolBar("Main", self)
        self.toolbar.setMovable(False)
        self.toolbar.setFloatable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)

        self.toggle_params_button = QToolButton()
        self.toggle_params_button.clicked.connect(self._toggle_params)
        self.toolbar.addWidget(self.toggle_params_button)

        self.lang_button, self.lang_actions = self._build_toolbar_menu_button(
            title="language",
            options=("uk", "en"),
            callback=self._set_language,
        )
        self.toolbar.addWidget(self.lang_button)

        self.theme_button, self.theme_actions = self._build_toolbar_menu_button(
            title="theme",
            options=("light", "dark"),
            callback=self._set_theme,
        )
        self.toolbar.addWidget(self.theme_button)

    def _build_toolbar_menu_button(
        self,
        title: str,
        options: tuple[str, ...],
        callback: Any,
    ) -> tuple[QToolButton, dict[str, QAction]]:
        button = QToolButton()
        button.setObjectName(f"{title}Button")
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        menu = QMenu(button)
        group = QActionGroup(menu)
        group.setExclusive(True)
        actions: dict[str, QAction] = {}

        for option in options:
            action = QAction(option, group)
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, value=option: callback(value))
            menu.addAction(action)
            actions[option] = action

        button.setMenu(menu)
        return button, actions

    def _build_results_tab(self) -> None:
        self.results_tab = QWidget()
        self.tabs.addTab(self.results_tab, "")

        layout = QVBoxLayout(self.results_tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.params_card = QFrame(objectName="card")
        params_layout = QVBoxLayout(self.params_card)
        params_layout.setContentsMargins(12, 12, 12, 12)
        params_layout.setSpacing(10)

        self.controls_title = QLabel(objectName="sectionTitle")
        params_layout.addWidget(self.controls_title)

        controls_grid = QGridLayout()
        controls_grid.setHorizontalSpacing(14)
        controls_grid.setVerticalSpacing(8)

        self.symbols_combo = CheckableComboBox(self.config.available_tickers, self.config.default_symbols)
        self.symbols_combo.selection_changed.connect(self._sync_run_button_state)
        self.benchmark_combo = self._build_combo(self.config.available_benchmarks, self.config.benchmark_symbol)
        self.period_combo = self._build_combo(self.config.available_periods, self.config.period)
        self.interval_combo = self._build_combo(self.config.available_intervals, self.config.interval)

        self.lookback_spin = QSpinBox()
        self.lookback_spin.setRange(5, 120)
        self.lookback_spin.setSingleStep(1)
        self.lookback_spin.setValue(self.config.lookback_window)

        self.rf_spin = QDoubleSpinBox()
        self.rf_spin.setDecimals(4)
        self.rf_spin.setRange(0.0, 0.30)
        self.rf_spin.setSingleStep(0.005)
        self.rf_spin.setValue(self.config.risk_free_rate_annual)

        self.max_weight_spin = QDoubleSpinBox()
        self.max_weight_spin.setDecimals(2)
        self.max_weight_spin.setRange(0.05, 1.0)
        self.max_weight_spin.setSingleStep(0.05)
        self.max_weight_spin.setValue(self.config.max_weight)

        self.field_labels: dict[str, QLabel] = {}
        controls = [
            ("symbols", self.symbols_combo, 0, 0),
            ("benchmark", self.benchmark_combo, 0, 1),
            ("period", self.period_combo, 1, 0),
            ("interval", self.interval_combo, 1, 1),
            ("lookback", self.lookback_spin, 2, 0),
            ("risk_free", self.rf_spin, 2, 1),
            ("max_weight", self.max_weight_spin, 3, 0),
        ]
        for key, widget, row, col in controls:
            controls_grid.addWidget(self._field_wrap(key, widget), row, col)

        controls_grid.setColumnStretch(0, 1)
        controls_grid.setColumnStretch(1, 1)
        params_layout.addLayout(controls_grid)

        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(10)

        self.run_btn = QPushButton(objectName="primaryButton")
        self.run_btn.clicked.connect(self._run_analysis)

        self.export_btn = QPushButton()
        self.export_btn.clicked.connect(self._export_report)
        self.export_btn.setEnabled(False)

        buttons_layout.addWidget(self.run_btn, 1)
        buttons_layout.addWidget(self.export_btn, 1)
        params_layout.addLayout(buttons_layout)
        layout.addWidget(self.params_card, 0)

        content_splitter = QSplitter(Qt.Orientation.Horizontal)
        content_splitter.setChildrenCollapsible(False)
        content_splitter.setHandleWidth(8)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        self.summary_card = QFrame(objectName="card")
        summary_layout = QVBoxLayout(self.summary_card)
        summary_layout.setContentsMargins(12, 12, 12, 12)
        self.summary_label = QLabel(objectName="summaryLabel")
        self.summary_label.setWordWrap(True)
        summary_layout.addWidget(self.summary_label)
        left_layout.addWidget(self.summary_card, 0)

        left_tables_splitter = QSplitter(Qt.Orientation.Vertical)
        left_tables_splitter.setChildrenCollapsible(False)
        left_tables_splitter.setHandleWidth(8)

        self.weights_card, self.weights_title, self.weights_table = self._build_table_card("weights", 2)
        self.metrics_card, self.metrics_title, self.metrics_table = self._build_table_card("metrics", 6)
        left_tables_splitter.addWidget(self.weights_card)
        left_tables_splitter.addWidget(self.metrics_card)
        left_tables_splitter.setSizes([240, 500])
        left_layout.addWidget(left_tables_splitter, 1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        self.details_card, self.details_title, self.details_table = self._build_table_card("details", 4)
        right_layout.addWidget(self.details_card, 1)

        content_splitter.addWidget(left_panel)
        content_splitter.addWidget(right_panel)
        content_splitter.setSizes([650, 950])
        content_splitter.setStretchFactor(0, 0)
        content_splitter.setStretchFactor(1, 1)
        layout.addWidget(content_splitter, 1)

    def _build_charts_tab(self) -> None:
        self.charts_tab = QWidget()
        self.tabs.addTab(self.charts_tab, "")

        layout = QVBoxLayout(self.charts_tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        chart_card = QFrame(objectName="card")
        card_layout = QVBoxLayout(chart_card)
        card_layout.setContentsMargins(10, 10, 10, 10)

        self.figure = Figure(figsize=(9, 7), dpi=105)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        card_layout.addWidget(self.canvas, 1)
        layout.addWidget(chart_card, 1)

    def _field_wrap(self, key: str, widget: QWidget) -> QWidget:
        wrap = QFrame(objectName="fieldWrap")
        layout = QFormLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        label = QLabel(objectName="fieldLabel")
        self.field_labels[key] = label
        layout.addRow(label, widget)
        return wrap

    def _build_table_card(self, kind: str, columns: int) -> tuple[QFrame, QLabel, QTableWidget]:
        card = QFrame(objectName="card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = self._section_label("")
        table = QTableWidget(0, columns)
        self._configure_table(table, kind)
        layout.addWidget(title)
        layout.addWidget(table, 1)
        return card, title, table

    def _build_combo(self, items: list[str], selected: str) -> QComboBox:
        combo = QComboBox()
        combo.addItems(items)
        combo.setCurrentText(selected)
        return combo

    def _section_label(self, text: str) -> QLabel:
        return QLabel(text, objectName="sectionTitle")

    def _configure_table(self, table: QTableWidget, table_kind: str) -> None:
        spec = self.TABLE_SPECS[table_kind]
        table.setColumnCount(spec.column_count)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(False)
        table.setWordWrap(False)
        table.setCornerButtonEnabled(False)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        table.setMinimumHeight(spec.min_height)
        if spec.max_height is not None:
            table.setMaximumHeight(spec.max_height)

        header = table.horizontalHeader()
        header.setHighlightSections(False)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setMinimumSectionSize(80)
        header.setStretchLastSection(False)
        for index, mode in enumerate(spec.resize_modes):
            header.setSectionResizeMode(index, mode)

    def _toggle_params(self) -> None:
        self.params_visible = not self.params_visible
        self.params_card.setVisible(self.params_visible)
        self._update_toggle_button_text()

    def _update_toggle_button_text(self) -> None:
        key = "toolbar_toggle_params_hide" if self.params_visible else "toolbar_toggle_params_show"
        self.toggle_params_button.setText(self.t(key))

    def _set_language(self, code: str) -> None:
        if code == self.current_language:
            return
        self.current_language = code
        self._apply_language()

    def _set_theme(self, code: str) -> None:
        if code == self.current_theme:
            return
        self.current_theme = code
        self._apply_theme()
        if self.last_result is not None:
            self._draw_chart(self.last_result)

    def _theme_palette(self, mode: str) -> ThemePalette:
        if mode == "dark":
            return ThemePalette(
                bg="#0f1723",
                card="#171f2d",
                card2="#0d1622",
                text="#eaf2fb",
                muted="#9db1c8",
                border="#27364c",
                button="#2a3b52",
                button_hover="#324861",
                primary="#3b82f6",
                primary_hover="#2563eb",
                header="#233247",
                selection="#24496f",
                table_alt="#132134",
                success="#10b981",
                danger="#ef4444",
            )
        return ThemePalette(
            bg="#f4f7fb",
            card="#ffffff",
            card2="#fbfcfe",
            text="#142235",
            muted="#59708a",
            border="#d8e1eb",
            button="#e9eff7",
            button_hover="#dbe7f4",
            primary="#3b82f6",
            primary_hover="#2563eb",
            header="#eef3f9",
            selection="#d8ebff",
            table_alt="#f6f9fd",
            success="#10b981",
            danger="#ef4444",
        )

    def _apply_theme(self) -> None:
        self._palette = self._theme_palette(self.current_theme)
        p = self._palette
        self.setStyleSheet(
            f"""
            QWidget {{
                background-color: {p.bg};
                color: {p.text};
                font-size: 13px;
            }}
            QToolBar {{
                background: {p.card};
                border-bottom: 1px solid {p.border};
                spacing: 8px;
                padding: 4px;
            }}
            QFrame#card {{
                background-color: {p.card};
                border: 1px solid {p.border};
                border-radius: 14px;
            }}
            QFrame#fieldWrap {{
                background: transparent;
                border: none;
            }}
            QLabel#titleLabel {{
                font-size: 22px;
                font-weight: 800;
                color: {p.text};
            }}
            QLabel#subtitleLabel {{
                font-size: 13px;
                color: {p.muted};
                margin-bottom: 2px;
            }}
            QLabel#sectionTitle {{
                font-size: 15px;
                font-weight: 700;
                color: {p.text};
                padding: 2px 0;
            }}
            QLabel#fieldLabel {{
                color: {p.muted};
                font-weight: 600;
            }}
            QLabel#summaryLabel {{
                background-color: {p.card2};
                border: 1px solid {p.border};
                border-radius: 10px;
                padding: 12px;
                font-size: 15px;
                line-height: 1.45em;
            }}
            QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{
                background-color: {p.card2};
                border: 1px solid {p.border};
                border-radius: 9px;
                padding: 6px 10px;
                color: {p.text};
                min-height: 20px;
            }}
            QComboBox::drop-down, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::up-button, QSpinBox::down-button {{
                border: none;
                width: 20px;
            }}
            QPushButton {{
                background-color: {p.button};
                border: 1px solid {p.border};
                border-radius: 10px;
                padding: 10px 16px;
                font-weight: 700;
            }}
            QPushButton:hover {{
                background-color: {p.button_hover};
            }}
            QPushButton:disabled {{
                color: {p.muted};
            }}
            QPushButton#primaryButton {{
                background-color: {p.primary};
                border-color: {p.primary};
                color: white;
            }}
            QPushButton#primaryButton:hover {{
                background-color: {p.primary_hover};
            }}
            QTableWidget {{
                background-color: {p.card2};
                border: 1px solid {p.border};
                border-radius: 10px;
                gridline-color: {p.border};
                alternate-background-color: {p.table_alt};
                selection-background-color: {p.selection};
                selection-color: {p.text};
                padding: 2px;
            }}
            QTableWidget::item {{
                padding: 8px 10px;
                border: none;
            }}
            QHeaderView::section {{
                background-color: {p.header};
                color: {p.text};
                padding: 10px;
                border: none;
                font-weight: 700;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 10px;
                margin: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {p.border};
                min-height: 30px;
                border-radius: 5px;
            }}
            QScrollBar:horizontal {{
                background: transparent;
                height: 10px;
                margin: 4px;
            }}
            QScrollBar::handle:horizontal {{
                background: {p.border};
                min-width: 30px;
                border-radius: 5px;
            }}
            QScrollBar::add-line, QScrollBar::sub-line {{
                background: none;
                border: none;
            }}
            QMenu {{
                background-color: {p.card};
                color: {p.text};
                border: 1px solid {p.border};
            }}
            QMenu::item:selected {{
                background-color: {p.selection};
            }}
            QToolButton {{
                background: {p.button};
                border: 1px solid {p.border};
                border-radius: 8px;
                padding: 6px 10px;
                font-weight: 600;
            }}
            QToolButton:hover {{
                background: {p.button_hover};
            }}
            QTabWidget::pane {{
                border: none;
            }}
            QTabBar::tab {{
                background: {p.button};
                border: 1px solid {p.border};
                padding: 8px 14px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                margin-right: 4px;
            }}
            QTabBar::tab:selected {{
                background: {p.card};
                font-weight: 700;
            }}
            """
        )
        self._apply_chart_theme()

    def _apply_chart_theme(self) -> None:
        if not hasattr(self, "figure"):
            return
        p = self._palette
        self.figure.set_facecolor(p.card2)
        for ax in self.figure.axes:
            self._style_axis(ax)
        self.canvas.draw_idle()

    def _apply_language(self) -> None:
        self.setWindowTitle(self.t("window_title"))
        self.header.setText(self.t("title"))
        self.subtitle.setText(self.t("subtitle"))
        self.controls_title.setText(self.t("analysis_parameters"))
        self.run_btn.setText(self.t("running") if self._analysis_thread else self.t("run"))
        self.export_btn.setText(self.t("export"))

        if self.last_result is None:
            self.summary_label.setText(self.t("summary_pending"))

        self.weights_title.setText(self.t("weights_section"))
        self.metrics_title.setText(self.t("metrics_section"))
        self.details_title.setText(self.t("details_section"))
        self.tabs.setTabText(0, self.t("results_tab"))
        self.tabs.setTabText(1, self.t("charts_tab"))

        for key, label in self.field_labels.items():
            label.setText(self.t(key))

        self.symbols_combo.set_translations(
            placeholder=self.t("ticker_placeholder"),
            count_template=self.t("ticker_count"),
        )
        self.weights_table.setHorizontalHeaderLabels([self.t("weights_asset"), self.t("weights_weight")])
        self.metrics_table.setHorizontalHeaderLabels(
            [
                self.t("metric_asset"),
                self.t("metric_model"),
                self.t("metric_mae"),
                self.t("metric_rmse"),
                self.t("metric_dir"),
                self.t("metric_forecast"),
            ]
        )
        self.details_table.setHorizontalHeaderLabels(
            [
                self.t("detail_asset"),
                self.t("detail_daily"),
                self.t("detail_annual"),
                self.t("detail_weight"),
            ]
        )

        self.lang_button.setText(self.t("toolbar_language"))
        self.theme_button.setText(self.t("toolbar_theme"))
        self._update_toggle_button_text()

        self.lang_actions["uk"].setText(self.t("lang_uk"))
        self.lang_actions["en"].setText(self.t("lang_en"))
        self.lang_actions[self.current_language].setChecked(True)
        self.theme_actions["light"].setText(self.t("theme_light"))
        self.theme_actions["dark"].setText(self.t("theme_dark"))
        self.theme_actions[self.current_theme].setChecked(True)

        status_key = "status_running" if self._analysis_thread else "status_ready"
        self.statusBar().showMessage(self.t(status_key), 4000)
        if self.last_result is not None:
            self._render_result(self.last_result)

    def _set_busy(self, is_busy: bool) -> None:
        self.run_btn.setEnabled(not is_busy and len(self.symbols_combo.selected_items()) >= 2)
        self.run_btn.setText(self.t("running") if is_busy else self.t("run"))
        self.export_btn.setEnabled(not is_busy and self.last_result is not None)
        self.params_card.setEnabled(not is_busy)
        self.statusBar().showMessage(self.t("status_running") if is_busy else self.t("status_ready"))

    def _sync_run_button_state(self) -> None:
        if self._analysis_thread is not None:
            return
        self.run_btn.setEnabled(len(self.symbols_combo.selected_items()) >= 2)

    def _collect_inputs(self) -> tuple[list[str], str, str, str]:
        self.config.lookback_window = self.lookback_spin.value()
        self.config.risk_free_rate_annual = float(self.rf_spin.value())
        self.config.max_weight = float(self.max_weight_spin.value())
        self.config.benchmark_symbol = self.benchmark_combo.currentText().strip()
        self.config.period = self.period_combo.currentText().strip()
        self.config.interval = self.interval_combo.currentText().strip()

        symbols = self.symbols_combo.selected_items()
        if len(symbols) < 2:
            raise ValueError(self.t("need_symbols"))
        return symbols, self.config.benchmark_symbol, self.config.period, self.config.interval

    def _run_analysis(self) -> None:
        if self._analysis_thread is not None:
            return

        try:
            symbols, benchmark, period, interval = self._collect_inputs()
        except Exception as exc:
            QMessageBox.critical(self, self.t("error_title"), str(exc))
            self.statusBar().showMessage(str(exc), 7000)
            return

        self._set_busy(True)
        self._analysis_thread = QThread(self)
        self._analysis_worker = AnalysisWorker(
            config=deepcopy(self.config),
            symbols=symbols,
            benchmark_symbol=benchmark,
            period=period,
            interval=interval,
        )
        self._analysis_worker.moveToThread(self._analysis_thread)
        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.finished.connect(self._on_analysis_finished)
        self._analysis_worker.failed.connect(self._on_analysis_failed)
        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.failed.connect(self._analysis_thread.quit)
        self._analysis_thread.finished.connect(self._cleanup_analysis_thread)
        self._analysis_thread.start()

    @Slot(object)
    def _on_analysis_finished(self, result: PipelineResult) -> None:
        self.last_result = result
        self._render_result(result)
        self.statusBar().showMessage(self.t("status_done"), 5000)

    @Slot(str)
    def _on_analysis_failed(self, error_text: str) -> None:
        QMessageBox.critical(self, self.t("error_title"), error_text)
        self.statusBar().showMessage(error_text, 7000)

    @Slot()
    def _cleanup_analysis_thread(self) -> None:
        if self._analysis_worker is not None:
            self._analysis_worker.deleteLater()
            self._analysis_worker = None
        if self._analysis_thread is not None:
            self._analysis_thread.deleteLater()
            self._analysis_thread = None
        self._set_busy(False)
        if self.last_result is not None:
            self.export_btn.setEnabled(True)

    def _render_result(self, result: PipelineResult) -> None:
        summary = result.optimization.summary
        lines = [
            self.t("portfolio_created"),
            self.t("exp_return").format(value=summary.expected_return_annual),
            self.t("volatility").format(value=summary.volatility_annual),
            self.t("sharpe").format(value=summary.sharpe_ratio),
        ]

        if "CASH" in result.optimization.weights.index and result.optimization.weights.loc["CASH"] > 0.99:
            lines.append(self.t("cash_reco"))
        elif summary.expected_return_annual < 0:
            lines.append(self.t("negative_warning"))

        self.summary_label.setText("\n".join(lines))
        self._fill_weights_table(result.optimization.weights)
        self._fill_metrics_table(result.model_metrics)
        self._fill_details_table(result)
        self._draw_chart(result)

    def _fill_weights_table(self, weights: pd.Series) -> None:
        visible_weights = weights[weights > 1e-6].sort_values(ascending=False)
        rows = [[symbol, f"{weight:.2%}"] for symbol, weight in visible_weights.items()]
        self._populate_table(self.weights_table, rows, left_align_columns={0}, row_height=34)

    def _fill_metrics_table(self, metrics: list[Any]) -> None:
        rows = [
            [
                metric.symbol,
                metric.model_name,
                f"{metric.mae:.6f}",
                f"{metric.rmse:.6f}",
                f"{metric.directional_accuracy:.2%}",
                f"{metric.prediction:.4%}",
            ]
            for metric in metrics
        ]
        self._populate_table(self.metrics_table, rows, left_align_columns={0, 1}, row_height=32)

    def _fill_details_table(self, result: PipelineResult) -> None:
        daily = result.expected_returns_daily.sort_index()
        weights = result.optimization.weights.reindex(daily.index).fillna(0.0)
        annualized = (1.0 + daily) ** self.config.trading_days_per_year - 1.0

        table = pd.DataFrame(
            {
                "asset": daily.index,
                "daily": daily.values,
                "annual": annualized.values,
                "weight": weights.values,
            }
        ).sort_values(["weight", "annual"], ascending=[False, False])

        rows = [
            [
                rec.asset,
                f"{rec.daily:.4%}",
                f"{rec.annual:.2%}",
                f"{rec.weight:.2%}",
            ]
            for rec in table.itertuples(index=False)
        ]
        self._populate_table(self.details_table, rows, left_align_columns={0}, row_height=34)

    def _populate_table(
        self,
        table: QTableWidget,
        rows: list[list[str]],
        *,
        left_align_columns: set[int],
        row_height: int,
    ) -> None:
        table.setUpdatesEnabled(False)
        table.clearContents()
        table.setRowCount(len(rows))

        for row_index, values in enumerate(rows):
            table.setRowHeight(row_index, row_height)
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                alignment = Qt.AlignmentFlag.AlignVCenter | (
                    Qt.AlignmentFlag.AlignLeft if column_index in left_align_columns else Qt.AlignmentFlag.AlignCenter
                )
                item.setTextAlignment(alignment)
                table.setItem(row_index, column_index, item)

        table.setUpdatesEnabled(True)

    def _draw_chart(self, result: PipelineResult) -> None:
        self.figure.clear()
        p = self._palette

        gs = self.figure.add_gridspec(
            2,
            2,
            height_ratios=[1.8, 1.0],
            width_ratios=[1, 1],
            hspace=0.38,
            wspace=0.22,
        )

        ax_top = self.figure.add_subplot(gs[0, :])
        ax_weights = self.figure.add_subplot(gs[1, 0])
        ax_returns = self.figure.add_subplot(gs[1, 1])

        for ax in (ax_top, ax_weights, ax_returns):
            self._style_axis(ax)

        normalized = result.prices.div(result.prices.iloc[0])
        normalized.plot(ax=ax_top, linewidth=1.8)
        ax_top.set_yscale("log")
        ax_top.set_title(self.t("chart_top"), color=p.text, fontsize=16, fontweight="bold", pad=10)
        ax_top.set_ylabel(self.t("chart_ylabel_top"), color=p.text, fontsize=11)
        ax_top.set_xlabel(self.t("chart_date"), color=p.text, fontsize=11)
        ax_top.legend(loc="upper left", ncol=min(5, len(normalized.columns)), fontsize=9, frameon=False)

        weights = result.optimization.weights[result.optimization.weights > 1e-5].sort_values(ascending=True)
        if weights.empty:
            weights = pd.Series([0.0], index=["CASH"])
        ax_weights.barh(weights.index.tolist(), weights.values, color=p.primary, height=0.45)
        ax_weights.set_title(self.t("chart_bottom"), color=p.text, fontsize=14, fontweight="bold", pad=8)
        ax_weights.set_xlabel(self.t("chart_ylabel_bottom"), color=p.text, fontsize=11)
        ax_weights.set_xlim(0, max(0.05, float(weights.max()) * 1.12 if not weights.empty else 1.0))

        daily = result.expected_returns_daily.sort_index()
        annualized = ((1.0 + daily) ** self.config.trading_days_per_year - 1.0).sort_values(ascending=True)
        colors = [p.success if value >= 0 else p.danger for value in annualized.values]
        ax_returns.barh(annualized.index.tolist(), annualized.values, color=colors, height=0.45)
        ax_returns.set_title(self.t("chart_top2"), color=p.text, fontsize=14, fontweight="bold", pad=8)
        ax_returns.set_xlabel(self.t("chart_ylabel_return"), color=p.text, fontsize=11)

        self.figure.subplots_adjust(top=0.94, bottom=0.08, left=0.08, right=0.985)
        self.canvas.draw_idle()

    def _style_axis(self, ax: Any) -> None:
        p = self._palette
        ax.set_facecolor(p.card2)
        ax.tick_params(colors=p.text, labelsize=10)
        ax.xaxis.label.set_color(p.text)
        ax.yaxis.label.set_color(p.text)
        ax.title.set_color(p.text)
        for spine in ax.spines.values():
            spine.set_color(p.border)
        ax.grid(alpha=0.16, color=p.border)

    def _export_report(self) -> None:
        if self.last_result is None:
            return

        folder = QFileDialog.getExistingDirectory(self, self.t("choose_folder"))
        if not folder:
            return

        try:
            output = self.exporter.export(folder, self.last_result.model_metrics, self.last_result.optimization)
        except Exception as exc:
            QMessageBox.critical(self, self.t("error_title"), str(exc))
            self.statusBar().showMessage(str(exc), 7000)
            return

        QMessageBox.information(
            self,
            self.t("export_done"),
            self.t("report_saved").format(name=Path(output).name),
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._analysis_thread is not None:
            self._analysis_thread.quit()
            self._analysis_thread.wait(3000)
        super().closeEvent(event)
