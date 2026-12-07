"""队伍管理（Qt 版）：列出 / 新建 / 编辑 / 删除我方队伍。

功能对齐 Tk 版 ui/team_manager.py：
- 截取技能页 / 截取状态页 / 识别队伍（两步截图 → OCR → 草稿校对）；
- 测试识别（tests/myteam 下两张固定图）；
- 草稿校对：昵称/特性/道具/性格/4 招式/6 能力值 + 加点，同属性候选改判、
  性格箭头、OCR 告警；
- 保存走 PokePilot 兼容 JSON（team.store.save_team）。
"""
import os
import queue
import threading
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontMetricsF, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame,
                               QGridLayout, QHeaderView, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QTableWidget,
                               QTableWidgetItem, QTextEdit, QVBoxLayout,
                               QWidget)

from ..config import ROOT
from ..team import my_team, store
from ..team.builder import PokemonBuilder
from ..team.models import Team
from ..team.natures import parse_nature
from . import assets
from .theme import font

SOURCE_ZH = {"pokepilot": "PokePilot", "ocr": "截图识别", "manual": "手填",
             "opponent": "对手"}
STAT_ZH = {"hp": "HP", "attack": "攻击", "defense": "防御",
           "sp_atk": "特攻", "sp_def": "特防", "speed": "速度"}
STAT_KEYS = [("hp", "HP"), ("attack", "攻击"), ("defense", "防御"),
             ("sp_atk", "特攻"), ("sp_def", "特防"), ("speed", "速度")]

TEST_MOVES_IMG = os.path.join(ROOT, "tests", "myteam", "moves.png")
TEST_STATS_IMG = os.path.join(ROOT, "tests", "myteam", "stats.png")


def _parse_int(text, default=0, lo=None, hi=None):
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        return default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


class TeamManager(QDialog):
    def __init__(self, parent, cfg, on_changed=None, frame_provider=None):
        super().__init__(parent)
        self.cfg = cfg
        self.on_changed = on_changed
        self.frame_provider = frame_provider
        self.setWindowTitle("队伍管理")
        self.resize(760, 520)
        self.shots = {"moves": None, "stats": None}
        self._shot_text = {"moves": "未截取", "stats": "未截取"}
        self._rows = {}
        self._build()
        self.refresh()

    # ---- 界面 ------------------------------------------------------------
    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel("已保存的队伍")
        title.setStyleSheet("font-weight:bold; font-size:11pt;")
        top.addWidget(title)
        top.addStretch(1)
        no_frame = self.frame_provider is None
        self.btn_moves = QPushButton("截取技能页")
        self.btn_stats = QPushButton("截取状态页")
        self.btn_run = QPushButton("识别队伍")
        self.btn_test = QPushButton("测试识别")
        self.btn_moves.setEnabled(not no_frame)
        self.btn_stats.setEnabled(not no_frame)
        self.btn_run.setEnabled(False)
        self.btn_moves.clicked.connect(lambda: self._capture("moves"))
        self.btn_stats.clicked.connect(lambda: self._capture("stats"))
        self.btn_run.clicked.connect(self._recognize)
        self.btn_test.clicked.connect(self._recognize_test)
        for b in (self.btn_moves, self.btn_stats, self.btn_run, self.btn_test):
            top.addWidget(b)
        lay.addLayout(top)

        self.lbl_cap = QLabel("")
        self.lbl_cap.setStyleSheet("color:#6b7280; font-size:8pt;")
        lay.addWidget(self.lbl_cap)
        self._update_capture_ui()

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["名称", "来源", "只数",
                                              "更新时间"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.doubleClicked.connect(lambda _i: self._edit())
        lay.addWidget(self.table, 1)

        bar = QHBoxLayout()
        btn_cur = QPushButton("设为当前")
        btn_edit = QPushButton("编辑…")
        btn_del = QPushButton("删除")
        btn_close = QPushButton("关闭")
        btn_cur.clicked.connect(self._set_current)
        btn_edit.clicked.connect(self._edit)
        btn_del.clicked.connect(self._delete)
        btn_close.clicked.connect(self.accept)
        bar.addWidget(btn_cur)
        bar.addWidget(btn_edit)
        bar.addWidget(btn_del)
        bar.addStretch(1)
        bar.addWidget(btn_close)
        lay.addLayout(bar)

        self.hint = QLabel("")
        self.hint.setStyleSheet("color:#8a8f98; font-size:8pt;")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)

    # ---- 数据 ------------------------------------------------------------
    def refresh(self):
        self.table.setRowCount(0)
        self._rows = {}
        current = store.current_team_id(self.cfg)
        items = store.list_teams(self.cfg)
        for row, item in enumerate(items):
            name = item["slot_name"]
            if item["id"] == current:
                name = "● " + name
            self.table.insertRow(row)
            values = (name, SOURCE_ZH.get(item["source"],
                                          item["source"] or "-"),
                      str(item["count"]),
                      (item["updated_at"] or "").replace("T", " "))
            for col, text in enumerate(values):
                cell = QTableWidgetItem(text)
                cell.setData(Qt.UserRole, item["id"])
                self.table.setItem(row, col, cell)
            self._rows[item["id"]] = item
        if not items:
            self.hint.setText(
                "还没有队伍。翻到「招式与更多」页点『截取技能页』，"
                "再翻到「状态」页点『截取状态页』，最后点『识别队伍』。")
        else:
            self.hint.setText("双击一行编辑；● 表示当前使用的队伍。")

    def _selected(self):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "先在列表里选一支队伍")
            return None
        cell = self.table.item(row, 0)
        if cell is None:
            return None
        return self._rows.get(cell.data(Qt.UserRole))

    # ---- 动作 ------------------------------------------------------------
    def _after_change(self):
        self.refresh()
        if self.on_changed:
            self.on_changed(store.current_team(self.cfg))

    def _set_current(self):
        item = self._selected()
        if not item:
            return
        store.set_current(item["id"], self.cfg)
        self.cfg.reload(force=True)
        self._after_change()

    def _delete(self):
        item = self._selected()
        if not item:
            return
        ret = QMessageBox.question(self, "删除队伍",
                                   "确定删除「%s」？" % item["slot_name"])
        if ret != QMessageBox.Yes:
            return
        ok = store.delete_team(item["id"], self.cfg)
        self.cfg.reload(force=True)
        self._after_change()
        if not ok:
            QMessageBox.warning(
                self, "删除失败",
                "没找到队伍文件：%s\n（列表已刷新，请确认后重试）" % item["id"])

    def _edit(self):
        item = self._selected()
        if not item:
            return
        TeamEditor(self, self.cfg, item["team"],
                   on_saved=self._after_change).exec()

    # ---- 三步：技能页 / 状态页 / 识别 -----------------------------------
    def _update_capture_ui(self):
        self.lbl_cap.setText("技能页：%s　状态页：%s"
                             % (self._shot_text["moves"],
                                self._shot_text["stats"]))
        self.btn_run.setEnabled(
            all(v is not None for v in self.shots.values()))

    def _capture(self, key):
        frame = self.frame_provider() if self.frame_provider else None
        if frame is None:
            QMessageBox.information(
                self, "没有画面",
                "当前没有可用的采集画面，请先在主窗口选好采集源。")
            return
        self.shots[key] = frame.copy()
        h, w = frame.shape[:2]
        self._shot_text[key] = "%d×%d %s" % (w, h, time.strftime("%H:%M:%S"))
        self._update_capture_ui()

    def _recognize(self):
        if not all(v is not None for v in self.shots.values()):
            QMessageBox.information(self, "提示", "两页都截取后再识别")
            return
        # open() = 模态但非阻塞：进度窗照常走事件循环，完成后回调草稿窗。
        # 必须保留引用，否则 Python 包装对象可能被回收、进度轮询会停。
        self._ocr_dialog = OcrProgress(
            self, self.cfg, self.shots["moves"], self.shots["stats"],
            on_done=self._after_ocr, dump=self._make_dump("capture"))
        self._ocr_dialog.open()

    def _recognize_test(self):
        missing = [p for p in (TEST_MOVES_IMG, TEST_STATS_IMG)
                   if not os.path.isfile(p)]
        if missing:
            QMessageBox.information(
                self, "缺少测试图片",
                "找不到测试图片：\n%s\n\n请把 moves.png / stats.png 放到 "
                "tests/myteam/ 下。" % "\n".join(missing))
            return
        self._ocr_dialog = OcrProgress(
            self, self.cfg, TEST_MOVES_IMG, TEST_STATS_IMG,
            on_done=self._after_ocr, dump=self._make_dump("test"))
        self._ocr_dialog.open()

    def _make_dump(self, tag):
        if not self.cfg.is_debug():
            return None
        dbg = self.cfg.debug_cfg()
        dump = my_team.DebugDump(
            self.cfg.debug_dir(), tag,
            save_icons=dbg.get("save_icons", True),
            save_numbers=dbg.get("save_numbers", True))
        if dump.dir:
            self.hint.setText("调试模式：识别中间产物已存到 %s"
                              "（改 app.json → debug.mode 可关闭）" % dump.dir)
        return dump

    def _after_ocr(self, detects, move_cards, stat_cards):
        DraftEditor(self, self.cfg, detects, move_cards, stat_cards,
                    on_saved=self._after_change).exec()


# ---------------------------------------------------------------------------
# OCR 进度窗
# ---------------------------------------------------------------------------
class OcrProgress(QDialog):
    def __init__(self, parent, cfg, moves_path, stats_path, on_done=None,
                 dump=None):
        super().__init__(parent)
        self.setWindowTitle("识别队伍截图…")
        self.setModal(True)
        self.setFixedWidth(380)
        self.on_done = on_done
        self.dump = dump
        self._result = None
        self._error = None
        self._q = queue.Queue()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        self.lbl = QLabel("准备中…")
        lay.addWidget(self.lbl)
        self.pb = QProgressBar()
        self.pb.setRange(0, 0)          # indeterminate
        lay.addWidget(self.pb)

        self._thread = threading.Thread(
            target=self._work, args=(moves_path, stats_path), daemon=True)
        self._thread.start()
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

    def closeEvent(self, event):
        if self._thread.is_alive():
            event.ignore()
            return
        event.accept()

    def _work(self, moves_path, stats_path):
        try:
            def progress(text):
                self._q.put(text)
            self._result = my_team.parse_team_draft(
                moves_path, stats_path, progress=progress, dump=self.dump)
        except Exception as exc:
            self._error = exc

    def _poll(self):
        while True:
            try:
                self.lbl.setText(self._q.get_nowait())
            except queue.Empty:
                break
        if self._thread.is_alive():
            return
        self._timer.stop()
        self.accept()
        if self._error is not None:
            QMessageBox.critical(self.parentWidget() or self, "识别失败",
                                 str(self._error))
            return
        if self.dump is not None and self.dump.dir:
            print("[debug] 识别中间产物 %d 张 → %s"
                  % (self.dump.saved, self.dump.dir))
        if self.on_done and self._result:
            # 等进度窗真正关闭后再开草稿窗，避免嵌套模态叠在一起
            result = self._result
            QTimer.singleShot(0, lambda: self.on_done(*result))


# ---------------------------------------------------------------------------
# 草稿校对 / 编辑
# ---------------------------------------------------------------------------
class DraftEditor(QDialog):
    """截图草稿校对（也可用于编辑已有队伍）。"""

    def __init__(self, parent, cfg, detects, move_cards, stat_cards,
                 on_saved=None, team=None):
        super().__init__(parent)
        self.cfg = cfg
        self.detects = detects
        self.move_cards = move_cards
        self.stat_cards = stat_cards
        self.on_saved = on_saved
        self.team = team
        self._rows = []
        self.setWindowTitle("校对队伍（草稿）")
        self.resize(1240, 840)
        self._build()

    PAGE_BG = "#f4f5f7"
    CARD_BG = "#ffffff"
    CARD_LINE = "#e3e8ee"

    # ---- 固定列宽（彻底对齐的关键：标签/数值/EV 都按同一宽度排） ----
    CARD_W = 592
    LABEL_W, ENTRY_W = 46, 100          # 左栏：4 字标签 + 输入
    MOVE_ICON, MOVE_W = 18, 80          # 中栏：属性图标 + 招式输入
    STAT_LABEL_W, ARROW_W = 40, 12      # 右栏：4 字标签 + 箭头
    STAT_W, EV_W, EVHINT_W = 40, 30, 14  # 能力值 / EV / “ev”
    COLUMN_WIDTHS = (
        (0, LABEL_W), (1, ENTRY_W),
        (2, MOVE_ICON), (3, MOVE_W),
        (4, STAT_LABEL_W), (5, ARROW_W), (6, STAT_W), (7, EV_W),
        (8, EVHINT_W),
        (9, STAT_LABEL_W), (10, ARROW_W), (11, STAT_W), (12, EV_W),
        (13, EVHINT_W),
    )

    def _build(self):
        # 整窗浅灰底 + 白色圆角卡片（对齐 Tk 版草稿窗观感）
        self.setStyleSheet("QDialog { background:%s; }" % self.PAGE_BG)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)

        top = QHBoxLayout()
        lbl_name = QLabel("名称")
        lbl_name.setStyleSheet("font-size:9pt;")
        top.addWidget(lbl_name)
        self.name_edit = QLineEdit(
            self.team.slot_name if self.team else "我的队伍")
        self.name_edit.setFixedWidth(200)
        top.addWidget(self.name_edit)
        hint = QLabel("昵称能对上时已自动按昵称改判；下拉 = 同属性候选"
                      "（含性别/形态）　橙色 = OCR 反推有告警")
        hint.setStyleSheet("color:#b4690e; font-size:8pt;")
        top.addWidget(hint)
        top.addStretch(1)
        lay.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setStyleSheet(
            "QScrollArea { background:%s; border:none; }" % self.PAGE_BG)
        inner = QWidget()
        inner.setStyleSheet("background:%s;" % self.PAGE_BG)
        grid = QGridLayout(inner)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)

        for i in range(6):
            card = self._build_row(grid, i)
            # 列优先：左列 1/2/3，右列 4/5/6
            grid.addWidget(card, i % 3, i // 3)

        bar = QHBoxLayout()
        btn_save = QPushButton("保存并设为当前")
        btn_save.setStyleSheet(
            "background:#e6f2ea; border:1px solid #cfe3d6; border-radius:4px;"
            " padding:5px 14px;")
        btn_cancel = QPushButton("取消")
        btn_save.clicked.connect(self._save)
        btn_cancel.clicked.connect(self.reject)
        bar.addStretch(1)
        bar.addWidget(btn_save)
        bar.addWidget(btn_cancel)
        lay.addLayout(bar)

    def _build_row(self, grid, idx):
        detect = self.detects[idx] if idx < len(self.detects) else {}
        moves = self.move_cards[idx] if idx < len(self.move_cards) else {}
        stats = self.stat_cards[idx] if idx < len(self.stat_cards) else {}

        card = QFrame()
        card.setObjectName("draftCard")
        card.setMinimumWidth(self.CARD_W)
        card.setStyleSheet(
            "QFrame#draftCard { background:%s; border:1px solid %s;"
            " border-radius:12px; }" % (self.CARD_BG, self.CARD_LINE))
        card.setAttribute(Qt.WA_StyledBackground, True)
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 10, 12, 12)
        box.setSpacing(4)

        # ---- 卡片头：立绘 | 名称(固定8字宽) | 形态 | 性别 | 属性 | 改判 | ⚠ ----
        head = QHBoxLayout()
        head.setSpacing(6)
        icon_lbl = QLabel()
        icon_lbl.setFixedSize(48, 48)
        icon_lbl.setStyleSheet("background:transparent;")
        head.addWidget(icon_lbl)
        title_lbl = QLabel("")
        title_lbl.setStyleSheet(
            "font-weight:bold; font-size:10pt; background:transparent;")
        # 名称占位固定为「8 个汉字」宽度（对齐 Tk 版，单双列都不跳）
        name_px = QFontMetricsF(font(10, bold=True)).horizontalAdvance(
            "8. " + "中" * 8) + 4
        title_lbl.setFixedWidth(int(max(120, name_px)))
        head.addWidget(title_lbl)
        form_lbl = QLabel("")
        form_lbl.setStyleSheet("color:#8a8f98; font-size:8pt;"
                               " background:transparent;")
        form_lbl.setFixedWidth(56)
        head.addWidget(form_lbl)
        sex_lbl = QLabel()
        sex_lbl.setFixedSize(18, 18)
        head.addWidget(sex_lbl)
        types_frame = QWidget()
        types_frame.setFixedWidth(42)
        types_lay = QHBoxLayout(types_frame)
        types_lay.setContentsMargins(0, 0, 0, 0)
        types_lay.setSpacing(2)
        head.addWidget(types_frame)
        head.addStretch(1)
        cand_cb = QComboBox()
        cand_cb.setFixedWidth(150)
        cand_cb.setToolTip("识别错误？在这里选择同属性宝可梦改判")
        head.addWidget(cand_cb)
        warn_lbl = QLabel("⚠")
        warn_lbl.setStyleSheet("color:#b4690e; font-size:10pt;"
                               " background:transparent;")
        warn_lbl.setFixedWidth(14)
        warn_lbl.hide()          # 没有告警时不占位
        head.addWidget(warn_lbl)
        box.addLayout(head)

        # ---- 卡身：单网格固定列宽（左信息 / 中招式 / 右两列能力值） ----
        body = QGridLayout()
        body.setHorizontalSpacing(3)
        body.setVerticalSpacing(3)
        body.setContentsMargins(0, 2, 0, 0)
        box.addLayout(body)
        for col, width in self.COLUMN_WIDTHS:
            body.setColumnMinimumWidth(col, width)

        def left_field(row, label, value):
            lbl = QLabel(label)
            lbl.setStyleSheet("color:#6b7280; font-size:8pt;"
                              " background:transparent;")
            lbl.setFixedWidth(self.LABEL_W)
            body.addWidget(lbl, row, 0)
            edit = QLineEdit("" if value is None else str(value))
            edit.setFixedWidth(self.ENTRY_W)
            body.addWidget(edit, row, 1)
            return edit

        nickname = left_field(0, "昵称", moves.get("nickname", ""))
        ability = left_field(1, "特性", moves.get("ability", ""))
        item = left_field(2, "道具", moves.get("held_item", ""))
        nature = left_field(3, "性格",
                            self._nature_text(stats.get("nature", "")))
        nature.editingFinished.connect(
            lambda i=idx: self._update_nature_arrows(i))

        move_vars, move_icons = [], []
        moves_list = list(moves.get("moves") or []) + [""] * 4
        for k in range(4):
            icon = QLabel()
            icon.setFixedSize(self.MOVE_ICON, self.MOVE_ICON)
            icon.setStyleSheet("background:transparent;")
            body.addWidget(icon, k, 2)
            edit = QLineEdit(moves_list[k] or "")
            edit.setFixedWidth(self.MOVE_W)
            edit.editingFinished.connect(
                lambda i=idx, j=k: self._refresh_move_icon(i, j))
            body.addWidget(edit, k, 3)
            move_vars.append(edit)
            move_icons.append(icon)

        stats_data = stats.get("stats") or {}
        evs_data = stats.get("evs") or {}
        stat_vars, ev_vars, arrows = {}, {}, {}
        for i, (key, label) in enumerate(STAT_KEYS):
            r = i % 3
            base = 4 + (i // 3) * 5      # 第一组 4~8，第二组 9~13
            lbl = QLabel(label)
            lbl.setStyleSheet("color:#6b7280; font-size:8pt;"
                              " background:transparent;")
            lbl.setFixedWidth(self.STAT_LABEL_W)
            body.addWidget(lbl, r, base)
            arrow = QLabel("")
            arrow.setStyleSheet("color:#c2410c; font-weight:bold;"
                                " background:transparent;")
            arrow.setFixedWidth(self.ARROW_W)
            body.addWidget(arrow, r, base + 1)
            sv = QLineEdit(str(stats_data.get(key, "") or ""))
            sv.setFixedWidth(self.STAT_W)
            body.addWidget(sv, r, base + 2)
            ev = QLineEdit(str(evs_data.get(key, "") or ""))
            ev.setFixedWidth(self.EV_W)
            body.addWidget(ev, r, base + 3)
            evhint = QLabel("ev")
            evhint.setStyleSheet("color:#9aa0a8; font-size:7pt;"
                                 " background:transparent;")
            evhint.setFixedWidth(self.EVHINT_W)
            body.addWidget(evhint, r, base + 4)
            stat_vars[key] = sv
            ev_vars[key] = ev
            arrows[key] = arrow

        row = {
            "detect": detect, "nickname": nickname, "ability": ability,
            "item": item, "moves": move_vars, "nature": nature,
            "stats": stat_vars, "evs": ev_vars,
            "icon_lbl": icon_lbl, "title_lbl": title_lbl,
            "form_lbl": form_lbl, "sex_lbl": sex_lbl,
            "types_lay": types_lay, "warn_lbl": warn_lbl,
            "cand_cb": cand_cb, "cand_slugs": [], "arrows": arrows,
            "move_icons": move_icons,
        }
        self._rows.append(row)

        cand_cb.activated.connect(lambda _i, i=idx: self._on_cand_pick(i))
        self._refresh_row(idx)
        self._update_nature_arrows(idx)
        for k in range(4):
            self._refresh_move_icon(idx, k)
        return card

    # ---- 招式属性图标 ----------------------------------------------------
    def _refresh_move_icon(self, idx, k):
        row = self._rows[idx]
        icons = row.get("move_icons") or []
        if k >= len(icons):
            return
        text = (row["moves"][k].text() or "").strip()
        type_en = ""
        if text:
            db = self._species().db
            info = db.get_move(db.move_zh_to_en(text)) or {}
            type_en = info.get("type") or ""
        pm = assets.load_type_pixmap(type_en, 18) if type_en else None
        icons[k].setPixmap(pm if pm is not None else QPixmap())

    # ---- 性格 / 箭头 -----------------------------------------------------
    @staticmethod
    def _nature_text(raw):
        up, down, found = parse_nature(raw)
        if not found:
            return raw or ""
        parts = []
        if up:
            parts.append(STAT_ZH.get(up, up) + "↑")
        if down:
            parts.append(STAT_ZH.get(down, down) + "↓")
        return "/".join(parts) if parts else "无修正"

    def _update_nature_arrows(self, idx):
        row = self._rows[idx]
        up, down, _found = parse_nature(row["nature"].text())
        for key, label in row["arrows"].items():
            label.setText("↑" if key == up else ("↓" if key == down else ""))

    # ---- 改判：名称 / 同属性 / 形态 --------------------------------------
    def _species(self):
        return my_team.get_species_index()

    def _refresh_row(self, idx):
        row = self._rows[idx]
        detect = row["detect"] or {}
        index = self._species()
        slug = detect.get("slug") or ""
        roster_row = index.by_slug.get(slug)
        if roster_row:
            info = index.db.get_pokemon(slug) or {}
            name = (info.get("name_zh") or roster_row["name"] or slug).strip()
        else:
            name = detect.get("name") or "?"
        row["title_lbl"].setText("%d. %s" % (idx + 1, name))

        form = str((roster_row or {}).get("form") or "").lower()
        if form and form not in my_team.GENDER_ZH and \
                form not in name.lower():
            row["form_lbl"].setText(my_team.FORM_ZH.get(form, form))
        else:
            row["form_lbl"].setText("")

        pm = assets.load_sprite_pixmap(
            store.sprite_fs_path(detect.get("sprite_key")), 48)
        row["icon_lbl"].setPixmap(pm if pm is not None else QPixmap())
        sex = assets.load_sex_pixmap(detect.get("gender"), 18)
        row["sex_lbl"].setPixmap(sex if sex is not None else QPixmap())

        types_lay = row["types_lay"]
        while types_lay.count():
            item = types_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for t in detect.get("types") or []:
            pm = assets.load_type_pixmap(t, 18)
            lbl = QLabel()
            if pm is not None:
                lbl.setPixmap(pm)
            else:
                from .cardutil import type_color, type_zh
                lbl.setText(type_zh(t))
                lbl.setStyleSheet(
                    "background:%s; color:#ffffff; font-size:7pt; padding:1px 3px;"
                    % type_color(t))
            types_lay.addWidget(lbl)

        cands = index.same_types(detect.get("types"))
        row["cand_slugs"] = [r["slug"] for r in cands]
        cb = row["cand_cb"]
        cb.clear()
        cb.addItems([index.label(r) for r in cands])
        if slug in row["cand_slugs"]:
            cb.setCurrentIndex(row["cand_slugs"].index(slug))

    def _apply_species(self, idx, slug):
        row = self._rows[idx]
        old = row["detect"] or {}
        card = self._species().detect_card(
            slug, score=old.get("score"), is_shiny=old.get("is_shiny", False))
        if card is None:
            return
        card["gender"] = old.get("gender")
        row["detect"] = my_team.apply_gender_form(card)
        self._refresh_row(idx)
        self._refresh_warnings(idx)

    def _refresh_warnings(self, idx):
        row = self._rows[idx]
        builder = PokemonBuilder()
        info = builder.db.get_pokemon((row["detect"] or {}).get("slug") or "") \
            or {}
        base_stats = info.get("base_stats") or {}
        stats = {k: _parse_int(v.text(), 0, 0, 999)
                 for k, v in row["stats"].items() if v.text().strip()}
        evs = {k: _parse_int(v.text(), 0, 0, 32)
               for k, v in row["evs"].items() if v.text().strip()}
        if not base_stats or not stats:
            row["warn_lbl"].setToolTip("")
            row["warn_lbl"].hide()
            return
        nature, _evs, warnings = builder.infer_nature_and_evs(
            base_stats, stats, evs)
        if nature:
            row["nature"].setText(self._nature_text(nature))
            self._update_nature_arrows(idx)
        # 告警只留一个 ⚠，详情放 tooltip（保持卡片头简洁、不挤占对齐）
        if warnings:
            row["warn_lbl"].setToolTip(warnings[0])
            row["warn_lbl"].show()
        else:
            row["warn_lbl"].setToolTip("")
            row["warn_lbl"].hide()

    def _on_cand_pick(self, idx):
        row = self._rows[idx]
        i = row["cand_cb"].currentIndex()
        if 0 <= i < len(row["cand_slugs"]):
            self._apply_species(idx, row["cand_slugs"][i])

    # ---- 保存 ------------------------------------------------------------
    def _save(self):
        builder = PokemonBuilder()
        roster = []
        for i, row in enumerate(self._rows):
            detect = row["detect"]
            if not detect or detect.get("slug") in (None, "", "unknown"):
                continue
            moves_data = {
                "nickname": row["nickname"].text().strip(),
                "ability": row["ability"].text().strip(),
                "held_item": row["item"].text().strip(),
                "moves": [v.text().strip() for v in row["moves"]
                          if v.text().strip()],
            }
            stats_data = {
                "nature": row["nature"].text().strip(),
                "stats": {k: _parse_int(v.text(), 0, 0, 999)
                          for k, v in row["stats"].items()
                          if v.text().strip()},
                "evs": {k: _parse_int(v.text(), 0, 0, 32)
                        for k, v in row["evs"].items() if v.text().strip()},
            }
            moves_data = builder.correct_move_cards([moves_data])[0]
            try:
                pokemon = builder.build_pokemon(
                    detect_data=detect, moves_data=moves_data,
                    stats_data=stats_data, language="zh")
            except Exception as exc:
                QMessageBox.critical(self, "构建失败",
                                     "第 %d 只：%s" % (i + 1, exc))
                return
            roster.append(pokemon)
        if not roster:
            QMessageBox.information(self, "提示", "没有可保存的宝可梦")
            return

        team = Team(id=(self.team.id if self.team else ""),
                    slot_name=self.name_edit.text().strip() or "我的队伍",
                    source=(self.team.source if self.team else "ocr"),
                    roster=roster)
        if self.team:
            team.created_at = self.team.created_at
        store.save_team(team, self.cfg, make_current=True)
        self.cfg.reload(force=True)
        self.accept()
        if self.on_saved:
            self.on_saved()


class TeamEditor(DraftEditor):
    """编辑已保存的队伍（把 Team 拆回草稿结构）。"""

    def __init__(self, parent, cfg, team, on_saved=None):
        detects, move_cards, stat_cards = _team_to_drafts(team)
        super().__init__(parent, cfg, detects, move_cards, stat_cards,
                         on_saved=on_saved, team=team)
        self.setWindowTitle("编辑队伍")


def _team_to_drafts(team):
    detects, move_cards, stat_cards = [], [], []
    for p in team.roster:
        detects.append({
            "id": p.index, "name": p.name, "slug": p.slug,
            "sprite_key": p.sprite, "types": p.types, "score": 0.0,
        })
        move_cards.append({
            "nickname": p.nickname or "",
            "ability": (p.ability_names() or [""])[0],
            "held_item": (p.item_names() or [""])[0],
            "moves": p.move_names(),
        })
        stat_cards.append({
            "nature": p.nature or "",
            "stats": p.stats or {},
            "evs": p.evs or {},
        })
    return detects, move_cards, stat_cards
