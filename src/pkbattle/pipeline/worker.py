"""识别线程。

只开一条线程, 内部按到期时间调度两个进程:
    进程1  battle_start   默认 10s 一次
    进程2  battle_text    默认 66ms 一次 (只在 BATTLE 状态)

为什么不开两条线程: 2 核机器上会 GIL 抢核, 且 onnxruntime 线程池互相干扰。
"""
import queue
import re
import threading
import time

from ..perception.ocr import OnnxRec
from ..understanding.corrector import TextCorrector
from .detectors import (AbilityDetector, BattleStartDetector, BattleTextDetector,
                        CommandTurnDetector, HPDetector, PhaseDetector,
                        TurnDetector, is_self_faint_text, is_switch_back_text)
from .session import BattleSession

#: 「X倒下了」——掉血动画太快时靠它把最后一段血量补到 0%
_FAINT_RE = re.compile(r"^(?:对手的)?(?P<actor>.+?)倒下了[!！。.\s]*$")


class AnalysisWorker(threading.Thread):
    def __init__(self, hub, cfg, emit, log_dir, team_ctx=None):
        super().__init__(daemon=True)
        self.hub = hub
        self.cfg = cfg
        self.emit = emit
        self.log_dir = log_dir
        self.team_ctx = team_ctx         # P3 日志校验用；本期只注入不使用

        self.running = False
        self.state = "WAIT_START"          # WAIT_START | BATTLE
        self.session = None
        self.rec = None
        self.corrector = TextCorrector(cfg)   # 落盘前按双方队伍纠正名字/技能

        self._start_det = BattleStartDetector()
        self._text_det = BattleTextDetector()
        self._ability_det = AbilityDetector()
        self._phase_det = PhaseDetector()
        self._hp_det = HPDetector()
        self._turn_det = TurnDetector()          # 旧: 招式说明按钮(trigger=button)
        self._turn_cmd = CommandTurnDetector()   # 新: COMMAND 命中(trigger=command)
        self.phase = "BATTLE"       # PREP 准备阶段 | BATTLE 对战阶段(动画)
        self.phase_reason = "battle"   # command 菜单 / battle 动画 / switch 换人菜单
        self.menu_open = False      # COMMAND 菜单(含特殊换人菜单)打开中
        self.turn = 0               # 第几回合
        self._last_line_is_turn = False   # 上一条写入日志的是不是「第N回合」

        # 我方换人技能(急速折返等)日志后的 COMMAND 菜单: 算动画, 不计回合
        self._switch_pending = False
        self._switch_special = False
        self._switch_t0 = 0.0
        self._switch_until = 0.0
        self._hit_streak = 0
        self._miss_streak = 0
        self._armed = True          # 允许触发新对局; 触发后置 False, 等文字消失再重新武装
        self._cmd = queue.Queue()

    # ---- 外部控制(线程安全) ----------------------------------------------
    def stop(self):
        self.running = False

    def new_session(self, mode="unknown"):
        """手动开新对局。"""
        self._cmd.put(("new", mode))

    def team_snapshot(self):
        """当前双方队伍快照（P3 日志校验用；没有注入时返回 None）。"""
        if self.team_ctx is None:
            return None
        return self.team_ctx.snapshot()

    def _fix(self, text):
        """落盘/发事件前纠错：名字、技能、特性按本局双方队伍改回标准名。"""
        text = str(text or "")
        if not text:
            return text
        try:
            if self.team_ctx is not None:
                snap = self.team_ctx.snapshot()
                self.corrector.update(my_team=snap.my_team,
                                      opp_team=snap.opp_team,
                                      version=snap.version)
        except Exception:
            pass
        try:
            return self.corrector.fix(text)
        except Exception:
            return text

    def _infer_faint_zero(self):
        """「倒下了补零」开关：config/log_analysis.json → inferences.faint_zero_hp。"""
        try:
            cfg = self.cfg.log_analysis() or {}
        except Exception:
            return False
        item = (cfg.get("inferences") or {}).get("faint_zero_hp") or {}
        return bool(item.get("enabled", True))

    def _zero_on_faint(self, text):
        """「X倒下了」但没读到 0% 那一帧 → 先补一条归零行，再写倒下行。

        掉血动画一滚完状态框就消失，最后一格常常读不到（实测
        battle_20261126_150400 第 23~25 行：14% 之后直接「倒下了」）。
        补出来的一行带（推断）标记，分析侧据此把最后一段伤害并到 0。
        """
        if self.session is None or not self._infer_faint_zero():
            return
        match = _FAINT_RE.match(str(text or "").strip())
        if not match:
            return
        raw = match.group("actor")
        side = "opp" if str(text).strip().startswith("对手的") else "my"
        name = self.corrector.canonical_species(raw, side)
        if not name:
            return
        kind = "self" if side == "my" else "foe"
        for item in self._hp_det.snapshots(kind):
            # HP 检测器里缓存的是 OCR 原文，先同样归一成标准名再比
            stored = (self.corrector.canonical_species(item["name"], side)
                      if item["name"] else "")
            if stored != name:
                continue
            line = self._hp_det.zero(item["slot"])
            if not line:
                return
            self._last_line_is_turn = False
            self.session.add(line)
            self.emit("hp", {"slot": item["slot"], "label": item["label"],
                             "kind": item["kind"], "name": item["name"],
                             "prev": (item["last"] or {}).get("key"),
                             "cur": "0%", "conf": 1.0, "text": line,
                             "inferred": True,
                             "count": self.session.count})
            return

    # ---- 主循环 ----------------------------------------------------------
    def run(self):
        self.running = True
        self.emit("status", "正在加载 OCR 模型…")
        try:
            self.rec = OnnxRec()
        except Exception as exc:
            self.emit("error", "OCR 模型加载失败: %s" % exc)
            self.running = False
            return
        self.emit("status", "OCR 就绪")

        next_start = 0.0
        next_text = 0.0
        next_ability = 0.0
        next_phase = 0.0
        next_turn = 0.0
        next_hp = 0.0
        last_fid = -1

        while self.running:
            self._drain_cmd()

            frame, fid = self.hub.get()
            if frame is None:
                time.sleep(0.005)
                continue
            if fid == last_fid:
                time.sleep(0.003)          # 必须 sleep, 否则打满单核饿死 Tk
                continue
            last_fid = fid

            now = time.perf_counter()
            procs = self.cfg.processes()
            bs = procs.get("battle_start") or {}
            bt = procs.get("battle_text") or {}

            # ---- 进程1 ----------------------------------------------------
            if now >= next_start:
                if self.state == "BATTLE":
                    interval = bs.get("interval_battle_s", bs.get("interval_s", 10))
                else:
                    interval = bs.get("interval_s", 10)
                next_start = now + max(0.5, float(interval))
                if bs.get("enabled", True):
                    self._guard("battle_start", self._run_start, frame, bs)

            # ---- 进程4: 对战子阶段(先跑, 后面的进程都要看它) ----------------
            ph = procs.get("phase") or {}
            if self.state == "BATTLE" and ph.get("enabled", True) and now >= next_phase:
                ph_poll = max(20, int(ph.get("poll_ms", 200)))
                self._guard("phase", self._run_phase, frame, ph, ph_poll)
                next_phase = time.perf_counter() + ph_poll / 1000.0

            # ---- 进程6: 回合开始(旧按钮方案; trigger=command 时在 _run_phase 里) ----
            tn = procs.get("turn") or {}
            if self.state == "BATTLE" and tn.get("enabled", True) and now >= next_turn:
                t_poll = max(20, int(tn.get("poll_ms", 200)))
                self._guard("turn", self._run_turn, frame, tn, t_poll)
                next_turn = time.perf_counter() + t_poll / 1000.0

            # COMMAND 菜单打开(含特殊换人菜单) -> 文本/特性/血量都不识别:
            # 菜单上文字太多, 会把招式名/说明/能力值读成战斗日志。
            menu_open = bool(ph.get("enabled", True) and self.menu_open)
            recognize = (self.state == "BATTLE") and not menu_open

            # ---- 进程5: 血量变化(只在对战阶段) -----------------------------
            # 放在文本/特性**之前**: 状态框只挂 0.5~2.7 秒(掉血动画一滚完就消失),
            # 而文本一次 OCR 就要 200~400ms。排在后面会被文本拖过头, 少读一两口
            # -> 提交出来的血量停在滚动中间(实测 32% -> 10% 而真正的结果是 1%)。
            hp = procs.get("hp") or {}
            hp_on = recognize and hp.get("enabled", True)
            if hp_on and now >= next_hp:
                hp_poll = max(20, int(hp.get("poll_ms", 30)))
                self._guard("hp", self._run_hp, frame, hp, ph, hp_poll)
                next_hp = time.perf_counter() + hp_poll / 1000.0
            # 血量正在读掉血动画 -> 这一拍不给文本/特性, 让血量把最后几口读完
            hp_busy = bool(hp_on and self._hp_det.busy(
                float(hp.get("priority_max_s", 1.5))))

            # ---- 进程2: 战斗文本(只在对战阶段) -----------------------------
            if recognize and not hp_busy and bt.get("enabled", True) and now >= next_text:
                poll_ms = max(10, int(bt.get("poll_ms", 66)))
                self._guard("battle_text", self._run_text, frame, bt, poll_ms)
                # 从 OCR 结束之后开始算下一次轮询: OCR 本身要 200~400ms,
                # 用 OCR 之前的 now 会让下一轮立刻又开始, 白烧 CPU。
                next_text = time.perf_counter() + poll_ms / 1000.0

            # ---- 进程3: 特性发动(只在对战阶段) -----------------------------
            ab = procs.get("ability") or {}
            if recognize and not hp_busy and ab.get("enabled", False) and now >= next_ability:
                ab_poll = max(20, int(ab.get("poll_ms", 200)))
                self._guard("ability", self._run_ability, frame, ab, ab_poll)
                next_ability = time.perf_counter() + ab_poll / 1000.0

        self._close_session()

    def _guard(self, tag, fn, *args):
        """单个进程抛异常不能把整条识别线程带走(否则界面一直显示『识别中』但什么都不做)。"""
        try:
            fn(*args)
        except Exception as exc:
            self._err_at = getattr(self, "_err_at", 0.0)
            now = time.time()
            if now - self._err_at > 5.0:      # 同样的错 5 秒内只报一次, 别刷屏
                self._err_at = now
                self.emit("error", "%s 处理异常: %s" % (tag, exc))

    # ---- 进程1 -----------------------------------------------------------
    def _run_start(self, frame, cfg):
        """准备文字是常驻的, 所以必须用「文字消失 -> 重新武装」来分对局,
        否则进入 BATTLE 后每一轮采样都会再命中, 把同一局切成无数个文件。
        """
        rect = self.cfg.roi_rect("battle_start")
        if rect is None:
            return
        res = self._start_det.detect(frame, rect, self.rec, cfg)

        # ---- 没命中: 累计连续未命中, 够次数就重新武装 ----------------------
        if not res["mode"]:
            self._hit_streak = 0
            self._miss_streak += 1
            if self._miss_streak >= max(1, int(cfg.get("rearm_misses", 2))):
                self._armed = True
            return

        self._miss_streak = 0
        if not self._armed:
            return                  # 已触发过, 等准备文字消失

        self._hit_streak += 1
        need = max(1, int(cfg.get("confirm_hits_prep", 1)))
        self.emit("probe", "命中「%s」conf=%.2f [%d/%d]"
                  % (res["text"], res["conf"], self._hit_streak, need))
        if self._hit_streak < need:
            return

        self._hit_streak = 0
        self._armed = False
        self._new_session(res["mode"], source="auto", info=res)

    # ---- 进程2 -----------------------------------------------------------
    def _run_text(self, frame, cfg, poll_ms):
        rect = self.cfg.roi_rect("battle_text")
        if rect is None:
            return
        for text, conf in self._text_det.update(frame, rect, self.rec, cfg, poll_ms):
            text = self._fix(text)
            self._note_switch_text(text)   # 我方急速折返等: 后续 COMMAND 算动画
            self._zero_on_faint(text)      # 先补归零行，再写倒下行
            self._last_line_is_turn = False
            if self.session is not None:
                self.session.add(text)
                count = self.session.count
            else:
                count = 0
            self.emit("text", {"text": text, "conf": conf, "count": count})

    # ---- 进程3 -----------------------------------------------------------
    def _run_ability(self, frame, cfg, poll_ms):
        """特性发动弹窗。只读**已标定**的那几块: 没标定的 ROI 是默认猜测值,
        里面全是状态框/场景, 会不停 OCR 出一堆垃圾还白烧 CPU。
        """
        rects = {}
        for key in ("ability_left", "ability_right"):
            if not self.cfg.roi_configured(key):
                continue
            rect = self.cfg.roi_rect(key)
            if rect:
                rects[key] = rect
        if not rects:
            return

        for hit in self._ability_det.update(frame, rects, self.rec, cfg, poll_ms):
            line = self._fix("[特性/道具·%s] %s" % (hit["side"], hit["text"]))
            self._last_line_is_turn = False
            if self.session is not None:
                self.session.add(line)
                count = self.session.count
            else:
                count = 0
            self.emit("ability", {"text": line, "side": hit["side"],
                                  "conf": hit["conf"], "count": count})

    # ---- 进程4 -----------------------------------------------------------
    def _run_phase(self, frame, cfg, poll_ms):
        """三个 COMMAND 区域 -> 准备阶段/动画阶段; 换人菜单特殊态; 回合(COMMAND 触发)。"""
        cmd_items = []
        if cfg.get("command_enabled", True):
            for key in PhaseDetector.COMMAND_KEYS:
                if not self.cfg.roi_configured(key):
                    continue
                rect = self.cfg.roi_rect(key)
                if rect:
                    cmd_items.append((key, rect))
        cmd_rects = [rect for _, rect in cmd_items]

        procs = self.cfg.processes()
        turn_cfg = procs.get("turn") or {}
        switch_cfg = procs.get("switch_back") or {}

        if not cmd_rects:
            # 一个 COMMAND 区域都没标定 -> 关掉阶段门控(恒为动画), 文本/特性/血量照跑
            self.menu_open = False
            if self.phase != "BATTLE" or self.phase_reason != "battle":
                self.phase, self.phase_reason = "BATTLE", "battle"
                self._phase_det.reset()
                self.emit("phase", {"phase": "BATTLE", "reason": "battle", "count": 0})
            return

        cmd = self._phase_det.match_commands(frame, cmd_rects, cfg)
        now = time.perf_counter()
        special = self._update_special(cmd[0], now, switch_cfg)

        prev = self.phase
        changed = self._phase_det.update(cfg=cfg, poll_ms=poll_ms,
                                         command_rects=cmd_rects,
                                         special=special, cmd=cmd)
        self.phase = self._phase_det.phase
        self.phase_reason = self._phase_det.reason
        self.menu_open = bool(self._phase_det.menu_open or special)
        if changed is not None:
            if self.phase != prev:
                # 换阶段时把文本/特性检测器复位: 否则上个阶段残留的 pending 会串到这一阶段
                self._text_det.reset()
                self._ability_det.reset()
            idx = self._phase_det.command_idx
            cmd_key = cmd_items[idx][0] if 0 <= idx < len(cmd_items) else ""
            self.emit("phase", {"phase": self.phase, "reason": self.phase_reason,
                                "count": 0,
                                "command_score": round(self._phase_det.command_score, 3),
                                "command_idx": idx,
                                "command_key": cmd_key,
                                "special": bool(special)})

        # ---- 回合(trigger=command): 与 phase 共用同一次 COMMAND 结果 ------
        if (turn_cfg.get("enabled", True)
                and (turn_cfg.get("trigger") or "command") == "command"):
            allow = True
            if turn_cfg.get("block_consecutive", True):
                allow = (self.turn <= 0) or (not self._last_line_is_turn)
            n = self._turn_cmd.update(self.menu_open, special, turn_cfg,
                                      poll_ms, allow=allow,
                                      skip_first=turn_cfg.get("skip_first", True))
            if n == -1:
                self.emit("probe", "已跳过开局默认回合")
            elif n == 0:
                self.emit("probe", "回合已跳过: 上一条日志就是回合行")
            elif n is not None:
                self._write_turn(n, self._phase_det.command_score)

    def _update_special(self, hit, now, cfg):
        """我方换人技能日志后的 COMMAND 菜单 -> 动画阶段, 不计回合。"""
        if not cfg.get("enabled", True):
            self._switch_pending = False
            self._switch_special = False
            return False
        window = float(cfg.get("window_s", 5.0))
        hold = float(cfg.get("hold_s", 1.0))
        timeout = float(cfg.get("timeout_s", 60.0))

        if self._switch_pending:
            age = now - self._switch_t0
            if age > timeout:
                self._switch_pending = False
            elif hit:
                self._switch_pending = False
                self._switch_special = True
                self._switch_until = now + hold
            elif age > window:
                self._switch_pending = False

        if self._switch_special:
            age = now - self._switch_t0
            if age > timeout:
                self._switch_special = False
            elif hit:
                self._switch_until = now + hold
            elif now > self._switch_until:
                self._switch_special = False
        return bool(self._switch_special)

    def _note_switch_text(self, text):
        """换人技能日志 & 换人完成「上吧！」-> 特殊菜单窗口。"""
        t = str(text or "").strip()
        if not t:
            return
        if t.startswith("上吧"):
            self._switch_pending = False
            self._switch_special = False
            return
        sw = (self.cfg.processes().get("switch_back") or {})
        faint = bool(sw.get("faint_enabled", True))
        if (is_switch_back_text(t)
                or (faint and is_self_faint_text(t))):
            self._switch_pending = True
            self._switch_special = False
            self._switch_t0 = time.perf_counter()

    def _write_turn(self, n, conf=1.0):
        self.turn = n
        line = "第%d回合" % n
        if self.session is not None:
            self.session.add(line)
            count = self.session.count
        else:
            count = 0
        self._last_line_is_turn = True
        self.emit("turn", {"turn": n, "text": line,
                           "conf": round(float(conf), 3), "count": count})

    # ---- 进程6(旧: 招式说明按钮, 默认停用) -------------------------------
    def _run_turn(self, frame, cfg, poll_ms):
        """trigger=button 时的旧方案; trigger=command 时由 _run_phase 统一处理。"""
        if (cfg.get("trigger") or "command") != "button":
            return
        if not self.cfg.roi_configured("menu_status"):
            return
        if not any(self.cfg.roi_configured(k) for k in PhaseDetector.COMMAND_KEYS):
            return
        rect = self.cfg.roi_rect("menu_status")
        if not rect:
            return

        n = self._turn_det.update(frame, rect, cfg, poll_ms, self.phase)
        if n is not None:
            self._write_turn(n, getattr(self._turn_det, "score", 1.0))

    # ---- 进程5 -----------------------------------------------------------
    def _run_hp(self, frame, cfg, phase_cfg, poll_ms):
        rects = {}
        for hp_key, box_key, kind, label in HPDetector.SLOTS:
            if not self.cfg.roi_configured(hp_key):
                continue
            hp_rect = self.cfg.roi_rect(hp_key)
            box_rect = self.cfg.roi_rect(box_key)
            if hp_rect and box_rect:
                rects[hp_key] = (hp_rect, box_rect)
        if not rects:
            return

        for hit in self._hp_det.update(frame, rects, self.rec, cfg, phase_cfg, poll_ms):
            hit["text"] = self._fix(hit["text"])
            self._last_line_is_turn = False
            if self.session is not None:
                self.session.add(hit["text"])
                hit["count"] = self.session.count
            self.emit("hp", hit)

    # ---- 会话 ------------------------------------------------------------
    def _new_session(self, mode, source="auto", info=None):
        self._close_session()
        logcfg = self.cfg.app().get("log") or {}
        try:
            self.session = BattleSession(
                self.log_dir, mode,
                prefix=logcfg.get("file_prefix", "battle"),
                include_header=logcfg.get("include_header", True),
                with_timestamp=logcfg.get("with_timestamp", False),
                flush_each=logcfg.get("flush_every_line", True),
            )
        except Exception as exc:
            self.emit("error", "创建日志文件失败: %s" % exc)
            self.session = None
            self.state = "BATTLE"
            return

        self._text_det.reset()
        self._ability_det.reset()
        self._phase_det.reset()
        self._hp_det.reset()
        self._turn_det.reset()
        self._turn_cmd.reset()
        self.turn = 0
        self._last_line_is_turn = False
        self.phase = "BATTLE"
        self.phase_reason = "battle"
        self.menu_open = False
        self._switch_pending = False
        self._switch_special = False
        self._switch_t0 = 0.0
        self._switch_until = 0.0
        self.state = "BATTLE"
        self.emit("phase", {"phase": "BATTLE", "reason": "battle", "count": 0})
        self._armed = False          # 等准备文字消失后才允许下一次触发
        self._miss_streak = 0
        self.emit("battle_start", {
            "mode": mode,
            "source": source,
            "text": (info or {}).get("text", ""),
            "conf": (info or {}).get("conf", 0.0),
        })
        self.emit("session_new", {"path": self.session.path, "mode": mode})

    def _close_session(self):
        sess = self.session
        self.session = None
        if sess is None:
            return
        if sess.empty:
            # 一行都没录到(开始识别失败 / 对局结束后「双打对战」文字再次出现误触发):
            # 不保存这一局, txt 与 sidecar json 都不留
            sess.discard()
        else:
            sess.close()

    def _drain_cmd(self):
        while True:
            try:
                cmd, arg = self._cmd.get_nowait()
            except queue.Empty:
                return
            if cmd == "new":
                mode = arg if arg in ("double", "single") else "unknown"
                self._new_session(mode, source="manual")
            elif cmd == "reset":
                self._close_session()
                self._text_det.reset()
                self._ability_det.reset()
                self._phase_det.reset()
                self._hp_det.reset()
                self._turn_det.reset()
                self._turn_cmd.reset()
                self.turn = 0
                self._last_line_is_turn = False
                self.phase = "BATTLE"
                self.phase_reason = "battle"
                self.menu_open = False
                self._switch_pending = False
                self._switch_special = False
                self._switch_t0 = 0.0
                self._switch_until = 0.0
                self.state = "WAIT_START"
                self.emit("reset", {})
