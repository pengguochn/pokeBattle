"""识别进程。

进程1 BattleStartDetector  准备阶段常驻的「单打对战 / 双打对战」
进程2 BattleTextDetector   战斗文本(整句弹出, 不同文本分别弹出)
进程3 AbilityDetector      特性发动弹窗
进程4 PhaseDetector        对战子阶段: 准备阶段(选技能/菜单) / 对战阶段(动画)
进程5 HPDetector           双方血量变化 (对方百分比, 我方 当前/最大)
"""
import difflib
import os
import re
import time

import cv2
import numpy as np

from ..imutil import imread_unicode
from ..perception.ocr import find_text_lines
from ..perception.reader import crop_rect, mask_of, read_lines, join_lines


# ==========================================================================
# 进程 1: 对局开始
# ==========================================================================
class BattleStartDetector:
    """文字在整个准备阶段常驻, 背景才是动画 -> 单帧命中即可, 不需要稳定性判定。"""

    def detect(self, frame, rect, rec, cfg=None):
        cfg = cfg or {}
        text, conf = self._read(frame, rect, rec, cfg)
        mode = None
        for kw in cfg.get("keywords_double", ["双打对战"]):
            if kw and kw in text:
                mode = "double"
                break
        if mode is None:
            for kw in cfg.get("keywords_single", ["单打对战"]):
                if kw and kw in text:
                    mode = "single"
                    break
        return {"mode": mode, "text": text, "conf": conf}

    @staticmethod
    def _read(frame, rect, rec, cfg):
        crop = crop_rect(frame, rect)
        if crop is None:
            return "", 0.0
        pairs = read_lines(
            crop, rec,
            max_lines=int(cfg.get("max_lines", 2)),
            v_min=int(cfg.get("v_min", 170)),
            s_max=int(cfg.get("s_max", 95)),
            invert=bool(cfg.get("invert", False)),
        )
        conf = min((c for _, c in pairs), default=0.0)
        return join_lines(pairs), conf


# ==========================================================================
# 进程 2: 战斗文本
# ==========================================================================
class BattleTextDetector:
    """状态机: 空白 -> 有字(OCR) -> 发一次 -> (空白 clear_ms) -> 允许再发

    ★ 判据是「画面变了就 OCR, 文本去重」, 不再要求「掩码连续 N ms 完全不变」。

    为什么改(2026-10 实测 test.mp4): 战斗文本底下是**动态背景**, 白色掩码里混进
    大量背景高光, 掩码每 3~4 帧就整体变一次(帧间差异 165%~545%)。原来的
    `settle_ms=120` 需要掩码连续不变, 而 OCR 本身要 300ms, 两次轮询之间背景必然
    变过 -> 稳定判据几乎永远达不到, 真机实测 96s/100s 两句正文全漏, 只录到计时器。

    现在:
      1. 墨迹太少                  -> 空白(累计 blank_ms)
      2. 没有「行高合理」的文字行    -> 空白(动态背景会把整个 ROI 连成一条 120px 高的大行)
      3. 掩码和上次 OCR 时几乎一样  -> 直接跳过(计时器这种常驻静态文本只读一次)
      4. 否则 OCR -> 去噪 / 置信度 / 同一句去重 -> 发
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.blank_ms = 0.0
        self.emitted = False
        self.blank_since_emit = True
        self.last_text = None
        self.last_emit_ts = 0.0
        self.state = "EMPTY"
        self._ocr_mask = None      # 上次 OCR 时的掩码
        self._ocr_ok = False       # 上次 OCR 是否真的跑过(跑过才允许「没变就跳过」)
        self._pending = None       # 上一次 OCR 的结果, 等这一次确认

    def update(self, frame, rect, rec, cfg=None, poll_ms=66):
        cfg = cfg or {}
        crop = crop_rect(frame, rect)
        if crop is None:
            return []

        mask = mask_of(crop,
                       v_min=int(cfg.get("v_min", 170)),
                       s_max=int(cfg.get("s_max", 95)),
                       invert=bool(cfg.get("invert", False)))
        if mask is None:
            return []

        # ---- 1. 墨迹太少 = 空白 -------------------------------------------
        ink = int(np.count_nonzero(mask))
        if ink < int(cfg.get("min_ink_px", 25)):
            return self._blank(poll_ms, cfg)

        # ---- 2. 必须存在行高合理的文字行 -----------------------------------
        h_min = int(cfg.get("min_line_h", 12))
        h_max = int(cfg.get("max_line_h", 80))
        lines = [b for b in find_text_lines(mask) if h_min <= (b[1] - b[0]) <= h_max]
        if not lines:
            return self._blank(poll_ms, cfg)

        self.blank_ms = 0.0

        # ---- 3. 画面没变过就不重复 OCR -------------------------------------
        # 有待确认的句子时必须继续 OCR, 否则静态画面会把这句卡在 pending 永不确认。
        if self._ocr_ok and self._ocr_mask is not None and self._pending is None:
            prev = int(np.count_nonzero(self._ocr_mask))
            diff = int(np.count_nonzero(mask != self._ocr_mask))
            base = max(1, min(ink, prev))
            if diff / float(base) < float(cfg.get("change_ratio", 0.15)):
                return []

        text, conf = self._ocr(crop, lines, rec, cfg)
        self._ocr_mask = mask
        self._ocr_ok = True

        # ---- 4. 过滤 --------------------------------------------------------
        if (not text
                or self._is_noise(text, cfg)
                or conf < float(cfg.get("min_conf", 0.0))
                or len(text) < int(cfg.get("min_len", 3))):
            self._pending = None
            return []

        # ---- 5. 连续两次读到同一句才算数 -------------------------------------
        # 文字弹出瞬间可能只渲染出一半(实测先读到「上吧冠三级的」, 40ms 后才是整句),
        # 只读一次会把半句当正文发出去。
        if not self._same_text(text, self._pending):
            self._pending = text
            return []
        emit_text = text if len(text) >= len(self._pending) else self._pending
        self._pending = None

        # ---- 6. 同一句还在屏幕上 -> 不重复发(背景动画会让它被反复 OCR) --------
        if not self.blank_since_emit and self._same_text(emit_text, self.last_text):
            return []

        self.last_text = emit_text
        self.last_emit_ts = time.time()
        self.blank_since_emit = False
        self.state = "STABLE"
        self.emitted = True
        return [(emit_text, conf)]

    # ---- 工具 ------------------------------------------------------------
    def _blank(self, poll_ms, cfg):
        self.blank_ms += poll_ms
        if self.blank_ms >= float(cfg.get("clear_ms", 300)):
            self.state = "EMPTY"
            self.emitted = False
            self.blank_since_emit = True
            self._ocr_mask = None      # 画面空了 -> 下次有字必须重新 OCR
            self._ocr_ok = False
            self._pending = None
        return []

    @staticmethod
    def _ocr(crop, lines, rec, cfg):
        pairs = []
        for (y0, y1, x0, x1) in lines[:int(cfg.get("max_lines", 3))]:
            img = crop[y0:y1, x0:x1]
            if img.size == 0:
                continue
            try:
                txt, conf = rec(img)
            except Exception:
                continue
            txt = (txt or "").strip()
            if txt:
                pairs.append((txt, float(conf)))
        conf = min((c for _, c in pairs), default=0.0)
        return join_lines(pairs), conf

    @staticmethod
    def _same_text(a, b):
        """同一句被 OCR 读成「少一个字 / 多一个噪声符号」也算同一句。"""
        if not b:
            return False
        if a == b or a.startswith(b) or b.startswith(a):
            return True
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85

    @staticmethod
    def _is_noise(text, cfg):
        # 白名单: 配了就要求文本必须命中其中任意一条, 否则丢弃
        # (特性弹窗永远是「宝可梦名的特性」, 用它挡掉状态面板/血量数字)
        req = cfg.get("require_patterns") or []
        if req:
            ok = False
            for pat in req:
                try:
                    if re.search(pat, text):
                        ok = True
                        break
                except re.error:
                    ok = True
                    break
            if not ok:
                return True

        patterns = cfg.get("noise_patterns") or []
        for pat in patterns:
            try:
                if re.match(pat, text):
                    return True
            except re.error:
                continue
        return False


# ==========================================================================
# 进程 3: 特性发动
# ==========================================================================
class AbilityDetector:
    """特性发动弹窗（实测样式: 右对齐白字两行 `炽焰咆哮虎的` / `威吓`）。

    判据跟战斗文本**完全一样**（动态背景、弹出、消失），所以每侧各复用一个
    `BattleTextDetector` 实例，只是输出带上侧别。

    为什么不共用同一个实例: 左右两侧是独立的弹窗，各自的 pending / 去重
    / 空白状态必须分开，否则一侧的清空会把另一侧正在确认的句子打掉。
    """

    SIDES = (("ability_left", "我方"), ("ability_right", "对方"))

    def __init__(self):
        self._dets = dict((key, BattleTextDetector()) for key, _ in self.SIDES)

    def reset(self):
        for det in self._dets.values():
            det.reset()

    def update(self, frame, rects, rec, cfg=None, poll_ms=200):
        out = []
        for key, side in self.SIDES:
            rect = rects.get(key)
            if not rect:
                continue
            for text, conf in self._dets[key].update(frame, rect, rec, cfg, poll_ms):
                out.append({"side": side, "text": text, "conf": conf})
        return out


# ==========================================================================
# 进程 4: 对战子阶段(准备阶段 vs 对战阶段)
# ==========================================================================
def avatar_visible(frame, rect, kind, cfg):
    """状态框(含头像)是否显示。

    现在只给**血量进程**用: 框出现了才读数字, 消失了就提交/兜底;
    阶段判定已经改由 COMMAND 决定, 不再看头像。

    判据: 框的「头部色块」里目标色调的像素占比。
        对方框 = 洋红 (H 143~175)   我方框 = 蓝紫 (H 100~145)

    为什么不用亮度/饱和度: 战场地面本身就是高饱和的绿/紫, 隐藏时也会被判成显示。
    实测 318 秒视频: 显示 0.66~0.83, 隐藏 0.00~0.22 → 阈值 0.12 很宽裕。
    注意菜单会把整个 HUD 压暗 (选招式时对方框掉到 0.19~0.29), 所以阈值不能高。
    """
    crop = crop_rect(frame, rect)
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    dx, dy, fw, fh = (cfg.get("head_foe") if kind == "foe" else cfg.get("head_self")) \
        or (0.30, 0.12, 0.50, 0.34)
    x0, y0 = int(dx * w), int(dy * h)
    x1, y1 = int((dx + fw) * w), int((dy + fh) * h)
    sub = crop[max(0, y0):y1, max(0, x0):x1]
    if sub.size == 0:
        return False

    lo, hi, s_min, v_min = (cfg.get("hue_foe") if kind == "foe" else cfg.get("hue_self")) \
        or ((143, 175, 120, 80) if kind == "foe" else (100, 145, 100, 40))
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi) &
         (hsv[:, :, 1] >= s_min) & (hsv[:, :, 2] >= v_min))
    return float(np.count_nonzero(m)) / float(m.size) >= float(cfg.get("hue_min", 0.12))


class CommandDetector:
    """菜单里的常驻大写 `COMMAND`。

    2026-12 起阶段判定完全靠它: `menu_command` / `menu_command_2` /
    `menu_command_3` 三块区域, 同时只会有一个出现, 任一命中 = 准备阶段。

    为什么用模板匹配而不是 OCR:
        它是一个固定字体、固定大小、固定位置的英文单词, 模板匹配一次不到 0.1ms;
        OCR 一次要 30~100ms, 还得配「连续两次读到同一句」的稳定性判定。
    实测 318 秒视频(阈值 0.6): 出现时 0.87~1.00, 消失时 0.00~0.09, 区分度极大。

    模板是内置资源(从一张菜单截图裁出来的), 用户改 ROI 位置即可, 不需要重新做模板。
    """

    REL_PATH = os.path.join("templates", "command.png")

    def __init__(self, tpl=None, rel_path=None):
        self.rel_path = rel_path or self.REL_PATH
        self.tpl = tpl if tpl is not None else self._load_default(self.rel_path)

    @property
    def ready(self):
        return self.tpl is not None and getattr(self.tpl, "size", 0) > 0

    @staticmethod
    def _load_default(rel_path=None):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            return imread_unicode(os.path.join(
                here, "resources", rel_path or CommandDetector.REL_PATH))
        except Exception:
            return None

    def score(self, frame, rect):
        """0~1 的相似度。模板缺失 / 取不到画面时返回 0(等于「没看到」)。"""
        if not self.ready or frame is None or rect is None:
            return 0.0
        crop = crop_rect(frame, rect)
        if crop is None or crop.size == 0:
            return 0.0

        tpl = self.tpl
        th, tw = tpl.shape[:2]
        ch, cw = crop.shape[:2]
        best = -1.0
        # 用户把框画大了: 在原尺寸下框内搜索(文字大小没变, 不能缩放)
        if ch >= th and cw >= tw:
            best = float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED).max())
        # 框尺寸跟模板不一致: 再按比例归一化比一次(框画小/画松都能用)
        if (ch, cw) != (th, tw):
            interp = cv2.INTER_AREA if ch * cw > th * tw else cv2.INTER_LINEAR
            small = cv2.resize(crop, (tw, th), interpolation=interp)
            best = max(best, float(cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED).max()))
        if best != best:          # 纯色区域做归一化相关会出 NaN
            return 0.0
        return max(0.0, min(1.0, best))


# ==========================================================================
# 换人技能日志(我方急速折返等): 后面的 COMMAND 菜单属于动画阶段
# ==========================================================================
_SWITCH_BACK_RE = re.compile(
    r"^(?P<mon>.+?)要回到(?P<trainer>.+?)的身边了[!！。.\s]*$")


def is_switch_back_text(text):
    """我方换人技能日志?（对方换人不产生玩家菜单，不算）"""
    t = str(text or "").strip()
    if not t or t.startswith("对手的"):
        return False
    return bool(_SWITCH_BACK_RE.match(t))


_SELF_FAINT_RE = re.compile(r"^(?P<mon>.+?)倒下了[!！。.\s]*$")


def is_self_faint_text(text):
    """我方宝可梦倒下? 随后可能弹「选择替换宝可梦」菜单, 也不算新回合。"""
    t = str(text or "").strip()
    if not t or t.startswith("对手的"):
        return False
    return bool(_SELF_FAINT_RE.match(t))


# ==========================================================================
# 进程 4: 对战子阶段(COMMAND-only)
# ==========================================================================
class PhaseDetector:
    """对战子阶段: 三个 COMMAND 区域任一命中 = 准备阶段; 都不命中 = 动画阶段。

    2026-12 改版:
        - 阶段只由 COMMAND 决定, 不再用 4 个状态框/头像做判定;
        - 三个 COMMAND 区域同时只会有一个出现, 任一命中即可;
        - 我方换人技能(急速折返等)后的 COMMAND 菜单属于动画阶段(reason=switch),
          由 worker 的 switch_back 状态机传入 special=True。

    头像判定 avatar_visible() 仍保留, 但只给血量进程判断「状态框出现了没」用。
    """

    COMMAND_KEYS = ("menu_command", "menu_command_2", "menu_command_3")

    def __init__(self, command=None):
        self.cmd = command if command is not None else CommandDetector()
        self.reset()

    def reset(self):
        self.phase = "BATTLE"
        self.reason = "battle"      # command | battle | switch
        self.count = 0              # 兼容旧事件字段, 不再表示头像数
        self.command_score = 0.0
        self.command_idx = -1
        self.command_hit = False
        self._cmd_ms = 0.0

    @property
    def menu_open(self):
        """COMMAND 菜单仍算打开(含 command_hold_ms 的闪断兜底)。"""
        return self._cmd_ms > 0.0

    def match_commands(self, frame, rects, cfg=None):
        """三个 COMMAND 区域各算一次分, 返回 (hit, best, idx)。"""
        cfg = cfg or {}
        thr = float(cfg.get("command_min_score", 0.6))
        best, idx, hit = 0.0, -1, False
        for i, rect in enumerate(rects or ()):
            score = self.cmd.score(frame, rect)
            if score > best:
                best, idx = score, i
            if score >= thr:
                hit = True
        self.command_score = best
        self.command_idx = idx
        self.command_hit = hit
        return hit, best, idx

    def update(self, frame=None, cfg=None, poll_ms=200,
               command_rects=None, special=False, cmd=None):
        """返回 (phase, reason), 与上一次不同才返回; 否则 None。"""
        cfg = cfg or {}
        if cmd is None:
            hit, score, idx = self.match_commands(frame, command_rects, cfg)
        else:
            hit, score, idx = cmd
        self.command_score = float(score)
        self.command_idx = int(idx)
        self.command_hit = bool(hit)

        if hit:
            self._cmd_ms = float(cfg.get("command_hold_ms", 200))
        else:
            self._cmd_ms = max(0.0, self._cmd_ms - poll_ms)

        prev = (self.phase, self.reason)
        if special:
            self.phase, self.reason = "BATTLE", "switch"
        elif self._cmd_ms > 0.0:
            self.phase, self.reason = "PREP", "command"
        else:
            self.phase, self.reason = "BATTLE", "battle"
        return (self.phase, self.reason) if (self.phase, self.reason) != prev else None


# ==========================================================================
# 进程 6: 回合开始(COMMAND 触发)
# ==========================================================================
class CommandTurnDetector:
    """回合: 动画(无 COMMAND)结束后的第一次 COMMAND 命中计新回合。

    与 phase 共用同一次 COMMAND 匹配结果, 不额外做模板匹配。
    特殊换人菜单(special=True)不计, 并解除武装; 之后的动画会重新武装。

    开局第一次 COMMAND 菜单会被 skip_first 跳过（对局开始默认先弹一次菜单），
    同一回合真正的指令菜单（通常是招式选择）才计为第 1 回合。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn = 0
        self.armed = True           # 选完人后的第一次 COMMAND = 第 1 回合
        self.hit_ms = 0.0
        self.absent_ms = 0.0
        self.pending_ms = 0.0
        self._skip_first = True     # 开局第一个菜单不算回合（父进程会消耗一次）
        self._skip_hold = False     # 已跳过, 等这个菜单真正消失后再允许计数

    def update(self, hit, special=False, cfg=None, poll_ms=200,
               allow=True, skip_first=False):
        """返回新的回合数 / None / -1(跳过开局默认回合) / 0(连续兜底拦下)。"""
        cfg = cfg or {}
        if hit:
            self.hit_ms += poll_ms
            self.absent_ms = 0.0
        else:
            self.hit_ms = 0.0
            self.absent_ms += poll_ms
            self.pending_ms = 0.0

        if self._skip_hold:
            # 刚跳过的那个菜单还开着: 整个菜单都不计数
            self.pending_ms = 0.0
            if not hit:
                self._skip_hold = False
            return None

        if special:
            # 换人技能后的菜单: 明确不计回合; 解除武装, 等后面的动画重新武装
            self.armed = False
            self.pending_ms = 0.0
            return None

        if not hit and self.absent_ms >= float(cfg.get("arm_after_s", 0.8)) * 1000.0:
            self.armed = True

        if self.armed and hit:
            self.pending_ms += poll_ms
            if self.pending_ms >= float(cfg.get("commit_delay_ms", 300)):
                self.pending_ms = 0.0
                if skip_first and self._skip_first:
                    # 开局默认生成的那一个回合: 跳过, 但保持武装,
                    # 让同一回合真正的指令菜单（通常是招式选择）计为第 1 回合
                    self._skip_first = False
                    self._skip_hold = True
                    return -1
                self.armed = False
                if not allow:
                    # 兜底: 上一条日志就是「第N回合」, 不允许连续出现
                    return 0
                self.turn += 1
                return self.turn
        return None


# ==========================================================================
# 旧的回合触发: 招式说明按钮(trigger=button, 默认已停用)
# ==========================================================================
class TurnDetector:
    """回合开始: 指令菜单里的「招式说明」按钮(查看状态 下方)一次模板匹配。

    与 CommandDetector 完全同一套匹配方案(不走 OCR), 一次 <0.1ms。

    计数规则(用户约定):
        1) 选完人后第一次出现           -> 第 1 回合
        2) 对战动画结束后的第一次出现   -> 下一回合
        招式/换人子菜单里的重复出现不加。

    为什么必须看 phase:
        按钮在招式/换人界面里**不是常驻的**, 玩家来回切会反复闪。
        只有 phase 真的走完一次 BATTLE(对战动画) 才能算新回合;
        只看「消失又出现」会把子菜单的闪烁全算成回合。

    武装(armed)规则:
        - 对局开始 armed=True, 覆盖「选完人第一次出现」;
        - 之后只有 phase==BATTLE 持续 arm_after_s、且按钮已消失 arm_absent_ms,
          才重新武装;
        - 命中一次立刻 armed=False -> 同一次动画里按钮闪多少次都不会多计。
    """

    REL_PATH = os.path.join("templates", "move_desc.png")

    def __init__(self, det=None):
        self.det = det if det is not None else CommandDetector(rel_path=self.REL_PATH)
        self.reset()

    def reset(self):
        self.turn = 0
        self.armed = True           # 选完人后的第一次出现 = 第 1 回合
        self.present_ms = 0.0
        self.absent_ms = 0.0
        self.battle_ms = 0.0
        self.score = 0.0

    def update(self, frame, rect, cfg=None, poll_ms=200, phase="PREP"):
        """喂一帧, 返回新的回合数(命中时) / None。"""
        cfg = cfg or {}
        score = self.det.score(frame, rect) if rect else 0.0
        self.score = score
        hit = score >= float(cfg.get("min_score", 0.6))

        if hit:
            self.present_ms += poll_ms
            self.absent_ms = 0.0
        else:
            self.present_ms = 0.0
            self.absent_ms += poll_ms

        # ---- 只有真的走完一次对战动画才重新武装 --------------------------
        if phase == "BATTLE":
            self.battle_ms += poll_ms
            if (self.battle_ms >= float(cfg.get("arm_after_s", 0.8)) * 1000.0
                    and self.absent_ms >= float(cfg.get("arm_absent_ms", 300))):
                self.armed = True
        else:
            self.battle_ms = 0.0

        if (self.armed and hit
                and self.present_ms >= float(cfg.get("confirm_ms", 120))):
            self.turn += 1
            self.armed = False
            self.present_ms = 0.0
            return self.turn
        return None


# ==========================================================================
# 进程 5: 血量变化
# ==========================================================================
_NAME_FRAC = {"foe": (0.24, 0.08, 0.46, 0.24),
              "self": (0.24, 0.08, 0.40, 0.32)}


def _self_candidates(t):
    """从 OCR 文本里枚举所有可能的「当前/最大」切法。

    OCR 经常把斜杠读成 7 或者干脆吞掉:
        "2077207" -> 207/207    "871176" -> 87/176
    所以不能只按一个固定正则切, 要把中间那一位当成「可能是分隔符也可能是数字」全部试一遍。
    """
    out = []
    n = len(t)
    for i in range(1, n):
        for j in (i + 1, i + 2):
            if j > n:
                continue
            a, mid, b = t[:i], t[i:j], t[j:]
            if not a.isdigit() or not b.isdigit():
                continue
            if len(a) > 3 or len(b) > 3:
                continue
            if mid and not (mid.isdigit() or mid in "/7|:l.,"):
                continue
            cur, mx = int(a), int(b)
            if mx > 0 and 0 <= cur <= mx <= 999:
                out.append((cur, mx))
    return out


def _mk_self(cur, mx):
    return {"key": "%d/%d" % (cur, mx), "cur": cur, "max": mx,
            "pct": int(round(100.0 * cur / mx)),
            "show": "%d/%d (%d%%)" % (cur, mx, int(round(100.0 * cur / mx)))}


def parse_hp(text, kind, prev_max=None):
    """把 OCR 文本解析成 {'key','pct','cur','max','show'}。

    对方: 百分比 `100%`
    我方: 当前/最大 `207/207`
    """
    t = (text or "").strip().replace(" ", "").replace("％", "%")
    if not t:
        return None
    if kind == "self":
        cands = _self_candidates(t)
        if not cands:
            return None
        # 同一只宝可梦最大 HP 不变 -> 优先选跟上一次最大 HP 一致的那种切法;
        # 同分时取「当前值更大」的那个("2077207" 应切成 207/207 而不是 20/207)
        best = None
        for c in cands:
            if prev_max is not None and c[1] != prev_max:
                continue
            if best is None or (c[1], c[0]) > (best[1], best[0]):
                best = c
        if best is None:
            best = max(cands, key=lambda c: (c[1], c[0]))
        return _mk_self(*best)
    m = re.search(r"(\d{1,3})\s*%", t)
    if not m:
        m = re.search(r"(\d{1,3})", t)
    if m:
        pct = int(m.group(1))
        if 0 <= pct <= 100:
            return {"key": "%d%%" % pct, "pct": pct, "cur": None, "max": None,
                    "show": "%d%%" % pct}
    return None


class HPDetector:
    """4 个槽位的血量变化。只在「对战阶段」跑。

    ★ 为什么必须是「出现 -> 读变化前 -> 等稳定 -> 提交」的状态机:

      实测一次掉血(tests/test.mp4, 我方 186.40~187.27s):
          出现后第 1~4 帧        数字还是 **变化前** 的 207/207
          第 5 帧起              数字开始**逐级往下滚** 186 → 169 → … → 46
          滚动到 46 用掉 ~0.87s  每一级只停留 1~2 帧(33~66ms)
          框消失只有 2 帧(~67ms), 消失过程中 OCR 读到的是空

      于是旧实现(每 250ms 读一次、连续两次一致就发)有三个坑:
        1. 入场动画没结束就开读 -> 读到变化**前**的血量, 却当成结果发出去;
        2. 滚动途中读到中间值(169/207), 只要连续两次一样就当成结果;
        3. 框消失太快 -> 最后一帧读不出东西, 只能拿 pending 兜底。
      现在:
        1. 框出现后第一次读到有效值就记成「变化前(pre)」; 淡入/被别的 OCR 拖住时
           第一口可能不准 -> 前 pre_window_ms 内取**最大**的那个(掉血动画只往下走);
        2. 同一个值必须连续 settle_reads 次、且持续 settle_ms 才认(350ms 远大于
           滚动时每一级 33~100ms 的停留时间, 不可能把中间值当成结果);
        3. 提交点 = 稳定的时候(不用等框消失); 框若提前消失, 用最后读到的值兜底;
        4. 提交后该槽位进入 SETTLED, 不再 OCR(框还会挂 1~2 秒, 纯浪费 CPU)。

      日志里的「从多少」用的是**上次提交的值**(pre 只在该槽位第一次出现时兜底),
      这样每行都能接上, 也不会被一次瞬时误读带偏。

      首次出现一定记一条(哪怕没掉血), 因为**换人之后不一定还会弹血条**,
      没有这条基线后面就不知道「从多少变成多少」。
    """

    SLOTS = (
        ("hp_self_1", "self_1", "self", "我方1"),
        ("hp_self_2", "self_2", "self", "我方2"),
        ("hp_foe_1", "foe_1", "foe", "对方1"),
        ("hp_foe_2", "foe_2", "foe", "对方2"),
    )

    HIDDEN, APPEAR, SHOWN, SETTLED = "HIDDEN", "APPEAR", "SHOWN", "SETTLED"

    def __init__(self):
        self.reset()

    @staticmethod
    def _new_state():
        return {"state": HPDetector.HIDDEN, "t0": 0.0,
                "pre": None,          # 变化前(第一次读到的值)
                "last": None,         # 上次提交的值 -> 下次的「从多少」
                "cand": None,         # 稳定判定的候选值
                "cand_n": 0, "cand_t": 0.0,
                "name": ""}

    def reset(self):
        self._st = dict((k, self._new_state()) for k, _, _, _ in self.SLOTS)

    def snapshots(self, kind=None):
        """→ 已经提交过血量的槽位（给「倒下了补零」用）。"""
        out = []
        for hp_key, _box, k, label in self.SLOTS:
            if kind and k != kind:
                continue
            st = self._st[hp_key]
            if st["last"] is None:
                continue
            out.append({"slot": hp_key, "label": label, "kind": k,
                        "name": st["name"] or "", "last": st["last"]})
        return out

    def zero(self, slot):
        """「倒下了」但没读到 0% 那一帧：把该槽位已提交值改成 0%，返回要补的日志行。

        状态框一滚完就消失，27 → 0 这一级常常读不到（实测
        battle_20261126_150400 第 23~25 行）。补出来的一行带（推断）标记，
        分析侧据此把最后一段伤害并到 0，不会拆成 78%→14%、14%→0% 两段。
        """
        for hp_key, _box, kind, label in self.SLOTS:
            if hp_key != slot:
                continue
            st = self._st[hp_key]
            last = st["last"]
            if last is None or int(last.get("pct") or 0) <= 0:
                return ""
            if kind == "self":
                mx = last.get("max")
                if not mx:
                    return ""
                zero = {"key": "0/%d" % mx, "cur": 0, "max": mx, "pct": 0,
                        "show": "0/%d (0%%)" % mx}
            else:
                zero = {"key": "0%", "cur": None, "max": None, "pct": 0,
                        "show": "0%"}
            name = st["name"] or ""
            line = "[血量·%s] %s%s → %s（推断）" % (
                label, (name + " ") if name else "", last["show"], zero["show"])
            st["last"] = zero
            st["state"] = self.SETTLED
            st["pre"] = None
            st["cand"] = None
            st["cand_n"] = 0
            return line
        return ""

    def busy(self, limit_s=1.5):
        """正在读**真正在滚动**的掉血动画 -> True。

        worker 靠它让文本/特性这一拍先让路: 状态框只挂 0.5~2.7 秒, 而文本一次 OCR
        要 200~400ms、一句还要停留好几秒。实测不让路的话最后一两口读不到, 提交值停在
        滚动中间(同一个 90% 掉血, 三次跑出过 29% / 13% / 6%)。

        只认「读到过值、而且值和出现时那一口不一样」: 换人后弹出来的框数值没变(100%
        还是 100%), 这种框根本没有要读的东西, 挡着只会把特性弹窗(2~3 秒就消失)吞掉。
        `limit_s` 是让路上限: 超过这么久还没稳定就放文本过去, 免得饿死。
        """
        now = time.perf_counter()
        for st in self._st.values():
            if st["state"] not in (self.APPEAR, self.SHOWN):
                continue
            if now - float(st["t0"] or now) > float(limit_s):
                continue
            pre, cand = st["pre"], st["cand"]
            if cand is not None and (pre is None or cand["key"] != pre["key"]):
                return True
        return False

    def update(self, frame, rects, rec, cfg=None, phase_cfg=None, poll_ms=250):
        cfg = cfg or {}
        phase_cfg = phase_cfg or {}
        out = []
        now = time.perf_counter()
        for hp_key, box_key, kind, label in self.SLOTS:
            item = rects.get(hp_key)
            if not item:
                continue
            hp_rect, box_rect = item
            st = self._st[hp_key]

            # ---- 框不在: 还没提交就用最后读到的值兜底 ---------------------
            if not avatar_visible(frame, box_rect, kind, phase_cfg):
                if st["state"] not in (self.HIDDEN, self.SETTLED):
                    self._commit(st, out, hp_key, label, kind,
                                 frame, box_rect, rec, cfg)
                st["state"] = self.HIDDEN
                st["pre"] = None
                st["cand"] = None
                st["cand_n"] = 0
                st["cand_t"] = 0.0
                continue

            if st["state"] == self.HIDDEN:      # 出现的那一帧: 只记时间, 不 OCR
                st["state"] = self.APPEAR
                st["t0"] = now
                st["pre"] = None
                st["cand"] = None
                st["cand_n"] = 0
                continue
            if st["state"] == self.SETTLED:     # 已提交, 等它消失
                continue

            age_ms = (now - st["t0"]) * 1000.0
            if age_ms < float(cfg.get("enter_delay_ms", 50)):
                continue                        # 入场动画还没结束

            val = self._read(frame, hp_rect, rec, cfg, kind, st["last"])
            if val is None:
                continue

            if st["pre"] is None:
                st["pre"] = val
                st["state"] = self.SHOWN
            elif (age_ms <= float(cfg.get("pre_window_ms", 400))
                    and val["pct"] > st["pre"]["pct"]):
                # 入场淡入时数字可能只渲染了一半("100%" 被读成 "10%"),
                # 也可能线程被别的 OCR 拖住, 第一口已经落在滚动中间(45%)。
                # 掉血动画里数字只会往下走 -> 窗口内取**最大**的那个当「变化前」。
                st["pre"] = val

            if st["cand"] is not None and val["key"] == st["cand"]["key"]:
                st["cand_n"] += 1
            else:
                st["cand"], st["cand_n"], st["cand_t"] = val, 1, now

            if (st["cand_n"] >= max(1, int(cfg.get("settle_reads", 2)))
                    and (now - st["cand_t"]) * 1000.0 >= float(cfg.get("settle_ms", 350))):
                self._commit(st, out, hp_key, label, kind,
                             frame, box_rect, rec, cfg)
        return out

    # ---- 读一个数字 -------------------------------------------------------
    @staticmethod
    def _read(frame, hp_rect, rec, cfg, kind, last):
        crop = crop_rect(frame, hp_rect)
        if crop is None or crop.size == 0:
            return None
        try:
            text, conf = rec(crop)
        except Exception:
            return None
        if float(conf) < float(cfg.get("min_conf", 0.85)):
            return None
        # 血量文字最多 7 个字符("207/207"); 更长的基本是动画特效被读成数字
        if len((text or "").strip()) > int(cfg.get("max_len", 8)):
            return None
        val = parse_hp(text, kind, last["max"] if last else None)
        if val is not None:
            val["conf"] = float(conf)
        return val

    # ---- 提交一条 ---------------------------------------------------------
    def _commit(self, st, out, hp_key, label, kind, frame, box_rect, rec, cfg):
        val = st["cand"] if st["cand"] is not None else st["pre"]
        st["state"] = self.SETTLED
        if val is None:                  # 一次都没读成功
            return

        pre, last = st["pre"], st["last"]
        # 换人信号: 血量明显跳高(>5 个点) 或最大 HP 变了 -> 这已经是**另一只**宝可梦。
        # 此时 last 属于上一只, 不能当「从多少」(否则会写出「杖尾鳞甲龙 1% → 100%」)。
        switched = bool(last is not None and (
            val["pct"] > last["pct"] + 5
            or (val.get("max") and last.get("max") and val["max"] != last["max"])))
        # ★ 正常情况下「从多少」优先用**上次提交的值**, 不用刚读到的 pre。
        #   理由: pre 只是一次瞬时读数 —— 入场淡入可能只渲染一半("100%"->"10%"),
        #   线程被别的 OCR 拖住时第一口还可能落在滚动中间(45%)。日志要的是
        #   「上一次记的值 -> 这次稳定下来的值」, 这样每一行都能接上, 也不会出现
        #   "10% → 32%" 这种越打越多的怪行。pre 只在该槽位**第一次**出现、
        #   或者**换人**时兜底(那时 last 已经是别人的血量了)。
        if switched:
            base = pre if (pre is not None and pre["key"] != val["key"]) else None
        elif last is not None:
            base = last if last["key"] != val["key"] else None
        elif pre is not None and pre["key"] != val["key"]:
            base = pre
        else:
            base = None                  # 血量没变

        if base is None:
            if last is not None and not switched:
                return                   # 没变化, 不重复发
            if not cfg.get("emit_initial", True):
                return                   # 首次/换人基线被关掉

        # 换人 -> 名字缓存作废。宁可留空也不能写上一只的名字: 实测换人后名字小字
        # 常读不出(<0.8), 留着旧名字就会写出「烈箭鹰 0% → 100%」这种假记录。
        if switched:
            st["name"] = ""

        name = self._read_name(frame, box_rect, kind, rec, cfg) or st["name"]
        st["name"] = name
        if base is None:
            line = "[血量·%s] %s%s" % (label, (name + " ") if name else "",
                                      val["show"])
        else:
            line = "[血量·%s] %s%s → %s" % (label, (name + " ") if name else "",
                                           base["show"], val["show"])

        out.append({"slot": hp_key, "label": label, "kind": kind, "name": name,
                    "prev": base["key"] if base else None, "cur": val["key"],
                    "conf": val.get("conf", 0.0), "text": line})
        st["last"] = val
        st["cand"] = None
        st["cand_n"] = 0

    @staticmethod
    def _read_name(frame, box_rect, kind, rec, cfg):
        if not cfg.get("read_name", True):
            return ""
        x, y, w, h = box_rect
        dx, dy, fw, fh = _NAME_FRAC[kind]
        rect = (int(x + dx * w), int(y + dy * h), int(fw * w), int(fh * h))
        crop = crop_rect(frame, rect)
        if crop is None or crop.size == 0:
            return ""
        try:
            txt, conf = rec(crop)
        except Exception:
            return ""
        # 名字左边偶尔会蹭到立绘/装饰, 读出一个前导标点("，仆刀将军") -> 去掉
        txt = (txt or "").strip().strip("，,。.、:：;；·…♀♂ ")
        if float(conf) < float(cfg.get("min_name_conf", 0.8)):
            return ""
        return txt

