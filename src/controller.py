"""
手势操控有限状态机（FSM）与系统键鼠驱动模块。

核心交互特性：
1. ROI 区域映射 + 1€ Filter 自适应平滑移动
2. 光标冻结机制：切换到点击类手势时立即锁定光标，避免手形变化导致点偏
3. 短按单击 / 长按蓄力双击（带视觉进度环反馈，彻底避免三击误触）
4. 握拳拖拽 + 丢帧容错缓冲，防止拖到一半意外松手
"""

import ctypes
import platform
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from pynput.mouse import Button, Controller as MouseController

from src.detector import Detection
from src.smoother import BaseSmoother


def get_screen_size() -> Tuple[int, int]:
    """获取主屏幕真实物理分辨率（Windows 下开启 DPI 感知防偏移）。"""
    if platform.system() == "Windows":
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    return 1920, 1080


@dataclass
class ControlFeedback:
    state: str = "IDLE"                  # 当前状态机状态
    charge_progress: float = 0.0         # OK 长按双击蓄力进度 [0.0, 1.0]
    event_text: str = ""                 # 最近一次触发的事件提示
    event_active: bool = False           # 提示是否仍在显示窗口内
    cursor_frozen: bool = False          # 光标是否处于冻结态
    is_dragging: bool = False            # 是否正在拖拽


class GestureController:
    def __init__(
        self,
        ctrl_cfg: dict,
        roi: Tuple[float, float, float, float],
        smoother: BaseSmoother,
        dry_run: bool = False,
    ) -> None:
        self.cfg = ctrl_cfg
        self.roi = roi
        self.smoother = smoother
        self.dry_run = dry_run
        self.enabled = True

        self.screen_w, self.screen_h = get_screen_size()
        self.mouse = None if dry_run else MouseController()

        # 光标移动模式："relative"（触控板相对续移，默认） | "absolute"（ROI 绝对映射）
        self.move_mode = str(ctrl_cfg.get("move_mode", "relative")).lower()
        self.move_gain = float(ctrl_cfg.get("move_gain", 1.5))

        # 短按单击 / 长按双击（秒）
        self.click_min_hold = float(ctrl_cfg.get("click_min_hold", 0.15))
        self.double_click_hold = float(ctrl_cfg.get("double_click_hold", 0.90))
        self.click_cooldown = float(ctrl_cfg.get("click_cooldown", 0.35))
        self.click_release_confirm = float(ctrl_cfg.get("click_release_confirm", 0.08))
        self.click_post_freeze = float(ctrl_cfg.get("click_post_freeze", 0.22))

        self.drag_engage_hold = float(ctrl_cfg.get("drag_engage_hold", 0.15))
        self.drag_release_grace = float(ctrl_cfg.get("drag_release_grace", 0.18))

        self.right_click_hold = float(ctrl_cfg.get("right_click_hold", 0.20))
        self.right_release_hold = float(ctrl_cfg.get("right_release_hold", 0.18))
        self.right_no_hand_hold = float(ctrl_cfg.get("right_no_hand_hold", 0.65))
        self.right_click_cooldown = float(ctrl_cfg.get("right_click_cooldown", 0.80))

        self.scroll_hold = float(ctrl_cfg.get("scroll_hold", 0.16))
        self.scroll_interval = float(ctrl_cfg.get("scroll_interval", 0.08))
        self.scroll_amount = int(ctrl_cfg.get("scroll_amount", 3))

        # 状态机内部变量
        self._ok_start_t: Optional[float] = None
        self._ok_last_seen_t: float = 0.0
        self._ok_lost_t: Optional[float] = None
        self._ok_locked: bool = False
        self._release_at: Optional[float] = None
        self._release_frames = 0
        self._click_cd_until: float = 0.0
        self._click_freeze_until: float = 0.0

        self._fist_start_t: Optional[float] = None
        self._fist_last_seen_t: float = 0.0
        self._is_dragging: bool = False

        self._peace_start_t: Optional[float] = None
        self._peace_locked: bool = False
        self._right_cd_until: float = 0.0
        self._peace_release_t: Optional[float] = None
        self._peace_release_without_hand = False

        self._last_scroll_t: float = 0.0
        self._scroll_label: Optional[str] = None
        self._scroll_start_t = 0.0

        # 相对位移模式状态（触控板式抬手续移）
        self._move_anchor: Optional[Tuple[float, float]] = None
        self._cursor_x: float = self.screen_w / 2.0
        self._cursor_y: float = self.screen_h / 2.0

        # HUD 事件提示
        self._event_text: str = ""
        self._event_until: float = 0.0

    def _emit_event(self, text: str, now: float, duration: float = 0.8) -> None:
        self._event_text = text
        self._event_until = now + duration

    def _map_to_screen(
        self, cx: float, cy: float, frame_w: int, frame_h: int
    ) -> Tuple[float, float]:
        """将摄像头 ROI 区域内的归一化坐标线性映射到全屏坐标。"""
        nx = cx / max(frame_w, 1)
        ny = cy / max(frame_h, 1)
        x_min, y_min, x_max, y_max = self.roi

        rx = (nx - x_min) / max(x_max - x_min, 1e-4)
        ry = (ny - y_min) / max(y_max - y_min, 1e-4)
        rx = min(max(rx, 0.0), 1.0)
        ry = min(max(ry, 0.0), 1.0)
        return rx * self.screen_w, ry * self.screen_h

    def _reset_move_anchor(self) -> None:
        self._move_anchor = None
        self.smoother.reset()

    def _sync_cursor_pos(self) -> None:
        if not self.dry_run and self.mouse is not None:
            try:
                pos = self.mouse.position
                if isinstance(pos, (tuple, list)) and len(pos) == 2:
                    self._cursor_x, self._cursor_y = float(pos[0]), float(pos[1])
            except Exception:
                pass

    def _move_cursor(
        self, cx: float, cy: float, frame_w: int, frame_h: int, now: float
    ) -> None:
        if self.move_mode == "absolute":
            sx, sy = self._map_to_screen(cx, cy, frame_w, frame_h)
            fx, fy = self.smoother.update(sx, sy, now)
            self._cursor_x = min(max(fx, 0.0), float(self.screen_w - 1))
            self._cursor_y = min(max(fy, 0.0), float(self.screen_h - 1))
            if not self.dry_run and self.enabled:
                self.mouse.position = (int(self._cursor_x), int(self._cursor_y))
            return

        # 相对位移模式：在当前光标位置上叠加平滑后的手部相对位移，抬手重比不重置
        fx, fy = self.smoother.update(cx, cy, now)
        if self._move_anchor is None:
            self._sync_cursor_pos()
            self._move_anchor = (fx, fy)
            return

        x_min, y_min, x_max, y_max = self.roi
        roi_w = max((x_max - x_min) * max(frame_w, 1), 1.0)
        roi_h = max((y_max - y_min) * max(frame_h, 1), 1.0)
        dx = (fx - self._move_anchor[0]) / roi_w * self.screen_w * self.move_gain
        dy = (fy - self._move_anchor[1]) / roi_h * self.screen_h * self.move_gain
        self._move_anchor = (fx, fy)

        self._cursor_x = min(max(self._cursor_x + dx, 0.0), float(self.screen_w - 1))
        self._cursor_y = min(max(self._cursor_y + dy, 0.0), float(self.screen_h - 1))
        if not self.dry_run and self.enabled:
            self.mouse.position = (int(round(self._cursor_x)), int(round(self._cursor_y)))

    def _left_click(self, count: int = 1) -> None:
        if not self.dry_run and self.enabled:
            self.mouse.click(Button.left, count)

    def _right_click(self) -> None:
        if not self.dry_run and self.enabled:
            self.mouse.click(Button.right, 1)

    def _scroll(self, dy: int) -> None:
        if not self.dry_run and self.enabled:
            self.mouse.scroll(0, dy)

    def _start_drag(self, now: float) -> None:
        if not self._is_dragging:
            self._is_dragging = True
            if not self.dry_run and self.enabled:
                self.mouse.press(Button.left)
            self._emit_event("DRAG START", now)

    def _stop_drag(self, now: float) -> None:
        if self._is_dragging:
            self._is_dragging = False
            if not self.dry_run and self.enabled:
                self.mouse.release(Button.left)
            self._emit_event("DRAG RELEASE", now)

    def toggle_enabled(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled:
            self.cleanup()
        return self.enabled

    def cleanup(self) -> None:
        """安全释放可能处于按下状态的鼠标左键。"""
        if self._is_dragging:
            self._is_dragging = False
            if not self.dry_run:
                self.mouse.release(Button.left)
        self._reset_click_candidate()
        self._click_cd_until = 0.0
        self._click_freeze_until = 0.0
        self._right_cd_until = 0.0
        self._reset_move_anchor()
        self._fist_start_t = None
        self._peace_start_t = None
        self._peace_locked = False
        self._peace_release_t = None
        self._scroll_label = None

    def _reset_click_candidate(self) -> None:
        self._ok_start_t = None
        self._ok_last_seen_t = 0.0
        self._ok_lost_t = None
        self._ok_locked = False
        self._release_at = None
        self._release_frames = 0

    def update(
        self,
        detection: Optional[Detection],
        frame_shape: Tuple[int, int],
        now: Optional[float] = None,
    ) -> ControlFeedback:
        if now is None:
            now = time.perf_counter()

        frame_h, frame_w = frame_shape
        label = detection.label if detection is not None else None

        if not self.enabled:
            return ControlFeedback(state="PAUSED", cursor_frozen=True)

        # 识别到其他姿势或持续移开手才重新启用右键。
        if label != "peace":
            self._peace_start_t = None
        if self._peace_locked and label != "peace":
            missing = label is None
            if self._peace_release_t is None or self._peace_release_without_hand != missing:
                self._peace_release_t = now
                self._peace_release_without_hand = missing
            elif now - self._peace_release_t >= (self.right_no_hand_hold if missing else self.right_release_hold):
                self._peace_locked = False
        else:
            self._peace_release_t = None

        if label != self._scroll_label:
            self._scroll_label = label
            self._scroll_start_t = now

        # ------------------------------------------------------------------
        # 1. 优先处理拖拽态的丢帧容错与释放（保证拖窗口/进度条不掉链子）
        # ------------------------------------------------------------------
        if self._is_dragging:
            if label == "fist" and detection is not None:
                self._fist_last_seen_t = now
                self._move_cursor(
                    detection.center[0], detection.center[1], frame_w, frame_h, now
                )
                return ControlFeedback(
                    state="DRAGGING",
                    is_dragging=True,
                    event_text=self._event_text,
                    event_active=now < self._event_until,
                )
            elif label == "palm" or (now - self._fist_last_seen_t) > self.drag_release_grace:
                self._stop_drag(now)
                self._fist_start_t = None
                self._reset_move_anchor()
            else:
                # 仍在丢帧容错窗口内，保持按住不松手，但暂停锚点防恢复时跳变
                self._reset_move_anchor()
                return ControlFeedback(
                    state="DRAGGING (GRACE)",
                    is_dragging=True,
                    event_text=self._event_text,
                    event_active=now < self._event_until,
                )

        # ------------------------------------------------------------------
        # 2. 处理 OK 松手事件：短按松手（不限后续手势）-> 触发左键单击
        # ------------------------------------------------------------------
        if self._ok_start_t is not None and label != "ok":
            if self._ok_locked:
                if (now - self._ok_last_seen_t) <= self.click_release_confirm:
                    return ControlFeedback(
                        state="CLICK_LOCKED",
                        charge_progress=1.0,
                        event_text=self._event_text,
                        event_active=now < self._event_until,
                        cursor_frozen=True,
                    )
                self._reset_click_candidate()
            else:
                if self._ok_lost_t is None:
                    self._ok_lost_t = now
                released_for = now - self._ok_lost_t
                held = self._ok_lost_t - self._ok_start_t
                if released_for < self.click_release_confirm:
                    # 短暂防抖缓冲：避免蓄力中途 1~2 帧闪断提前触发单击或归零
                    return ControlFeedback(
                        state="CLICK_CHARGING",
                        charge_progress=min(max(held / self.double_click_hold, 0.0), 1.0),
                        event_text=self._event_text,
                        event_active=now < self._event_until,
                        cursor_frozen=True,
                    )
                if self.click_min_hold <= held < self.double_click_hold and now >= self._click_cd_until:
                    self._left_click(1)
                    self._click_cd_until = now + self.click_cooldown
                    self._click_freeze_until = now + self.click_post_freeze
                    self.smoother.reset()
                    self._emit_event("SINGLE CLICK", now)
                    self._reset_click_candidate()
                    return ControlFeedback(
                        state="SINGLE_CLICK",
                        event_text=self._event_text,
                        event_active=now < self._event_until,
                        cursor_frozen=True,
                    )
                self._reset_click_candidate()

        # 非移动/拖拽手势时清除相对位移锚点，下次重新起手从当前光标位置续移
        if label not in ("one", "fist"):
            self._reset_move_anchor()

        # 非 fist 时重置握拳启动计时
        if label != "fist":
            self._fist_start_t = None

        # ------------------------------------------------------------------
        # 3. 按当前检测到的手势执行状态转移
        # ------------------------------------------------------------------
        state = "IDLE"
        charge_progress = 0.0
        cursor_frozen = True

        if label == "one" and detection is not None:
            if now < self._click_freeze_until:
                state = "CLICK_FREEZE"
                cursor_frozen = True
                self._reset_move_anchor()
            else:
                state = "MOVING"
                cursor_frozen = False
                self._move_cursor(
                    detection.center[0], detection.center[1], frame_w, frame_h, now
                )

        elif label == "ok":
            # 进入 OK 手势立刻冻结光标，防止手形变换造成点偏
            cursor_frozen = True
            self._ok_last_seen_t = now
            self._ok_lost_t = None
            self._release_at = None
            self._release_frames = 0

            if self._ok_locked:
                state = "CLICK_LOCKED"
                charge_progress = 1.0
            elif now < self._click_cd_until:
                state = "COOLDOWN"
            else:
                if self._ok_start_t is None:
                    self._ok_start_t = now

                held = now - self._ok_start_t
                if held >= self.double_click_hold:
                    self._left_click(2)
                    self._ok_locked = True
                    self._click_cd_until = now + self.click_cooldown
                    self._click_freeze_until = now + self.click_post_freeze
                    self.smoother.reset()
                    self._emit_event("DOUBLE CLICK!", now)
                    state = "DOUBLE_CLICK"
                    charge_progress = 1.0
                else:
                    state = "CLICK_CHARGING"
                    charge_progress = min(max(held / self.double_click_hold, 0.0), 1.0)

        elif label == "fist" and detection is not None:
            if self._fist_start_t is None:
                self._fist_start_t = now
            self._fist_last_seen_t = now
            held = now - self._fist_start_t
            if held >= self.drag_engage_hold:
                self._reset_move_anchor()
                self._start_drag(now)
                self._move_cursor(
                    detection.center[0], detection.center[1], frame_w, frame_h, now
                )
                state = "DRAGGING"
                cursor_frozen = False
            else:
                state = "DRAG_READY"
                cursor_frozen = True
                self._reset_move_anchor()

        elif label == "peace":
            cursor_frozen = True
            if self._peace_locked:
                state = "RIGHT_LOCKED"
            elif now < self._right_cd_until:
                state = "COOLDOWN"
            else:
                if self._peace_start_t is None:
                    self._peace_start_t = now
                held = now - self._peace_start_t
                if not self._peace_locked and held >= self.right_click_hold:
                    self._right_click()
                    self._peace_locked = True
                    self._right_cd_until = now + self.right_click_cooldown
                    self._emit_event("RIGHT CLICK", now)
                    state = "RIGHT_CLICK"
                else:
                    state = "RIGHT_CHARGING"

        elif label in ("like", "dislike"):
            is_up = label == "like"
            state = "SCROLL_UP" if is_up else "SCROLL_DOWN"
            if now - self._scroll_start_t < self.scroll_hold:
                state = "SCROLL_READY"
            elif now - self._last_scroll_t >= self.scroll_interval:
                self._scroll(self.scroll_amount if is_up else -self.scroll_amount)
                self._last_scroll_t = now
                self._emit_event("SCROLL UP" if is_up else "SCROLL DOWN", now, duration=0.3)

        elif label == "palm":
            state = "STANDBY (PALM)"
            self.smoother.reset()

        else:
            state = "NO_HAND"

        return ControlFeedback(
            state=state,
            charge_progress=charge_progress,
            event_text=self._event_text,
            event_active=now < self._event_until,
            cursor_frozen=cursor_frozen,
            is_dragging=self._is_dragging,
        )
