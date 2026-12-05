"""
监控画面 HUD 可视化绘制模块。
在实时画面上叠加 ROI 有效区、手部检测框、状态面板、OK 长按蓄力进度环与操作反馈提示。
"""

from typing import Optional, Tuple

import cv2
import numpy as np

from src.controller import ControlFeedback
from src.detector import Detection


STATE_COLORS = {
    "MOVING": (80, 220, 100),
    "CLICK_CHARGING": (0, 215, 255),
    "CLICK_RELEASE": (0, 200, 255),
    "DOUBLE_CLICK": (0, 140, 255),
    "CLICK_LOCKED": (0, 140, 255),
    "DRAG_READY": (255, 190, 90),
    "DRAGGING": (255, 140, 0),
    "DRAGGING (GRACE)": (255, 180, 80),
    "RIGHT_CHARGING": (210, 150, 255),
    "RIGHT_CLICK": (200, 100, 255),
    "RIGHT_LOCKED": (180, 100, 220),
    "SCROLL_READY": (200, 200, 100),
    "SCROLL_UP": (255, 200, 0),
    "SCROLL_DOWN": (255, 200, 0),
    "COOLDOWN": (150, 150, 150),
    "STANDBY (PALM)": (180, 180, 180),
    "PAUSED": (80, 80, 255),
}


def draw_hud(
    frame: np.ndarray,
    detection: Optional[Detection],
    feedback: ControlFeedback,
    roi: Tuple[float, float, float, float],
    fps: float,
    dry_run: bool = False,
) -> np.ndarray:
    h, w = frame.shape[:2]

    # 1. 绘制 ROI 有效操控框
    rx1, ry1 = int(roi[0] * w), int(roi[1] * h)
    rx2, ry2 = int(roi[2] * w), int(roi[3] * h)
    roi_color = (100, 220, 100) if not feedback.cursor_frozen else (160, 160, 160)
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_color, 2)
    cv2.putText(
        frame,
        "Active Control ROI",
        (rx1 + 8, ry1 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        roi_color,
        1,
        cv2.LINE_AA,
    )

    # 2. 绘制手部检测框与蓄力进度环
    if detection is not None:
        x1, y1, x2, y2 = detection.bbox
        cx, cy = int(detection.center[0]), int(detection.center[1])
        color = STATE_COLORS.get(feedback.state, (0, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 5, color, -1)

        tag = f"{detection.label} {detection.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x1, max(y1 - th - 10, 0)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            frame,
            tag,
            (x1 + 4, max(y1 - 5, th)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        # 绘制 OK 短按/长按双击蓄力圆环
        if feedback.charge_progress > 0.0:
            radius = 34
            end_angle = int(360 * feedback.charge_progress)
            cv2.circle(frame, (cx, cy), radius, (80, 80, 80), 4, cv2.LINE_AA)
            cv2.ellipse(
                frame,
                (cx, cy),
                (radius, radius),
                -90,
                0,
                end_angle,
                (0, 200, 255),
                5,
                cv2.LINE_AA,
            )

    # 3. 左上角状态信息面板
    panel_w, panel_h = 310, 118
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    mode_str = "DRY-RUN" if dry_run else ("ACTIVE" if feedback.state != "PAUSED" else "PAUSED")
    state_color = STATE_COLORS.get(feedback.state, (220, 220, 220))
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}   Mode: {mode_str}",
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"State: {feedback.state}",
        (24, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        state_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "[Space] Pause/Resume   [Q] Quit",
        (24, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    # 4. 顶部居中事件触发提示（Toast）
    if feedback.event_active and feedback.event_text:
        text = feedback.event_text
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        tx = (w - tw) // 2
        ty = 52
        cv2.rectangle(frame, (tx - 16, ty - th - 12), (tx + tw + 16, ty + 10), (30, 160, 255), -1)
        cv2.putText(
            frame,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return frame
