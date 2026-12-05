"""
基于目标检测的实时手势操控主程序。
用法：
    python -m src.main                     # 正常启动（接管鼠标）
    python -m src.main --dry-run           # 演练模式（仅识别和画 HUD，不控制鼠标）
    python -m src.main --model weights/best.onnx
"""

import argparse
import os
import sys
import time

import cv2
import yaml

from src.camera import CameraStream
from src.controller import GestureController
from src.detector import ONNXGestureDetector
from src.hud import draw_hud
from src.smoother import build_smoother


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Hand Gesture Control via ONNX YOLO")
    parser.add_argument("--config", type=str, default="config.v2.yaml", help="配置文件路径")
    parser.add_argument("--model", type=str, default=None, help="覆盖配置文件中的 ONNX 模型路径")
    parser.add_argument("--camera", type=int, default=None, help="覆盖摄像头 ID")
    parser.add_argument("--dry-run", action="store_true", help="仅可视化调试，不执行真实键鼠操作")
    parser.add_argument("--max-frames", type=int, help="演练时测试指定帧数后退出")
    args = parser.parse_args()
    if args.max_frames is not None and (not args.dry_run or args.max_frames < 1):
        parser.error("--max-frames requires --dry-run and a positive number")
    return args


def choose_hand(detections, frame_shape, roi):
    height, width = frame_shape
    x_min, y_min, x_max, y_max = roi
    eligible = [
        hand for hand in detections
        if x_min * width <= hand.center[0] <= x_max * width
        and y_min * height <= hand.center[1] <= y_max * height
    ]
    return eligible[0] if len(eligible) == 1 else None


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.config):
        print(f"[Error] 找不到配置文件: {args.config}")
        sys.exit(1)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_path = args.model or cfg["model"]["path"]
    if not os.path.exists(model_path):
        print(
            f"[Error] 找不到 ONNX 模型文件: {model_path}\n"
            "请按 README 中的本机训练或 Colab 流程导出与当前配置匹配的 ONNX 模型。"
        )
        sys.exit(1)

    class_names = {int(k): str(v) for k, v in cfg["classes"].items()}
    detector = ONNXGestureDetector(
        model_path=model_path,
        class_names=class_names,
        input_size=int(cfg["model"].get("input_size", 640)),
        conf_threshold=float(cfg["model"].get("conf_threshold", 0.45)),
        iou_threshold=float(cfg["model"].get("iou_threshold", 0.45)),
    )
    print(f"[Info] ONNX 模型加载成功 ({model_path}) | 执行后端: {detector.active_provider}")

    cam_cfg = cfg["camera"]
    cam_id = args.camera if args.camera is not None else int(cam_cfg.get("id", 0))
    camera = CameraStream(cam_id, int(cam_cfg.get("width", 1280)), int(cam_cfg.get("height", 720)))

    roi = tuple(float(v) for v in cam_cfg.get("roi", [0.18, 0.15, 0.82, 0.82]))
    flip_h = bool(cam_cfg.get("flip_horizontal", True))
    release_timeout = float(cam_cfg.get("release_timeout", 0.5))
    disconnect_timeout = float(cam_cfg.get("disconnect_timeout", 3.0))

    smoother = build_smoother(cfg["smoother"])
    controller = GestureController(
        ctrl_cfg=cfg["controller"],
        roi=roi,
        smoother=smoother,
        dry_run=args.dry_run,
    )

    print("[Info] 系统已启动：按 [Space] 暂停/恢复操控，按 [Q]/[Esc] 或点窗口右上角 [X] 退出。")
    window_name = "Gesture Control HUD"
    quit_keys = (ord("q"), ord("Q"), 27)
    window_shown = False
    frames_processed = 0
    fps = 0.0
    prev_t = time.perf_counter()

    camera.start()
    started_at = time.perf_counter()
    last_frame_at = None
    try:
        while True:
            latest, error = camera.snapshot()
            now = time.perf_counter()
            if error:
                controller.cleanup()
                print(f"[Error] {error}. Mouse released.")
                raise SystemExit(1)

            if latest is None:
                if now - started_at > 8.0:
                    controller.cleanup()
                    print("[Error] Camera startup timeout. Mouse released.")
                    raise SystemExit(1)
                time.sleep(0.01)
                continue

            frame_age = now - latest[0]
            if frame_age > disconnect_timeout:
                controller.cleanup()
                print("[Error] Camera frame timeout. Mouse released.")
                raise SystemExit(1)
            if frame_age > release_timeout:
                controller.cleanup()
                if (cv2.waitKey(10) & 0xFF) in quit_keys:
                    break
                if window_shown and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            if latest[0] == last_frame_at:
                if (cv2.waitKey(10) & 0xFF) in quit_keys:
                    break
                if window_shown and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            last_frame_at, frame = latest
            if flip_h:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            detections = detector.detect(frame)
            primary = choose_hand(detections, frame.shape[:2], roi)

            newest, camera_error = camera.snapshot()
            finished_at = time.perf_counter()
            if camera_error or newest is None or (finished_at - newest[0]) > disconnect_timeout:
                controller.cleanup()
                print(f"[Error] {camera_error or 'Camera frame timeout'}. Mouse released.")
                raise SystemExit(1)
            if (finished_at - newest[0]) > release_timeout or (finished_at - last_frame_at) > release_timeout:
                controller.cleanup()
                continue
            feedback = controller.update(primary, frame.shape[:2], now=now)
            vis = draw_hud(frame, primary, feedback, roi=roi, fps=fps, dry_run=args.dry_run)

            cv2.imshow(window_name, vis)
            window_shown = True
            key = cv2.waitKey(1) & 0xFF
            frames_processed += 1
            if args.max_frames is not None and frames_processed >= args.max_frames:
                print(f"[Info] Finished dry run: {frames_processed} frames, {fps:.1f} FPS")
                break
            if key in quit_keys or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord(" "):
                state = controller.toggle_enabled()
                print(f"[Info] 鼠标操控已{'恢复' if state else '暂停'}")
    except KeyboardInterrupt:
        pass
    finally:
        controller.cleanup()
        camera.close()
        cv2.destroyAllWindows()
        print("[Info] 程序已安全退出。")


if __name__ == "__main__":
    main()
