"""
本地摄像头样本采集工具（用于 Domain Adaptation 域自适应微调）。
将自己房间光线、背景下的少量手势图片加入训练集，可大幅提升本地实测准确率。

用法：
    python scripts/collect_local_data.py --out data/local_samples
操作：
    按键盘数字键 0~6 抓拍对应手势图片，按 Q 退出。
"""

import argparse
import os
import time

import cv2
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.v2.yaml")
    parser.add_argument("--out", type=str, default="data/local_samples")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    classes = {int(k): str(v) for k, v in cfg["classes"].items()}
    for cid, name in classes.items():
        os.makedirs(os.path.join(args.out, f"{cid}_{name}"), exist_ok=True)

    cap = cv2.VideoCapture(int(cfg["camera"].get("id", 0)), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["camera"].get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["camera"].get("height", 720)))

    counts = {cid: 0 for cid in classes}
    print("=== 本地样本采集启动 ===")
    for cid, name in classes.items():
        print(f"  按 [{cid}] 采集: {name}")
    print("  按 [Q] 退出")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            if cfg["camera"].get("flip_horizontal", True):
                frame = cv2.flip(frame, 1)

            vis = frame.copy()
            y = 30
            for cid, name in classes.items():
                cv2.putText(
                    vis,
                    f"[{cid}] {name}: {counts[cid]}",
                    (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 200),
                    2,
                )
                y += 28

            cv2.imshow("Local Sample Collector", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if ord("0") <= key <= ord("9"):
                cid = key - ord("0")
                if cid in classes:
                    name = classes[cid]
                    save_path = os.path.join(
                        args.out, f"{cid}_{name}", f"{name}_{int(time.time() * 1000)}.jpg"
                    )
                    cv2.imwrite(save_path, frame)
                    counts[cid] += 1
                    print(f"[Saved] {save_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
