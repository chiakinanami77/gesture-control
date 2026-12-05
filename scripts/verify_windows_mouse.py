"""Send real Windows mouse events to an isolated test window."""

import argparse
import ctypes
from ctypes import wintypes
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import time
import tkinter as tk

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.controller import GestureController
from src.detector import Detection, ONNXGestureDetector
from src.smoother import build_smoother


def examples(config, synthetic):
    names = config["classes"]
    if synthetic:
        return {name: Detection(index, name, 1.0, (0, 0, 1, 1), (0.5, 0.5))
                for index, name in names.items()}, None
    model = config["model"]
    detector = ONNXGestureDetector(str(ROOT / model["path"]), names, model["input_size"],
                                   model["conf_threshold"], model["iou_threshold"])
    dataset = ROOT / "data/hagrid-seven"
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    matches = {}
    hits = Counter()
    totals = Counter()
    for row in manifest:
        label = row["label"]
        if row["split"] != "test" or totals[label] >= 40:
            continue
        totals[label] += 1
        encoded = np.fromfile(dataset / "images/test" / row["image"], dtype=np.uint8)
        detections = detector.detect(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
        if detections and detections[0].label == label:
            hits[label] += 1
            matches.setdefault(label, detections[0])
    counts = {label: {"top_detection_hit": hits[label], "images": totals[label]}
              for label in names.values()}
    print("ONNX test images:", counts, flush=True)
    if set(matches) != set(names.values()):
        raise RuntimeError("Could not verify ONNX output for every class.")
    return matches, counts


class MouseWindow:
    def __init__(self, config):
        self.roi = tuple(config["camera"]["roi"])
        self.control = GestureController(config["controller"], self.roi,
                                         build_smoother(config["smoother"]))
        self.original = self.control.mouse.position
        self.root = tk.Tk()
        self.root.title("Gesture Control — Windows mouse test (Esc cancels)")
        self.root.attributes("-topmost", True)
        x, y = (self.control.screen_w - 500) // 2, (self.control.screen_h - 320) // 2
        self.root.geometry(f"500x320+{x}+{y}")
        self.label = tk.Label(self.root, text="Testing mouse events…", font=("Segoe UI", 14))
        self.label.pack(pady=15)
        self.events = Counter()
        for sequence, name in (
            ("<ButtonPress-1>", "left_down"), ("<ButtonRelease-1>", "left_up"),
            ("<ButtonPress-3>", "right_down"), ("<ButtonRelease-3>", "right_up"),
            ("<B1-Motion>", "drag_move"), ("<Motion>", "move"),
        ):
            self.root.bind(sequence, lambda _event, key=name: self.events.update([key]))
        self.root.bind("<MouseWheel>", self.wheel)
        self.root.bindtags((*self.root.bindtags(), "DoubleClickProbe"))
        self.root.bind_class("DoubleClickProbe", "<Double-Button-1>",
                             lambda _event: self.events.update(["double_click"]))
        self.cancelled = False
        self.root.bind("<Escape>", lambda _event: self.cancel())
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)
        self.root.update()
        self.root.focus_force()
        self.center = (self.root.winfo_rootx() + 250, self.root.winfo_rooty() + 160)
        user32 = ctypes.windll.user32
        self.window_from_point = user32.WindowFromPoint
        self.window_from_point.argtypes = (wintypes.POINT,)
        self.window_from_point.restype = wintypes.HWND
        self.ancestor = user32.GetAncestor
        self.ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.ancestor.restype = wintypes.HWND
        self.hwnd = self.ancestor(self.root.winfo_id(), 2)

    def cancel(self):
        self.cancelled = True

    def wheel(self, event):
        self.events["wheel_up" if event.delta > 0 else "wheel_down"] += abs(event.delta)

    def inside(self, position):
        hwnd = self.window_from_point(wintypes.POINT(*map(int, position)))
        return hwnd and self.ancestor(hwnd, 2) == self.hwnd

    def hold(self, detection, duration, offset=0):
        sx, sy = self.center[0] + offset, self.center[1]
        x1, y1, x2, y2 = self.roi
        x = (x1 + (x2 - x1) * sx / self.control.screen_w) * 1000
        y = (y1 + (y2 - y1) * sy / self.control.screen_h) * 1000
        detection = replace(detection, center=(x, y)) if detection else None
        until = time.perf_counter() + duration
        while time.perf_counter() < until:
            self.root.update()
            if self.cancelled:
                raise RuntimeError("Mouse test cancelled.")
            current = self.control.mouse.position
            if not self.inside((sx, sy)) or not self.inside(current):
                bounds = self.root.winfo_rootx(), self.root.winfo_rooty(), self.root.winfo_width(), self.root.winfo_height()
                raise RuntimeError(f"Test window is not under the pointer: cursor={current}, target={(sx, sy)}, window={bounds}.")
            self.control.update(detection, (1000, 1000))
            self.root.update()
            time.sleep(0.035)

    def assert_events(self, **expected):
        for key, wanted in expected.items():
            if self.events[key] != wanted:
                raise AssertionError(f"{key}: got {self.events[key]}, expected {wanted}; {dict(self.events)}")

    def run(self, hand, rounds):
        results = []
        if not self.inside(self.center):
            raise RuntimeError("Windows mouse test could not establish a visible target.")
        self.control.mouse.position = self.center
        for index in range(rounds):
            self.label.config(text=f"Testing mouse events · round {index + 1}/{rounds}")
            self.hold(hand["palm"], 0.4)
            self.events.clear()
            start = self.control.mouse.position
            self.hold(hand["one"], 0.24, -75)
            assert abs(self.control.mouse.position[0] - start[0]) >= 30
            frozen = self.control.mouse.position
            self.hold(hand["ok"], 0.26, 65)
            assert self.control.mouse.position == frozen, "Pointer moved during OK confirmation"
            self.hold(hand["one"], 0.16, -75)
            self.assert_events(left_down=1, left_up=1)
            self.hold(hand["palm"], 0.4)
            self.hold(hand["ok"], 1.08)
            self.hold(hand["palm"], 0.25)
            self.assert_events(left_down=3, left_up=3, double_click=1)
            self.hold(hand["peace"], 0.45)
            self.hold(None, 0.2)
            self.hold(hand["peace"], 1.0)
            self.assert_events(right_down=1, right_up=1)
            self.hold(hand["palm"], 0.26)
            self.hold(hand["peace"], 0.42)
            self.assert_events(right_down=2, right_up=2)
            self.hold(hand["like"], 0.43)
            assert self.events["wheel_up"] > 0
            upwards = self.events["wheel_up"]
            self.assert_events(wheel_down=0)
            self.hold(hand["dislike"], 0.43)
            assert self.events["wheel_down"] > 0
            self.assert_events(wheel_up=upwards)
            downwards = self.events["wheel_down"]
            self.hold(None, 0.18)
            self.assert_events(wheel_up=upwards, wheel_down=downwards)
            self.hold(hand["fist"], 0.25, -55)
            self.assert_events(left_down=4, left_up=3)
            self.hold(hand["fist"], 0.28, 65)
            assert self.events["drag_move"] > 0
            self.hold(hand["palm"], 0.18)
            self.assert_events(left_down=4, left_up=4)
            self.hold(hand["fist"], 0.26)
            self.assert_events(left_down=5, left_up=4)
            self.control.cleanup()
            self.hold(None, 0.13)
            self.assert_events(left_down=5, left_up=5)
            results.append(dict(self.events))
        return results

    def close(self):
        try:
            self.control.cleanup()
            if self.inside(self.control.mouse.position):
                self.control.mouse.position = self.original
        finally:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--rounds", type=int, default=2, choices=range(1, 6))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.v2.yaml").read_text(encoding="utf-8"))
    hands, counts = examples(config, args.synthetic)
    window = MouseWindow(config)
    try:
        batches = window.run(hands, args.rounds)
    finally:
        window.close()
    result = {"source": "synthetic detections" if args.synthetic else "ONNX held-out images",
              "rounds_passed": len(batches), "windows_events": batches}
    if counts is not None:
        result["onnx_top_detections"] = counts
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
