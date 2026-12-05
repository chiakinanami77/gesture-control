"""
基于 ONNX Runtime 的轻量化 YOLO 目标检测推理封装。
不依赖 PyTorch / Ultralytics 运行时，适合本地 CPU / GPU 低延迟部署。
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import yaml


@dataclass
class Detection:
    cls_id: int
    label: str
    conf: float
    bbox: Tuple[int, int, int, int]      # (x1, y1, x2, y2) 原图像素坐标
    center: Tuple[float, float]          # (cx, cy) 原图中心点坐标


class ONNXGestureDetector:
    def __init__(
        self,
        model_path: str,
        class_names: Dict[int, str],
        input_size: int = 640,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> None:
        self.class_names = class_names
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # 优先尝试 GPU（CUDA / DirectML），不可用时自动回退到 CPU
        available = ort.get_available_providers()
        providers = []
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
            if p in available:
                providers.append(p)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(6, os.cpu_count() or 4)
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        self.input_name, self.output_name = model_input.name, model_output.name
        if any(isinstance(size, int) and size != input_size for size in model_input.shape[-2:]):
            raise ValueError(f"ONNX input {model_input.shape} does not match input_size={input_size}")
        names_metadata = self.session.get_modelmeta().custom_metadata_map.get("names")
        if names_metadata:
            model_names = yaml.safe_load(names_metadata)
            if isinstance(model_names, list):
                model_names = dict(enumerate(model_names))
            if model_names != class_names:
                raise ValueError(f"ONNX classes {model_names} do not match config {class_names}")
        self.active_provider = self.session.get_providers()[0]

    def _letterbox(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """保持长宽比的 Letterbox 缩放，边缘填充灰边 (114, 114, 114)。"""
        h, w = image.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (self.input_size - new_w) // 2
        pad_h = (self.input_size - new_h) // 2
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
        return canvas, scale, (pad_w, pad_h)

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        canvas, scale, pad = self._letterbox(image)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))  # HWC -> CHW
        blob = np.expand_dims(blob, axis=0)   # NCHW
        return np.ascontiguousarray(blob), scale, pad

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int],
    ) -> List[Detection]:
        """
        解析 YOLOv8 / YOLO11 ONNX 输出: shape = [1, 4 + num_classes, N]
        """
        preds = np.squeeze(raw_output, axis=0)  # [4 + C, N]
        feature_count = 4 + len(self.class_names)
        if preds.ndim != 2 or feature_count not in preds.shape:
            raise ValueError(f"Incompatible detection output shape: {raw_output.shape}; expected {feature_count} channels")
        if preds.shape[0] == feature_count:
            preds = preds.T  # [N, 4 + C]

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]

        mask = confs >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]
        cls_ids = cls_ids[mask]

        # xywh -> xyxy（在 letterbox 坐标系下）
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0

        # 还原到原图坐标
        pad_w, pad_h = pad
        orig_h, orig_w = orig_shape
        x1 = np.clip((x1 - pad_w) / scale, 0, orig_w)
        y1 = np.clip((y1 - pad_h) / scale, 0, orig_h)
        x2 = np.clip((x2 - pad_w) / scale, 0, orig_w)
        y2 = np.clip((y2 - pad_h) / scale, 0, orig_h)

        # 使用 OpenCV NMSBoxes（需要 [x, y, w, h]）
        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confs.tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )

        detections: List[Detection] = []
        if len(indices) == 0:
            return detections

        for idx in np.array(indices).flatten():
            bx1, by1, bx2, by2 = int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])
            cid = int(cls_ids[idx])
            label = self.class_names.get(cid, str(cid))
            cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            detections.append(
                Detection(
                    cls_id=cid,
                    label=label,
                    conf=float(confs[idx]),
                    bbox=(bx1, by1, bx2, by2),
                    center=(cx, cy),
                )
            )

        # 按置信度降序排序
        detections.sort(key=lambda d: d.conf, reverse=True)
        return detections

    def detect(self, frame: np.ndarray) -> List[Detection]:
        blob, scale, pad = self._preprocess(frame)
        raw_output = self.session.run([self.output_name], {self.input_name: blob})[0]
        return self._postprocess(raw_output, frame.shape[:2], scale, pad)
