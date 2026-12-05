# 基于目标检测的实时手势操控系统（《深度学习实践》大作业进阶题 1）

基于轻量化目标检测模型（YOLO11n / YOLOv8n）与纯 `ONNX Runtime + OpenCV` 本地推理管线实现的无接触实时桌面鼠标操控系统，完整支持 **移动、单击、长按蓄力双击、拖拽、右键、上下滚轮、安全待机** 七类交互。

---

## 1. 系统架构与核心亮点

- **纯 ONNX 轻量化部署推理**：最终模型导出为静态 ONNX（`640×640`，`weights/gesture-v3-640.onnx`），本地推理端不依赖 PyTorch / Ultralytics，仅通过 `ONNX Runtime (DirectML / CPU) + OpenCV` 自主完成 Letterbox 预处理、推理与 NMS 后处理，RTX 4060 DirectML 单帧平均延迟仅 **11.98 ms（83.5 FPS）**。
- **自适应防抖跟手滤波**：内置 `NoFilter`、`EMAFilter` 与 `OneEuroFilter`（1€ Filter）三种平滑器，兼顾静止悬停防抖与快速移动低延迟跟手。
- **防误触有限状态机（FSM）与异常安全保护**：
  - **光标冻结**：进入点击类手势时立即锁定光标，防止手指弯曲造成落点偏移。
  - **短按确认单击 / 长按蓄力双击**：带 HUD 环形蓄力条与瞬时丢帧容错，双击触发后自动锁定防连点。
  - **握拳拖拽容错与断流保护**：支持丢帧缓冲防中途掉件；操作区（ROI）外或多手同框时拒识新动作；摄像头卡顿超 `0.5s` 自动释放鼠标左键，持续断流超 `3.0s` 安全退出。

### 七类手势操控映射（默认 `config.v2.yaml`）

| 类别 ID | HaGRID 标签 | 操控功能 | 状态机交互规则 |
| :---: | :--- | :--- | :--- |
| 0 | `one`（竖食指） | 移动光标 | 触控板式相对位移续移（抬手不重置） + 1€ Filter 自适应平滑 |
| 1 | `ok`（OK 手势） | 左键单击 / 双击 | **光标冻结**；短按（0.15~0.90s）松手即单击；长按满 `0.90s`（黄圈转满）触发双击并锁定 |
| 2 | `fist`（握拳） | 左键按住拖拽 | 稳定 `0.15s` 按下左键跟随移动，含 `0.30s` 运动模糊丢帧容错缓冲 |
| 3 | `peace`（比耶） | 右键单击 | 光标冻结 + 稳定 `0.20s` 触发，换姿势或持续移开手后解除锁定 |
| 4 | `like`（拇指向上） | 滚轮向上 | 稳定确认 `0.16s` 后按固定间隔连续向上滚动 |
| 5 | `dislike`（拇指向下） | 滚轮向下 | 稳定确认 `0.16s` 后按固定间隔连续向下滚动 |
| 6 | `palm`（五指张开） | 安全待机 | 光标冻结、重置滤波器，立即释放拖拽并取消待确认点击 |

> 注：仓库同时保留四类精简配置 `config.v1.yaml`（`weights/gesture-v1.onnx`）与 640 分辨率 Colab 配置 `config.yaml`。

---

## 2. 目录结构

```text
gesture-control/
├── config.v2.yaml               # 默认七类 640x640 ONNX 全局配置（gesture-v3-640）
├── config.v1.yaml               # 四类精简版配置
├── config.yaml                  # Colab 640x640 版配置
├── requirements.txt             # 本地轻量化推理依赖
├── src/
│   ├── camera.py                # 独立后台线程低延迟摄像头采集
│   ├── detector.py              # ONNX Runtime 目标检测封装（Letterbox + NMS + 元数据校验）
│   ├── smoother.py              # 光标平滑滤波器（NoFilter / EMA / OneEuroFilter）
│   ├── controller.py            # 核心有限状态机（FSM）与 Windows DPI 感知键鼠驱动
│   ├── hud.py                   # 实时监控 HUD（ROI 框、检测框、状态面板、双击蓄力环）
│   └── main.py                  # 主程序入口（支持演练模式与超时安全释放）
├── scripts/
│   ├── train_local.py           # 按人物 ID 无泄露划分 HaGRID 数据集、本地训练与 ONNX 导出
│   ├── benchmark_fps.py         # ONNX 推理延迟/FPS 与滤波器抖动/滞后量化评测
│   ├── verify_windows_mouse.py  # 独立窗口真实 Windows 鼠标事件回放验证
│   └── collect_local_data.py    # 本地摄像头样本抓拍工具（用于真实光照微调）
├── tests/
│   └── test_control_safety.py   # 状态机防误触、ROI 过滤与摄像头断流安全单元测试
├── colab/
│   └── train_and_export.ipynb   # Google Colab 云端训练与导出备选脚本
└── weights/                     # 存放导出的 ONNX 权重（如 gesture-v2.onnx）
```

---

## 3. 本地安装与运行

```powershell
# 1. 创建虚拟环境并安装本地推理依赖（若已有 .venv 可跳过创建）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 演练模式启动（只看摄像头检测框、状态机和蓄力环，不接管鼠标）
.\.venv\Scripts\python.exe -m src.main --dry-run

# 3. 正式启动实时手势操控（默认读取 config.v2.yaml 与 weights/gesture-v3-640.onnx）
.\.venv\Scripts\python.exe -m src.main
```

**运行快捷键**：
- **`Space`**：随时暂停 / 恢复鼠标接管（暂停时自动释放按键）
- **`Q` / `Esc`**：安全退出程序并释放鼠标状态

---

## 4. 模型训练与导出（本机 GPU / Colab 二选一）

### 路线 A：本机 GPU 训练（推荐）
需额外安装带 CUDA 的 `torch`、`torchvision`、`ultralytics` 与 `onnx`。
将 [HaGRID Sample 30k 384p (v5)](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p/versions/5) 放入 `data/hagrid-30k-v5.zip`，将预训练权重 `yolo11n.pt` 放入 `weights/yolo11n.pt`：

```powershell
# 按人物 user_id 哈希划分训练/验证/测试集（防数据泄露，默认每类 400/80/80）
.\.venv\Scripts\python.exe scripts/train_local.py prepare --profile seven

# 训练、在独立测试集评估并自动导出 weights/gesture-v3-640.onnx
.\.venv\Scripts\python.exe scripts/train_local.py train --profile seven --imgsz 640 --epochs 15 --batch 16 --amp --run gesture-v3-640
```

### 路线 B：Google Colab 云端训练
将 `colab/train_and_export.ipynb` 上传至 Google Colab（T4 GPU），按单元格顺序完成数据准备、训练与导出，将生成的 `.onnx` 放入 `weights/` 并使用 `--config config.yaml` 启动。

---

## 5. 单元测试与量化评测

```powershell
# 运行状态机与断流安全单元测试
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 输出 ONNX 推理延迟、FPS 与三种滤波器的静止抖动 / 移动跟踪误差对比表
.\.venv\Scripts\python.exe scripts/benchmark_fps.py --config config.v2.yaml

# 在专用测试窗口内回放验证真实 Windows 鼠标事件（运行期间请勿手动移动鼠标，Esc 中止）
.\.venv\Scripts\python.exe scripts/verify_windows_mouse.py --rounds 2
```

---

## 6. 参考资料与开源致谢

- **数据集**：Kapitanov et al., *HaGRID — HAnd Gesture Recognition Image Dataset*, WACV 2024.
- **检测器训练框架**：[Ultralytics YOLO (YOLOv8 / YOLO11)](https://github.com/ultralytics/ultralytics)（仅用于训练与导出，本地推理管线 `src/detector.py` 为基于 ONNX Runtime 的自主实现）。
- **坐标平滑算法**：Casiez et al., *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*, CHI 2012（`src/smoother.py` 自主实现）。
