"""
光标坐标平滑滤波器模块。
提供三种策略便于对比实验（可直接写入大作业报告中的优化过程与量化指标）：
1. NoFilter: 无滤波基线
2. EMAFilter: 指数移动平均
3. OneEuroFilter: 一欧元自适应低通滤波（慢速强滤波防抖，快速低延迟跟手）
"""

import math
from typing import Optional, Tuple


class BaseSmoother:
    def reset(self) -> None:
        pass

    def update(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        raise NotImplementedError


class NoFilter(BaseSmoother):
    def update(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        return x, y


class EMAFilter(BaseSmoother):
    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._x: Optional[float] = None
        self._y: Optional[float] = None

    def reset(self) -> None:
        self._x = None
        self._y = None

    def update(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        if self._x is None or self._y is None:
            self._x, self._y = x, y
        else:
            self._x = self.alpha * x + (1.0 - self.alpha) * self._x
            self._y = self.alpha * y + (1.0 - self.alpha) * self._y
        return self._x, self._y


class _LowPass1D:
    def __init__(self) -> None:
        self.y: Optional[float] = None

    def reset(self) -> None:
        self.y = None

    def filter(self, value: float, alpha: float) -> float:
        if self.y is None:
            self.y = value
        else:
            self.y = alpha * value + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter(BaseSmoother):
    """
    参考 Casiez et al. (CHI 2012) 提出的 1€ Filter 算法实现。
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.008,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = _LowPass1D()
        self._y_filter = _LowPass1D()
        self._dx_filter = _LowPass1D()
        self._dy_filter = _LowPass1D()
        self._last_time: Optional[float] = None
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None

    def reset(self) -> None:
        self._x_filter.reset()
        self._y_filter.reset()
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._last_time = None
        self._last_x = None
        self._last_y = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def update(self, x: float, y: float, timestamp: float) -> Tuple[float, float]:
        if self._last_time is None or self._last_x is None or self._last_y is None:
            self._last_time = timestamp
            self._last_x, self._last_y = x, y
            self._x_filter.filter(x, 1.0)
            self._y_filter.filter(y, 1.0)
            return x, y

        dt = max(timestamp - self._last_time, 1e-4)
        self._last_time = timestamp

        # 估算速度
        dx = (x - self._last_x) / dt
        dy = (y - self._last_y) / dt
        self._last_x, self._last_y = x, y

        alpha_d = self._alpha(self.d_cutoff, dt)
        edx = self._dx_filter.filter(dx, alpha_d)
        edy = self._dy_filter.filter(dy, alpha_d)

        # 动态调整截止频率：速度越快，截止频率越高，延迟越低
        cutoff_x = self.min_cutoff + self.beta * abs(edx)
        cutoff_y = self.min_cutoff + self.beta * abs(edy)

        fx = self._x_filter.filter(x, self._alpha(cutoff_x, dt))
        fy = self._y_filter.filter(y, self._alpha(cutoff_y, dt))
        return fx, fy


def build_smoother(cfg: dict) -> BaseSmoother:
    method = cfg.get("method", "one_euro").lower()
    if method == "none":
        return NoFilter()
    if method == "ema":
        return EMAFilter(alpha=float(cfg.get("ema_alpha", 0.35)))
    return OneEuroFilter(
        min_cutoff=float(cfg.get("one_euro_min_cutoff", 1.2)),
        beta=float(cfg.get("one_euro_beta", 0.008)),
        d_cutoff=float(cfg.get("one_euro_d_cutoff", 1.0)),
    )
