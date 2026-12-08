"""NumPy 实现的批量梯度下降；训练后参数还原至平方米和万元。"""
import numpy as np


def vector(values, name):
    """将非空、有限的一维数值输入转换为数组。"""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数值") from exc
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} 必须是非空有限一维数组")
    return array


class LinearRegressionGD:
    """最小化缩放后 MSE/2，不调用现成回归模型。"""

    def __init__(self, rate=0.18, steps=200):
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate < 2:
            raise ValueError("学习率必须在 (0, 2) 内")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("迭代次数必须是正整数")
        self.rate, self.steps = rate, steps
        self.w = self.b = None

    def fit(self, x, y):
        """仅用训练集估计均值与标准差，同时更新斜率和截距。"""
        x, y = vector(x, "x"), vector(y, "y")
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("训练至少需要两个对应样本")
        self.center = float(x.mean())
        self.scale = float(x.std())
        if self.scale == 0:
            raise ValueError("所有面积相同，无法唯一确定斜率")
        z, target = (x - self.center) / self.scale, y / 100
        w = b = 0.0
        self.loss = [float(np.mean(target ** 2))]  # 缩放后 MSE，含第0步
        for _ in range(self.steps):
            error = w * z + b - target
            dw, db = float(np.mean(error * z)), float(np.mean(error))
            w, b = w - self.rate * dw, b - self.rate * db
            self.loss.append(float(np.mean((w * z + b - target) ** 2)))
        self.w = 100 * w / self.scale
        self.b = 100 * b - self.w * self.center
        return self

    def predict(self, x):
        """预测标量或非空一维批量输入。"""
        if self.w is None:
            raise ValueError("请先训练模型")
        scalar = np.isscalar(x)
        values = vector([x] if scalar else x, "预测面积")
        result = self.w * values + self.b
        return float(result[0]) if scalar else result

