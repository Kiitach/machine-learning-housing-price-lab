"""原始万元单位上的回归指标。"""
import numpy as np
from .linear_regression import vector


def regression_metrics(actual, predicted):
    """返回 MAE/MSE/RMSE/R²；常数标签或单样本的 R² 为 None。"""
    actual, predicted = vector(actual, "真实值"), vector(predicted, "预测值")
    if len(actual) != len(predicted):
        raise ValueError("真实值与预测值长度不一致")
    error = actual - predicted
    mse = float(np.mean(error ** 2))
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return {"mae": float(np.mean(abs(error))), "mse": mse, "rmse": mse ** 0.5,
            "r2": 1 - float(np.sum(error ** 2)) / denominator if denominator else None}

