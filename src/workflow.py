"""实验和界面共用的训练、预测与异常值处理流程。"""
import numpy as np
from .data_loader import prepare, add_outliers, sample_rows, split_rows, SEED
from .linear_regression import LinearRegressionGD
from .metrics import regression_metrics


def filter_outliers(train):
    """一次训练残差MAD筛选；阈值预设，不访问测试集或人工标记。"""
    x, y, _, _, _ = prepare(train, [])
    preliminary = LinearRegressionGD().fit(x, y)
    residual = y - preliminary.predict(x)
    middle = float(np.median(residual))
    mad = float(np.median(abs(residual - middle)))
    cutoff = max(10.0, 3.5 * 1.4826 * mad)
    keep = abs(residual - middle) <= cutoff
    kept = [dict(r) for r, ok in zip(train, keep) if ok]
    removed = [r["id"] for r, ok in zip(train, keep) if not ok]
    if len(kept) < 2:
        raise ValueError("异常筛选后训练样本不足")
    return kept, {"median_residual": middle, "mad": mad, "cutoff": cutoff, "removed_ids": removed}


def run_condition(rows, count=23, condition="baseline", seed=SEED, rate=0.18, steps=200):
    """在共同教师测试集上评估一个条件，所有预处理只拟合训练数据。"""
    if condition not in ("baseline", "added", "filtered", "source_typo"):
        raise ValueError("未知实验条件")
    train, test = split_rows(rows, keep_typo=condition == "source_typo")
    train = sample_rows(train, count, seed)
    if condition in ("added", "filtered"):
        train = add_outliers(train)
    screening = None
    if condition == "filtered":
        train, screening = filter_outliers(train)
    x, y, tx, ty, fill = prepare(train, test)
    model = LinearRegressionGD(rate, steps).fit(x, y)
    pred = model.predict(tx)
    return {"model": model, "train": train, "test": test, "x": x, "y": y,
            "test_x": tx, "test_y": ty, "predictions": pred, "fill": fill,
            "metrics": regression_metrics(ty, pred), "screening": screening}

