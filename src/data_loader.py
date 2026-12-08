"""保留原始记录和教师预定义划分；填补参数只来自当前训练子集。"""
import json
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "houses.json"
SEED = 20261208


def load_houses(path=DATA_PATH):
    """读取本地教学记录，允许面积缺失，不静默接受其他非法字段。"""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("数据必须是非空记录列表")
    for row in rows:
        if not isinstance(row, dict) or row.get("split") not in ("train", "test"):
            raise ValueError("记录缺少合法划分")
        for key in ("area", "price"):
            value = row.get(key)
            if key == "area" and key in row and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须是正有限数值")
    return [dict(row, id=i) for i, row in enumerate(rows)]


def split_rows(rows, keep_typo=False):
    """复制并沿用教师划分；默认排除训练集预先标记的录入错误。"""
    train = [dict(r) for r in rows if r["split"] == "train" and (keep_typo or not r.get("typo"))]
    test = [dict(r) for r in rows if r["split"] == "test"]
    if len(train) < 2 or not test:
        raise ValueError("训练或测试样本不足")
    return train, test


def sample_rows(train, count, seed=SEED):
    """固定种子生成嵌套随机子集；全部样本时保留来源顺序。"""
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= len(train):
        raise ValueError("训练样本数超出范围")
    order = list(train)
    if count != len(train):
        random.Random(seed).shuffle(order)
    return [dict(r) for r in order[:count]]


def prepare(train, test):
    """当前训练子集中位数填补训练及测试；不读取测试价格估计参数。"""
    areas = [r["area"] for r in train if r["area"] is not None]
    if not areas:
        raise ValueError("训练面积全部缺失")
    fill = float(np.median(areas))
    def arrays(rows):
        return (np.array([fill if r["area"] is None else r["area"] for r in rows], dtype=float),
                np.array([r["price"] for r in rows], dtype=float))
    return *arrays(train), *arrays(test), fill


def add_outliers(train):
    """人工垂直异常点：140㎡/650万元、150㎡/700万元；不改来源。"""
    return [dict(r) for r in train] + [
        {"id": -1, "area": 140.0, "price": 650.0, "split": "train", "synthetic": True},
        {"id": -2, "area": 150.0, "price": 700.0, "split": "train", "synthetic": True}]

