"""共享绘图样式，明确区分训练与留出样本。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def fit_figure(result, title="房价教学数据与线性拟合", baseline=None, area=None):
    """绘制当前训练、共同测试集及真实计算的直线。"""
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.scatter(result["x"], result["y"], c="#2365b4", label="当前训练样本", s=30)
    ax.scatter(result["test_x"], result["test_y"], facecolors="none", edgecolors="#d17a28", label="共同测试样本", s=65)
    grid = np.linspace(30, 165, 160)
    ax.plot(grid, result["model"].predict(grid), c="#16816a", label="当前拟合")
    if baseline is not None:
        ax.plot(grid, baseline["model"].predict(grid), "--", color="#667085", label="基准拟合")
    artificial = [r for r in result["train"] if r.get("synthetic")]
    if artificial:
        ax.scatter([r["area"] for r in artificial], [r["price"] for r in artificial], marker="x", s=90, color="#d34545", label="人工异常值")
    if area is not None:
        ax.scatter([area], [result["model"].predict(area)], marker="*", s=130, color="#9d55ad", label="输入面积预测")
    ax.set(xlabel="房屋面积（㎡）", ylabel="房价（万元）", title=title)
    ax.grid(alpha=.16)
    ax.legend(loc="upper left", fontsize=9)
    return fig
