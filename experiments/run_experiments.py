"""固定教师测试集，自动保存训练规模、异常值和学习率实验。"""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import importlib.metadata
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import DATA_PATH, SEED, load_houses, split_rows
from src.workflow import run_condition
from src.plotting import fit_figure, plt


def save_csv(path, rows):
    """UTF-8 CSV 结果，可被电子表格软件直接读取。"""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """运行全部条件，不使用测试标签选择训练或清洗超参数。"""
    out = ROOT / "results"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = load_houses()
    before = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    raw, manifests, conditions = [], [], {}

    def record(group, name, count=23, repeat=0, rate=.18, steps=200):
        mode = name if group == "outliers" else "baseline"
        result = run_condition(rows, count, mode, SEED + repeat, rate, steps)
        model = result["model"]
        raw.append({"experiment": group, "condition": name, "repeat": repeat,
                    "seed": SEED + repeat, "requested_n": count, "train_n": len(result["train"]),
                    "test_n": len(result["test"]), "rate": rate, "steps": steps,
                    "w": model.w, "b": model.b, **result["metrics"],
                    "train_mse": model.loss[-1] * 10000})
        manifests.append({"experiment": group, "condition": name, "repeat": repeat,
                          "train_ids": [r["id"] for r in result["train"]],
                          "test_ids": [r["id"] for r in result["test"]],
                          "imputation_median": result["fill"], "center": model.center,
                          "scale": model.scale, "screening": result["screening"]})
        return result

    base = record("baseline", "baseline")
    for n in (6, 12, 23):
        for repeat in range(30):
            record("sample_size", str(n), n, repeat)
    for name in ("baseline", "added", "filtered", "source_typo"):
        conditions[name] = record("outliers", name, 24 if name == "source_typo" else 23)
    rates = {}
    for rate in (.01, .05, .18, .6):
        rates[rate] = record("learning_rate", str(rate), rate=rate)
    save_csv(out / "raw_results.csv", raw)
    summary = []
    for group, name in sorted({(r["experiment"], r["condition"]) for r in raw}):
        subset = [r for r in raw if r["experiment"] == group and r["condition"] == name]
        row = {"experiment": group, "condition": name, "runs": len(subset), "train_n": subset[0]["train_n"]}
        for key in ("w", "b", "mae", "mse", "rmse", "r2"):
            values = [r[key] for r in subset]
            row[key + "_mean"] = float(np.mean(values))
            row[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    save_csv(out / "summary_results.csv", summary)
    save_csv(out / "test_predictions.csv", [{"id": row["id"], "area": float(x), "actual": float(y),
              "predicted": float(p), "residual_actual_minus_predicted": float(y-p)}
              for row, x, y, p in zip(base["test"], base["test_x"], base["test_y"], base["predictions"])])
    save_csv(out / "loss_history.csv", [{"rate": rate, "iteration": i, "scaled_mse": loss,
              "mse_wan_squared": loss * 10000} for rate, result in rates.items()
              for i, loss in enumerate(result["model"].loss)])
    reference = np.linalg.lstsq(np.column_stack((base["x"], np.ones(len(base["x"])))), base["y"], rcond=None)[0]
    parameters = {"seed": SEED, "rate": .18, "steps": 200, "w": base["model"].w,
                  "b": base["model"].b, "metrics": base["metrics"], "train_n": 23, "test_n": 6,
                  "predict_100": base["model"].predict(100), "predict_120": base["model"].predict(120),
                  "lstsq_w": float(reference[0]), "lstsq_b": float(reference[1]),
                  "max_parameter_difference": float(np.max(abs(reference-[base["model"].w,base["model"].b]))),
                  "artificial_outliers": [{"area":140,"price":650},{"area":150,"price":700}],
                  "screening": conditions["filtered"]["screening"]}
    (out / "model_parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "split_manifest.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = {"raw_n":len(rows), "source_train_n":24, "source_test_n":6,
             "missing_area_ids":[r["id"] for r in rows if r["area"] is None],
             "source_typo_ids":[r["id"] for r in rows if r.get("typo")], "data_sha256":before,
             "data_unchanged":before == hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
             "python":platform.python_version(),
             "packages":{p:importlib.metadata.version(p) for p in ("numpy","matplotlib","streamlit")}}
    (out / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    fig = fit_figure(base, "教师房价教学数据：23条训练 / 6条测试")
    fig.savefig(figures / "01_baseline_fit.png", dpi=170); plt.close(fig)
    sizes = sorted([r for r in summary if r["experiment"] == "sample_size"], key=lambda r:r["train_n"])
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
    for ax, metric, label in zip(axes, ("rmse", "w"), ("测试 RMSE（万元）", "斜率（万元/㎡）")):
        ax.errorbar([r["train_n"] for r in sizes], [r[metric+"_mean"] for r in sizes],
                    yerr=[r[metric+"_std"] for r in sizes], fmt="o-", capsize=5)
        ax.set(xlabel="训练样本数", ylabel=label, xticks=[6,12,23]); ax.grid(alpha=.2)
    fig.suptitle("共同6条测试集，30次抽样：均值 ± 样本标准差")
    fig.savefig(figures / "02_sample_size.png", dpi=170); plt.close(fig)
    fig = fit_figure(conditions["added"], "人工异常值使拟合直线偏移", baseline=base)
    ax=fig.axes[0]; grid=np.linspace(30,165,160)
    ax.plot(grid,conditions["filtered"]["model"].predict(grid),":",color="#a351a6",linewidth=2.5,label="MAD筛选后")
    ax.legend(fontsize=9)
    fig.savefig(figures / "03_outlier_comparison.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for rate,result in rates.items(): ax.semilogy(result["model"].loss, label=f"η={rate}")
    ax.set(xlabel="梯度更新次数",ylabel="训练 MSE（价格除以100后）",title="固定训练数据的学习率与收敛")
    ax.legend(); ax.grid(alpha=.2)
    fig.savefig(figures / "04_convergence.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    residual=base["test_y"]-base["predictions"]
    axes[0].scatter(base["test_x"],residual); axes[0].axhline(0,color="gray",linestyle="--")
    axes[0].set(xlabel="测试面积（㎡）",ylabel="真实值 − 预测值（万元）",title="留出集残差")
    axes[1].scatter(base["test_y"],base["predictions"]); axes[1].plot([100,350],[100,350],"--",color="gray")
    axes[1].set(xlabel="真实房价（万元）",ylabel="预测房价（万元）",title="真实值与预测值")
    fig.suptitle("仅6条留出样本，不能推断总体误差规律")
    fig.savefig(figures / "05_residuals.png",dpi=170); plt.close(fig)
    print(json.dumps(parameters,ensure_ascii=False,indent=2))
    print(f"Saved {len(raw)} runs, {len(summary)} summary rows, 5 figures; data unchanged={audit['data_unchanged']}")


if __name__ == "__main__":
    main()

