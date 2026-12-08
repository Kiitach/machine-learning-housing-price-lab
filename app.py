"""Streamlit 房价教学实验界面：与批量实验复用相同流程。"""
import pandas as pd
import streamlit as st
from src.data_loader import load_houses, SEED, ROOT
from src.workflow import run_condition
from src.plotting import fit_figure, plt

st.set_page_config(page_title="线性回归 · 房价预测实验", layout="wide", initial_sidebar_state="expanded")
st.title("线性回归房价预测实验")
st.caption("人工智能导论 · 梯度下降与模型性能分析")
st.info("本项目使用教学数据，仅用于展示线性回归算法及其预测机制，不用于真实房产估价或交易决策。")
rows = load_houses()
with st.sidebar:
    st.header("实验参数")
    count = st.slider("训练样本数", 6, 23, 23)
    rate = st.select_slider("学习率", options=[.01,.05,.18,.6], value=.18)
    steps = st.slider("梯度更新次数", 1, 200, 200)
    added = st.checkbox("加入人工异常值", value=False)
    filtered = st.checkbox("启用训练残差 MAD 筛选", value=False, disabled=not added)
    st.caption(f"固定随机种子：{SEED}\n\n共同测试集：教师预定义的6条记录。")
    st.caption("原始训练集中已标记的录入错误按教师规则排除；缺失面积仅用当前训练子集中位数填补。")
mode = "filtered" if added and filtered else "added" if added else "baseline"
result = run_condition(rows, count, mode, rate=rate, steps=steps)
baseline = run_condition(rows, count, rate=rate, steps=steps)
left,right = st.columns([2.5,1])
with left:
    st.subheader("教学数据与拟合直线")
    fig = fit_figure(result, "当前实验：面积与房价", baseline if added else None)
    st.pyplot(fig, width="stretch"); plt.close(fig)
with right:
    st.subheader("输入面积并预测")
    area = st.number_input("房屋面积（㎡）", min_value=1.0,max_value=300.0,value=100.0,step=5.0)
    prediction = result["model"].predict(area)
    st.metric("预测房价（万元）", f"{prediction:.2f}")
    st.write(f"**斜率 w：** {result['model'].w:.6f} 万元/㎡")
    st.write(f"**截距 b：** {result['model'].b:.6f} 万元")
    st.caption(f"实际训练 {len(result['train'])} 条 · 测试 6 条\n\n面积填补值：{result['fill']:.2f} ㎡")
    if area < min(result["x"]) or area > max(result["x"]):
        st.warning("输入超出当前训练面积范围，属于外推，可信程度有限。")
st.subheader("共同测试集评价")
for col,key,label in zip(st.columns(4),("mae","mse","rmse","r2"),("MAE（万元）","MSE（万元²）","RMSE（万元）","R²")):
    col.metric(label,f"{result['metrics'][key]:.4f}")
st.subheader("实验条件对比")
comparisons=[]
for label,condition in (("原始训练（按教师规则清理）","baseline"),("加入2条人工异常值","added"),("加入后MAD筛选","filtered")):
    r=run_condition(rows,count,condition,rate=rate,steps=steps)
    comparisons.append({"条件":label,"训练数":len(r["train"]),"w":r["model"].w,"b":r["model"].b,**r["metrics"]})
st.dataframe(pd.DataFrame(comparisons),hide_index=True,width="stretch")
st.caption("人工异常点固定为140㎡/650万元和150㎡/700万元；MAD阈值=max(10万元, 3.5×1.4826×训练残差MAD)。不根据测试标签选阈值。")
if result["screening"]:
    st.json(result["screening"],expanded=False)
with st.expander("查看全部原始教学数据（未覆盖源文件）"):
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
with st.expander("查看当前测试集逐条预测"):
    st.dataframe(pd.DataFrame({"面积（㎡）":result["test_x"],"实际（万元）":result["test_y"],"预测（万元）":result["predictions"]}),hide_index=True)
with st.expander("查看自动实验结果与收敛图"):
    summary=ROOT/"results/summary_results.csv"
    if summary.exists():
        st.dataframe(pd.read_csv(summary),hide_index=True)
        st.image(str(ROOT/"results/figures/04_convergence.png"))
    else:
        st.write("运行 python experiments/run_experiments.py 生成结果。")

