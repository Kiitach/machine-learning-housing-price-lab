# 基于线性回归的房价预测与模型性能分析

人工智能导论机器学习实验：用 NumPy 自行实现批量梯度下降，通过面积预测教学房价，观察训练规模、异常值、学习率与模型表现的关系。没有调用现成回归模型代替核心实现，不使用神经网络或外部AI API。

## 数据与参考来源

[教师实验网站](https://relumeow.top/AIIntroduceCourse/ch5-ml/index.html) / [原始数据](https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json) / [离线工程](https://relumeow.top/AIIntroduceCourse/ch5-ml/downloads/machine-learning-lab.zip)。

30条合成或自编的房价教学记录：24条来源训练、6条来源测试。默认排除教师明确标注的1条录入错误，得到23条训练；另1条缺失面积只按当前训练子集中位数填补。单位为㎡、万元。完整源文件留在本地参考目录，仓库只包含必要的 houses 摘录和原工程 Apache-2.0 许可副本，详见 [数据说明](data/README.md) 与 [参考归属](references/README.md)。

教师贡献为场景、数据、划分与梯度下降训练思想。新增实现包括模块化算法、MAE/RMSE、原单位参数、输入验证、重复抽样、训练MAD筛选、学习率对比、自动实验、测试和Streamlit界面。完整教师工程未作为本人成果提交。

## 环境与启动

Python 3.12或以上；实际验证为Python 3.14.10，Windows，NumPy 2.5.5、Matplotlib 3.11.2、Streamlit 1.68.0。Matplotlib在Windows优先使用微软雅黑/黑体；其他系统需要可用的中文字体。

在项目根目录执行，Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments\run_experiments.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8514
```

浏览器打开 [本地实验界面](http://127.0.0.1:8514)。独立核心调用：

```python
from src.linear_regression import LinearRegressionGD
model = LinearRegressionGD(rate=0.18, steps=200).fit([1, 2, 3], [5, 8, 11])
print(model.w, model.b, model.predict(4))  # 约3、2、14
```

Linux/macOS可使用 `.venv/bin/python` 和 `/` 路径，尚未在这些系统实测。核心不依赖Streamlit，界面及图表依赖requirements中的包。没有写死本机绝对路径。

## 算法与实验复现

模型 `ŷ=wx+b`。训练将面积按训练统计量标准化、价格除以100，最小化MSE/2。每步用旧参数计算两个梯度再同时更新，最后还原到原单位。评估MAE、MSE、RMSE、R²；常数目标的R²为None。相同面积、非有限值、空数组、样本不足等会报清晰错误。

运行 `python experiments/run_experiments.py` 自动执行99组条件：

1. 基准：23条训练、固定教师6条测试，η=0.18、200步。
2. 规模：6、12、23条，各30次，种子20261208至20261237；小子集嵌套，所有组共用测试集。全量23条的重复组相同，标准差接近零不代表独立证据。
3. 异常值：基准、加入2条人工高价记录、加入后训练残差MAD筛选；另单列保留教师原typo条件。新增点为140㎡/650万元、150㎡/700万元，禁止覆盖原始数据。
4. 学习率：0.01、0.05、0.18、0.6，固定200步并保存完整训练损失。

筛选从初步拟合的训练残差计算中位数和MAD，阈值预设 `max(10万元, 3.5×1.4826×MAD)`，只筛一次再重训，不访问测试标签或synthetic标记。加入异常值也会改变按训练规则重估的填补中位数，因此这是完整流程比较。该筛选对高污染、高杠杆及稀有合法样本可能失效，不保证恢复基准。

## 主要实际结果

基准模型：`ŷ = 2.159359 × 面积 + 22.825879`，100㎡预测238.76万元，120㎡预测281.95万元。独立 `numpy.linalg.lstsq` 参数最大差 `1.42e-13`。

| 条件 | MAE（万元） | RMSE（万元） | R² |
|---|---:|---:|---:|
| 基准23条训练 | 5.4339 | 6.8239 | 0.992752 |
| 加入人工异常值 | 27.8778 | 32.3719 | 0.836892 |
| 加入后MAD筛选 | 5.4339 | 6.8239 | 0.992752 |

6/12/23条训练组的平均RMSE为10.5857/8.6978/6.8239万元。学习率0.01在200步内未充分收敛，RMSE34.2122；0.05/0.18/0.6分别为6.8275/6.8239/6.8239。不能把R²当作预测正确率，有限教学样本结果不能推广到真实房市。

原始数字见 [逐次结果](results/raw_results.csv)、[汇总](results/summary_results.csv)、[参数](results/model_parameters.json)、[逐条预测](results/test_predictions.csv)、[划分清单](results/split_manifest.json)和[损失轨迹](results/loss_history.csv)。31项unittest实际通过，见 [测试输出](verification/test_results.txt)。

## 实际运行截图与实验图表

![主界面与拟合](report/assets/screenshots/01_main.png)

![120㎡预测](report/assets/screenshots/02_prediction.png)

![加入人工异常值](report/assets/screenshots/03_outliers.png)

![异常值拟合对比](results/figures/03_outlier_comparison.png)

另外保留筛选后真实界面截图，以及训练规模、收敛和残差图，详见 [截图目录](report/assets/screenshots) / [图表目录](results/figures)。

## 项目结构

```text
src/                 核心算法、数据读取、指标、流程与绘图
app.py               Streamlit交互界面
data/                必要教学数据、来源说明与许可副本
experiments/         自动实验脚本
tests/               unittest及Streamlit AppTest
results/             原始/汇总结果、数据审计、参数与5张图表
report/              去身份报告与图片；正式身份版只保留本地
references/          来源与归属说明；完整参考工程只保留本地
verification/        网站观察、课程映射、测试与交付核验
```

报告见 [实验报告（去身份版）](report/实验报告_公开版.md)。本地正式身份报告不进入Git历史。仓库经明确授权转为公开，2026-12-08已核验未登录浏览器可访问，README中的4张图片实际加载成功。

## 教学用途与局限

本项目使用教学数据，仅用于展示线性回归算法及其预测机制，不用于真实房产估价或交易决策。仅面积一个特征，不能解释地段、楼龄、装修及非线性因素；测试集只有6条，不能形成总体统计结论。测试集不用于训练及清洗选参；多次展示固定测试分数也不等同于新的独立验证。AI助手执行资料阅读、编程、实验、截图和报告整理，不把这些经历描述为学生亲自操作或已掌握全部知识。
