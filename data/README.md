# 数据来源与使用

来源：[教师 data.json](https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json)，2026-12-08 下载。`houses.json` 是其中 `houses` 列表的原样数值提取，仅改 JSON 排版，不修改记录、顺序或划分。来源完整 JSON、ZIP 和工程保存在本地 references/，不重复上传。

30条自编/生成教学数据，不是真实成交数据。字段：area（㎡）、price（万元）、split（train/test）、可选 typo（预标记录入错误）。原始训练24条、测试6条；来源行号从0开始，第8条面积缺失，第17条为104.2㎡/610万元且typo=true。默认排除第17条，训练23条，缺失面积用当前训练子集的中位数填补。

下载工程根目录包含 Apache-2.0 LICENSE，范围未另行排除 data.json；据该工程许可再分发所需数据摘录，保留全文于 LICENSE-course.txt。未发现单独的数据许可或额外限制，未据此声称取得真实房产数据权利。完整来源数据SHA256：`dffe916b82ccea78f6a7233610bced009410e2bd965a04023342de7a903a2f2f`。

人工拓展异常点由 src/data_loader.py 动态生成：140㎡/650万元、150㎡/700万元，id=-1/-2，synthetic=true；不写回原文件。所有实验继续使用教师固定6条留出记录。
