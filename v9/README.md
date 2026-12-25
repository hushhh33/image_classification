# 第九轮 · 双尺度病灶与全卷联合分类

[最终 notebook](../NCCT_Final.ipynb) · [训练前方案](plan.md) · [嵌套消融](results.md) · [锁定模型 Test 复评](test_report.md)

开发期冻结 Test，采用外五折、内四折选择结构、融合比例和阈值。最终 G0.25 由增强 LR 和双尺度局部加全卷的 3D CNN 组成。锁定后使用历史 Test 评估一次，准确率 87.62%，召回 69.23%，特异度 94.00%，ROC AUC 0.8973。该数据在较早轮次曾用于探索。

![混淆矩阵及 ROC](NCCT_Test_ROC.png)

## 复现

使用 Linux、Python 3.10 和本目录 requirements.txt 的依赖。用 `python reproduce.py /path/to/Train /path/to/new_output` 从 200 个原始 Train 病例重训。目标目录须尚不存在，文件系统须支持目录符号链接。旧作业号只用于对应历史实验。训练入口只处理 Train。新权重只用于自有授权数据，可用 `python predict.py /path/to/new_output/run_2 /path/to/case_ncct.nii.gz` 推理，须提供配对 ROI。

evaluate_locked.py 归档了本次单次测试逻辑，验证私有权重与配置的原始哈希，未接入重训或 notebook 默认运行。公开仓库没有私有模型、原始影像或逐例预测。test_summary.json 仅包含指标及 ROC 折点的假阳性、真阳性累计数。plot_test.py 可用 Pillow 重绘，非 Windows 系统请设置 CJK_REGULAR 和 CJK_BOLD 两个中文字体路径。
