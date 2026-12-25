# NCCT 课程作业复现
[最终算法 notebook](NCCT_Final.ipynb) · [第九轮复现与消融](v9/README.md) · [锁定 Test 结果与 ROC](v9/test_report.md)

先读[实验报告](实验报告.md)。仓库只包含代码、汇总报告和实验方案，不分发影像、标注、逐例预测或模型。请在自己的数据和环境中从头训练后运行复核脚本。原始目录保持 Train、Test 下各有 CVST 与 PICH 两个子目录，文件按 *_ncct.nii.gz 和 *_ncct-roi.nii.gz 配对。运行位置为项目根目录。程序以金标准 ROI 为输入。

## 已完成的运行

- 2026-12-21 实验使用 Python 3.14.7、NumPy 2.5.5、SciPy 1.18.1、NiBabel 5.5.0 提取特征，本地依赖目录为 .deps。features.jsonl 的 SHA-256 为 c46f0fdd524b03e428b9fd4a459f0488df3f6a252b6668d1794dc90761165398。
- 189 代码与日志位于 $HOME/ich_course，原始副本、特征和结果位于 ${ICH_ROOT:-$HOME/ich_course}。使用已有环境 python，未修改该环境。训练依赖见 requirements.txt。
- 运行 sbatch job.sbatch cached，Slurm 112445 在 cpu 分区 node05 上完成，耗时 47 秒，日志 ich-112445.log，结果 run_112445。cached 读取已经校验的本地特征表。重跑会按新作业号生成新目录。完整模式 sbatch job.sbatch 会先检查原图哈希，再重新提取并替换特征表，请保留原始表以便逐值复验。不同版本的影像和数值库可能有细微差异。

## 本机复核与单例推理

PowerShell 中执行以下命令。推理只需要 NumPy、SciPy 和 NiBabel。linear.json 是本次锁定模型的标准化均值、尺度、系数、截距及阈值，不依赖特定版本的 scikit-learn。

~~~powershell
$env:PYTHONPATH="$PWD/.deps"
python verify.py
python predict.py run_112445/linear.json Test/CVST/001_ncct.nii.gz
~~~

verify.py 对比 202 例的概率和类别。predict.py 接受原图路径，在同目录自动寻找对应 ROI。输出第一项是预测类别，第二项始终是 CVST 的概率。类别名和文件名不作为特征。

## 从头训练

使用 Python 3.11 独立环境安装 requirements.txt。下面命令适用于本地复现。精确复用本次特征时跳过第二行。使用新的输出目录避免覆盖。

~~~bash
python -m pip install -r requirements.txt
python extract.py .
python classify.py . run_new
~~~

训练结果包括所有候选的 grid.csv、同一阈值消融 ablation.csv、模型比较 comparison.csv、训练折外预测 oof.csv、最终模型 model.joblib、测试预测 test.csv 与 metrics.json。若选中 LR，可用 python export_lr.py run_new 导出便携模型。仅加载自行生成的 joblib。课程报告中的表格取自 run_112445，重跑无需按测试分数筛选模型。


## 预训练表征与消融

详见 [NCCT 分类探索](NCCT分类探索.md)。v2/plan.md 与 v2/plan_v3.md 保留了训练前的设计。新增环境使用 Python 3.10、PyTorch 2.4.1、torchvision 0.19.1 及单独获取的 [DINOv3](https://github.com/facebookresearch/dinov3) 代码和 ViT-B/16 权重，使用时遵循相应许可。将 DINOV3_PARENT 设为 dinov3 包所在的父目录，ICH_ROOT 设为数据根目录。仓库不含权重。脚本里的历史作业号是可复核的实验标识，复跑时请将 run_112445、run_112468、run_112479 替换为自己的相应运行目录。Slurm 入口均在 v2 下执行。

本研究以课程数据和人工 ROI 为条件，测试集已参与探索，报告不可用于临床决策。

## [第四轮 DINOv3 末层微调与双视角消融](v4/README.md)

[第五轮 BrainCT-CLIP、解剖跨注意力及难负例消融](v5/README.md)

[第六轮 动态融合、概率校准与难例排序](v6/README.md)

[第七轮 Train 内嵌套验证、体积匹配和分布偏移](v7/README.md)

[第八轮 DINOv3 多层 LoRA、体积条件对比与 Group DRO](v8/README.md)
