# NCCT 课程作业复现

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

