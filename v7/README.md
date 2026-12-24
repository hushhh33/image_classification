# 第七轮 · Train 内嵌套验证和压力测试

[预注册](plan.md) · [消融与结论](results.md)

设置 ICH_ROOT 指向含 Train/CVST 与 Train/PICH 的数据根目录。环境为 Python 3.10、NumPy 1.26.4、SciPy 1.14.1、scikit-learn 1.5.2、nibabel 5.3.2、joblib。按集群配置修改 job.sh 分区。进入 v7 后运行 sbatch job.sh prepare.py，完成后运行 sbatch -c 1 --mem=4G job.sh evaluate.py 提取作业号。运行 python coverage.py "$ICH_ROOT/run_评估作业号" 复核。历史编号仅供对应结果。

第一次 MLP 训练出现 39 次迭代上限警告，正式版本提高求解器迭代与调用上限，主流程预测不变。仓库只含最终脚本及汇总。历史 Test 已参与前轮探索，本轮未使用 Test。内部交叉验证无法代表外院表现。
