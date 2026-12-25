# 第八轮 · DINOv3 双层 LoRA、对称性与困难组学习

[预注册](plan.md) · [完整消融](results.md)

使用 V7 的 Train 专用缓存，将 encode.py 中 run_113204 换成实际提取目录。设置 ICH_ROOT 和 DINOV3_PARENT（包含 dinov3 包的目录），按 [DINOv3](https://github.com/facebookresearch/dinov3) 许可自备 ViT-B/16 权重放入 encode.py 指定的 torch 缓存。环境沿用 V7 加 PyTorch 2.4.1、torchvision 0.19.1。在 v8 中先 sbatch job.sh encode.py，再 sbatch job.sh fit.py 编码作业号。运行 python audit.py 训练结果目录 复核。

仅使用 Train。历史 Test 已影响研究假设。未随代码发布数据、逐例预测和权重。
