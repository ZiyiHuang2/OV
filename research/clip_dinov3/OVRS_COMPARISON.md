# 用 OVRS 做 iSAID 配对比较

`run_ovrs.py` 在独立的 OVRS 环境运行作者公开的四向匹配与尺度感知解码，复用 C-series 审计过的 iSAID 原始清单。支持全词表、H1 与 H2。H1 留出 storage tank、tennis court、bridge，H2 留出 plane、basketball court、roundabout。留类训练使用 12 个类别、原验证掩膜和 15 类推理词表。报告采用与 C-series 一致的混淆矩阵方向、指标和有序样本哈希。评估固定训练终点与完整 6,363 张 Val。

## 准备上游环境

按 [OVRS 依赖说明](https://github.com/caoql98/OVRS/blob/aacbb104d3c6d31c311c58725be1c6a010d5421a/INSTALL.md) 准备 Python 3.10 或更新版本及可用的 Detectron2、CUDA 环境。需要一个独立的 OVRS checkout 和 C-series 使用的 OpenAI CLIP ViT-B/16 初始化权重。启动器校验权重哈希并传给 OVRS。

在本仓库根目录执行一次以下命令。`upstream` 可以改成服务器上合适的路径。

```bash
upstream="$PWD/../upstream-ovrs"
git clone https://github.com/caoql98/OVRS.git "$upstream"
git -C "$upstream" checkout --detach aacbb104d3c6d31c311c58725be1c6a010d5421a
git -C "$upstream" apply --unidiff-zero "$PWD/research/clip_dinov3/upstream_patches/ovrs_isaid.patch"
```

该补丁建立公开仓库中 `*_ours` 模型、head、predictor 与 aggregator 的入口链，并让 BCE 仅计算标签有效的像素。上游 BCE 会把 255 像素作为所有类别的负例。修补后，原背景与留出类别重映射的像素都被排除。更新步数照常计入，全 ignore 的 batch 产生零分割损失。

## 先跑 H1

把下面的 `manifest` 和 `clip_weights` 改为服务器上现有 C-series 文件。使用原始的全词表 iSAID manifest，启动器会生成并核验 H1/H2 的训练掩膜。每组使用单独的输出目录。

```bash
manifest=/path/to/isaid/manifest.json
clip_weights=/path/to/ViT-B-16.pt
args=(--upstream "$upstream" --manifest "$manifest" --clip-weights "$clip_weights"
      --split H1 --clip-mode frozen --batch-size 4 --epochs 15 --seed 42
      --output "$PWD/output/ovrs_isaid_h1_frozen_s42")
CUDA_VISIBLE_DEVICES=0 python research/clip_dinov3/run_ovrs.py train "${args[@]}"
CUDA_VISIBLE_DEVICES=0 python research/clip_dinov3/run_ovrs.py eval "${args[@]}"
```

- **冻结对照**使用 `--clip-mode frozen`。batch 4 下，15 次训练集等量采样为 67,785 个更新。OVRS 保留自己的采样器、增强、优化器和 BCE，匹配的是样本预算，实际更新数取决于 batch size。
- **主干微调对照**使用 `--clip-mode attention`，另建输出目录。相同采样预算可用于比较冻结与微调，另可加 `--updates 100000` 复用论文报告的更新预算。两者均采用这里的掩膜语义和固定独立验证口径。
- 将 `--split H1` 和输出目录改为 `H2` 或 `full`，即可开展其他两组。中断后，沿用原参数调用 `train --resume`，启动器会检查协议和检查点。`eval` 要用与训练相同的参数。它写出 `report.json`，其中 `unseen_miou` 对应 held mIoU，`harmonic_iou` 对应 hIoU。训练端只载入 seen 文本，评估端才载入完整词表。

用 `sample_ids_sha256` 与 C0/B0/C1 的完整 Val 报告检查样本顺序。`training_protocol.json` 和 `training_complete.json` 记录训练设置、上游源码差异摘要和最终权重校验信息。

每 5,000 步保存一次恢复快照，一份新快照写完后替换上一份。续跑时把上次恢复点也纳入滚动保留。固定终点权重写完、校验摘要入档且 `last_checkpoint` 指向它之后，清理该次运行跟踪的中间快照。磁盘应容纳上一份恢复快照和新写入文件同时存在的峰值。历史未纳入跟踪的文件继续由原运行管理。
