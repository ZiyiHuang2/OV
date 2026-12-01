# C1 共享重建与独立区域命名

这两条路线有独立的执行入口，可以用同一份归档 C1 权重分别检验。报告记录基座 checkpoint、清单、样本顺序、输入尺寸、编码器权重和词表。首版读取冻结 CLIP 和 DINO 的 schema-2 C1 checkpoint。

## A · 同一组粗分数，三种空间恢复

| 实验臂 | 操作 |
| --- | --- |
| `bilinear` | 双线性上采样 C1 的粗类别分数 |
| `native_decoder` | 复用 C1 的原生引导解码器及其残差 |
| `shared_reassembly` | 从 DINO 末层特征预测二维位移，用同一局部插值权重重采样每个类别的粗分数 |

新头的位移从零初始化，初始像素分数逐位等于双线性端点。每轴最大位移默认为一个粗 patch。这个参数化让每个位置的插值仅依赖局部四邻域，同时让词表的扩展和重排直接沿用同一个采样场。训练只更新新头，使用归档 C1 的原始训练清单和类别顺序。只输出最后一轮的新头权重，评估时核验其对应的 C1 SHA-256。

三臂共用一次特征提取和同一张粗分数图。评估的 `--rotations 4` 为同权重推理，对每臂反旋转后累加像素 logits 再取类别。报告包含逐类 IoU、Seen／Held／hIoU、相对双线性修正或覆盖的像素和语义连通块数量。边界计数只考虑两个有效像素之间的真值类别过渡。原生解码器基于历史 C1 训练，重新训练的新头与它的对比是整套解码方案对比。

## B · 同一批 DINO 候选，两种 CLIP 命名决策

候选区域来自 DINO patch 网格的四邻接边。对各相似度阈值求连通块，每个阈值按面积排序，再跨阈值轮流取唯一掩膜，直到达到候选上限。CLIP 对掩膜内原生 patch 余弦分数取面积加权平均。这里复用的是掩膜内汇总语义证据的思路，区域生成器是固定的 DINO 邻接规则。

| 实验臂 | 操作 |
| --- | --- |
| `dense_c1` | 原生 C1 全图预测 |
| `dense_clip` | 原生 CLIP patch 分数的全图双线性预测 |
| `region_to_word` | 每个候选区域各选最高分的类别，经分数阈值接受 |
| `word_to_region` | 每个词检索最多若干候选区域，经同一阈值接受 |

两个区域决策共用候选与分数矩阵。重叠区域按命名分数决定像素归属，同分按候选顺序及词表顺序处理。`_pure` 将无区域覆盖记为弃权，计入真值类的假阴性。`_overlay` 将区域命名写入 C1，其他像素沿用 C1。`_clip_overlay` 将相同位置换成双线性密集 CLIP。`_patch_clip_overlay` 则沿用区域预测的 patch 到像素映射，直接写入各 patch 的 CLIP 类别。对比区域写回和后一臂可以隔离区域打分的影响。候选数、接受的区域与类别匹配数以及有效像素覆盖一并记录。默认阈值和候选预算用于首轮诊断，两种决策的实际接受覆盖可能不同。

几何诊断用真值类别的 8 连通块。逐类记录最高候选 IoU、达到 0.25 和 0.50 的数量，以及用真值连通块汇总同一 CLIP 分数时的命名正确数。每种区域决策另外统计 IoU 至少为 0.50 且接受了正确名称的连通块数量。该计数在重叠区域决定最终像素标签之前计算。真值掩膜只用于度量，Ignore 像素从几何交并集和分割计分中排除。统计单位为语义连通块。B 首轮固定单方向推理。

优先检查留出类的候选匹配比例与给定真值区域后的正确命名比例。前者低时可试更细的区域生成或更高分辨率，后者低时可试重新编码区域、调整语义读出。两者都高时，区域臂与同覆盖密集 CLIP 臂给出决定是否继续做区域决策的对照。

## 运行

从 `research/clip_dinov3` 运行，先按 [环境与数据](README.md#环境与数据) 准备依赖。对 H1、H2 分别填写各自的冻结 C1 checkpoint 和原始清单，每次写入不同目录。

```bash
common=(--checkpoint /path/to/c1/eval.pt \
        --manifest /path/to/source/manifest.json \
        --clip-weights /path/to/ViT-B-16.pt \
        --dino-weights /path/to/dinov3_vitb16_pretrain_lvd1689m.pth)

python run_c1_structure_region.py train-a "${common[@]}" \
  --epochs 3 --batch-size 4 --output /path/to/a_train
python run_c1_structure_region.py eval-a "${common[@]}" \
  --head /path/to/a_train/head.pt --rotations 1 --output /path/to/a_eval_one
python run_c1_structure_region.py eval-a "${common[@]}" \
  --head /path/to/a_train/head.pt --rotations 4 --output /path/to/a_eval_four
python run_c1_structure_region.py eval-b "${common[@]}" --output /path/to/b_eval
```

每个入口可加 `--limit 4` 做冒烟。评估报告保留该限制和 A 的训练采样上限。验证输出是 `report.json`。默认源域模式检查 checkpoint 记录的原始清单 SHA-256，确保 H1／H2 使用各自的清单。跨数据集推理使用目标清单并传 `--protocol transfer`，只计算该清单的整体与逐类 IoU，避免用类名是否重合定义目标域的 Seen／Held。公开划分对比应采用论文对应清单和计分规则。
