# OV NextGen KE v1.3 · 空间算子选择与细节修正

## 研究决策

建议先在真实源数据上预检 X0、XQ、XQ-A。先看显式比较锚点能否改善边界，再检验局部细节修正能否改善缺少纯锚点的小目标。XL 和 XP 保留为备选方案。XQ-R 用于揭示明暗依赖，值得在决定采用 XQ-A 后作为机制消融。不要将合成实验的排序当作真实 mIoU 排名。

实现基于 ZiyiHuang2/OV 的 f6d170c，保持 DINO.txt L/16 冻结、E 的语义适配器、24×24 锚点和 96×96 传播网格。所有 X 组使用 logits 传播与双线性末端插值，默认计算 CE 加按类平均的独立 BCE。未开启 KD、显式空间损失或停止梯度。所有新模块都使用 PyTorch 原生算子。

## 一、探索如何改变模型

[LSKNet 代码](https://github.com/zcablii/LSKNet/blob/main/mmrotate/models/backbones/lsknet.py) 用空间选择扩大有效上下文。[SAPA 论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/83ccb398f3ce9c4d137011f36a03c7d4-Abstract.html) 与 [后续工作](https://arxiv.org/abs/2307.08198) 讨论高、低分辨率位置间的相似性。[DySample 代码](https://github.com/tiny-smart/dysample/blob/main/dysample.py) 直接学习连续采样坐标。这三个设计分别回答“看多大范围”“如何比较候选”和“从哪里采样”。本版只取机制做受控改写，未加载这些方法的权重，也没有复现它们的完整模型。

### 共同起点

第 12、18 层视觉特征拼接后经 1×1 卷积和 PixelShuffle，得到每个细网格位置的 8 维表示。拼接缩放后的 RGB 和 2 个子位置坐标，经共享形式的 3×3 卷积得到 32 通道。各模型独立训练。每次重新初始化使用相同种子，语义主干和共享形状的前层对齐。

所有 X 组初始权重都等于 95% 像素中心对齐的双线性核加 5% 合法邻居均匀核。E01-G 保留随机输出投影，X0 将其归零。XQ 的 Query 初始为零，Key 保持随机，避免双方初始梯度同时为零。模块起始输出一致，不代表优化速度一致。

| 配置 | 可训练参数 | 主要变化 | 失败的可能原因 |
|---|---:|---|---|
| X0 | 1,859,502 | 共享位置特征经 3×3 卷积产生九个空间权重的修正项 | 缺少对候选锚点的直接比较 |
| XL | 1,862,008 | 5×5 深度卷积串联膨胀率 3 的 7×7 深度卷积，对两路响应做逐位置选择 | 上下文可能引入无关地物，候选范围仍为九邻域 |
| XQ | 1,857,925 | 细位置查询与九个粗锚点的键逐一匹配 | 键来自同一条结构分支，容易共享错误 |
| XP | 1,857,479 | 预测二维连续偏移，限制在每轴半个粗网格内 | 一个点很难同时表达多个分离区域 |
| XQ-R | 1,881,221 | 在 XQ 上加入局部有符号 RGB 变化产生的文本相关修正 | 可能依赖前景明、背景暗等外观规律 |
| XQ-A | 1,881,221 | 与 XQ-R 同参数量，只将局部高通分量改为绝对值 | 抹去有用的亮暗方向，也可能放大纹理噪声 |

XQ 将每个细位置映射成 16 维 Query。对应 4×4 特征先平均，再投影为归一化的 16 维 Key。按位置计算 Query 与九个 Key 的内积，加上几何先验的对数，屏蔽越界项后做 softmax。实现按粗网格批量相乘，不构造每个类别的注意力矩阵。Query 未归一化，因此其模长影响对几何先验的修正强度。这里的细网格 Query 来自重排结构与 RGB，不能称作原生高分辨率 DINO 特征。

XP 的位置为标准双线性位置加 0.5×tanh(偏移)。子位置距锚点中心最多 3/8 格，因此每轴最多跨 7/8 格，九个邻居足够。用显式局部权重表示边界截断的双线性采样，保留 5% 均匀分量。其余算子的 5% 只属于初始先验，训练后仍允许改变。测试对照了 grid_sample 的输出、输入梯度和偏移梯度。XP 是有界点采样对照，不能等同于完整的 DySample。

### 为什么要单独设计修正路径

对固定类别，非负且和为 1 的空间权重只能在候选分数的最小值和最大值之间插值。若九个分数相同，卷积、注意力与采样偏移都会得到相同结果。这个约束针对单视图、固定输入分数。端到端训练仍然可以改变粗分数，局部裁剪也可能看到更多细节。

XQ-R 与 XQ-A 先把 RGB 对齐到骨干输入，减去每个 16×16 块的均值。XQ-R 保留符号，XQ-A 取幅度。4×4 像素重排为 48 通道，经一层 3×3 卷积和 GELU 压到 16 通道，与文本投影相乘，除以 4 后经 tanh 得到修正。每个 4×4 子网格再减去自身均值，加入 XQ 的传播分数。文本投影零初始化，新分支起步时不改变 XQ。

修正值绝对值不超过 2，零均值只在最终插值前、各自锚点的 4×4 网格内成立。它可以突破局部候选分数范围，但不能保证目标出现，也不能恢复彻底缺失的语义。只有 XQ-A 的细节分支对整体明暗反转近似不变，其他视觉分支仍会变化。文本相关修正可能重新引入源域偏差，必须看留出类和缺席误报。

## 二、真实训练前完成的两项探索

### 标注几何

使用 384×384 合成掩码和 0.75 纯度阈值。10×10 小块在 96×96 网格上有 4 个前景中心，细斜线 |x−y|<4 有 96 个，两者均无合格同类邻居。较宽斜线 |x−y|<17 有 844 个中心，384 个中心自身合格，加入周围邻居后 844 个都有候选。结果说明邻域扩大在部分形状上有帮助。纯度针对显式空间监督，不能代表冻结特征里有多少语义。

support_probe.py 可用实际源训练集复测。统计每个类别在全图和裁剪下的采样数、中心命中率、九邻居支持率和可判别率。max_mass_point 是在已知标注时有界采样对同类锚点可分配质量的理论上确界，max_mass_flexible 是任意非负归一核的上确界。limited_at_half 统计后者能达 0.5 而前者达不到的中心数。这些是几何诊断，不是预测概率或性能上限。

### 三种子合成边界重建

用 96×96 合成图生成直边和宽约 6 像素的细带。模拟编码器，固定粗分数为真值在 6×6 网格内的面积占比线性变换。每个配置训练三次，每次 60 步，种子 11、29、47，每批 4 张，用均方误差恢复 24×24 连续分数。每类形状评估 32 张，反转 RGB 时粗分数保持不变。真实模型的粗分数也可能随对比变化，此处刻意隔离空间读出。圆环在第一轮发现明暗依赖后追加，未用于训练。XQ-A 是看到第一轮结果后设计的探索性候选。

下表为三种子平均边界区域 MAE，越低越好。目标分数范围为 −1 到 1。合成边界区域定义为 3×3 邻域中连续真值不恒定的位置。固定双线性只用粗分数，不受 RGB 反转影响。

| 算子 | 直边 | 反转直边 | 细带 | 反转细带 | 圆环 | 反转圆环 |
|---|---:|---:|---:|---:|---:|---:|
| 双线性 | 0.561 | 0.561 | 0.586 | 0.586 | 0.590 | 0.590 |
| X0 | 0.486 | 0.485 | 0.522 | 0.585 | 0.529 | 0.589 |
| XL | 0.471 | 0.470 | 0.521 | 0.583 | 0.528 | 0.586 |
| XQ | 0.237 | 0.235 | 0.403 | 0.496 | 0.412 | 0.491 |
| XP | 0.463 | 0.466 | 0.532 | 0.572 | 0.540 | 0.577 |
| XQ-R | 0.157 | 1.053 | 0.118 | 1.105 | 0.117 | 1.124 |
| XQ-A | 0.298 | 0.313 | 0.298 | 0.353 | 0.298 | 0.343 |

XQ 在两种直边上优于 XQ-A。更值得警惕的是，XQ 在反转细带的前景中心 MAE 为 1.145，X0 为 1.080，边界均值变好并不保证前景识别改善。XQ-A 对同一指标为 0.817。完整逐种子数据见 checks/toy_edges.json。模型使用模拟特征、理想粗分数和专门的重建损失，不能将结果写作真实遥感精度，也不能直接推翻其他算子。

## 三、运行顺序

把 ZIP 解压到干净的基准仓库根目录。按 README.md 配置环境和源清单。预检输出和正式目录分开。以下命令用于 Bash。

~~~bash
set -euo pipefail
D=research/ov_nextgen
sha256sum -c "$D/SHA256SUMS"
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST"
python -m unittest discover -s "$D" -v
python "$D/support_probe.py" --source-manifest "$SOURCE_MANIFEST" --samples 256 > source-geometry.json
# 如需重现两个 CPU 探索
python "$D/support_probe.py" > geometry-local.json
python "$D/toy_edges.py" > toy-local.json
for a in X0 XQ XQ-A; do
  bash "$D/run.sh" train --arm "$a" --max-steps 5 --probe-every 1 --output "runs/check-$a"
done
python "$D/preflight.py" --after-step 0 runs/check-{X0,XQ,XQ-A} > runs/check-X.json
~~~

前 5 步用于检查显存、数值及梯度。关注 spatial_query、spatial_key、detail_text 和 detail_pixels 的梯度是否在零初始化后出现。XQ-A 的 detail 更新量可以单独读取。若用 88,754 张训练图，默认完整训练为 5 轮、55,475 步，按源验证选择 best。以下仅在真实预检通过后执行。

~~~bash
for a in X0 XQ XQ-A; do
  bash "$D/run.sh" train --arm "$a" --output "runs/$a"
done
# 每个目标数据集使用独立输出目录。BINARY_T 在评估前用源域或固定开发规则确定
common=(eval --manifest "$TARGET" --dataset-name "$DATASET" --groups "$GROUPS_JSON" --binary-threshold "${BINARY_T:?}")
out="runs/eval-$DATASET"
for a in X0 XQ XQ-A; do
  bash "$D/run.sh" "${common[@]}" --checkpoint "runs/$a/best.pt" --output "$out/$a"
done
python "$D/compare.py" --output "$out/similarity.json" ablate "$out/X0/report.json" "$out/XQ/report.json"
python "$D/compare.py" --output "$out/detail.json" ablate "$out/XQ/report.json" "$out/XQ-A/report.json"
bash "$D/run.sh" "${common[@]}" --checkpoint runs/XQ-A/best.pt --intervention no-detail --output "$out/disabled"
python "$D/compare.py" --output "$out/sensitivity.json" sensitivity "$out/XQ-A/report.json" "$out/disabled/report.json"
~~~

X0 与 XQ 只比较空间读出方案，参数量和归纳偏置略有差别。XQ 与 XQ-A 比较整条幅度细节路径，若要归因于符号处理必须追加 XQ-R。prior-only 临时把预测核替换为共同几何核，no-detail 临时关掉细节分支。flat-rgb 只干预空间权重输入，RGB 细节支路保持工作。干预只表示已训练模型的依赖程度。

启用 --binary-threshold 后，额外报告 gt_band 和 interior。对有效像素之间的四邻接真值变化取两端，再向外膨胀一像素，剔除 ignore。分别在边界带和剩余区域重算多类混淆矩阵及 mIoU。这是区域内 mIoU，不是标准 Boundary IoU。各数据集对应的地面距离不同，要看逐集结果。缺标数据用 --absent 指定确认缺席的配对。优先检查严格未见类、边界带、前景召回和缺席误报是否同时可接受。若只有边界改善，结论应限于空间恢复。
