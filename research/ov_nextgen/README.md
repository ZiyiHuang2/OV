# OV NextGen KE v1.3.1 · K / E / X / P

本目录是 ZiyiHuang2/OV 的增量实现，依赖 [codex/ov-nseries-v1 的 f6d170c](https://github.com/ZiyiHuang2/OV/tree/f6d170ce6b5e6e1c3622e46e5c70793e9271053f)。解压到该提交对应的仓库根目录，仅新增 research/ov_nextgen。保留原 N 系列、权重、数据及其哈希检查。请在独立工作树中试验，不要合并到已在运行的训练目录。下列命令均从 OV 根目录执行。

**先按 [PREFLIGHT.md](PREFLIGHT.md) 完成真机预检，再运行下文的正式训练示例。** 固定 DINO.txt L/16，复用 N 系列 PyTorch 训练与评估协议。K 组以 N00 为受控宿主，E 组复用冻结编码器和双视图几何，独立实现语义与空间计算。默认损失、梯度截断、全局裁剪和 AdamW 规则沿用 v1。原版 v1、v1.1、v1.2、v1.3 的 best.pt 可在核对原始代码哈希后评估。跨版本不续训，latest.pt 保留在产生它的代码版本中。

**本轮先看 [验证报告与命令](OV_v1.3.1_验证报告.md)。** v1.3.1 保留模型和损失，扩充训练探针、区域评估和成对合成对照。[X 系列设计与实验](OV_X_v1.3_设计与实验.md) 保留为历史记录。 X0、XL、XQ、XP、XQ-R、XQ-A 同属 E 架构族，沿用原训练和评估命令。新对照允许 E01-G → X0、X0 → XL / XQ / XP、XQ → XQ-R / XQ-A、XQ-R → XQ-A。跨版本加载用于复核，正式消融统一使用 v1.3.1 训练和评估。本文后续各节保留 K/E 的原始用法。

上版的 [模块设计审查](OV_KE_v1.2_模块设计审查.md) 说明 K、E 路径。E02-P 隔离学习式聚合和最终插值，E00-L、E01-G、E04-K1 可独立启用。历史 K0–K3、E00–E04 保留架构。v1.2 在 variants.py 注册实验因素，ke_losses.py 组合损失，engine.py 管理优化。训练恢复校验训练相关文件，评估加载校验模型相关文件，报告比较另核对评估代码。单独修改 preflight.py 或 compare.py 不会阻止权重加载。推理仍依赖固定版本的 N 系列。

## 首先验证

沿用 N 系列环境与 manifest。CPU 验收环境使用 Python 3.12、PyTorch 2.7.1+cpu、NumPy、SciPy、Pillow。正式实验还需要原 DINOv3 源码及其依赖、DINO.txt L/16 权重、分词表、实际数据与支持 BF16 的 CUDA 设备。官方 checkout 的固定 SHA 由原 encoder.py 检查。

```bash
D=research/ov_nextgen
python "$D/audit.py"
python -m unittest discover -s "$D" -v
python "$D/smoke384.py"
python "$D/module_audit.py"
```

audit.py 默认只查文件，不加载模型。upstream.json 记录所用上游文件的 SHA-256。旧 checkpoint 校验会覆盖原目录中新增的非测试脚本。新训练的 recipe.json 同时记录上游、当前代码、模板、源清单与词表。改过代码后请另开输出目录，保留原版本用于续训。

## 首日执行顺序

1. 原 N 脚本参数中取出并导出 SOURCE_MANIFEST、SOURCE_NAME、DINOV3_REPO、BACKBONE、HEAD、BPE、BACKBONE_SHA256、HEAD_SHA256、BPE_SHA256。名称与路径按原实验填写，校验值从已核实的权重清单获取。run.sh 只负责传参，无需改源码，也可直接运行 python research/ov_nextgen/train.py --help。
2. 先在独立目录做 K1 真机预检，检查 probe.jsonl。不要用首步近零梯度判定断路。核实峰值显存、两条共享路径的梯度比例、教师响应、裁剪量和步耗时后再决定 KD 权重。K1/K2/K3 固定使用相同权重、阈值及预算。若改变 microbatch，请同步改变所有比较组的正式配方。
3. 评估已有 N00 或训练 K0，进行 P 组复核。K1 可先行。审核留出词表后启动 K2。优先看固定未见组、各数据集和总均值，K3 是扩大规模的可选实验。E 组先比较 E00/E01/E02-P/E02，核查覆盖后检验 E03/E04，后两者不要求 E02 先胜出。
4. 所有输出路径需独立，运行命令会直接使用所选设备，不调用集群调度系统。训练目录会保存可续训 latest.pt、按源域验证选择的 best.pt、训练和验证报告、探针记录。训练到 stop 步时还未完成一个 epoch 就没有 best.pt。

```bash
D=research/ov_nextgen
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST"
# 完成预检后设置并导出统一 KD_WEIGHT。K0 同样记录该值以锁定配方，实际不运行 KD
bash "$D/run.sh" train --arm K0 --kd "${KD_WEIGHT:?}" --output runs/K0
bash "$D/run.sh" train --arm K1 --kd "${KD_WEIGHT:?}" --output runs/K1
# 仅在同配方任务中断后使用
# bash "$D/run.sh" train --arm K1 --kd "${KD_WEIGHT:?}" --output runs/K1 --resume
bash "$D/run.sh" train --arm E00 --output runs/E00
```

默认设定为 384 输入，rank 64，batch 8，microbatch 4，5 epoch，D4，seed 42，AdamW，学习率 2e-4，衰减 .01，warmup 300，梯度范数上限 1，默认 0° 整图+相对滑窗。88,754 张完整训练清单对应 55,475 步。--max-steps 只限制本次运行，仍用完整预算的调度。--train-limit 和 --val-limit 产生的测试 checkpoint 只允许限量评估。每个有效 batch 内，整图和局部按各自有效像素总数归一，局部使用回投全局与本地输出等权融合。整批忽略标签时跳过参数更新并记录，调度仍前进一步。

## K 组与词表

| arm | 每步采样池 | 模型 |
|---|---|---|
| K0 | 无 | N00 原分割路径 |
| K1 | 源域全部类别 | N00 + 原词蒸馏 |
| K2 | 与源域等量的额外概念，正式为 35 | N00 + 等量扩展词蒸馏 |
| K3 | 128 个额外概念 | N00 + 扩大采样池 |

K3 表示蒸馏词表规模实验，未来稠密语义场架构尚未实现。主分支始终只有源域类别。每有效 batch 按 seed 和 step 确定性无放回采样，所有微批及两视图共享 16 个查询。教师是同视图冻结末层 raw patch 和辅助文本的余弦响应，学生通过共享 Adapter 与 Interaction 得到门控前响应。教师停止梯度，辅助查询不进入分割解码器。每张图只编码全局与局部各一次。分割 CE 加权叠加两视图全部 patch 的平均 Huber，默认 --kd 1 --delta 0.1。辅助任务不使用标签，含未标注 patch。参数为工程初值，尚无真机调参结论。

probe.jsonl 默认前 3 步和每 100 步记录一次。aux 是加权损失。gradients 分别统计 Adapter、Interaction 在整个有效 batch 上的分割梯度范数、加权 KD 梯度范数、比例、方向余弦，均在裁剪之前。clip_factor 是全体参数共享的裁剪倍率。零范数对应的未定义值写为 null。记录来自同一反向图，探针步显存和耗时会更高。

configs/aux35.draft.json 和 aux128.draft.json 为候选草案，前者是后者的子集。结合真实源、目标词表检查别名、上下位、受保护的测试概念及实际图像覆盖。将待报告的严格未见概念填入 heldout，清除交集，保持采样池大小，审核后在独立副本将 reviewed 设为 true。代码检查规范化名称，语义同义关系需人工审定。不要根据外域分数反复修改。严格留出组在各实验间取相同交集。自动规范化不理解复合标签和翻译。

```bash
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST" --arm K2 --vocab "$VOCAB35"
bash "$D/run.sh" train --arm K2 --kd "${KD_WEIGHT:?}" --vocab "$VOCAB35" --output runs/K2
bash "$D/run.sh" train --arm K3 --kd "${KD_WEIGHT:?}" --vocab "$VOCAB128" --parent-vocab "$VOCAB35" --output runs/K3
```

## E 组

| arm | 空间恢复 | 监督和梯度 |
|---|---|---|
| E00 | 双线性插值 logits | 最终分割 |
| E01 | 可学习 3×3 归属，聚合 logits | 最终分割 |
| E02-P | 概率混合后转回 log-odds，再做末端插值 | 最终分割 |
| E02 | 概率混合和末端插值，再转回 log-odds | 最终分割 |
| E03 | 同 E02 | 加入显式空间监督，联合反传 |
| E04 | 同 E02 | 分割只更新语义，空间只接收归属监督 |

可选的 E00-L 缩小语义隐层，E01-G 加几何先验，E04-K1 加源域适配器余弦蒸馏。均直接使用 --arm 参数，无需改代码。E04-K1 与 E04 共享 KD_WEIGHT 记录和其他训练设置，只有前者启用蒸馏。三项独立检验不要求组合训练。

视觉端四层输入由冻结编码器提供。语义端复用 LayerAdapter 和独立余弦匹配，学习共享偏置。空间端根据第 12、18 层结构、RGB 和子格坐标生成每个位置的 9 个锚点权重，越界权重严格为零。默认从 24×24 到 96×96，然后双线性恢复到输入平面。按类分块聚合，不构造全局像素×锚点矩阵。E02–04 同时传播 p 与 1-p，再取对数差得到每类 log-odds；沿用 N 的多视图分数融合。所有 E 组采用 log-odds 上的多类 CE 和按类平均的独立 BCE，--bce 默认 1。独立证据不要求各类和为 1。仅适用于有效像素互斥且标签穷尽的任务，不要直接用于缺标的多标签训练。

显式空间监督使用原图标注统计 anchor 占比，含 ignore 分母。--purity 默认 .75。对 96×96 的中心标签计算同类可靠邻居的权重和，取负对数，无匹配则跳过。按图平均，两视图等权，默认 --space 1。监控 spatial_coverage。没有可靠邻域时 E04 无有效空间梯度，仍须报告覆盖。E04 没有增加独立锚点的额外 BCE，语义通过最终 CE+BCE 更新，便于与 E03 仅比较停止梯度的效果。

## P 组与外域评估

先设置 TARGET、DATASET 和 CKPT，分别指向与历史一致的目标 manifest、名称和 N/K 的 best.pt。旧 N 权重严格校验原 source、代码、权重及模板。禁止用 latest.pt 冒充正式评估权重。先用独立目录 --largest 2 按真实图像面积选取最大样本做显存预检。诊断持有当前图像多个阶段的分数，峰值随原图和词表增大，不缓存全数据集。

```bash
bash "$D/run.sh" native --manifest "$TARGET" --dataset-name "$DATASET" --output runs/native-target
bash "$D/run.sh" eval --checkpoint "$CKPT" --manifest "$TARGET" --dataset-name "$DATASET" --output runs/K1-target
bash "$D/run.sh" diagnose --checkpoint "$CKPT" --manifest "$TARGET" --dataset-name "$DATASET" \
  --pair "large vehicle" "small vehicle" --extra "$D/configs/extra.example.json" --output runs/probe-target
```

- P01 的 stages 包含原生、双向交互、门控、跨尺度残差后和最终解码输出。逐阶段使用相同窗口与融合规则。无跨尺度模块或只跑 whole 时，cross 和 gate 相同。诊断只支持 0° 的 whole 或 whole_plus_slide。
- P02 的 extra 是 JSON 字符串数组。P0 是原始 final，P1 是扩展词表全竞争，P2 是扩展计算后只在旧类中决策，P3 在两层 LinearClassMix 都限制旧查询只能读旧类 K/V，新查询仍读全词表。P3 自动检查旧 logits 恢复。P1、P3 额外一行一列汇总新增词预测，不把缺少 GT 的新类记作已验证正确。无关、相似、真正存在的新增概念分开运行。
- P03 的 pair 使用 target 词表中的精确名称，前者为正类。以全体真实家族像素的两类分差计算近似 AUROC，区间 [-32,32) 分 4096 个桶并记录两端溢出数。单一类别时为 null。偏置扫描只用于诊断，不参与 checkpoint 选择或最终零样本报告。无需此项时可以省略 --pair。
- eval、native、diagnose 可加 --groups 文件，格式为 JSON 对象，键为组名，值为精确类名数组，互斥且覆盖所有目标类。建议使用 seen、related、unseen、teacher_only、other。unseen 名称与训练或蒸馏直接重合会报错。基于同一个联合词表的混淆矩阵分组，未单独重跑小词表。

## 正式消融与同权重干预

ablate 只接受两份按对照、处理顺序排列的 v1.3.1 完整 eval 报告。评估时 best.pt 旁需保留同一训练生成的 train_report.json。脚本核对完整预算、最佳权重 SHA、源数据身份、代码、超参、评测样本与推理协议。训练配方一致时，允许按源验证选出不同 epoch 的 best。不要用 --limit、诊断、干预或未结束的预检结果做正式消融。仅当分组经人工审定、严格留出定义一致时，才可据此报告未见概念结果。

允许的方向包括 K0 → K1 → K2 → K3，E00-CE → E00 → E01 → E02-P → E02 → E03 → E04 → E04-K1，以及 E00 → E00-L、E01 → E01-G。E00-CE 使用 --arm E00 --bce 0。compare 对纯 K/E 报告默认执行严格检查。overview 可展示多项变化，不授权单因素结论。旧 N 系列四组交互效应比较仍采用原协议。

~~~bash
python "$D/compare.py" --output runs/E-mix.json ablate runs/E01-eval/report.json runs/E02-P-eval/report.json
python "$D/compare.py" --output runs/E-resize.json ablate runs/E02-P-eval/report.json runs/E02-eval/report.json
python "$D/compare.py" --output runs/table.json overview runs/E01-eval/report.json runs/E02-eval/report.json
~~~

下例检查同一 E04 权重依赖 RGB 空间信息的程度。两份 eval 应使用同一分组和二值阈值。用 sensitivity 计算干预相对原输出的 mIoU 变化，负值表示去掉信息后得分下降。不能直接把差值解释为训练增益。干预只在 eval 生效，退出时移除 Hook。N/K 支持 no-adapter、no-global、no-local、uniform-class。E 支持 no-adapter，具备空间分支时另支持 flat-structure、flat-rgb、no-phase。

~~~bash
args=(eval --checkpoint "$E_CKPT" --manifest "$TARGET" --dataset-name "$DATASET" --binary-threshold 0.5)
bash "$D/run.sh" "${args[@]}" --output runs/E04-reference
bash "$D/run.sh" "${args[@]}" --intervention flat-rgb --output runs/E04-flat-rgb
python "$D/compare.py" --output runs/rgb.json sensitivity runs/E04-reference/report.json runs/E04-flat-rgb/report.json
~~~

## B 组、交互效应和 G 组数据审核

外部方法先使用各自推理程序，按目标词表顺序导出原分辨率整数 ID PNG。index.json 含 model、weights、protocol、classes、masks 五个字段，前三项描述模型、权重身份和推理条件，classes 与目标类表一致，masks 是从 sample_id 到相对于 index.json 的 PNG 路径映射。脚本检查 ID 集合、有效区域、尺寸及类别范围。只统一计分，未内置 Pi-Seg、CAFe-DINO 的模型或权重。

```bash
python "$D/compare.py" --output runs/external.json external --index "$INDEX" --manifest "$TARGET" --dataset-name "$DATASET"
python "$D/compare.py" --output runs/paired.json compare runs/native-target/report.json runs/external.json
python "$D/compare.py" --output runs/interaction.json compare runs/N0{0,1,2,3}/report.json
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST" --families "$FAMILIES"
```

每次比较同一个数据集。四个 N 组报告的交互为 N03−N02−N01+N00，含 stages 时同时逐阶段计算。比较会核对样本、标签、词表、分组，一致性不代表外部训练条件匹配。families 是从父类名到源域子类名列表的 JSON 对象，检查互斥关系并统计训练图像数和像素数，不自动推断父子关系。G 组训练未启用。

## 验收边界

checks 目录包含测试记录和两次更新的形状检查。全部使用模拟编码器、合成图像与临时 manifest。N03 测试权重由原训练入口临时生成。没有加载服务器上的真实权重、训练数据或历史 checkpoint，没有测量真实 GPU 吞吐，不应将测试日志中的 mIoU 解读为模型效果。清单级哈希和路径比较也不能证明跨数据集地理独立。
