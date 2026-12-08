# N 系列第三方审核：最小补充执行安排

本目录是 N00–N03 v1 的独立评估补充，不改模型、训练入口、历史依赖、checkpoint schema 或 N 系列代码哈希。不增加新训练分支。

## 1. 审核取舍

- 采纳 A04-P10 同权重多尺度评估：分离观察策略、双视图训练及新增机制。
- 固定等权融合风险成立，但是假设性风险，保留四组统一训练和主评估，训练后用同一权重做 slide 与 whole_plus_slide 的配对诊断；不修改融合网络。
- N02 的准确名称为“多视图类别原型双向图文对齐”。并没有额外的同地物跨视图一致性损失。历史 F07 支持方向但不保证跨域增益。保留原 loss，关注已记录的 prototypes/paired_classes；若 N02/N03 有明确收益且论文需要区分普通额外监督与多视图特性，再安排单视图对齐对照，不阻塞首轮四组。
- 保留已有数据隔离审核，当前 path overlap 检查不是图像内容审核。由服务器任务执行者核对 grouped42 已审计版本与 manifest/vocab 哈希。
- 真实 GPU 训练前检与实际大图推理前检必须完成；CPU 合成测试不等同于实训验收。

## 2. 对照表（所有十集沿原来的 manifest 和指标，不根据测试集选 epoch）

| 模型/权重 | 推理模式 | 观察规则 | 用途 |
|---|---|---|---|
| 同一 A04-P10 已有源域最佳权重 | whole（如历史结果需核对） | 整图 | 核验历史成绩口径 |
| 同一 A04-P10 已有源域最佳权重 | whole_plus_slide | 固定 512/256 | 对照观测密度 |
| 同一 A04-P10 已有源域最佳权重 | whole_plus_slide | N v1 相对窗口 | 新观测规则下 A04 参照 |
| N00 | whole_plus_slide | N v1 相对窗口 | 双视图训练配方整体作用 |
| N01/N02/N03 | whole_plus_slide | N v1 相对窗口 | A/B 两机制及协同 |
| 各自同一 N best | slide | N v1 相对窗口 | 固定融合的诊断，非可逐数据集择优主结果 |

A04 固定/相对窗口使用同一权重、同一文本锚点、同一目标样本列表/类别、相同精度/旋转与相同模式。历史整图分数不可直接与固定滑窗分数混称。N00 与 A04 新窗口差异表示整个双视图训练配方的影响；如源域选模标准、实际训练步数、D4、编码输入不同，应显式记录，不保证是纯多视图训练因果效应。N01/N02/N03 与 N00 的受控比较才主要回答 A、B 机制贡献。

正式主结果固定 whole_plus_slide；slide 是附加诊断，不能每个数据集用两者最大值替代主表，不能据外域测试分数选择 checkpoint。跨域评估与真正未见类泛化不同。

## 3. 部署与运行

将本目录放到与 `research/ov_transfer_multiview` 同级，先确认 N v1 的基础依赖校验通过。
`controls.py` 只读取原有 checkpoint，不迁移/覆盖它。
支持已核对的原始 M-series v2-2 格式、A04-P10、frozen、guided/grid4、十模板、同源域及同预训练权重。严格校验执行相关文件 SHA256 和 legacy 前缀，严格加载全部任务头。服务器若使用了不同的 best 封装格式，先读取实际 metadata、确认其来源，不可猜测权重或绕过完整性判断。
测试命令：

```bash
cd research/ov_transfer_multiview_controls
python -m unittest -v test_controls.py
```

以下变量从服务器已有正式配置和 N v1 README 获取，不猜测路径或哈希。

```bash
COMMON=(
 --source-manifest "$SOURCE_MANIFEST" --source-name GlobalRSOV95K-grouped42
 --dinov3-repo "$DINOV3_REPO" --backbone "$BACKBONE" --head "$HEAD" --bpe "$BPE"
 --backbone-sha256 "$BACKBONE_SHA256" --head-sha256 "$HEAD_SHA256" --bpe-sha256 "$BPE_SHA256"
 --device cuda --precision bf16 --size 384 --rank 64
 --fraction .5 --window 512 --stride 256 --rotations 0
)
# 先核实是此前源域选出的 A04 权重，不使用外域成绩挑选。
for rule in fixed relative; do
 python controls.py a04-eval "${COMMON[@]}" --checkpoint "$A04_BEST" \
   --manifest "$TARGET_MANIFEST" --dataset-name "$TARGET_NAME" \
   --mode whole_plus_slide --window-rule "$rule" --output "$CONTROL_ROOT/$TARGET_NAME/$rule"
done
# 针对现有十集发起评估，原有调度不改动。
```

对已有 N v1 best，仅通过 run_nseries.py eval 的 --mode slide 做诊断评估，在不同输出目录记录，不改变训练配方。

## 4. GPU 前检

1. 使用 N v1 README 的实际 3 optimizer steps smoke 命令，四组均使用真实 DINO.txt 和实际数据、effective batch 8、microbatch 4、BF16。核对关键损失有限、adapter/cross 梯度非断开、N02/N03 有有效 prototype、训练吞吐、显存。cross 的零初始化出层使第一步上游梯度为零是预期行为，后续确认输出投影实际更新。若 OOM，在**正式训练开始前**四组统一 microbatch 2 或 1，不降低有效 batch，不擅自增加 GPU。
2. 使用 N03 完成至少一次真实更新后的 latest.pt，运行完整尺寸推理。以下可重复提供 --manifest；建议包含已有十集，扫描 RGB 文件头，分别选择原图像素×类别数最大和窗口数量最多的真实样本。两个条件命中同一图则只运行一次。只读 RGB、运行完整 N03 前向；记录类别数、尺寸、窗口数、峰值显存 allocated/reserved、用时、输出形状/有限性，不用目标标签、不计算目标 mIoU，不进行任何目标域调参。

```bash
python controls.py n-preflight "${COMMON[@]}" --checkpoint "$N03_SMOKE/latest.pt" \
   --manifest "$VDD_MANIFEST" --manifest "$OTHER_LARGE_TARGET_MANIFEST" \
   --mode whole_plus_slide --output "$PREFLIGHT_ROOT/large_native"
```

实际显存测试才决定能否运行；42 类与 4000×2748 组合是压力估算，单个 FP32 logits = 1.72 GiB，VDD 实际词表不一定为 42 类，不能把估算当实测。前检若失败，优先保持计算与模型数学定义不变，通过内存安全的等价分块/累积修复，再做回归验证；不预先重构推理。

3. 真实权重前检成功后安排四组统一完整 5 epochs，现有 M 系列和服务器任务不暂停。每轮固定源域 val 选 best，target labels 绝不进入训练/选模。完整大图推理和源 val 耗时是实际资源开销，队列依据测得成本安排。

## 5. 本地验收边界

补充脚本 4/4 CPU 自动化测试通过：
- 从实际历史 NextModel 的非零权重严格还原，固定观测三种模式及旋转下逐元素一致。
- 复现 256/384/512/1024 及 2748×4000 图的窗口数量。
- 拒绝不匹配的历史权重/metadata/执行依赖。
- 合成 manifest 端到端两种观察规则评估，报告 checkpoint/数据哈希一致，原权重未修改，以及完整尺寸前检入口。

合成测试中指标不是正式实验结果。没有实际历史权重、远程数据或 CUDA，尚不能声称正式前检已通过。未推送仓库或启动/调整服务器任务。
