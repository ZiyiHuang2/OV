# B0 推理与区域对照

`run_b0_followup.py` 复用 C-series 的 B0 检查点和已固定版本的 CLIP／DINOv3。三个入口独立评估，各自写入 schema-2 `report.json`。报告记录权重、验证清单和样本集合的 SHA-256，以及词表与推理参数。环境准备见 [双分支 README](README.md)，SciPy 使用 `requirements-combinations.txt` 中的版本。

## 运行

从 `research/clip_dinov3` 执行。语义实验传入 H1 或 H2 的 B0 检查点，以及相应的完整 iSAID 验证清单，保留原始 15 类评估词表。同一划分的两条语义实验共用检查点。异视野使用原外域评估所用的 B0 权重与目标域清单。

```bash
common=(--clip-weights "$CLIP_WEIGHTS" --dino-weights "$DINO_WEIGHTS")

python run_b0_followup.py rerank "${common[@]}" \
  --manifest "$HELD_MANIFEST" --checkpoint "$HELD_B0" --output out/h1_rerank

python run_b0_followup.py recover "${common[@]}" \
  --manifest "$HELD_MANIFEST" --checkpoint "$HELD_B0" --output out/h1_recover

python run_b0_followup.py views "${common[@]}" \
  --manifest "$LOVEDA_MANIFEST" --checkpoint "$EXTERNAL_B0" --output out/loveda_views \
  --window 512 --stride 256 --endpoint-report "$ARCHIVED_VIEW_REPORT"
```

可以先用新输出目录和 `--limit 4` 检查数据、权重及 report。异视野的冒烟运行省略 `--endpoint-report`。滑窗宽度是原图裁剪尺寸，编码尺寸仍按 B0 检查点设置。三种实验检测到非有限分数时会中止并报告样本身份。

## 同区重排

先用 B0 粗网格前两名的余弦分差选择争议锚点，记录锚点 top-k 词表，基于 DINO 局部相似性取连通区域。写回区域保留归属同一个锚点、处于触发范围且 B0 原图预测与锚点首选一致的像素。

| 文本证据 | 锚点冻结读出 | 区域冻结读出 |
| --- | --- | --- |
| 普通遥感描述 | `point_fixed` | `region_fixed` |
| 通用详细描述 | `point_detailed` | `region_detailed` |
| 针对竞争类的描述 | `point_competitive` | `region_competitive` |

六格共享候选、写回掩膜和更新公式。三种文本使用同样的两个模板与等权集成，通用详细描述和竞争描述都包含多个可见属性。竞争组对未定义的类别对回退到通用详细描述。区域组等权平均归一化 token 后直接计算线性匹配。[描述库](followup_prompts.json)

`coverage_by_class` 统计有效标注上的可写回覆盖。`baseline_errors_by_class` 以 B0 判错像素和 B0 找到不足一半的真实对象为分母，记录空间覆盖、正确候选和真正有对应竞争描述的覆盖。别只读总体覆盖。比较 `competitive` 与 `detailed` 时，结合各组的 `paired_regions` 看纠正发生在哪些区域。描述来自已有混淆分析，独立场景复验须事先锁定描述。

## 候选补入

ClearCLIP 式读出和原生 dense CLIP 各自提名。两路提名使用相同的峰值数量上限、分数下限和 DINO 连通规则，后续验证统一读取 ClearCLIP 分数。分数下限可能导致两路实际候选数不同，报告保留各自的候选数量。候选在冻结前同时检查粗网格和原图 B0 top-k 的缺席，已有 B0 类别及其 top-k 候选都不会被这条路径占位。

对于每个提名来源，固定候选类、写回掩膜和验证分数。三个接受规则依次使用 ClearCLIP 锚点分数、锚点加内外环均值差、以及再加区域内该类对最强竞争类的均值差。区域没有可用外环时，对应差值取零并计数。掩膜重叠时高分候选先写入。

`coverage_by_source_and_class` 和 `baseline_errors_by_source_and_class` 归因候选覆盖。`oracle_recoverable_objects` 是离线覆盖上限，假设已提名的正确像素全部写入，同时保留原正确像素。它用于估量验证还有多大改善空间。

`curves` 包含六条扫描曲线和各自的零写入点。`matched_budget_descriptive` 在当前验证集上比较预算内的阈值。预算单位为每 1,000 个已标注有效像素上的新增错误像素，优先比较找回的留类对象，随后考虑丢掉的留类对象和误改量。

要评估独立阈值，在与 H1/H2 分离的开发影像上使用替代留出类。应按原图场景划分，入口会检查样本 ID 和留出类是否重叠，并检查编码尺寸、权重和区域参数。

```bash
python run_b0_followup.py recover "${common[@]}" \
  --manifest "$PROXY_DEV_MANIFEST" --checkpoint "$PROXY_DEV_B0" \
  --proxy-development-budget 5 --output out/proxy_recover

python run_b0_followup.py recover "${common[@]}" \
  --manifest "$HELD_MANIFEST" --checkpoint "$HELD_B0" \
  --threshold-lock out/proxy_recover/threshold_lock.json --output out/h1_recover_locked
```

对象按同类别真值的八连通区域近似。正确预测覆盖至少一半时计为找到。报告记录找回与丢失对象、贴边对象和原正确像素被覆盖的数量。接受区域中，新增写入的有效像素多于一半错误时记为错误区域。无新增有效像素的写入另由 `written_regions` 与 `scored_regions` 的差记录。iSAID 的 `255` 像素不参与这些计数，完整影像误报需要可信背景标注。

## 异视野

| 对照 | CLIP | DINO |
| --- | --- | --- |
| 双整图 | 整图 | 整图 |
| CLIP 整图 | 整图 | 滑窗 |
| DINO 整图 | 滑窗 | 整图 |
| 双滑窗 | 滑窗 | 滑窗 |
| 整图＋滑窗 | 两塔分别参与双整图和双滑窗，输出 logits 各占一半 | 两塔分别参与双整图和双滑窗 |

有滑窗的一组在窗口坐标内调用原 B0 头。整图塔每幅图只编码一次，通过裁剪窗口的原图坐标采样到局部 token 中心。拼接按原图重叠像素等权平均 logits。报告每塔实际编码视图数、平均推理延迟、PyTorch 峰值已分配显存和逐类 IoU。计时从图像驻留设备开始，涵盖输入缩放、编码、坐标对齐、预测融合和 argmax。五组按图像轮换测量顺序。混合视野测到的是完整实现的表现，空间采样和插值对特征范数的影响也包含在内。

历史脚本独立于当前仓库。`--endpoint-report` 读取历史报告的整理版，先核对身份，再核对整体与逐类 IoU。参考文件所需键如下。

| 键 | 值 |
| --- | --- |
| `schema` | `1` |
| `checkpoint_sha256`、`sample_ids_sha256` | 历史检查点和样本集合的 SHA-256，样本 ID 排序后以换行分隔 |
| `manifest_sha256` | 可选，完全相同的验证清单文件哈希 |
| `images`、`eval_classes` | 图像数和按标签 ID 排列的词表 |
| `size`、`window`、`stride` | 编码尺寸和滑窗设置 |
| `arms` | `whole` 和 `sliding`，可选 `whole_plus_sliding`；每组含 `miou_percent` 和按类别列出的 `class_iou_percent` |

缺失类别的历史 IoU 用 `null`。只拿到历史总分时，可以传 `--reference-whole` 和 `--reference-sliding` 做弱检查，报告将标记为 `scalar_only`。有参考值且结果超出容差时，入口先写报告，再返回非零状态。

## CPU 回归检查

```bash
python -m unittest test_b0_followup
```
