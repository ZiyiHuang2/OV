# B0 推理与区域对照

`run_b0_followup.py` 复用 C-series 的 B0 检查点和已固定版本的 CLIP／DINOv3。三个入口独立评估，各自写入 `report.json`。报告记录权重、验证清单和样本集合的 SHA-256，以及词表与推理参数。环境准备见 [双分支 README](README.md)，SciPy 使用 `requirements-combinations.txt` 中的版本。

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
  --window 512 --stride 256 --reference-whole "$ARCHIVED_WHOLE" \
  --reference-sliding "$ARCHIVED_SLIDING"
```

可以先用新输出目录和 `--limit 4` 检查数据、权重及 report。异视野的两项历史分数按百分数传入，可在冒烟测试时一起省略。正式复验给定两个值时，入口会在写入诊断后以非零状态标记超过容差的结果。对照还应核实样本、权重和输入尺寸。滑窗宽度是原图裁剪尺寸，编码尺寸仍按 B0 检查点设置。

## 同区重排

先用 B0 粗网格前两名的余弦分差选择争议锚点，记录锚点 top-k 词表，基于 DINO 局部相似性取连通区域。写回区域保留归属同一个锚点、处于触发范围且 B0 原图预测与锚点首选一致的像素。

| 对照 | 视觉证据 | 文本证据 |
| --- | --- | --- |
| `point_fixed` | 锚点冻结读出 | 固定遥感描述 |
| `region_fixed` | 区域归一化 token 的等权平均 | 固定遥感描述 |
| `point_competitive` | 锚点冻结读出 | 类对竞争描述 |
| `region_competitive` | 区域归一化 token 的等权平均 | 类对竞争描述 |

四格共用 B0、触发、候选列表、写回掩膜和更新公式。两种文本都使用同样的两个模板与等权集成。区域池化后直接计算线性匹配。不在 [描述库](followup_prompts.json) 中的类别对使用对应的固定描述，报告附带定义过的类对和实际覆盖像素数。描述由已有混淆分析启发，正式泛化结论需要独立划分或场景。

先看报告里的 `coverage_by_class`。其中 `covered_pixels` 是最终可写回范围对真实类别的覆盖，`candidate_pixels` 还要求正确类进入该区域的冻结候选。另记录按真实连通区域计的任意覆盖和过半覆盖。先用这些分母判断四格可改动的范围，再比较逐类 IoU、恢复和误改。

## 候选补入

ClearCLIP 式读出在 B0 粗网格 top-k 缺该类的位置提名，DINO 连通区域限定空间支持。同一批候选的类别、掩膜和峰值分数在三个接受规则间固定。三个排序分数依次使用峰值、峰值加内外环均值差、以及再加区域内该类对最强竞争类的均值差。区域没有可用外环时，对应差值取零并计数。掩膜重叠时高分候选先写入。

`curves` 保存每条阈值曲线。默认阈值和预算是首轮实验设置。`matched_budget_descriptive` 在同一套验证预测上，从各规则的已测行选择预算内恢复对象最多的行。预算单位是每 1,000 个有效像素上的新增错误像素。这张表用于描述取舍，独立复验时应在开发集锁定阈值。

对象按同类别真值的八连通区域近似。一个对象被正确预测覆盖至少一半时记作找到。报告记录找到状态相对 B0 的变化、贴边对象变化、逐类对象变化和被覆盖的原正确像素。接受区域中，新增写入的有效像素有多于一半错误时记为错误区域。无新增有效像素的写入另由 `written_regions` 与 `scored_regions` 的差记录。iSAID 的 `255` 像素不参与这些计数，完整地图的误报需要在有可信背景标注的外部影像上验证。

## 异视野

| 描述 | CLIP | DINO |
| --- | --- | --- |
| 整图 | 整图 | 整图 |
| CLIP 整图 | 整图 | 滑窗 |
| DINO 整图 | 滑窗 | 整图 |
| 双滑窗 | 滑窗 | 滑窗 |

有滑窗的一组在窗口坐标内调用原 B0 头。整图塔每幅图只编码一次，通过裁剪窗口的原图坐标采样到局部 token 中心。拼接按原图重叠像素等权平均 logits。报告每塔实际编码视图数、平均推理延迟、PyTorch 峰值已分配显存和逐类 IoU。计时从图像驻留设备开始，涵盖输入缩放、编码、坐标对齐、预测融合和 argmax。

历史窗口评估脚本独立于当前仓库。应先核对整图与双滑窗端点，再解释混合视野的排名和延迟。

## CPU 回归检查

```bash
python -m unittest test_b0_followup
```
