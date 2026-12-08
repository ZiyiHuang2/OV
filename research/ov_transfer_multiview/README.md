# N-series v1 — N00–N03

新增独立目录：`research/ov_transfer_multiview`。基于 `ZiyiHuang2/OV` 的
`codex/ov-mseries-v2` 分支所读取的实际代码（见 BASE_BLOBS.json），不修改 A、M
系列代码、数据集划分或已经运行的任务。本交付是可合入分支的增量包，不包含权重、历史代码和数据。

## 1. 四组配对实验
| Arm | 真实全局/局部观察 | 跨尺度 A | 对齐 B | 可训练参数（1024 维，rank 64） |
|---|---|---|---|---:|
| N00 | yes | no | no | 2,473,527 |
| N01 | yes | yes | no | 2,739,832 |
| N02 | yes | no | yes | 2,473,527 |
| N03 | yes | yes | yes | 2,739,832 |

共享一套冻结 DINO.txt ViT-L/16（原有四层同网格 dense features），十模板文本
原型，原有 A04 LayerAdapter、Interaction、EvidenceGate、GuidedDecoder。
N01/N03 新增 266,305 参数；B 仅训练时参与且没有额外推理参数。
本轮是四组实验，不是 N03 已有更高性能的结论。

## 2. 算法与几何（明确首轮未指定的实现决策）
- 全局从原图缩放，局部先在原始可用图像上裁取再缩放。默认裁块边长为
  min(512, floor(0.5 * min(H,W)))（至少 1），保证已经切片的源图也具备大小视野差异。
  **不会修复数据集在存储前已丢失的细节。** 训练每图随机一个局部裁块，D4 在原图裁块前进行；
  基于 seed/epoch/sample ID 生成确定性随机数。
- 记录半开原图归一化坐标。局部 patch center 映射回全局 3×3 对应邻域；
  双线性取样、border padding、边界有效性 mask。类条件低秩查询读取共享视觉适配特征，
  零值 null 允许不使用补充信息，零初始化输出投影产生有正有负的类别匹配修正，
  修正加入 A04 cosine score 后乘同一个原始 logit scale，再进入原 GuidedDecoder。
  全局分支不被局部裁块修改。四组固定 0.5/0.5 的整图与局部分数融合相同。
- B 使用图文交互前的 LayerAdapter 输出，通过原生标注像素占有率聚合视觉原型。
  patch 内类别占有率默认 >=0.5（含 ignore 在分母）；没有有效证据则不构造原型。
  文本为冻结原始十模板锚点。视觉→文本交叉熵和文本→视觉逐正样本对比损失均按类平均，
  同类多视图是正样本，不作为彼此的负样本。文本→视觉负样本仅来自同图明确标注的其他类；
  默认从 B 的候选词表剔除通用 background/unknown/unlabeled/unlabelled 名称，
  不改变常规 CE 和正式数据集类别定义。若特殊名称需要排除须在训练前固定。
- Seg loss 为整图 CE 与对齐到对应裁块的固定融合局部 CE 的均值；源图标注 ignore
  只参与有效像素掩膜。总 loss = seg + 0.1 * align（N02/N03）。
  0.5 crop fraction、0.5 purity 和 0.1 权重是首轮固定研发起点，不是消融验证后的最优值。
- 推理复用现有指标和 manifest；每张图每个旋转仅计算一次全局状态，
  局部窗口顺序处理、重叠区域平均 logits、最终整图/滑窗按同样规则融合。
  推理窗口遵循训练视野定义（512、256 是上限，相对半边长为约束），
  与以前固定 512 滑窗的观察配置不同；不得静默混用历史成绩进行因果归因。
  默认 whole_plus_slide；whole 仅作为诊断（未触发 N01/N03 跨尺度分支）。

## 3. 训练配置及预算
源：已审计的 GlobalRSOV95K-grouped42，读取现有 manifest，不重新划分。
5 epochs，effective batch 8，microbatch 默认 4（显存不足可在**新运行开始前**统一设置为 2 或 1）。
微批按有效 batch 总有效像素/有效对齐样本归一化；最后不完整 batch 不丢弃。
若实际训练数为 88,754，则 ceil(88754/8)*5 = 55,475 次 optimizer updates，
443,770 张次原图，887,540 个视觉视图；不是 55,475 次单视图编码。
AdamW、head lr 2e-4、weight decay .01、warmup 300、cosine（复用 schedule），
seed42、D4、384、BF16 backbone autocast、FP32 A04/matching head。
冻结 encoder。5 epoch 是首轮研发预算，不是最终性能上限。

选模使用同一个源域 val manifest 的每轮 mIoU（默认 whole_plus_slide，单方向）。
不使用外域测试得分选权重。只保留 best.pt + latest.pt，另保留指标历史和 report；
latest 包含 optimizer、采样游标、RNG、当前 epoch、代码/权重/划分身份，
best 仅包含任务头与必要评估元数据，不复制预训练权重。
best 与 latest 有中间临时事务文件，正常完成无额外历史权重。
当前支持相同配方断点续训；改变训练总周期、微批等属于新配方，
后续若需要原优化器延长已完成预算，应另加明确 LR 阶段逻辑，不能静默改计划。

实际训练/源域验证计算量上升：原始单视图 1 次视觉前向，双视图训练 2 次。
默认整图+相对半边长滑窗对正方形源图可达 1+9 次观察，源域每轮验证也更昂贵。
没有真实显卡耗时/显存数据，**正式启动前在服务器测量吞吐与显存，以及目标测试耗时**；
保持现有 GPU 卡数，但不假定总 GPU 小时与旧训练相同。资源不足时先降低微批、合理排队，
禁止不同实验臂使用不同观察/评估配置。

## 4. 代码与落地方式

在现有仓库的兼容 checkout 中，将本增量包 research/ov_transfer_multiview 放在
research/ov_transfer、research/ov_transfer_next、research/clip_dinov3 同级。先验证依赖；
若服务器分支较新且校验失败，人工审查 diff 后再更新依赖锁，不要覆盖服务器历史代码。

```sh
cd research/ov_transfer_multiview
python verify_base.py
python -m unittest -v test_nseries.py test_runner.py test_production.py
```

服务器真实权重启动示例（变量由已有 M-series 正式任务配置填写，禁止猜测路径/哈希）：

```bash
COMMON=(
  --source-manifest "$SOURCE_MANIFEST" --source-name GlobalRSOV95K-grouped42
  --dinov3-repo "$DINOV3_REPO" --backbone "$BACKBONE" --head "$HEAD" --bpe "$BPE"
  --backbone-sha256 "$BACKBONE_SHA256" --head-sha256 "$HEAD_SHA256" --bpe-sha256 "$BPE_SHA256"
  --device cuda --precision bf16 --size 384 --rank 64
  --epochs 5 --batch-size 8 --microbatch-size 4
  --lr 2e-4 --weight-decay .01 --warmup 300 --seed 42 --augment d4
  --fraction .5 --window 512 --stride 256 --lambda-align .1 --purity .5
  --val-mode whole_plus_slide
)
# 真实权重前检；前检目录和正式目录区分。每组 3 optimizer steps。
# GPU 的分配由现有任务调度器负责，不抢占已运行任务。
for arm in N00 N01 N02 N03; do
  python run_nseries.py train "${COMMON[@]}" --arm "$arm" \
    --output "$SMOKE_ROOT/$arm" --max-steps 3
done
# 前检通过后，四组配方一致，交给现有调度器并行/排队执行：
python run_nseries.py train "${COMMON[@]}" --arm N00 --output "$RUN_ROOT/N00"
# N01、N02、N03 只改变 --arm 和 --output。
# 同一 run 恢复（包括采样顺序）：在原命令后加 --resume
```

**外域评估**使用已准备好的十个 target manifests，固定 best.pt，复用现有指标口径：
```bash
python run_nseries.py eval "${COMMON[@]}" \
    --checkpoint "$RUN_ROOT/N03/best.pt" \
    --manifest "$TARGET_MANIFEST" --dataset-name "$TARGET_NAME" \
    --mode whole_plus_slide --rotations 0 --output "$EVAL_ROOT/N03/$TARGET_NAME"
```
其他三组使用完全一致的目标 manifests/模式/旋转。目标数据路径与源 train 路径重叠会拒绝运行。
源身份以现有 manifest/vocab 哈希、来源数据集的既有审计为依据；路径隔离检查不是新的图像哈希去重审计。

## 5. 当前验收及边界
- 2026-12-08 本地 PyTorch 2.7.1 CPU：12/12 单元/生命周期测试通过。
- 实际 A04 head 与新拆分单视图路径随机非零权重逐元素等价；N00–N03 初始预测严格等价。
- 类重排、可变词表、非方形坐标、D4 和裁块确定性、真实源像素占比、空原型、
  多正样本、对齐梯度和冻结文本、跨尺度输出投影梯度、微批等价、权重恢复均通过。
- 模拟 manifest 的 2 epochs/4 steps 完整运行；中断于 step1 后续训结果逐参数等价，
  源验证 best/latest 以及不同目标 manifest eval 入口通过。
- 生产张量合成前后向：每组 1024 维、24×24 tokens、42 类、384 输出，B=1，梯度均有限。
  42 是压力测试词表大小，不假定实际 grouped42 类别数。
- 未完成真实 DINO.txt 权重 CUDA、真实源图分辨率统计、BF16 吞吐与真实训练。
  测试输出中的合成 mIoU 不是模型实验成绩。实际前检为正式实验前必要步骤。
- 没有修改外部仓库、没有启动或调整现有服务器任务。
