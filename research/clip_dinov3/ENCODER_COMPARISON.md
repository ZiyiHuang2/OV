# 强单塔／双塔语义证据对照 v1.1（复审）

状态：可进入服务器前检；尚无真实 iSAID 训练结果。此分支不改变旧 C1、D01、B0、E01/E02 的结构、参数名及训练口径，不把新模块写入默认实验队列。所有新增模型默认从头训练任务头，不更新基础编码器。

## 1. 研究问题和交付边界

源域适配后的留类性能不能用全类 mIoU 替代。历史 D01 78.23、B0 78.59、C1 81.30 是全类成绩；D01 H1 Held 0.94、C1 H1/H2 Held 接近零，说明仍需比较新增类别的竞争力。OVRS Attention 是外部性能参照，不是对 C1 任务头的单因素消融。

| Variant | 视觉塔 | 打分前多层残差 | 输出 | 优先级 |
|---|---|---|---|---|
| D01（历史） | DINO | 无 | 双线性 | 历史锚点 |
| D03 | DINO | DINO 四层 | 两级引导残差 + 双线性 | 第一轮 Full15/H1/H2 |
| D04 | DINO | DINO 四层 | 双线性 | 可选，只在需分离多层收益时 |
| D05 | DINO | 无 | 两级引导残差 + 双线性 | 可选，只在需分离解码收益时 |
| D06 | DINO | DINO 全十二层 × 192 维 | 同 D03 | 仅当需排除单塔容量不足时 |
| C1 | CLIP + DINO | CLIP 十二层 + DINO 四层 | 原 C1 | 第一轮配对 |
| G03 | CLIP + DINO | 同 C1 | 粗分数交互 + 原 C1 解码 | 独立探索臂，先前检，不能替代 D03 |

C1 已有的 A（共享位移重组）与 B（区域→词、词→区域）沿用 [C1_STRUCTURE_REGION.md](C1_STRUCTURE_REGION.md)，B0 推理诊断沿用 [INFERENCE_FOLLOWUP.md](INFERENCE_FOLLOWUP.md)。不重新实现这些模块。F05 的条件融合、C2 的区域对齐保留为历史控制；尚不再加一个融合/对齐损失的组合网格。

## 2. D03 数据流和关键选择

输入图像归一化后仅进入 DINOv3 ViT-B/16。第 9、10、11、12 层（零基索引 8、9、10、11）经一次 get_intermediate_layers 提取，形状 [B,N,768]，384 输入 N=576；与 C1 的 DINO 分支相同。

- 基础种子：末层 → 768→512 线性投影（历史 D01 初始化）得到 z0。
- 多层残差：四个独立 LayerNorm + 768→128 投影，softmax 层权重加权；128→512→512 MLP 的末层零初始化，得到 z=z0+residual。
- 词表：冻结 OpenAI CLIP 文本塔生成 [K,512]，余弦乘原 CLIP logit scale 得粗 logits [B,N,K]。D03/D04/D05/D06 不保留 CLIP 视觉子模块，也不创建虚假的 CLIP 引导通道。加载官方完整 CLIP 文件仅用于校验原始哈希和取出文本参数。
- 引导解码：第 11、9 层的 DINO 引导，沿用 C1 的两级空间解码拓扑及类别共享计算。解码第二张分数图是 **学习后的末层投影** z0 与文字的余弦，而非声称 DINO 原生拥有图文对齐。双线性粗 logits 加解码残差；残差输出层零初始化。D04 不调用 decoder，D05 不创建 multilayer residual。

公平性：功能匹配而非强行等参数。D03 不复制视觉特征冒充双塔，不人为扩大模型。报告实际可训练参数和常驻参数；C1/D03 的显存、延迟只在相同设备与测量条件下比较。历史 D01 仍沿原实现加载 CLIP 完整对象，尽管没有 CLIP 图像前向，不能直接声称其常驻显存是严格单塔。

复审控制：D03 的任务头为 1,195,477 参数，C1 为 2,735,073。在 D03 低于 C1 且需要解释差距时，再运行 D06。D06 读取 DINO 0–11 共十二层，每层 192 维（末层基础投影及第 11、9 层引导与 D03 相同），共 2,618,589 可训练参数，距 C1 约 -4.26%。所有增加的参数真实参与多层融合，不是虚假等容量。D06 是容量/层读取的联合控制，不是单变量宽度消融。即使双塔优于 D06，也只能支持“在这些有竞争力的配置下双塔有优势”，不能证明任何 DINO 单塔都无法达到。

**首轮不训练 D06。** 若 D03 在接近 Seen 下持平或胜过 C1，避免为参数匹配另开任务。若差距明显且计算资源允许，再补 D06；不扩展更多宽度、层数或组合网格。

诊断 API：模型 eval 时调用 forward(images,text,score_stage="coarse"|"both")；coarse_logits 为尺度化 logits，D03 的 reference_scores 为未乘 scale 的学习投影余弦，C1/G03 的 native_scores 为未乘 scale 的原生 CLIP 余弦。coarse 不调用 decoder，both 返回最终 logits。不得将 D03 reference_scores 当成原生零样本语义。

## 3. G03：受限的局部语义证据检索（非论文定稿）

动机：C3/C4 传播任务分数本身，F05 动态融合两个任务分支，B0 混合实验直接引入冻结 CLIP 原始分数。G03 单独检验的是：在 DINO 的几何关系与当前文本解释共同约束下，从 **固定原生 CLIP 证据** 检索局部语义，而不是把任务头当前预测向邻居扩散。初始结果与 C1 逐位一致；所有 C1 共用参数同 seed 初始化一致。

对每个 patch i，只查看含自身的有效 3×3 邻域。DINO 768→32 得几何相似度；将当前 posterior 与共享的 512→32 文本投影加权计算语义 context（不学习 K 维权重）。邻域权重为几何和语义余弦之和除以 0.2 后 masked softmax，读取固定 CLIP logits。第一步 posterior 来自 C1 粗 logits，第二步来自第一次修正后的 logits，两个步骤完全共享参数。令 r 为检索分数，s 为当前 logits：

s_next = s + 0.25 * tanh(gain) * sigmoid(gate) * (r - s)

gate 只读当前最强类别 posterior、DINO 邻域一致性和冻结 CLIP 邻域置信度。gain 零初始化，学习有符号的有界系数：正值靠近检索证据，负值离开；不能将其宣传为必然保语义或固定正向混合。CLIP 证据和 DINO backbone 均脱离梯度，只有低秩投影、门控和普通任务头有梯度。空间开销含 [B,N,9,32] 与 [B,N,9,K]，无全图 N×N 或 B×N×K×D 特征副本。允许词表扩展与重排，不输入 labels 或 GT 区域。

默认训练两步；eval 用 --exchange-steps 0/1/2 对同一 checkpoint 做消融，0 仅禁用交互模块，**不是另一份独立训练的 C1**。完整 C1 与完整 G03 都需独立训练，才能比较整体收益。若两步并不优于一步，不把迭代复杂度作为贡献。且单纯两步优于一步也不能证明反馈有效：可能只是累计修正强度变大。

复审增加三个同权重、同修正强度的推理反事实。先执行完整 adaptive 轨迹，得到每位置每步有符号系数 alpha_t；其他臂使用完全相同的 alpha_t，但替换被检索的原始证据。两步合成系数为 1-(1-alpha_1)(1-alpha_2)：

| --exchange-mode | 修改对象 | 科研判据 |
|---|---|---|
| adaptive（默认） | 随语义状态更新检索 | 完整原始 G03 |
| matched_static | 两步均读取第一次检索证据 | 固定累计系数，检验更新检索是否更好 |
| matched_self | 固定读取本位置原生 CLIP 分数 | 检验空间检索优于同强度直接混合 |
| matched_geometry | 只按已学习的 DINO 几何匹配读证据 | 检验文本条件是否提供额外价值 |

这些是控强度的条件推理反事实，仍使用 adaptive 轨迹的门控，不是各机制独立训练后的性能上限，也不是效率对照。它们不增加训练臂；只在 G03 有值得解释的结果时运行。若 G03 只是牺牲 Seen 换 Held，仍必须与简单混合曲线比较，不能宣称独立价值。负 gain 代表远离原生证据；接近零代表模块影响弱。不能把负值或零值宣称为保护语义。G03 的默认训练与 v1 保持一致，未因复审增加训练损失、参数或改变更新策略。

## 4. 固定实验协议与执行

唯一首轮主比较：同预算 D03 vs C1，Full15、H1、H2 各 seed42，384，batch24，15 epochs，计划 11,310 更新；AdamW lr=1e-3、wd=.01、warmup300、cosine floor .1、grad clip1，FP32/TF32 off。源域全量 Val 6363，单方向、固定 prompt，无旋转、native 混合、额外对齐、伪标签或路由。H1/H2 训练 12 类，留类像素 ignore=255，评估完整 15 类；复用源数据审计和 remap 验证。最终固定第 15 轮，不用同一 Val 的开发子集选最佳。若需调节 gate、混合系数或取舍边界，先登记独立开发集，再作正式复验。训练更新数不足即报告不符合主协议。

在服务器已准备好 README 中的固定依赖、GPU、权重与完整源 manifest 后运行（下面变量替换为实际路径）。优先复用已满足同一协议的 C1 权重/报告；新目录用相同源清单，未经配对报告审计不要混用。

```bash
# 从 research/clip_dinov3
export CSERIES_EPOCHS=15 CSERIES_SEED=42 CSERIES_SIZE=384
export CSERIES_VARIANTS=D03 CSERIES_UNATTENDED=1
for split in Full15 H1 H2; do
  if [[ "$split" == Full15 ]]; then
    unset CSERIES_HELD_SPLIT
  else
    export CSERIES_HELD_SPLIT="$split"
  fi
  bash run_isaid_suite.sh preflight "$manifest" "$clip" "$dino" "$out/$split" 24
  bash run_isaid_suite.sh main "$manifest" "$clip" "$dino" "$out/$split" 24
done
```

若 C1 历史报告缺失协议字段，先按现有官方 runner 用原第15轮 checkpoint 重新评估（不修改原权重）；若权重训练本身不匹配，才独立重训 C1。需要重训某划分时用新的输出目录、CSERIES_VARIANTS=C1。G03 同理使用单独目录、CSERIES_VARIANTS=G03，先做前检，预先冻结检查条件，再按研究预算决定是否进行正式训练；D04/D05/D06 不默认启动；先完成 D03 与 C1 对照、G03 前检，有余力且研究价值明确才做其他训练。

```bash
python compare_encoder_reports.py --split H1 \
  --c1 /archive/H1/C1/eval/report.json \
  --candidate "$out/H1/main/D03/eval/report.json"
# G03 完整权重报告：同一命令加 --variant G03。
# G03 同权重推理：g03_out 指本次 G03/H1 的独立输出目录。
for steps in 0 1 2; do
  python run_combinations.py eval --manifest "$g03_out/held_data/manifest.json" \
    --clip-weights "$clip" --dino-weights "$dino" --device cuda --size 384 \
    --batch-size 1 --workers 2 --seed 42 --warmup 30 \
    --checkpoint "$g03_out/main/G03/train/final.pt" --exchange-steps "$steps" \
    --data-sha256 "$source_data_hash" --output "$g03_out/exchange_$steps"
done
# source_data_hash 从源数据前检 isaid_data_audit.json 的 data_sha256 获取。
# 若需解释 G03 的正结果，在上面的 eval 命令上保持两步，
# 追加 --exchange-mode matched_static|matched_self|matched_geometry，
# 各写独立 output；或者追加 --stage-audit 产生单次前向分阶段指标。
```

比较工具拒绝不同词表、数据摘要、训练清单、更新数、学习率策略、编码器权重、采样和推理设置；同时核对固定 CLIP/DINO 哈希、训练侧词表/prompt/dtype/ignore，重算混淆矩阵的每类 IoU 并比较真值像素支持；输出整体、Seen、Held、hIoU 及逐类百分点差值。旧报告若没有上述 checkpoint_training 字段，使用原权重重评；不要为了让比较通过而修改报告。它不是自动模型选择器，不判断显著性。不满足固定口径的历史报告应另列。主判据仍是近似 Seen 下的 Held、两划分一致性与逐类支持，再以多 seed 复验；若 Seen 存在明显差异，曲线比较和独立开发集校准是下一步，不将单点差值解释为匹配 Seen 的提升。

分阶段诊断：eval 追加 --stage-audit。仅允许原模型单尺度、单方向且不额外混合。每图同一次前向输出 stage_metrics，包含 native_scores（C1/G03）或 reference_scores（DINO 学习投影）、pre_exchange_logits（G03）、coarse_logits、final_logits；每阶段报告 Seen/Held/hIoU/逐类 IoU/混淆矩阵。G03 额外报告 exchange_gain_tanh、exchange_strength 的均值、绝对值和正负比例。没有重新训练、减少类别或改变像素计分范围。该报告不用于比较延迟或正式主表；常规 eval 保持原口径。

## 5. 验收与可交付标准

| 验收面 | 实现或测试 |
|---|---|
| 可重复、可恢复 | 复用现有 schema-2 checkpoint、hash、优化器/RNG 恢复和数据审计；新 variant 独立输出，默认队列不变 |
| 结构正确性 | D03/04/05/06 初始输出等于 D01；G03 初始和关闭交互均等于同参数 C1；多层和解码消融端点一致 |
| 词表与标签 | 1/12/15/23 类运行、类别重排等变；推理拒绝 GT；ignore 像素梯度为零 |
| 真实依赖接口 | 用固定上游源码、随机 CLIP 与 DINO 权重测试 CLIP 文本读出逐位一致、DINO 一次多层 forward、末层等价、无冻结参数梯度 |
| 训练数值 | 三步 AdamW 后各模块可获有限非零梯度；G03 修正幅度有界、同权重步数控制有效、反事实保持完全相同累计系数 |
| 兼容与资源 | 旧 variant 回归及严格加载，现有区域/推理控制不改；只新增 opt-in CLI，D03 无视觉 CLIP 常驻；不声称 CPU 测试证明真实 GPU 性能 |
| 正式放行 | 实际权重 SHA、CUDA 前检、batch24 显存、完整 15 轮状态及 Val 6363 报告必须通过。真实数据前检未做完不得宣布科研结果 |

测试命令：

```bash
# 按 README 安装固定源码和环境后
PYTHONPATH="_deps/CLIP:_deps/dinov3:${PYTHONPATH:-}" \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -p 'test_*.py' -v
bash -n run_isaid_suite.sh
python test_isaid_suite.py
```

无固定上游源码的环境会跳过真实依赖接口测试，不得把跳过计为通过。CPU 随机权重验收与正式 GPU 前检是两道不同的门。


本次开发验证记录（2026-12-02）：Python 3.12、PyTorch 2.10.0+cpu；使用 README 指定的 CLIP 与 DINOv3 源码 commit，v1 的 111 项 unittest 全通过，无跳过；Bash 语法检查与 diff whitespace 检查通过。另与父提交的核心逐一进行 17 个历史 variant 的同 seed state-dict、严格加载及加扰动权重后的输出逐位对照，均相同。真实预训练权重、实际数据和 GPU 未在本环境运行；服务器仍需前检。原项目正式训练环境采用 README 中固定的 PyTorch/CUDA 版本，不以本次 CPU 测试替换。


复审 v1.1 验证记录（2026-12-02）：117 项 unittest 全通过，无跳过；独立 Bash 调度 fixture（含 D06 的显式选择）通过。与 v1 提交的 21 个 variant 比较，同 seed 参数及严格加载、扰动参数后的默认输出逐位相同；D03/D06/G03 使用真实生产头宽度、24×24 token 网格、256×256 输出，单图 CPU 合成输入完成 3 个有限梯度优化步及 12→15 类推理。没有实际权重、完整数据和 CUDA 前检，不能将其称为正式实验完成。保留固定配方，不扩大第一轮训练矩阵。
