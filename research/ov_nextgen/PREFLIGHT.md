# OV NextGen KE v1.3.1 真机预检

在 README.md 指定的 OV 基准根目录操作。按其中的首日说明导出源清单、DINOv3 路径、DINO.txt L/16 权重、BPE 及其校验值。预检目录与正式训练目录分开。下列命令会直接使用指定环境的 GPU，不提交调度任务。选择权重时只看源域，十个外域集作为开发评估集。

~~~bash
set -euo pipefail
D=research/ov_nextgen
sha256sum -c "$D/SHA256SUMS"
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST"
python -m unittest discover -s "$D" -v
~~~

## X 组

请先看 [验证报告与命令](OV_v1.3.1_验证报告.md)。所有 X 训练探针自动统计按类划分的锚点支持，XQ-R、XQ-A 额外计算移除修正前后的分差与纠错。X 组使用相同的骨干、输入和双视图监督，不要求先运行 K 组。建议先跑 source train 的 support_probe.py，再对 X0、XQ、XQ-A 使用独立目录做反传预检。X 组不启用显式空间监督，因此训练记录没有 E03/E04 的 coverage_counts。

## K 组

~~~bash
bash "$D/run.sh" train --arm K1 --max-steps 5 --probe-every 1 --output runs/check-K1
bash "$D/kd_preflight.sh" runs/pilot-K1 K1
python "$D/preflight.py" --after-step 300 runs/pilot-K1/kd{1,5,10} > runs/pilot-K1/post_warmup.json
~~~

第一条验收真实权重与反传。第二条固定初始化种子和采样顺序，以 1、5、10 三种权重分别从头训练 400 步，延用完整训练调度。只读源域，不自动续跑。通过 STEPS 可选 300 至 500 步。前 3 步和每 25 步记录探针。summary.json 排除前 50 步，给出 p10、中位数、p90、末值及观测数。默认 warmup 为 300 步，第三条只统计热身结束后的 4 个观测点。若只跑 300 步请跳过第三条。没有有效观测时汇总器会报错。

重点检查 adapter.ratio、interaction.ratio 和各自 cosine，对照 abs_error、seg、clip_factor 及跳步数。ratio 已乘 KD 权重。初始误差接近零与初始化相符，负余弦本身也不能判定迁移好坏。检查信号是否持续可测、是否伴随异常裁剪或源分割恶化。未发现合适权重时先查原始 probe.jsonl。确定后固定 KD_WEIGHT，K1、K2、K3 共用。预检不作为正式检查点。

### 留出词表

两份草案均未批准。checks/vocabulary_risks.json 列出部分待审概念。结合实际源域类名、目标标注规范和严格留出定义，把需隔离的别名、翻译及相关概念明确列入 semantic_groups。例如保护 photovoltaic array 时，核查 solar panel 和 solar farm。组名和组员一起检查。若同一组跨训练与留出集合，或同时命中源标签与扩展词，审核失败。每组需完整列出相关词，程序不推断未声明关系或跨组传递。保留人工审核结果并冻结版本，K3 应包含审定的 K2 词表，固定每步查询数量。没有真实清单时无法给出未见概念保证。

~~~bash
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST" --arm K2 --vocab "$VOCAB35"
python "$D/audit.py" --source-manifest "$SOURCE_MANIFEST" --arm K3 --vocab "$VOCAB128" --parent-vocab "$VOCAB35"
~~~

若单独预检 K3，使用 bash "$D/kd_preflight.sh" runs/pilot-K3 K3 "$VOCAB128" "$VOCAB35"。K2、K3 的 semantic_groups 和 heldout 需一致，K3 必须逐字保留审核后的全部 K2 词项。程序记录父词表 SHA。不同拼写的同义关系仍需人工审查。

## E 组

~~~bash
for arm in E00 E01 E02-P E02 E03 E04; do
  bash "$D/run.sh" train --arm "$arm" --max-steps 5 --probe-every 1 --output "runs/check-$arm"
done
python "$D/preflight.py" --after-step 0 runs/check-E0{0,1,2-P,2,3,4} > runs/check-E.json
~~~

5 步只验收设备、有限值、冻结编码器及梯度路径。检查覆盖偏差可在新目录延长 E03/E04 预检并增大探针间隔。E03/E04 是否训练取决于空间监督是否有效，不以 E02 胜出为前提。可选的 E00 单独 CE 对照使用 train --arm E00 --bce 0，单独建目录。它能检验 BCE 的作用，仍无法把 E00 与 N00 的其他差异归给单个模块。

branches 中的 preclip_l2、postclip_l2、update_l2 分别量化分支在统一裁剪前后的梯度和优化器执行后的参数改变量。no_supervision 列出两个视图都没有有效空间监督的采样步。E04 只切断分割经归属权重的反传，动量与衰减仍可能推动参数变化。整批像素均被忽略时跳过优化。

ce、weighted_bce、weighted_kd、weighted_space 单独记录各项实际损失。layer_grad_l2 记录主要线性层、注意力和卷积的裁剪前梯度。新增 informative_fraction 的分母与 coverage_valid_sites 一致，分子只包含同时存在可靠同类锚点和其他合法候选的位置。检查该比例和空间分支实际梯度，避免把整片同类地物的高覆盖误读为高监督强度。原损失归一化不变。

coverage 仅统计探针步。按视图和类别，以训练视图缩放后的四连通区域计面积，分为小于 256、256 至 1023、至少 1024 像素。component_retention 记录其中有多少连通域仍被空间网格采到。coverage_valid_sites 是有可靠邻居的中心数除以采样到的该类有效中心数。分母为零写 null。连通域是尺度近似，不能等同实例，缩放前已经丢失的目标无法计入。原 spatial_coverage 包含忽略位置，分母不同。

### 独立查询

预先固定阈值和报警面积，以下 0.5 和 1 像素仅为调用示例。禁止用目标测试结果反向选参。E_CKPT 指向 E 系列 best.pt，TARGET 和 DATASET 分别为目标清单与名称。

~~~bash
bash "$D/run.sh" eval --checkpoint "$E_CKPT" --manifest "$TARGET" --dataset-name "$DATASET" \
  --binary-threshold 0.5 --min-alarm-pixels 1 --output runs/E-query
~~~

同一次推理同时保留原 Argmax 和逐类独立阈值判断。binary 的比例均为 0 到 1。每类 IoU、Precision、Recall 先在真值含该类的图像上汇总有效像素。缺席时另计触发报警的图像比例 false_alarm_rate 和被误报的有效像素比例 absent_pixel_fpr。宏平均只纳入分母非零的类，同时报告纳入数量。

有效区没有该类标注只能说明标注阴性。缺标数据可用 --absent verified.json 指定人工确认的缺席图像和类名，例如 {"tile_12":["road","lake"]}。只对名单中的缺席配对计分，仍排除 ignore。与真值矛盾或包含未评测 ID 会报错。正例像素指标仍需完整的有效区标注。compare.py 比较全为二值报告时会核对阈值、报警面积、负例清单与推理协议。

## P 组

~~~bash
bash "$D/run.sh" diagnose --checkpoint "$CKPT" --manifest "$TARGET" --dataset-name "$DATASET" \
  --extra "$D/configs/extra.example.json" --largest 2 --host-maps --workers 0 --output runs/P-stress
~~~

CKPT 指向历史 N 或 K 系列 best.pt。使用与正式诊断一致的额外查询和类别对。--largest 逐张读取图像头，推理前写出 stress_samples.json。只估算 FP32 阶段图及滑窗累积副本，不能代替峰值测量。成功后 report.json 记录 CUDA 峰值 allocated 和 reserved，压力样本禁止进入 compare.py。--host-maps 将高分辨率插值、累积和统计放到主存，骨干和低分辨率解码仍在原设备，可能显著增加主存用量与耗时。正式诊断沿用预检通过的路径。若要改用默认设备路径，先在新目录去掉 --host-maps 再测一次。CPU 和 CUDA 插值可能有浮点差异，建议先在同一小样本对比两条路径。

checks/stress_cpu.json 对应 python "$D/test_stress_cpu.py" 的 Linux 合成负载。图像为 2048×2048 像素的测试输入，模拟编码器内部输入边长为 64，15 个原类与 3 个新增类。该脚本单独运行，峰值进程常驻内存约 4 GiB，不能据此推断真实模型显存或正式吞吐。
