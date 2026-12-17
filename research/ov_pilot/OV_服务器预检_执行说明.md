# OV NextGen KE v1.3.1　服务器预检与配对观测

本包供能够访问上次 N00 训练环境的执行者使用。目标是用真实源域数据判断额外视觉细节是否改善类别判断，并验收 K、E、X 的训练路径。不要启动完整训练，不要改动正在运行的目录，不要用外域成绩选超参数。

## 准备与第一条命令

从 ZiyiHuang2/OV 的 N 系列提交 f6d170ce6b5e6e1c3622e46e5c70793e9271053f 建立单独工作树。将 ZIP 解压至该工作树根目录。包中提供完整的 research/ov_nextgen 和新增的 research/ov_pilot，原 v1.3.1 内容逐字节不变。不包含上游仓库、GPU、权重或数据。若已安装同版 v1.3.1，只需复制 research/ov_pilot。请在 Linux 的原 N00 Python 环境中执行。

沿用 N00 实际启动脚本或已审核的环境文件，导出 SOURCE_MANIFEST、SOURCE_NAME、DINOV3_REPO、BACKBONE、HEAD、BPE、BACKBONE_SHA256、HEAD_SHA256、BPE_SHA256。这里 HEAD 是 DINO.txt 头权重路径。不要编造路径、根据待验文件自行回填哈希或只把草案的 reviewed 改为 true。缺参数时 check 会一次列出缺项。所有命令从 OV 仓库根目录执行，使用作业已经分配的 GPU。每条命令使用全新的输出目录，不覆盖同名实验。

~~~bash
set -euo pipefail
P=research/ov_pilot/pilot.py
R=runs/pilot131
python "$P" check --out "$R/check"
~~~

check 只核对当前依赖、原包校验和、BF16、权重文件指纹、DINOv3 提交、清单、训练与验证路径重叠，并抽读两个划分的首、中、尾样本。它不加载模型，不证明全部样本可读。查看 environment.json 的 ok、historical_counts_match、source.classes 和 source.val_classes。预期 88754 张训练、4700 张验证、35 个训练类。数量不同可做观测，批量训练预检会停止，避免错跑其他划分。

## 第一阶段　直接利用已训练模型

优先使用上次 N00 完整源域训练选出的 best.pt。将 N00_BEST 指向该权重，模型身份与划分会按原流程校验。同一次评估就能得到 Native、门控与解码结果。首次只取 8 张确认显存，正式诊断用固定种子抽取 256 张源验证图，每图随机一个裁块。两次样本前缀重合，不得把结果相加。

~~~bash
python "$P" observe --n00 "${N00_BEST:?}" --samples 8 --out "$R/n00-8"
python "$P" observe --n00 "$N00_BEST" --samples 256 --out "$R/n00-256"
~~~

若没有 N00 best.pt，可先运行下面的冻结 DINO.txt 观测，只输出 native。传入失配的 N00 不会静默退回 Native。

~~~bash
python "$P" observe --samples 256 --out "$R/native-256"
~~~

**主对照是 L 到 H。** G 是整图编码后回投到裁块的结果。H 是原图直接裁剪后送入 384 输入。L 在完全相同的裁剪范围内，按整图缩放后的有效采样密度先做抗混叠降采样，再交给相同编码器。对于边长 s、原图高 H₀ 宽 W₀，L 的两边分别取 round(384s/H₀) 和 round(384s/W₀)，限制在 1 至 s。L 与 H 使用相同位置、词表、输出网格和真值。GL 和 GH 表示整图与两种局部分数等权融合后的多类决定。

这能检验同视野内保留额外采样信息的效果。重采样滤波和边界插值也会影响结果。L 未精确重建整图处理器内部的视觉信号，G 到 L 还会改变上下文、物体尺度与位置。不能把 G 到 H 直接解释成纯分辨率收益。没有实际降低采样数的图像不进入涉及 L 的对照，degraded_images 为零时对应条目缺失，不能解读成收益为零。G 到 H 使用全部抽样图，禁止把不同分母上的差值直接相减。

### 如何读 observation.json

| 键 | 能回答的问题 |
|---|---|
| comparisons → native/L_to_H | 同一视野保留更多采样细节后，冻结图文模型能否认对更多像素 |
| comparisons → gated/L_to_H | N00 门控后的类别分数能否利用这些细节 |
| comparisons → decoded/L_to_H | 局部解码后收益是否仍在 |
| comparisons → decoded/GL_to_GH | 加入相同整图分数后，局部细节还有多少作用 |
| native_recovery_trace | 只跟踪 Native 从 L 错到 H 对的同一批像素，列出门控与解码两阶段的保留和丢失 |
| comparisons → H/native_to_gated、H/gated_to_decoded | 固定 H 输入，各阶段净纠错情况 |

每组分别提供 all、band、interior、lt256。边界带与小区域按完整原图真值生成后再裁剪，避免将被切断的大区域当成小目标。lt256 是四连通区域面积小于 256 个标注像素，可能包含背景碎片。分组有交集。fixed 是纠正数量，broken 是改错数量，net_accuracy_pp 是净正确率变化，miou_delta_pp 是分组 mIoU 变化，二者不可混用。mIoU 采用原协议中真值或预测非空类的平均数，前后有效类集合可能变化，请结合 per_class 查看。区间只针对净正确率，对有效样本图像做 1000 次成对重采样。图像可能来自同一地区，该区间不代表独立跨地区置信度。没有分母时结果为空。

如 Native 在内部区域和多个类别都有增益，但 decoded_retention 低，应检查 N00 的任务化处理为何丢失已纠正的证据。若主要改善只出现在边界，优先把 X 定位为空间细化。若 Native 没有稳定收益，不能据此否定更强视觉模型，先比较 K0、K1、K2。同样，源验证裁块不能证明未见概念提升，也不能作为外域基准排名。

## 第二阶段　真实训练路径验收

~~~bash
python "$P" smoke --microbatch 4 --out "$R/smoke"
~~~

smoke 串行运行 K0、K1、E00、E01、E02-P、E02、E03、E04、X0、XQ、XQ-R、XQ-A，每个只跑 5 步，共 60 步。逐组启动独立进程，反复加载真实权重会产生开销。先看日志、峰值显存和各步有限性。若显存不足，以新目录将全部对照的 microbatch 统一调为 2 或 1，保持有效 batch 8。不自动重试、续训或提交集群任务。以下两条为独立的短程预检，按可用算力选择，不会自动跟随 smoke 运行。

~~~bash
python "$P" kd --microbatch 4 --out "$R/kd"
python "$P" space --microbatch 4 --out "$R/space"
~~~

kd 默认运行 K1 的蒸馏权重 1、5、10，各 400 步。space 运行 X0、XQ、XQ-R、XQ-A，各 400 步。训练使用原 5 轮调度的开头，汇总采用热身后的第 325、350、375、400 步，五步验收则保留全部步。给 check、smoke 或 kd 添加 --k2-vocab 指向经过审核的 35 词 JSON，才会包含 K2，且词表仍需人工核对同义与上下位泄漏。kd 加 K2 后合计 2400 步。程序不替你决定 KD 权重。训练预检不产生可用于正式比较的 best.pt。

### 回传结果

优先保留 check/environment.json、n00-256/observation.json、smoke/summary.json 和实际运行阶段的 summary.json。出现问题时附失败配置的日志和 probe.jsonl，不需要上传原图、权重或认证信息。环境报告包含源类别名，观测报告包含源样本 ID 和哈希，跨环境传输前按项目要求处理。

## 已验证范围

CPU 下用小型模拟编码器、真实 N00 预测头、模拟清单验证了坐标、分组、阶段追踪、权重校验和 12 个训练入口的五步汇总。训练入口测试在进程内替换了真实权重加载和子进程启动，使用 64 输入与小词表。没有在 GPU 运行真实 DINO.txt。可通过以下命令复跑。

~~~bash
python -m unittest discover -s research/ov_nextgen -v
python -m unittest discover -s research/ov_pilot -v
~~~
