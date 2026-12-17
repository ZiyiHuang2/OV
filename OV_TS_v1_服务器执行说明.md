# OV NextGen 训练策略增量 v1

GitHub 分支已包含代码，直接从仓库根目录使用，无需再次解压。仅使用原始 ZIP 时，在 ZiyiHuang2/OV 的 f6d170ce6b5e6e1c3622e46e5c70793e9271053f 独立干净工作树根目录解压。包内 research/ov_nextgen 和 research/ov_pilot 来自原始 v1.3.1，research/ov_ts 是独立训练副本。ov_strategy 含此前的训练审计。无需覆盖已安装的旧工作树。依赖原 N 系列 Python 环境及 SciPy。权重、训练数据和历史仓库不在包内。勿把旧版文档中的本地检查结果当作当前服务器结果。

## 先做预检

继承原 N00 环境，设置 SOURCE_MANIFEST、SOURCE_NAME、DINOV3_REPO、BACKBONE、HEAD、BPE、BACKBONE_SHA256、HEAD_SHA256、BPE_SHA256、N00_BEST。各段单独执行，第一次失败即停。核对 88754/4700、35 类、历史权重和测试词表。已有相同指纹的结果可复用。

~~~bash
set -euo pipefail
sha256sum -c OV_TS_SHA256SUMS
P=research/ov_pilot/pilot.py
R="runs/ts-$(date +%Y%m%d-%H%M%S)"
python "$P" check --out "$R/check"
python "$P" observe --n00 "$N00_BEST" --samples 8 --out "$R/n8"
python "$P" observe --n00 "$N00_BEST" --samples 256 --out "$R/n256"
python "$P" smoke --microbatch 4 --out "$R/original"
~~~

确认原版通过后运行增量预检。9 个配置各 5 步，K1 微调只验教师路径。保留完整学习率计划。新目录避免覆盖。显存不足时微批改 1，记录失败臂。手动确认每项损失、非零视觉梯度、耗时与显存。脚本不启动正式任务。

~~~bash
bash research/ov_ts/smoke_ts.sh "$R/ts-smoke" 2
python ov_strategy/crop_replay.py --source-manifest "$SOURCE_MANIFEST" --samples 2048 --out "$R/crops.json"
~~~

## 正式实验分开运行

优先保留原 K1/K2 与 E/X 实验。先用原 Pilot 的 kd 和 space 各 400 步预检，K2 必须完成别名、上下位概念、保护类别审核，不能用 draft。对比 K1、K2 用相同蒸馏权重和步数。原系列按 research/ov_pilot 的执行说明运行。增量对照均使用 ov_ts 的同臂 TS00，不跨版本续训。建议第一轮为 E00 对 TS02、TS03，XQ-R 对 TS01，K0 对 TS04。无需每个模型跑遍所有策略。

| treatment | 行为 |
|---|---|
| TS00 | 原训练路径，骨干冻结 |
| TS01 | 对 D4 前原图统一增强，整图和局部共享像素。亮度与对比度各 0.5，范围 0.85 至 1.15，Gamma 同范围概率 0.3，饱和度 0.9 至 1.1 概率 0.3，噪声和模糊概率 0.2、0.1。随机源独立，不改变裁块 |
| TS02 | 末两层 Q/V 全秩增量 |
| TS03 | 末两层完整参数，编码器保持 eval 行为，文本冻结 |
| TS04 | 有效双视图按整图 0.5、融合 0.4、局部 0.1 分配。E/X 同时重分 CE 与 BCE，辅助项不变 |
| spread | 沿用 D4 与每图每轮一次局部抽样，跨五轮分散位置。只在真实标签重放支持时使用，不能凭覆盖面积判定有效 |

TS02/03 默认头部 2e-4、视觉 2e-6，同步余弦调度、全局裁剪。K 系列额外复制整套视觉骨干提供固定参考，门控和教师均读取原始特征，每视图多一次前向。报告资源开销。E/X 无此副本，E04-K1 禁止微调。每次只选一个策略。下例会完整训练，预检阶段不要运行。

~~~bash
T=research/ov_ts/run.sh
bash "$T" train --arm E00 --treatment TS02 --save-trajectory --output "$R/E00-TS02"
bash "$T" eval --checkpoint "$R/E00-TS02/best.pt" --dataset-name "$DEV_NAME" --manifest "$DEV_MANIFEST" --mode whole_plus_slide --output "$R/dev-best"
bash "$T" eval --trajectory --checkpoint "$R/E00-TS02/trajectory-1.pt" --dataset-name "$DEV_NAME" --manifest "$DEV_MANIFEST" --mode whole_plus_slide --output "$R/dev-1"
~~~

默认五轮 55475 步、有效 batch 8、微批 4、seed 42，按源域验证选 best。中断使用相同参数、同一目录加 --resume。可选 --save-trajectory 会另存第 1、3、5 轮模型，不含优化器。仅用于开发，不能作为正式最佳权重。观察固定清单上的整图与滑窗、严格未见类、缺席误报、小目标、逐集净收益。十集用于开发，另留未参与选择的最终数据。入围实验追加种子 3407 与 2026。

## 已验证范围

从仓库根目录运行 (cd research/ov_ts && python -m unittest discover -v)。CPU 51 项通过，含继承的 47 项和新增 4 项。模拟编码器与真实预测头，逐参数验证两种微调的中断恢复，检查冻结参考、局部损失、光度与裁剪、八种方向的坐标。未跑真实 GPU、真实权重和遥感训练。本地缺少 CUDA、数据清单及真实权重。GitHub 修订版补充了同模型 TS00 对单项策略的严格比较。使用 python research/ov_ts/compare.py --output result.json ablate baseline/report.json candidate/report.json，正式结果须来自完整训练的源域 best。
