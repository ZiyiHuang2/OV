# V / T / S 运行手册

在 myserver 的 huangziyi/ov_mseries 工作目录使用带 OpenAI clip 的 OV Python 环境。将本目录作为 OV/research/ov_dual 使用，沿用同一 checkout 的 ov_transfer_next、ov_transfer 和 clip_dinov3。训练和评测必须来自同一版代码。以下 plan 命令只输出命令行，不执行训练。GPU 由实际调度时选定。

## 当前首轮，三张表分开看

|问题|对照 → 候选|第一步|
|---|---|---|
|按区域重新识别有没有用|R0 原生 → R1 掩码引导 CLIP 读取|免训练，直接九域|
|第二塔提供什么|V0 单塔 → V1 直接加 CLIP → V3 让 DINO 决定 CLIP 从哪里读取|完整 COCO，同一步评九域|
|遥感标签怎么用|S0 过滤 COCO → S1 直接混训 / S2 面积加权邻接监督|H1 全词表和九域，保留有价值的方案再复验 H2|

Vcap、V2、S1a 与 T 仍可单独调用，首轮不排。R 不读分割权重，--stop 对 R 无作用，沿用公共评测器的 COCO 清单路径只作为接口输入，报告中 source 为空。V3 和 R1 共享冻结 CLIP 前 11 层的提取代码。新版 S2 取代旧中心点采样，不能复用旧实验快照。

~~~bash
D=OV/research/ov_dual
for v in R0 R1; do python "$D/plan.py" "$v" --target nine; done
for v in V0 V1 V3; do python "$D/plan.py" "$v" --stop 20; done
for v in S0 S1 S2; do python "$D/plan.py" "$v" --split H1 --stop 20; done
# 仅在对应 20 步任务完成后恢复。其他组同理
python "$D/plan.py" V3 --stop 5000 --resume
python "$D/plan.py" S2 --split H1 --stop 5000 --resume
~~~

S 组从同一预训练编码器、新 A04 头开始。H1、H2 分开跑。两个数据源的采样顺序各自由 seed+epoch 决定，尾批保留。先删除留类和 plane/airplane 别名，将对应标签改为 255，去掉原图没有有效标签的样本。保留原始 COCO 图片与遥感图中忽略区域的视觉上下文。不能排除上位词、预训练数据或近重复场景覆盖。S0 不回传遥感损失。S1 与 S1a 的系数由相同的前 16 批初始共享层梯度确定，S2 另算一次。恢复使用已保存系数，不再校准。

## 评测

~~~bash
python "$D/plan.py" V3 --stop 5000 --target nine
python "$D/plan.py" V1 --stop 5000 --target nine --mode repeat
python "$D/plan.py" V1 --stop 5000 --target nine --mode T2 --phrases data/descriptions/m06_bank_grouped42.json
python "$D/plan.py" V2 --stop 5000 --target loveda --mode T2 --side clip --phrases data/descriptions/m06_bank_grouped42.json
python "$D/plan.py" S2 --split H1 --stop 5000 --target isaid
~~~

nine 为九条外域评测命令。默认 T0 使用十模板，repeat 重复前两条。T1 同义表达、T2 外观描述、T3 子概念都从文件读取每类两条完整英文短语，叠加十模板后归一化平均。格式为 {"road":["phrase one","phrase two"]}，键须与目标类别完全一致。T4 将 T3 的两条短语按类别循环错配。T5 将 T3 的每条短语分别重复两次并拼到原十模板，独立前向两次，对解码后 logits 做温度 1 的 log-mean-exp；这包含两次完整交互，不等于只替换原型聚合函数。T1、T3 需先依据标注手册确定词库。T2 已有 M06 文件，勿当作同义词或子概念。V2 默认只改 DINO.txt，--side clip 只改 CLIP。其他组只有 DINO.txt。

## 从 report.json 比较

~~~bash
python "$D/compare_matrix.py" runs/paired_eval/{R0,R1}/native
python "$D/compare_matrix.py" runs/paired_eval/{V0,V1,V3}-seed42/5000/dino/T0
python "$D/compare_matrix.py" --holdout runs/paired_eval/{S0,S1,S2}-seed42/H1/5000/dino/T0
~~~

示例使用 Bash 大括号展开，待所有对应评测完成后运行。V/S 读取 runs/summary/isolation_{coco41,isaid}.json 的既有字节重叠审计，核对清单摘要、目标图数、采样、文本条件、模型权重和协议。不会重算全库 SHA。九域按各域 mIoU 等权。H1/H2 全 15 类参与竞争，报告 12 类参考、3 类留出、调和均值和逐类结果。V 和 S、H1 和 H2 分表。控制组不足时不把数字解释成机制证据。

## 回归

python OV/research/ov_dual/test_matrix.py 使用临时合成数据与旧项目测试编码器，实际执行小型优化及断点恢复。test_dual.py 依赖 challenge/intervene.py 与真实预训练权重，在 challenge 目录运行。上述验证不覆盖正式 GPU 收敛。
