# 部署与验证

## 服务器部署

在仓库根目录运行。使用带有 `venv` / `ensurepip` 的 Python 3.10，并准备 NVIDIA 驱动、CUDA Toolkit（含 `nvcc`）、CUDA 支持的 GCC/G++、Git、curl 和系统编译工具。
PyTorch 固定为 cu118，服务器建议使用 CUDA Toolkit 11.8 编译扩展。

```bash
# 替换为服务器上的实际路径。
PYTHON=python3.10 \
DATASET_ROOT=/srv/datasets/rdpn_datasets \
CUDA_HOME=/usr/local/cuda-11.8 \
CC=gcc CXX=g++ \
bash scripts/setup_local.sh

source .venv/bin/activate
bash scripts/check_local.sh
bash scripts/run_epoch1.sh
```

安装脚本会创建 `.venv`，安装 `requirements-local.txt`，检出固定版本的 Detectron2 并编译 CUDA / FPS 扩展。已有 `datasets` 目录或软链接时，可以省略 `DATASET_ROOT`；已有路径与显式指定的路径应保持一致。
`CUDA_HOME` 省略时从 PATH 中的 `nvcc` 推导；`CC` / `CXX` 默认使用 `gcc` / `g++`，按 CUDA Toolkit 的编译器支持范围指定。
GPU 架构默认由 PyTorch 检测；跨机器构建时通过 `TORCH_CUDA_ARCH_LIST` 显式指定目标 GPU 架构。`MAX_JOBS` 默认 2，可按服务器内存调整。

数据需提前准备，目录结构见 [readme.md](readme.md#datasets)。LM 验证与 LM13 试运行使用：

- `datasets/BOP_DATASETS/lm/`：模型、图像列表、真实 RGB-D 图像、场景标注和 `xyz_crop` 元数据。
- `datasets/BOP_DATASETS/lm/test/test_bboxes/bbox_faster_all.json`：LM13 测试检测框。
- `datasets/lm_imgn/`：合成训练集及相应元数据。
- `datasets/VOCdevkit/VOC2012/`：训练背景图像。
- `datasets/BOP_DATASETS/lm/train_pbr/`、`datasets/BOP_DATASETS/lmo/`：当前环境检查所需路径。

数据和元数据下载入口见 README。安装脚本负责链接已有数据；`check_local.sh` 会下载并校验官方 ape 权重。首次完整训练还需要下载 ResNet34 ImageNet 初始化权重。
`CUDA_VISIBLE_DEVICES` 可选择服务器 GPU，例如 `CUDA_VISIBLE_DEVICES=1 bash scripts/check_local.sh`。
调整完整一轮试运行的 batch 时，修改 `configs/local/lm13_epoch1.py` 的 `SOLVER.IMS_PER_BATCH`；汇总脚本从输出目录保存的配置读取 batch。

### 文件管理

- `configs/local/*.json` 是数据集定义，`*.lst` 是固定验证样本列表，随代码提交。
- `output/` 中的 JSON 报告、日志、评估结果和检查点均为执行产物，由 Git 忽略；下文列出的输出会在运行脚本时生成。
- `.cache/` 为可重新生成的数据索引缓存；`.venv/`、`.deps/`、`datasets/` 和 `pretrained_models/` 也由 Git 忽略。
- 历史验证结论保留在本文；临时状态、重复报告和安装重试日志可在核对后清理。训练检查点、训练损失及原始评估日志可留在本地。

### 驱动检查

部署前执行 `nvidia-smi`。出现 `Driver/library version mismatch` 时，检查已加载的 NVIDIA 内核驱动与用户态库版本；驱动更新后通常需要安排重启，再执行 CUDA 验证。
本次提交前的复检遇到该错误及 CUDA 初始化错误 804，GPU 验证停在环境检查阶段；语法、配置、pip 依赖检查及已有检查点 / 预测结果校验通过。下文性能与训练结论来自此前完成的运行。

## 本机验证环境

```bash
cd /home/an/Desktop/RDPN6D
source .venv/bin/activate
```

- Python 3.10.20，独立 `.venv` 包目录；基础解释器为 `/home/an/miniconda3/envs/FSDC/bin/python`。
- PyTorch 2.2.1+cu118、torchvision 0.17.1+cu118。
- Detectron2 0.6，源码提交 `70f454304e1a38378200459dd2dbca0f0f4a5ab4`。
- MMCV 1.7.2、PyTorch Lightning 1.6.0、NumPy 1.23.5。
- RTX 2080 Ti，11GB 显存；CUDA 11.8 PyTorch 运行库。
- Detectron2 使用系统 CUDA 11.5、GCC/G++ 10 编译，目标架构 `sm_75`，CUDA 算子实测通过。
- 数据软链接：`datasets -> /media/an/4T/datasets/rdpn_datasets`。

依赖清单：`requirements-local.txt`；完整安装版本：`output/setup/requirements-freeze.txt`。
本机配置保留旧版训练入口依赖，使用 pip 24.0 安装 Lightning 1.6.0。
系统 Python 缺少 ensurepip，因此选用了已有的 Python 3.10 解释器创建虚拟环境。

重新安装命令：

```bash
PYTHON=/home/an/miniconda3/envs/FSDC/bin/python \
DATASET_ROOT=/media/an/4T/datasets/rdpn_datasets \
CUDA_HOME=/usr CC=gcc-10 CXX=g++-10 TORCH_CUDA_ARCH_LIST=7.5 \
bash scripts/setup_local.sh
```

## 已完成的实际检查

| 检查 | 结果 |
| --- | --- |
| pip 依赖一致性 | 通过 |
| CUDA 卷积前向与反向 | 通过 |
| Detectron2 CUDA rotated NMS | 通过 |
| C++ FPS 扩展 | 通过 |
| 16 组真实 RGB、深度和 XYZ 文件完整性 | 通过 |
| 官方 ape 权重推理 | 4 张真实 LM RGB-D 图像，通过 |
| 原始训练入口 | 16 张真实图像、batch=2、FP32、8 次参数更新，通过 |
| 检查点保存 | 包含模型、优化器和调度器，通过 |
| 检查点重新加载推理 | 4 张图像，预测与训练后直接推理一致，通过 |

训练日志记录峰值显存约 971 MiB（PyTorch 分配统计）。
验证范围为 LM ape、GT 边界框和短程训练；完整数据集训练及精度评测可使用下方常规启动命令。

官方权重：`pretrained_models/rdpn_lm_ape.pth`，来源为
`https://huggingface.co/NTU-AI2Lab/RDPN/resolve/main/checkpoints/lmso/ape.pth`。
SHA256：`e3a443bcfba385aa6999d54eca38fd0e03efa7b25356c7237d974a2878acb700`。

## 复现检查

```bash
bash scripts/check_local.sh
```

输出位置：

- 汇总报告：`output/local_smoke/verification.json`
- 环境报告：`output/setup/environment-check.json`
- 官方权重推理日志：`output/local_smoke/official-inference.log`
- 训练日志：`output/local_smoke/training.log`
- 训练损失：`output/local_smoke/train/metrics.json`
- 训练检查点：`output/local_smoke/train/model_final.pth`
- 重新加载推理日志：`output/local_smoke/reload-inference.log`

仅运行推理：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python core/gdrn_modeling/main_gdrn.py \
  --config-file configs/local/lm_ape_smoke.py --num-gpus 1 --eval-only \
  --opts MODEL.WEIGHTS=pretrained_models/rdpn_lm_ape.pth \
         OUTPUT_DIR=output/local_smoke/official_inference
```

仅运行短程训练：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python core/gdrn_modeling/main_gdrn.py \
  --config-file configs/local/lm_ape_smoke.py --num-gpus 1
```

使用原始 LM13 配置进行常规训练，建议先使用 batch=2：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash core/gdrn_modeling/train_gdrn.sh configs/gdrn/lm/a6_cPnP_lm13.py 0 \
  --opts SOLVER.IMS_PER_BATCH=2 DATALOADER.NUM_WORKERS=2 \
         OUTPUT_DIR=output/local_train/lm13
```

该命令使用原始训练集配置（LM real + lm_imgn），首次启动会下载 ResNet34 ImageNet 初始化权重。
已链接的数据包含 LM、LM-O、lm_imgn、VOC2012；YCB-V、MP6D 等配置按各自数据要求准备后使用。

## 完整 1 epoch 试运行

```bash
bash scripts/run_epoch1.sh
# 重跑时使用新的输出目录：
OUT=output/local_epoch1/lm13_repeat bash scripts/run_epoch1.sh
```

配置为 `configs/local/lm13_epoch1.py`：原始 LM13 real + lm_imgn 训练集、batch=8、FP32、2 个数据加载进程。
使用 ResNet34 ImageNet 骨干初始化，姿态分支从随机权重开始；训练结束后重新加载 `model_final.pth`，对完整 `lm_13_test` 使用预计算 Faster R-CNN 边界框推理评估。

输出目录默认为 `output/local_epoch1/lm13/`：

- `run-status.json`：当前阶段与训练、推理耗时。
- `training.log` / `inference.log`：完整运行日志。
- `metrics.json`：训练损失。
- `gpu.csv`：每 5 秒采集的显存、利用率和温度。
- `model_final.pth`：训练后的模型、优化器及调度器状态。
- `summary.json`：训练步数、损失、显存和逐对象评估结果。

本次完整试运行结果：15,375 组训练样本、1,921 次更新，训练阶段 25 分 39 秒（含首次索引），13,425 张测试图像推理与评估共 9 分 7 秒。平滑训练损失从首条记录的 19.0963 到末条记录的 17.1354；ADD(S) 0.1d 宏平均召回率为 14.30%，5cm 平移召回率为 92.70%。全部预测姿态通过有限值及旋转矩阵正交性检查。

网络纯计算约 9.20ms/图，完整推理循环约 18.09ms/图。PyTorch 峰值分配统计为 9,660MiB；每 5 秒采样的 nvidia-smi 峰值为 2,716MiB（含桌面进程），采样统计与框架瞬时峰值分别记录。

汇总脚本对上游评估器中 eggbox/glue 的 `adi_10` 复用前一个对象变量的问题进行了汇总层校正：对称对象的该值取其正确的 `ad_10`（ADI）值，原始日志与评估文件保持原值。这里报告的 ADD(S) `ad_10` 保持原始评估值。

## 入口兼容修复

- `ref/__init__.py`：移除对仓库缺失的 `delta_full` 的启动导入。
- `core/gdrn_modeling/dataset_factory.py`：补充已列入注册表的 `itodd_train_pbr` 模块导入。
- `core/gdrn_modeling/models/resnet_backbone.py`：将调试模型前向放入主程序保护，消除导入副作用。
- `core/gdrn_modeling/main_gdrn.py`：异常继续向上传递，使失败运行返回非零退出码。

模型结构与损失计算保持原有实现。
