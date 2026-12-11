# 环境验证记录

## 独立安装验证（2026-12-11）

按 `SKILL.md` 在独立源码副本中创建全新虚拟环境（`include-system-site-packages = false`），重新安装依赖并编译 Detectron2 CUDA 和 FPS。复用系统驱动、工具链、Python 基础解释器、下载缓存、已有数据和通过 SHA256 校验的官方 ape 权重。

实测环境：Python 3.10.20、PyTorch 2.2.1+cu118、torchvision 0.17.1+cu118、Detectron2 0.6（提交 `70f454304e1a38378200459dd2dbca0f0f4a5ab4`）、CUDA Toolkit 11.5、GCC/G++ 10.5、NVIDIA 驱动 580.196.07、RTX 2080 Ti。服务器部署推荐 Toolkit 11.8。

| 检查 | 结果 |
| --- | --- |
| 官方 `skills-ref validate` | PASS |
| 预检正向与失败分支，共 8 项 | PASS |
| 全新环境依赖安装与 `pip check` | PASS |
| Detectron2 CUDA / FPS 源码编译 | PASS |
| CUDA 卷积前向 / 反向、CUDA NMS、FPS、关键模块导入 | PASS |
| 16 组真实 RGB / 深度 / XYZ 内容检查 | PASS |
| 官方 ape 权重，4 帧推理 | PASS |
| 16 帧、batch=2、FP32、8 次参数更新 | PASS，最终记录损失 16.8971 |
| 模型有限值、优化器和调度器保存 | PASS |
| 检查点重载后 4 帧预测一致性 | PASS |

预检覆盖正常环境、错误工作目录、缺少 Python、Python 版本错误、缺少编译器、缺少 Toolkit、数据根目录缺失、现有数据链接冲突。

依赖已统一到 `requirements.txt`；全部 42 项固定版本与验证环境一致，安装检查及 `pip check` 通过。

## 验证产物管理

验证结论保留于本文；独立安装临时目录、一次性报告副本、重试日志及重复检查点已清理。后续部署按主文件重新执行预检、安装和端到端验收，生成本次的环境及推理 / 训练报告。

最终检查点、训练指标及原始评估记录保存在本地 `output/`，数据、预训练权重和已安装运行环境继续保留。

清理后复检：`pip check`、CUDA 前向 / 反向、Detectron2 CUDA NMS、FPS 调用、16 组数据检查、正式及冒烟配置加载、skill 格式和本地链接均通过。FPS 在独立临时目录中从源码重建并导入成功，生成的 `_ext.c` 由构建流程自动创建。
