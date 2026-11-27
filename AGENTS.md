# 仓库指南

## 项目结构

- `mmdet3d/models/` 存放 BEVFusion 模型及组件，`mmdet3d/datasets/` 存放数据集适配器和数据变换，`mmdet3d/ops/` 存放 C++ 和 CUDA 算子。
- `configs/nuscenes/` 和 `configs/uavdataset/` 存放实验配置，`configs/uavdataset/splits/` 存放无人机数据集的划分配置。
- `tools/` 提供训练、评估和可视化入口，`tools/data_converter/` 存放数据转换脚本。`tests/`、`docs/` 和 `assets/` 分别存放单元测试、操作指南和演示素材。

## 构建、训练与评估

若机器系统为windows，那么为我进行代码构建的环境，并且我会使用git进行同步；若当前环境为linux，则为工作机环境，并且已使用conda创建名为bevf的虚拟环境进行代码的调试与模型的训练。

- `python setup.py develop` 以可编辑模式安装 `mmdet3d`，并编译本地扩展。
- `torchpack dist-run -np 1 python tools/train.py CONFIG --run-dir runs/my-run` 启动单卡训练。
- `torchpack dist-run -np 1 python tools/test.py CONFIG CHECKPOINT --eval bbox` 评估 nuScenes 目标检测结果。
- `python tools/evaluate.py CONFIG CHECKPOINT --split val` 计算无人机数据集验证集的评估指标。

将 `CONFIG` 和 `CHECKPOINT` 替换为实际的配置文件和模型检查点路径。无人机 V3 数据集转换和划分流程见 `docs/UAV_V3_RECAPTURE_PLAN.md`。

## 代码风格

Python 使用四个空格缩进，函数和模块使用小写下划线命名（`snake_case`），类使用大驼峰命名（`PascalCase`）。沿用现有 YAML 缩进，将共享配置放在最近一级的 `default.yaml`。对本次修改的 Python 文件运行 `isort --check-only` 和 `flake8`。Flake8 的 120 字符行长设置及规则例外见 `setup.cfg`。

## 测试

安装 NumPy、Pillow 和 PyYAML 后，运行 `python -m unittest discover -s tests`。测试文件命名为 `test_*.py`，测试方法以 `test_` 开头，测试类继承 `unittest.TestCase`。为数据转换、几何变换、数据划分和评估指标的回归测试使用小型样本。改动训练逻辑或本地算子时，执行针对性的 GPU 冒烟测试。仓库目前未配置覆盖率门槛。

## 提交与合并请求

使用简短且带类型前缀的提交标题，例如 `fix: 修复评估匹配` 或 `docs：补充训练指令`。在合并请求中说明改动，列出验证命令与结果，并在有相关议题时附上链接。涉及实验时，记录配置文件、数据集划分和相关指标。数据集、模型权重和运行产物分别存放在本地 `data/`、`pretrained/` 和 `runs/` 目录。

<!-- CODING_BEHAVIOR_RULES_START -->

## 编码行为增强规则

本区块仅适用于 Codex 的编码行为。项目已有业务规则继续有效，并在与本区块冲突时优先适用。

### 基本原则

1. 修改前先理解任务和项目结构，查阅相关文件，并依据实际内容作出判断。
2. 将改动限定在与当前任务直接相关的文件内。
3. 小问题采用局部修复，避免重构整个项目。
4. 仅添加用户要求的功能、依赖、文件或架构变更。
5. 优先采用能解决当前问题的最小可靠方案。
6. 仅在用户明确要求时删除、移动或覆盖重要文件。
7. 仅在任务明确要求时修改密钥、接口密钥、访问凭据、环境变量文件或本地私密配置。
8. 有疑问时先检查，再选择影响最小、最容易撤销的做法。

### 项目规则优先级

项目如有以下业务约定，应按既有规则执行。变更前须获得用户明确授权。

- 账号定位、栏目设置、发布频率和视觉风格。
- 图片生成规则及 Image Gen 工具使用规则。
- 发布包要求、可发布状态（`ready_to_publish`）的判定规则与合规要求。
- 内容库路径、仪表盘结构和已发布内容记录。
- 用户已确认的其他项目硬性规则。

### 修改完成后的输出要求

每次完成代码或文件修改后，用中文说明改了什么、为什么改、如何验证，以及剩余风险或未完成项。列出实际执行的检查和结果，明确标注未验证的内容，避免使用「应该可以」等未经验证的结论。

<!-- CODING_BEHAVIOR_RULES_END -->
