# AGENTS.md

本文件给后续 agent 使用。进入本仓库后先读这里，再按任务读取相关代码。

## 基本约定

- 始终用中文回复。
- 仓库根目录是 `/ai/dataset/workspace/wwy/Spatial/SpatialStack`，所有命令默认从仓库根目录运行。
- 修改前先说明要改哪些文件和原因；重要改动保持小步、聚焦，不做无关重构。
- 工作区可能有用户已有修改或未跟踪文件。不要回滚、覆盖、格式化无关文件；只处理本次任务涉及的文件。
- 不执行 `rm`、`git reset --hard`、`git checkout -- <file>` 等破坏性命令，除非用户明确要求并再次确认。
- 用户通常同意 `pwd`、`ls`、`find`、`rg`/`grep`、`sed`、读取文件、编辑已有文件等非破坏性操作；但仍必须遵守当前会话的工具权限和沙箱规则。
- 代码修改后要做最小可行验证。验证失败时优先修复；确需回滚时只回滚本次 agent 自己的改动，并说明原因。

## 环境与固定路径

- 推荐环境：`conda activate /ai/dataset/workspace/wwy/conda/spatialstack`
- 非交互运行时可直接用：`/ai/dataset/workspace/wwy/conda/spatialstack/bin/python`
- Qwen3.5-4B 默认路径：`/ai/dataset/models/Qwen3.5-4B`
- VGGT 默认路径：`/ai/dataset/models/vggt`
- 已处理训练数据：`/ai/dataset/datasets/SpatialStack/train/processed/merged_all_train.json`
- 训练脚本默认 cache：`/ai/dataset/.cache`，不要清理用户 cache。

## 项目功能概览

本仓库是 SpatialStack/Qwen3.5 相关代码，核心目标是把 VGGT 几何特征注入 Qwen3.5 多模态模型，用于 3D/spatial reasoning。代码里也保留了 Qwen2.5/`spatialstack` 的历史评估路径，处理 Qwen3.5 时优先看 `qwen3_5` 相关实现。

关键文件：

- `scripts/train/train.sh`：当前主要训练入口，支持环境变量覆盖参数。
- `scripts/train/train1.sh`、`train2.sh`、`train4.sh`、`train5.sh`：实验脚本，除非用户明确指定，不要当作唯一权威配置。
- `scripts/evaluation/eval.sh`：lmms-eval 评估入口。
- `src/qwen_vl/train/argument.py`：训练参数定义。
- `src/qwen_vl/train/train_qwen.py`：模型加载、config 写入、参数冻结逻辑。
- `src/qwen_vl/data/data_qwen.py`：数据读取、`geometry_encoder_inputs` 构造和 collator。
- `src/qwen_vl/model/modeling_qwen3_5.py`：Qwen3.5 几何注入主实现，包括子模块 target 解析、VGGT 层自动映射、forward 分支。
- `src/qwen_vl/model/feature_fusion.py`：融合 adapter，包括 layer-level 和 module-level adapter。
- `src/qwen_vl/model/geometry_encoders/vggt_encoder.py`：VGGT wrapper，`encode_layers()` 返回指定 aggregator 层特征。
- `src/lmms_eval/models/qwen3_5.py`：Qwen3.5 的 lmms-eval adapter。
- `src/lmms_eval/models/spatialstack.py`：偏 Qwen2.5 的历史 SpatialStack adapter。
- `VLMEvaluation_spatialstack_my.py`：本地自定义评估脚本，依赖上级目录中的 `VLMEvaluation像素.py`。

## 训练入口

常用训练命令：

```bash
MODEL_PATH=/ai/dataset/models/Qwen3.5-4B \
GEOMETRY_ENCODER_PATH=/ai/dataset/models/vggt \
DATASETS=/ai/dataset/datasets/SpatialStack/train/processed/merged_all_train.json \
USE_GEOMETRY_ENCODER=true \
DATA_FLATTEN=False \
OUTPUT_DIR=/ai/dataset/models/wwy_sft/<run_name> \
bash scripts/train/train.sh
```

注意事项：

- Qwen3.5 训练要求 `DATA_FLATTEN=False`；`FlattenedDataCollatorForSupervisedDataset` 不支持 `geometry_encoder_inputs`。
- 当前训练脚本使用 `per_device_train_batch_size=1`，几何 deepstack 代码里也有“单卡单样本”的假设。
- `USE_GEOMETRY_ENCODER=False` 是普通 Qwen3.5 SFT；`true` 才启用 VGGT 注入。
- VGGT encoder 默认冻结；`tune_mm_llm=True` 时语言模型可训练，融合 adapter 也会训练。

## 两种 VGGT 注入策略

### 1. 层级注入

当最终没有传入 `GEOMETRY_FUSION_MODULES` 时，走 layer-level deepstack。此时需要同时设置：

```bash
GEOMETRY_FUSION_LAYERS="0 1 2"
GEOMETRY_ENCODER_LAYERS="11 17 23"
```

含义是把 VGGT aggregator 的指定层显式注入到 Qwen3.5 decoder 的指定层。典型配置是 VGGT `[11,17,23]` 注入 Qwen3.5 LLM `[0,1,2]`。

重要：当前 `scripts/train/train.sh` 里 `GEOMETRY_FUSION_MODULES` 默认是非空列表，所以默认不是层级注入。因为 bash 的 `${VAR:-default}` 会在变量未设置或为空时回退到默认值，仅在命令前写 `GEOMETRY_FUSION_MODULES=` 不会关闭子模块注入。要训练层级注入，需要修改脚本让该变量最终为空，或改成不回退默认子模块列表。

### 2. 子模块注入

当 `GEOMETRY_FUSION_MODULES` 非空时，走 module-level deepstack，例如：

```bash
GEOMETRY_FUSION_MODULES="model.language_model.layers.10.mlp model.language_model.layers.11.self_attn model.language_model.layers.12.linear_attn"
```

支持的 target 形式：

- `model.language_model.layers.<idx>.mlp`
- `model.language_model.layers.<idx>.self_attn`
- `model.language_model.layers.<idx>.linear_attn`
- `...attn` 可作为别名，代码会按该层真实结构归一化为 `linear_attn` 或 `self_attn`。

子模块注入的关键行为：

- 代码会校验层号范围、子模块是否存在、归一化后是否重复。
- 默认不需要手动传 `GEOMETRY_ENCODER_LAYERS`；代码会按相对层位置自动映射 VGGT 层：`round_half_up(qwen_layer_idx / qwen_num_layers * geometry_num_layers)`，并 clamp 到合法范围。
- 如需手动指定子模块对应的 VGGT 层，可设置 `GEOMETRY_FUSION_MODULE_ENCODER_LAYERS`，数量必须与 `GEOMETRY_FUSION_MODULES` 一致，顺序一一对应；例如 3 个子模块对应 `GEOMETRY_FUSION_MODULE_ENCODER_LAYERS="11 17 23"`。
- 初始化后会把映射写入 config：`geometry_fusion_module_encoder_layers`、`geometry_module_encoder_layers`，同时把 `geometry_encoder_layers` 设为用到的 VGGT 层集合，并把 `geometry_fusion_layers` 置空。
- 同一 Qwen 层的 `mlp`、`self_attn`、`linear_attn` 即使映射到同一 VGGT 层，也会使用不同 adapter。
- 不能和 `vision_language_fusion_layers` 同时使用。
- `before_residual=true` 是默认行为：先改写 attention/MLP 分支输出，再由原 decoder layer 加 residual。若设为 `false`，则在 residual 相加后对 hidden states 做融合。

## 评估与推理

lmms-eval 评估 Qwen3.5 模型时使用 `MODEL_IMPL=qwen3_5`：

```bash
MODEL_PATH=/path/to/checkpoint \
MODEL_IMPL=qwen3_5 \
MODEL_ARGS_BASE="pretrained=/path/to/checkpoint,disable_thinking=true,max_num_frames=32,max_length=12800" \
OUTPUT_ROOT=logs/eval/<run_name> \
BENCHMARKS="vsibench" \
bash scripts/evaluation/eval.sh
```

评估分支由 checkpoint 的 `config.json` 决定：

- 有 `geometry_fusion_modules`：按子模块注入评估。
- 无 `geometry_fusion_modules` 且有 `geometry_fusion_layers`：按层级注入评估。

通常不需要在评估命令里重新传注入层列表，但要确保 `geometry_encoder_path` 可用；必要时可在 `MODEL_ARGS_BASE` 里加 `geometry_encoder_path=/ai/dataset/models/vggt`。

本地评估脚本：

```bash
/ai/dataset/workspace/wwy/conda/spatialstack/bin/python VLMEvaluation_spatialstack_my.py \
  --model_path /path/to/checkpoint
```

用户常用的本地评估脚本入口:

```bash
/ai/dataset/workspace/wwy/Spatial/run4.sh
```

单样本推理：

```bash
/ai/dataset/workspace/wwy/conda/spatialstack/bin/python scripts/inference/infer.py \
  --model-path /path/to/checkpoint \
  --image assets/sofas.jpg \
  --prompt "Describe this scene in a few complete sentences." \
  --disable-thinking \
  --max-new-tokens 128
```

比较实验时固定图像尺度。当前训练脚本的图像范围是 `min_pixels=16*28*28`、`max_pixels=576*28*28`；通用评估常用更高 `max_pixels`，结果可能不可直接公平比较。

## 验证建议

- Shell 脚本修改后先跑：`bash -n scripts/train/train.sh` 或对应脚本。
- Python 修改后优先跑：`/ai/dataset/workspace/wwy/conda/spatialstack/bin/python -m py_compile <changed.py>`。
- 涉及模型加载、config、checkpoint 权重 key 时，至少做一次小规模加载或 `LIMIT=1` 的评估冒烟测试；完整训练/完整评估很耗 GPU，除非用户明确要求，不要擅自启动长任务。
- 涉及 `geometry_fusion_modules` 时，重点检查 checkpoint `config.json` 是否保存了 `geometry_fusion_modules`、`geometry_module_encoder_layers`、`geometry_encoder_layers`。

## 代码修改守则

- 优先用 `rg` 搜索；读实现后再改，不凭记忆修改注入逻辑。
- 保持 config 字段兼容：训练保存的字段必须能被 `infer.py`、`src/lmms_eval/models/qwen3_5.py` 和 `VLMEvaluation_spatialstack_my.py` 自动恢复。
- 不要把大模型、数据集、cache、日志、`__pycache__` 纳入改动。
- 不要随意改默认输出目录到仓库内部大路径；大 checkpoint 应保存到 `/ai/dataset/models/...` 或用户指定目录。
- 对实验脚本中的中文路径和模型名保持原样，除非任务明确要求重命名。
