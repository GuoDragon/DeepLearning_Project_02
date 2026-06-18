# HYX 实验文字素材包（供 PX / LCL 撰写文档使用）

## 1. 项目基本信息

| 项目 | 内容 |
|------|------|
| 任务 | Project 2 - 任务 A：Instruction Fine-tuning |
| 负责人 | HYX |
| 底座模型 | Qwen/Qwen2.5-0.5B |
| 数据集 | yahma/alpaca-cleaned（Alpaca-style 指令数据） |
| 微调方法 | LoRA（参数高效微调） |
| 框架 | Hugging Face Transformers + PEFT + TRL |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8GB) |
| 训练耗时 | 4.92 分钟（1 epoch，237 steps） |
| 最终 Loss | 1.2177 |

## 2. 环境配置（E 盘，避免 C 盘空间不足）

### 虚拟环境路径
```
E:\Ax\深度学习实验2_env
```

### 缓存路径
```
pip 缓存: E:\Ax\pip_cache
HuggingFace 模型缓存: E:\Ax\huggingface_cache
```

### 一键配置
```powershell
cd Project2_TaskA_Finetuning
.\setup_env.ps1
```

### 激活环境
```powershell
E:\Ax\深度学习实验2_env\Scripts\Activate.ps1
$env:HF_HOME="E:\Ax\huggingface_cache"
$env:HF_ENDPOINT="https://hf-mirror.com"
```

### 关键依赖
- Python 3.13
- torch 2.6.0+cu124
- transformers, peft, trl, datasets, accelerate

## 3. 运行命令

### 步骤 1：数据预处理
```powershell
python data_preprocess.py --config configs/train_config.yaml
```
- 原始样本：2000 条
- 清洗后：1995 条
- 训练集：1895 条 | 测试集：100 条

### 步骤 2：LoRA 微调训练
```powershell
python train_lora.py --config configs/train_config.yaml
```

### 步骤 3：推理对比
```powershell
python inference_compare.py --config configs/train_config.yaml
```

## 4. 训练超参数

| 参数 | 值 |
|------|-----|
| max_samples | 2000 |
| train/test 划分 | 95% / 5% |
| max_seq_length | 512 |
| LoRA r | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| learning_rate | 2e-4 |
| batch_size | 4 |
| gradient_accumulation | 2 |
| effective batch size | 8 |
| epochs | 1 |
| total steps | 237 |
| fp16 | true |
| gradient_checkpointing | true |

## 5. 实验现象摘要

1. **Loss 变化**：从 step 5 的 1.65 逐步下降至最终 1.22，整体呈下降趋势。
2. **微调效果**：微调后模型回答更结构化（如分点列举），指令跟随格式更规范。
3. **仍存在的不足**：
   - 小模型（0.5B）在复杂逻辑推理上仍有错误（如集合运算样例）。
   - 部分回答存在事实性偏差或冗余。
   - 代码解释类任务表现一般。

## 6. 测试指令类别（6 类，共 12 条）

1. 问答（2条）
2. 翻译（2条）
3. 文本总结（2条）
4. 代码解释（2条）
5. 逻辑推理（2条）
6. 日常助手（2条）

详见 `examples/test_prompts.json` 与 `results/output_comparison.md`。

## 7. 常见问题与解决方案

| 问题 | 解决方案 |
|------|----------|
| C 盘空间不足 | 虚拟环境、pip 缓存、HF 缓存均放到 E 盘 |
| HuggingFace 下载超时 | 设置 `HF_ENDPOINT=https://hf-mirror.com` |
| `tokenizer` 参数报错 | transformers 新版改用 `processing_class=tokenizer` |
| 推理时显存溢出 | 顺序加载底座/微调模型，用完即释放 |
| Windows 无法使用 QLoRA | 0.5B 模型直接用 LoRA + fp16 即可 |

## 8. LoRA 适配器说明

- 路径：`adapters/lora_adapter/`
- 核心文件：`adapter_model.safetensors`（约 33MB）
- **不上传完整底座模型**，底座模型从 HuggingFace 在线加载
- 推理加载方式：`PeftModel.from_pretrained(base_model, adapter_path)`

## 9. 数据集来源

- 数据集：[yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)
- 格式：instruction / input / output（Stanford Alpaca 风格）
- 清洗：去重、过滤空样本、过滤过短输出

## 10. 交付文件清单

- [x] data_preprocess.py
- [x] train_lora.py
- [x] inference_compare.py
- [x] requirements.txt
- [x] configs/train_config.yaml
- [x] examples/test_prompts.json
- [x] results/training_log.txt
- [x] results/loss_curve.png
- [x] results/output_comparison.md
- [x] adapters/lora_adapter/（LoRA 权重）
- [x] notes/实验素材_HYX.md
