"""
LoRA 指令微调训练脚本

基于 Hugging Face Transformers + PEFT + TRL 实现 Alpaca-style instruction fine-tuning。
支持 LoRA；在 Linux + CUDA 环境下可切换为 QLoRA（4bit 量化）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logger(log_file: Path) -> list[str]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    return []


def append_log(logs: list[str], message: str, log_file: Path) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    logs.append(line)
    print(line)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_json_dataset(path: Path) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)


def tokenize_dataset(
    dataset: Dataset,
    tokenizer,
    max_seq_length: int,
) -> Dataset:
    """将 text 字段 tokenize，用于因果语言模型训练。"""

    def preprocess(batch: dict[str, list[str]]) -> dict[str, Any]:
        tokenized = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )
        labels = []
        for input_ids in tokenized["input_ids"]:
            label = input_ids.copy()
            # padding 位置不参与 loss 计算
            label = [
                (tid if tid != tokenizer.pad_token_id else -100)
                for tid in label
            ]
            labels.append(label)
        tokenized["labels"] = labels
        return tokenized

    return dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )


def build_model_and_tokenizer(cfg: dict[str, Any]):
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    base_model = model_cfg["base_model"]
    use_qlora = bool(model_cfg.get("use_qlora", False)) and torch.cuda.is_available()

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=model_cfg.get("trust_remote_code", False))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    if cfg.get("training", {}).get("gradient_checkpointing", False):
        model.enable_input_require_grads()
    return model, tokenizer, "QLoRA" if use_qlora else "LoRA"


class LossHistoryCallback:
    """记录训练 loss 用于绘图。"""

    def __init__(self, log_file: Path, logs: list[str]):
        self.log_file = log_file
        self.logs = logs
        self.steps: list[int] = []
        self.losses: list[float] = []

    def on_log(self, logs_dict: dict[str, Any]) -> None:
        if "loss" in logs_dict and "step" in logs_dict:
            self.steps.append(int(logs_dict["step"]))
            self.losses.append(float(logs_dict["loss"]))
            append_log(self.logs, f"step={logs_dict['step']} loss={logs_dict['loss']:.4f}", self.log_file)


def plot_loss_curve(steps: list[int], losses: list[float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(steps, losses, marker="o", linewidth=2)
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Instruction Fine-tuning Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Instruction Fine-tuning")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log_file = Path(cfg["logging"]["log_file"])
    logs = setup_logger(log_file)

    # 清空旧日志
    if log_file.exists():
        log_file.unlink()

    append_log(logs, "=== Instruction Fine-tuning 训练开始 ===", log_file)
    append_log(logs, f"PyTorch: {torch.__version__}", log_file)
    append_log(logs, f"CUDA available: {torch.cuda.is_available()}", log_file)
    if torch.cuda.is_available():
        append_log(logs, f"GPU: {torch.cuda.get_device_name(0)}", log_file)

    train_path = Path(cfg["data"]["output_dir"]) / "train.json"
    if not train_path.exists():
        raise FileNotFoundError(f"未找到训练数据 {train_path}，请先运行 data_preprocess.py")

    append_log(logs, f"加载训练数据: {train_path}", log_file)
    raw_dataset = load_json_dataset(train_path)
    append_log(logs, f"训练样本数: {len(raw_dataset)}", log_file)

    model, tokenizer, method = build_model_and_tokenizer(cfg)
    append_log(logs, f"微调方法: {method}", log_file)
    append_log(logs, f"底座模型: {cfg['model']['base_model']}", log_file)

    tokenized_dataset = tokenize_dataset(
        raw_dataset,
        tokenizer,
        max_seq_length=int(cfg["data"]["max_seq_length"]),
    )

    train_cfg = cfg["training"]
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        weight_decay=float(train_cfg["weight_decay"]),
        logging_steps=int(train_cfg["logging_steps"]),
        save_steps=int(train_cfg["save_steps"]),
        save_total_limit=int(train_cfg["save_total_limit"]),
        fp16=bool(train_cfg["fp16"]) and torch.cuda.is_available(),
        bf16=bool(train_cfg["bf16"]) and torch.cuda.is_available(),
        gradient_checkpointing=bool(train_cfg["gradient_checkpointing"]) and torch.cuda.is_available(),
        optim=str(train_cfg["optim"]),
        lr_scheduler_type=str(train_cfg["lr_scheduler_type"]),
        report_to=str(train_cfg["report_to"]),
        max_steps=int(train_cfg["max_steps"]),
        logging_dir=str(output_dir / "logs"),
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8,
    )
    loss_history = LossHistoryCallback(log_file, logs)

    class CustomTrainer(Trainer):
        def log(self, logs: dict[str, float] | None = None, start_time: float | None = None) -> None:
            super().log(logs, start_time)
            if logs:
                loss_history.on_log({**logs, "step": self.state.global_step})

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    append_log(logs, "开始训练...", log_file)
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    append_log(logs, f"训练完成，耗时: {elapsed / 60:.2f} 分钟", log_file)
    append_log(logs, f"最终训练 loss: {train_result.training_loss:.4f}", log_file)

    adapter_path = output_dir
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    append_log(logs, f"LoRA 适配器已保存至: {adapter_path}", log_file)

    # 记录超参数摘要
    summary = {
        "base_model": cfg["model"]["base_model"],
        "method": method,
        "train_samples": len(raw_dataset),
        "epochs": train_cfg["num_train_epochs"],
        "batch_size": train_cfg["per_device_train_batch_size"],
        "grad_accum": train_cfg["gradient_accumulation_steps"],
        "learning_rate": train_cfg["learning_rate"],
        "lora_r": cfg["lora"]["r"],
        "lora_alpha": cfg["lora"]["lora_alpha"],
        "training_time_minutes": round(elapsed / 60, 2),
        "final_loss": train_result.training_loss,
    }
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if loss_history.steps:
        plot_loss_curve(
            loss_history.steps,
            loss_history.losses,
            Path(cfg["logging"]["loss_plot"]),
        )
        append_log(logs, f"Loss 曲线已保存: {cfg['logging']['loss_plot']}", log_file)
    else:
        append_log(logs, "警告: 未记录到 loss 点，未生成曲线图", log_file)

    append_log(logs, "=== 训练流程结束 ===", log_file)


if __name__ == "__main__":
    main()
