"""
推理对比脚本 - 对比底座模型与 LoRA 微调后模型输出

支持批量读取 examples/test_prompts.json，按六大类指令生成对比文档。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型缓存使用 E 盘，避免占用 C 盘空间
os.environ.setdefault("HF_HOME", r"E:\Ax\huggingface_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def build_inference_prompt(instruction: str, input_text: str) -> str:
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    if input_text:
        return (
            "Below is an instruction that describes a task, paired with an input that provides further context. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            "### Response:\n"
        )
    return (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n"
        "### Response:\n"
    )


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def unload_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(base_model: str, adapter_path: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if adapter_path and Path(adapter_path).exists() else base_model
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float16).cuda()
        device = torch.device("cuda")
    else:
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
        device = torch.device("cpu")

    if adapter_path and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        model = base

    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def generate_response(
    model,
    tokenizer,
    device,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def run_all_inference(model, tokenizer, device, prompts, infer_cfg) -> list[str]:
    outputs: list[str] = []
    for idx, item in enumerate(prompts, start=1):
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        category = item.get("category", "未分类")
        prompt = build_inference_prompt(instruction, input_text)
        print(f"[{idx}/{len(prompts)}] 推理中: {category} - {instruction[:30]}...")
        outputs.append(
            generate_response(
                model,
                tokenizer,
                device,
                prompt,
                max_new_tokens=int(infer_cfg["max_new_tokens"]),
                temperature=float(infer_cfg["temperature"]),
                top_p=float(infer_cfg["top_p"]),
                do_sample=bool(infer_cfg["do_sample"]),
            )
        )
    return outputs


def run_comparison(cfg: dict[str, Any], prompts_path: Path, output_path: Path) -> None:
    base_model = cfg["model"]["base_model"]
    adapter_path = cfg["training"]["output_dir"]
    infer_cfg = cfg["inference"]

    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    print("加载底座模型并推理...")
    base_model_obj, base_tokenizer, base_device = load_model(base_model, adapter_path=None)
    base_outputs = run_all_inference(base_model_obj, base_tokenizer, base_device, prompts, infer_cfg)
    unload_model(base_model_obj)

    print("加载微调模型并推理...")
    ft_model_obj, ft_tokenizer, ft_device = load_model(base_model, adapter_path=adapter_path)
    ft_outputs = run_all_inference(ft_model_obj, ft_tokenizer, ft_device, prompts, infer_cfg)
    unload_model(ft_model_obj)

    lines: list[str] = [
        "# 模型输出对比结果",
        "",
        f"- 底座模型: `{base_model}`",
        f"- LoRA 适配器: `{adapter_path}`",
        f"- 测试样本数: {len(prompts)}",
        f"- GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        "",
    ]

    for idx, item in enumerate(prompts, start=1):
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        category = item.get("category", "未分类")
        base_output = base_outputs[idx - 1]
        ft_output = ft_outputs[idx - 1]

        lines.extend(
            [
                f"## 样例 {idx}: {category}",
                "",
                "**Instruction:**",
                instruction,
                "",
                "**Input:**",
                input_text if input_text else "(无)",
                "",
                "**Base model output:**",
                "```",
                base_output,
                "```",
                "",
                "**Fine-tuned model output:**",
                "```",
                ft_output,
                "```",
                "",
                "**Analysis:**",
                "微调后模型在指令跟随格式与任务相关性上应更接近 Alpaca 风格回答；"
                "若仍出现答非所问，可能与模型规模、训练步数或样本覆盖不足有关。",
                "",
                "---",
                "",
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"对比结果已保存至: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="底座模型 vs 微调模型推理对比")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--prompts", type=str, default="examples/test_prompts.json")
    parser.add_argument("--output", type=str, default="results/output_comparison.md")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_comparison(cfg, Path(args.prompts), Path(args.output))


if __name__ == "__main__":
    main()
