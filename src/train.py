# /// script
# dependencies = [
#   "accelerate>=1.0.0",
#   "bitsandbytes>=0.43.0",
#   "datasets>=3.0.0",
#   "peft>=0.13.0",
#   "pyyaml>=6.0.0",
#   "torch>=2.4.0",
#   "trackio<1.0",
#   "transformers>=4.46.0",
#   "trl>=0.12.0",
# ]
# ///

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


DEFAULT_CONFIG = {
    "run_name": "qwen2.5-0.5b-lora-100",
    "project": "small-llm-finetuning-lab",
    "trackio_space_id": "rafagildin/trackio",
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "dataset_name": "yahma/alpaca-cleaned",
    "dataset_split": "train",
    "max_examples": 100,
    "seed": 42,
    "output_dir": "outputs/lora_100",
    "hub_model_id": "rafagildin/small-llm-finetuning-lab-lora-100",
    "push_to_hub": True,
    "max_length": 512,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 0.0002,
    "logging_steps": 5,
    "save_steps": 25,
    "lora": {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    },
}


def load_config(path: str) -> dict:
    if not Path(path).exists():
        return DEFAULT_CONFIG

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def format_alpaca(row: dict) -> str:
    instruction = row["instruction"].strip()
    input_text = row.get("input", "").strip()
    output = row["output"].strip()

    if input_text:
        user = f"{instruction}\n\nInput:\n{input_text}"
    else:
        user = instruction

    return (
        "<|im_start|>user\n"
        f"{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{output}<|im_end|>"
    )


def build_dataset(cfg: dict):
    dataset = load_dataset(cfg["dataset_name"], split=cfg.get("dataset_split", "train"))
    dataset = dataset.shuffle(seed=cfg.get("seed", 42)).select(range(cfg["max_examples"]))
    return dataset.map(lambda row: {"text": format_alpaca(row)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lora_100.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.get("trackio_space_id"):
        os.environ.setdefault("TRACKIO_SPACE_ID", cfg["trackio_space_id"])

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    quantization_config = None
    if cfg.get("load_in_4bit", False):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    dataset = build_dataset(cfg)
    model_kwargs = {}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16

    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], **model_kwargs)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=str(output_dir),
            max_length=cfg["max_length"],
            num_train_epochs=cfg["num_train_epochs"],
            per_device_train_batch_size=cfg["per_device_train_batch_size"],
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            learning_rate=cfg["learning_rate"],
            max_grad_norm=cfg.get("max_grad_norm", 1.0),
            logging_steps=cfg["logging_steps"],
            save_steps=cfg["save_steps"],
            save_strategy="steps",
            report_to="trackio" if cfg.get("trackio_space_id") else "none",
            project=cfg["project"],
            run_name=cfg["run_name"],
            push_to_hub=cfg["push_to_hub"],
            hub_model_id=cfg["hub_model_id"],
            seed=cfg.get("seed", 42),
            fp16=cfg.get("fp16", torch.cuda.is_available()),
            dataset_text_field="text",
        ),
    )

    trainer.train()
    trainer.save_model()

    state_path = output_dir / "trainer_state.json"
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        with open(output_dir / "log_history.json", "w", encoding="utf-8") as handle:
            json.dump(state.get("log_history", []), handle, indent=2)

    if cfg["push_to_hub"]:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
