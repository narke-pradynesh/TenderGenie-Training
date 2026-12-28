import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from rewards import valid_json, no_repetition, fields_correct


MODEL_DIR = Path("models/lora_8b")
TRAIN_FILE = Path("data/extraction_train.jsonl")
OUTPUT_DIR = Path("models/grpo_9")
RESULTS_DIR = Path("results")

SEED = 42
NUM_GENERATIONS = 4
MAX_STEPS = 20
LEARNING_RATE = 1e-5
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
MAX_COMPLETION_LENGTH = 128
BETA = 0.04

FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation",
]


def build_prompt(text: str) -> str:
    system_prompt = (
        "You are a tender information extraction system.\n"
        "Extract the following fields from the tender notice:\n"
        "- tender_number\n"
        "- bid_end_date\n"
        "- emd_amount\n"
        "- organisation\n"
        "Return ONLY valid JSON with exactly these four fields.\n"
        "Do not add explanations or markdown."
    )

    return (
        "<|im_start|>system\n"
        f"{system_prompt}"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{text}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        if len(completion) > 0 and isinstance(completion[0], dict):
            return str(
                completion[0].get("content", "")
            )

    if isinstance(completion, dict):
        return str(
            completion.get("content", "")
        )

    return str(completion)


def json_reward(
    completions,
    **kwargs,
):
    rewards = []

    for completion in completions:
        text = completion_to_text(completion)
        rewards.append(
            valid_json(text)
        )

    return rewards


def repetition_reward(
    completions,
    **kwargs,
):
    rewards = []

    for completion in completions:
        text = completion_to_text(completion)
        rewards.append(
            no_repetition(text)
        )

    return rewards


def correctness_reward(
    completions,
    output=None,
    **kwargs,
):
    if output is None:
        output = kwargs.get("output")

    if output is None:
        return [0.0] * len(completions)

    rewards = []

    for completion, expected in zip(
        completions,
        output,
    ):
        text = completion_to_text(completion)

        rewards.append(
            fields_correct(
                text,
                expected,
            )
        )

    return rewards


def combined_reward(
    completions,
    output=None,
    **kwargs,
):
    if output is None:
        output = kwargs.get("output")

    if output is None:
        return [0.0] * len(completions)

    rewards = []

    for completion, expected in zip(
        completions,
        output,
    ):
        text = completion_to_text(completion)

        reward = (
            0.20 * valid_json(text)
            + 0.20 * no_repetition(text)
            + 0.60 * fields_correct(
                text,
                expected,
            )
        )

        rewards.append(reward)

    return rewards


def load_training_data():
    dataset = load_dataset(
        "json",
        data_files=str(TRAIN_FILE),
        split="train",
    )

    dataset = dataset.map(
        lambda example: {
            "prompt": build_prompt(
                example["input"]
            )
        }
    )

    return dataset


def load_model_and_tokenizer():
    with open(
        MODEL_DIR / "adapter_config.json",
        "r",
        encoding="utf-8",
    ) as f:
        adapter_config = json.load(f)

    base_model_name = adapter_config[
        "base_model_name_or_path"
    ]

    print(
        f"Base model: {base_model_name}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()

        if capability[0] >= 8:
            dtype = torch.bfloat16
            use_bf16 = True
            use_fp16 = False
        else:
            dtype = torch.float16
            use_bf16 = False
            use_fp16 = True
    else:
        dtype = torch.float32
        use_bf16 = False
        use_fp16 = False

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        MODEL_DIR,
        is_trainable=True,
    )

    model.config.use_cache = False

    return (
        model,
        tokenizer,
        use_bf16,
        use_fp16,
    )


def save_reward_plot(
    log_history,
):
    reward_values = []

    for entry in log_history:
        for key, value in entry.items():
            if not isinstance(value, (int, float)):
                continue

            if key in [
                "reward",
                "rewards",
                "mean_reward",
                "reward_mean",
            ]:
                reward_values.append(
                    float(value)
                )
                break

    if not reward_values:
        for entry in log_history:
            for key, value in entry.items():
                if (
                    isinstance(value, (int, float))
                    and "reward" in key.lower()
                ):
                    reward_values.append(
                        float(value)
                    )
                    break

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if reward_values:
        plt.figure(
            figsize=(8, 5)
        )

        plt.plot(
            range(1, len(reward_values) + 1),
            reward_values,
            marker="o",
        )

        plt.xlabel("Training Step")
        plt.ylabel("Mean Reward")
        plt.title("GRPO Mean Reward")

        plt.tight_layout()

        plot_path = (
            RESULTS_DIR
            / "grpo_mean_reward.png"
        )

        plt.savefig(
            plot_path,
            dpi=150,
        )

        plt.close()

        print(
            f"Reward plot saved to: {plot_path}"
        )

    else:
        print(
            "No reward values found in trainer log history."
        )


def save_training_metadata():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "lora_adapter": str(MODEL_DIR),
        "training_dataset": str(TRAIN_FILE),
        "output_directory": str(OUTPUT_DIR),
        "seed": SEED,
        "num_generations": NUM_GENERATIONS,
        "max_steps": MAX_STEPS,
        "learning_rate": LEARNING_RATE,
        "per_device_train_batch_size": (
            PER_DEVICE_BATCH_SIZE
        ),
        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),
        "max_completion_length": (
            MAX_COMPLETION_LENGTH
        ),
        "beta": BETA,
        "reward_weights": {
            "valid_json": 0.20,
            "no_repetition": 0.20,
            "fields_correct": 0.60,
        },
    }

    metadata_path = (
        RESULTS_DIR
        / "grpo_training_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print(
        f"Metadata saved to: {metadata_path}"
    )


def main():
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(
        f"Loading dataset: {TRAIN_FILE}"
    )

    dataset = load_training_data()

    print(
        f"Training examples: {len(dataset)}"
    )

    model, tokenizer, use_bf16, use_fp16 = (
        load_model_and_tokenizer()
    )

    print(
        f"LoRA adapter: {MODEL_DIR}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_args = GRPOConfig(
        output_dir=str(OUTPUT_DIR),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=(
            PER_DEVICE_BATCH_SIZE
        ),
        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),
        num_generations=NUM_GENERATIONS,
        max_completion_length=(
            MAX_COMPLETION_LENGTH
        ),
        max_steps=MAX_STEPS,
        beta=BETA,
        reward_weights=[0.20, 0.20, 0.60],
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=MAX_STEPS,
        save_total_limit=1,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            json_reward,
            repetition_reward,
            correctness_reward,
        ],
        reward_processing_classes=[
            tokenizer,
            tokenizer,
            tokenizer,
        ],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print(
        "Starting GRPO training..."
    )

    trainer.train()

    print(
        "GRPO training complete."
    )

    trainer.save_model(
        str(OUTPUT_DIR)
    )

    tokenizer.save_pretrained(
        str(OUTPUT_DIR)
    )

    save_training_metadata()

    save_reward_plot(
        trainer.state.log_history
    )

    print(
        f"GRPO model saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()