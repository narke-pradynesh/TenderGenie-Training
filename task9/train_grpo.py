import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

from rewards import (
    valid_json,
    no_repetition,
    fields_correct,
)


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

MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 128

BETA = 0.04


FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation",
]


SYSTEM_PROMPT = """You are a tender information extraction system.
Extract the following fields from the tender notice:
- tender_number
- bid_end_date
- emd_amount
- organisation
Return ONLY valid JSON with exactly these four fields.
Do not add explanations or markdown."""


reward_history = []


def build_prompt(text: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{text}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def normalize_completion(completion) -> str:
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        if not completion:
            return ""

        last = completion[-1]

        if isinstance(last, dict):
            return str(last.get("content", ""))

        return str(last)

    if isinstance(completion, dict):
        return str(completion.get("content", ""))

    return str(completion)


def grpo_reward(
    completions,
    output=None,
    **kwargs,
):
    if output is None:
        output = kwargs.get("output")

    if output is None:
        raise ValueError(
            "Expected gold outputs were not provided to the reward function."
        )

    rewards = []

    for completion, expected in zip(completions, output):
        completion_text = normalize_completion(completion)

        if isinstance(expected, str):
            expected = json.loads(expected)

        json_reward = valid_json(completion_text)
        repetition_reward = no_repetition(completion_text)
        correctness_reward = fields_correct(
            completion_text,
            expected,
        )

        reward = (
            0.20 * json_reward
            + 0.20 * repetition_reward
            + 0.60 * correctness_reward
        )

        rewards.append(reward)

    if rewards:
        reward_history.append(float(np.mean(rewards)))

    return rewards


def load_model_and_tokenizer():
    adapter_config = MODEL_DIR / "adapter_config.json"

    if adapter_config.exists():
        with adapter_config.open("r", encoding="utf-8") as f:
            config = json.load(f)

        base_model_name = config["base_model_name_or_path"]

        print(f"Base model: {base_model_name}")
        print(f"LoRA adapter: {MODEL_DIR}")

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

        model = PeftModel.from_pretrained(
            base_model,
            MODEL_DIR,
            is_trainable=True,
        )

    else:
        print(f"Loading complete model from: {MODEL_DIR}")

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR,
            trust_remote_code=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    return model, tokenizer


def load_training_dataset():
    dataset = load_dataset(
        "json",
        data_files=str(TRAIN_FILE),
        split="train",
    )

    dataset = dataset.map(
        lambda example: {
            "prompt": build_prompt(example["input"]),
            "output": example["output"],
        }
    )

    dataset = dataset.select_columns(
        ["prompt", "output"]
    )

    print(f"Training examples: {len(dataset)}")

    return dataset


def save_metadata():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": str(MODEL_DIR),
        "dataset": str(TRAIN_FILE),
        "output_dir": str(OUTPUT_DIR),
        "seed": SEED,
        "num_generations": NUM_GENERATIONS,
        "max_steps": MAX_STEPS,
        "learning_rate": LEARNING_RATE,
        "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "beta": BETA,
        "reward_weights": {
            "valid_json": 0.20,
            "no_repetition": 0.20,
            "fields_correct": 0.60,
        },
    }

    with (RESULTS_DIR / "grpo_config.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )


def save_reward_plot():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not reward_history:
        print("No reward history was recorded.")
        return

    plt.figure(figsize=(8, 5))

    steps = range(1, len(reward_history) + 1)

    plt.plot(
        steps,
        reward_history,
        marker="o",
    )

    plt.xlabel("Reward evaluation step")
    plt.ylabel("Mean reward")
    plt.title("GRPO Mean Reward")

    plt.grid(True)
    plt.tight_layout()

    output_file = RESULTS_DIR / "grpo_mean_reward.png"

    plt.savefig(output_file)
    plt.close()

    print(f"Reward plot saved to: {output_file}")


def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available.")
        print("GRPO training will be extremely slow on CPU.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_training_dataset()

    model, tokenizer = load_model_and_tokenizer()

    training_args = GRPOConfig(
        output_dir=str(OUTPUT_DIR),

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        num_generations=NUM_GENERATIONS,

        max_steps=MAX_STEPS,

        max_prompt_length=MAX_PROMPT_LENGTH,
        max_completion_length=MAX_COMPLETION_LENGTH,

        beta=BETA,

        logging_steps=1,
        save_steps=10,
        save_total_limit=2,

        bf16=torch.cuda.is_available(),

        gradient_checkpointing=True,

        report_to="none",

        seed=SEED,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=grpo_reward,
        args=training_args,
        train_dataset=dataset,
    )

    print("Starting GRPO training...")

    trainer.train()

    print("GRPO training complete.")

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    save_metadata()
    save_reward_plot()

    print(f"Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()