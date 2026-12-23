import json
import os
import time

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

TRAIN_FILE = "data/extraction_train.jsonl"
OUTPUT_DIR = "models/lora_8b"

SEED = 42

MAX_LENGTH = 512

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading dataset...")

dataset = load_dataset(
    "json",
    data_files=TRAIN_FILE,
)

print(dataset)

train_dataset = dataset["train"]

print(f"Training examples: {len(train_dataset)}")

def format_example(example):
    messages = [
        {
            "role": "system",
            "content": (
                "You extract structured fields from tender documents. "
                "Return only valid JSON with exactly these fields: "
                "tender_number, bid_end_date, emd_amount, organisation."
            ),
        },
        {
            "role": "user",
            "content": (
                "Extract the following tender fields and return only valid JSON.\n\n"
                + example["input"]
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(
                example["output"],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    return {
        "text": text
    }


print("Formatting dataset...")

formatted_dataset = train_dataset.map(
    format_example,
    remove_columns=train_dataset.column_names,
)

print("\nExample training text:\n")
print(formatted_dataset[0]["text"])

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )


tokenized_dataset = formatted_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
)

print("\nTokenization complete.")
print(tokenized_dataset)

print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
    trust_remote_code=True,
)

model.config.use_cache = False

print("\nApplying LoRA...")

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=TARGET_MODULES,
)

model = get_peft_model(
    model,
    lora_config,
)

model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=5,

    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,

    learning_rate=2e-4,

    logging_steps=1,

    save_strategy="epoch",
    save_total_limit=1,

    fp16=torch.cuda.is_available(),

    report_to="none",

    seed=SEED,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
)
print("\nStarting LoRA training...")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time

print(f"\nTraining time: {training_time:.2f} seconds")

print("\nSaving LoRA adapter...")

os.makedirs(OUTPUT_DIR, exist_ok=True)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"LoRA adapter saved to: {OUTPUT_DIR}")

metadata = {
    "base_model": MODEL_NAME,
    "task": "8b tender field extraction",
    "train_file": TRAIN_FILE,
    "train_examples": len(train_dataset),
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "epochs": 5,
    "batch_size": 4,
    "gradient_accumulation_steps": 2,
    "learning_rate": 2e-4,
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "lora_dropout": LORA_DROPOUT,
    "target_modules": TARGET_MODULES,
    "training_time_seconds": training_time,
}

with open(
    os.path.join(OUTPUT_DIR, "training_metadata.json"),
    "w",
) as f:
    json.dump(metadata, f, indent=2)

print("Training metadata saved.")
print("\nDone.")