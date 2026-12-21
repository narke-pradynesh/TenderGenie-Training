import json
from pathlib import Path

from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader


class InputExample:

    def __init__(self, texts, label):
        self.texts = texts
        self.label = label


chunks_file = Path("data/chunks.jsonl")
questions_file = Path("data/questions.jsonl")
hard_negatives_file = Path("data/hard_negatives.jsonl")
split_file = Path("data/split.json")

model_dir = Path("models/finetuned_cross_encoder")

model_dir.mkdir(parents=True, exist_ok=True)

base_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"

batch_size = 16
epochs = 3
learning_rate = 2e-5
max_length = 512
warmup_ratio = 0.1


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def main():

    print("\n______TASK 7 - CROSS-ENCODER FINE-TUNING_______")

    with open(split_file, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_tenders = set(split["train_tenders"])
    test_tenders = set(split["test_tenders"])

    print(f"\nTraining tenders: {len(train_tenders)}")
    print(f"Test tenders:     {len(test_tenders)}")

    chunks = load_jsonl(chunks_file)

    print(f"\nTotal chunks: {len(chunks)}")

    chunk_text = {
        chunk["chunk_id"]: chunk["text"]
        for chunk in chunks
    }

    questions = load_jsonl(questions_file)

    train_questions = [
        q for q in questions
        if q["tender_id"] in train_tenders
    ]

    test_questions = [
        q for q in questions
        if q["tender_id"] in test_tenders
    ]

    print(f"Training questions: {len(train_questions)}")
    print(f"Test questions:     {len(test_questions)}")

    hard_negative_records = load_jsonl(hard_negatives_file)

    hard_negatives_by_question = {
        record["question_id"]: record
        for record in hard_negative_records
    }

    print(f"Hard-negative records: {len(hard_negative_records)}")

    print("\n______TRAINING DATA_______")

    train_examples = []

    positive_count = 0
    negative_count = 0

    for question in train_questions:

        question_id = question["question_id"]
        query = question["question"]
        positive_chunk_id = question["positive_chunk_id"]

        if positive_chunk_id not in chunk_text:
            raise ValueError(
                f"Positive chunk not found: {positive_chunk_id}"
            )

        positive_text = chunk_text[positive_chunk_id]

        train_examples.append(
            InputExample(
                texts=[query, positive_text],
                label=1.0
            )
        )

        positive_count += 1

        if question_id not in hard_negatives_by_question:
            raise ValueError(
                f"No hard negatives found for {question_id}"
            )

        negative_chunks = hard_negatives_by_question[
            question_id
        ]["negative_chunks"]

        for negative in negative_chunks:

            negative_chunk_id = negative["chunk_id"]

            if negative_chunk_id not in chunk_text:
                print(
                    f"WARNING: Negative chunk not found: "
                    f"{negative_chunk_id}"
                )
                continue

            negative_text = chunk_text[negative_chunk_id]

            train_examples.append(
                InputExample(
                    texts=[query, negative_text],
                    label=0.0
                )
            )

            negative_count += 1

    print(f"Questions:      {len(train_questions)}")
    print(f"Positive pairs: {positive_count}")
    print(f"Negative pairs: {negative_count}")
    print(f"Total pairs:    {len(train_examples)}")

    expected_negatives = len(train_questions) * 20

    if negative_count != expected_negatives:
        print(
            f"\nWARNING: Expected {expected_negatives} negatives, "
            f"but found {negative_count}."
        )

    print("\n______LOADING BASE MODEL_______")

    print(f"\nModel: {base_model}")

    model = CrossEncoder(
        base_model,
        num_labels=1,
        max_length=max_length
    )

    print("Model loaded.")

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=batch_size
    )

    steps_per_epoch = len(train_dataloader)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    print("\n______TRAINING CONFIGURATION_______")

    print(f"Batch size:       {batch_size}")
    print(f"Epochs:            {epochs}")
    print(f"Learning rate:     {learning_rate}")
    print(f"Steps/epoch:      {steps_per_epoch}")
    print(f"Total steps:      {total_steps}")
    print(f"Warmup steps:     {warmup_steps}")
    print(f"Max sequence len: {max_length}")

    print("\n______STARTING FINE-TUNING_______")

    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={
            "lr": learning_rate
        },
        show_progress_bar=True
    )

    print("\n______SAVING MODEL_______")

    model.save(str(model_dir))

    print(f"\nFine-tuned model saved to:")
    print(model_dir)

    print("\n______FINE-TUNING COMPLETE_______")


if __name__ == "__main__":
    main()