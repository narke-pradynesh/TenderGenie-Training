import json
import re
from typing import Any


FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation",
]


def extract_json(completion: str) -> dict[str, Any] | None:
    if not isinstance(completion, str):
        return None

    text = completion.strip()

    text = re.sub(
        r"```json\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"```\s*",
        "",
        text,
    )

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL,
    )

    if match:
        try:
            parsed = json.loads(match.group(0))

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            return None

    return None


def normalize_value(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip()


def valid_json(completion: str) -> float:
    parsed = extract_json(completion)

    if isinstance(parsed, dict):
        return 1.0

    return 0.0


def no_repetition(completion: str) -> float:
    if not isinstance(completion, str):
        return 0.0

    text = completion.strip()

    if not text:
        return 0.0

    json_objects = re.findall(
        r"\{.*?\}",
        text,
        flags=re.DOTALL,
    )

    if len(json_objects) >= 2:
        normalized_objects = [
            obj.strip()
            for obj in json_objects
        ]

        for i in range(len(normalized_objects)):
            for j in range(i + 1, len(normalized_objects)):
                if normalized_objects[i] == normalized_objects[j]:
                    return 0.0

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) >= 2:
        seen_lines = set()

        for line in lines:
            if len(line) < 15:
                continue

            if line in seen_lines:
                return 0.0

            seen_lines.add(line)

    words = text.split()

    if len(words) >= 8:
        phrases = set()

        for i in range(len(words) - 3):
            phrase = " ".join(words[i:i + 4]).lower()

            if phrase in phrases:
                return 0.0

            phrases.add(phrase)

    return 1.0


def fields_correct(
    completion: str,
    expected: dict[str, Any],
) -> float:
    if not isinstance(expected, dict):
        return 0.0

    predicted = extract_json(completion)

    if not isinstance(predicted, dict):
        return 0.0

    correct = 0

    for field in FIELDS:
        expected_value = normalize_value(
            expected.get(field)
        )

        predicted_value = normalize_value(
            predicted.get(field)
        )

        if expected_value == predicted_value:
            correct += 1

    return correct / len(FIELDS)


def combined_reward(
    completion: str,
    expected: dict[str, Any],
) -> float:
    json_reward = valid_json(completion)
    repetition_reward = no_repetition(completion)
    correctness_reward = fields_correct(
        completion,
        expected,
    )

    reward = (
        0.20 * json_reward
        + 0.20 * repetition_reward
        + 0.60 * correctness_reward
    )

    return reward