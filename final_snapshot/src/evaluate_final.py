import json
import random
import string
import re
from collections import Counter

import numpy as np
import pandas as pd

import config
from retrieve_v5 import Retriever
from rag import answer_with_rag


YESNO_ALPHA = 0.3
OPEN_ALPHA = 0.8
FINAL_K = 1
EVIDENCE_PER_IMAGE = 2
GATE_THRESHOLD = 0.396
TEST_SIZE = config.EVAL_SAMPLE_SIZE
TEST_SEED = config.EVAL_SEED


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def token_f1(pred, gold):
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())

    if same == 0:
        return 0.0

    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


def contains(pred, gold):
    gold_normalized = normalize(gold)

    if not gold_normalized:
        return 0.0

    return 1.0 if gold_normalized in normalize(pred) else 0.0


def is_yesno_answer(gold):
    return normalize(gold) in {"yes", "no"}


def yesno_pred(pred):
    tokens = normalize(pred).split()

    if "yes" in tokens and "no" not in tokens:
        return "yes"

    if "no" in tokens and "yes" not in tokens:
        return "no"

    return None


def is_yesno_question(question):
    q = normalize(question)
    first = q.split()[0] if q else ""

    return first in {
        "is", "are", "am", "was", "were",
        "do", "does", "did",
        "can", "could",
        "has", "have", "had",
        "will", "would", "should",
        "may", "might"
    }


def adaptive_alpha(question):
    return YESNO_ALPHA if is_yesno_question(question) else OPEN_ALPHA


def load_test_sample(n, seed):
    from PIL import Image

    with open(config.description_bank_path("test")) as f:
        records = json.load(f)

    pairs = []

    for record in records:
        for qa in record["qa_pairs"]:
            pairs.append({
                "image_path": record["image_path"],
                "question": qa["question"],
                "gold": qa["answer"]
            })

    random.Random(seed).shuffle(pairs)

    if n is not None:
        pairs = pairs[:n]

    image_cache = {}

    for pair in pairs:
        path = pair["image_path"]

        if path not in image_cache:
            image_cache[path] = Image.open(path).convert("RGB")

        pair["image"] = image_cache[path]

    print("Final evaluation split: test")
    print(f"Final test sample: {len(pairs)} questions.")

    return pairs


def load_validation_calibration():
    path = config.RESULTS_DIR / "v5_gate_per_question.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing calibration file: {path}. "
            f"Run python src/evaluate_gate_v5.py first."
        )

    validation = pd.read_csv(path)

    required = {
        "question_type",
        "visual",
        "semantic",
        "combined",
        "margin"
    }

    missing = required - set(validation.columns)

    if missing:
        raise ValueError(
            f"Calibration file is missing columns: {sorted(missing)}"
        )

    calibration = {}

    for question_type in ["yesno", "open"]:
        part = validation[
            validation["question_type"] == question_type
        ]

        calibration[question_type] = {
            "visual": np.sort(part["visual"].to_numpy(dtype=float)),
            "semantic": np.sort(part["semantic"].to_numpy(dtype=float)),
            "combined": np.sort(part["combined"].to_numpy(dtype=float)),
            "margin": np.sort(part["margin"].to_numpy(dtype=float))
        }

    return calibration


def validation_percentile(value, sorted_values):
    if len(sorted_values) == 0:
        return 0.0

    position = np.searchsorted(
        sorted_values,
        value,
        side="right"
    )

    return position / len(sorted_values)


def multisignal_confidence(
    question_type,
    visual,
    semantic,
    combined,
    margin,
    calibration
):
    values = calibration[question_type]

    visual_rank = validation_percentile(
        visual,
        values["visual"]
    )

    semantic_rank = validation_percentile(
        semantic,
        values["semantic"]
    )

    combined_rank = validation_percentile(
        combined,
        values["combined"]
    )

    margin_rank = validation_percentile(
        margin,
        values["margin"]
    )

    if question_type == "yesno":
        score = (
            semantic_rank
            + combined_rank
            + margin_rank
        ) / 3.0
    else:
        score = (
            visual_rank
            + combined_rank
            + margin_rank
        ) / 3.0

    return {
        "score": float(score),
        "visual_rank": float(visual_rank),
        "semantic_rank": float(semantic_rank),
        "combined_rank": float(combined_rank),
        "margin_rank": float(margin_rank)
    }


def run_final(sample, retriever, calibration):
    rows = []

    for i, example in enumerate(sample, 1):
        question = example["question"]
        alpha = adaptive_alpha(question)

        question_type = (
            "yesno"
            if is_yesno_question(question)
            else "open"
        )

        output = answer_with_rag(
            retriever,
            example["image"],
            question,
            k=FINAL_K,
            alpha=alpha,
            gate_threshold=-1.0,
            fusion="qa_score",
            candidate_k=config.CANDIDATE_K,
            evidence_per_image=EVIDENCE_PER_IMAGE
        )

        retrieval = output["retrieval"]

        confidence = multisignal_confidence(
            question_type,
            retrieval["top1_similarity"],
            retrieval["top1_semantic"],
            retrieval["top1_combined"],
            retrieval["combined_margin"],
            calibration
        )

        answer = output["answer"]
        gold = example["gold"]
        answered = confidence["score"] >= GATE_THRESHOLD

        rows.append({
            "question": question,
            "gold": gold,
            "answer": answer,
            "question_type": question_type,
            "alpha": alpha,
            "visual": retrieval["top1_similarity"],
            "semantic": retrieval["top1_semantic"],
            "combined": retrieval["top1_combined"],
            "margin": retrieval["combined_margin"],
            "visual_rank": confidence["visual_rank"],
            "semantic_rank": confidence["semantic_rank"],
            "combined_rank": confidence["combined_rank"],
            "margin_rank": confidence["margin_rank"],
            "confidence": confidence["score"],
            "answered": answered,
            "EM": exact_match(answer, gold),
            "F1": token_f1(answer, gold),
            "Contains": contains(answer, gold),
            "yesno_correct": (
                float(yesno_pred(answer) == normalize(gold))
                if is_yesno_answer(gold)
                else np.nan
            ),
            "open_em": (
                exact_match(answer, gold)
                if not is_yesno_answer(gold)
                else np.nan
            )
        })

        if i % 20 == 0:
            print(f"  final {i}/{len(sample)}")

    return pd.DataFrame(rows)


def summarize_ungated(df):
    yesno = df[df["yesno_correct"].notna()]
    open_rows = df[df["open_em"].notna()]

    return {
        "System": "Final V4 ungated",
        "Coverage": 1.0,
        "EM": round(float(df["EM"].mean()), 3),
        "F1": round(float(df["F1"].mean()), 3),
        "Contains": round(float(df["Contains"].mean()), 3),
        "YesNo_Acc": round(
            float(yesno["yesno_correct"].mean()),
            3
        ),
        "OpenEnded_EM": round(
            float(open_rows["open_em"].mean()),
            3
        )
    }


def summarize_gated(df):
    answered = df[df["answered"]]
    yesno = answered[answered["yesno_correct"].notna()]
    open_rows = answered[answered["open_em"].notna()]

    return {
        "System": "Final V5 gated",
        "Coverage": round(len(answered) / len(df), 3),
        "EM": round(float(answered["EM"].mean()), 3),
        "F1": round(float(answered["F1"].mean()), 3),
        "Contains": round(float(answered["Contains"].mean()), 3),
        "YesNo_Acc": (
            round(
                float(yesno["yesno_correct"].mean()),
                3
            )
            if len(yesno)
            else None
        ),
        "OpenEnded_EM": (
            round(
                float(open_rows["open_em"].mean()),
                3
            )
            if len(open_rows)
            else None
        )
    }


def main():
    print("Final test evaluation")
    print(f"yes/no alpha={YESNO_ALPHA}")
    print(f"open alpha={OPEN_ALPHA}")
    print(f"K={FINAL_K}")
    print(f"evidence/image={EVIDENCE_PER_IMAGE}")
    print(f"frozen gate threshold={GATE_THRESHOLD}")

    calibration = load_validation_calibration()

    sample = load_test_sample(
        TEST_SIZE,
        TEST_SEED
    )

    retriever = Retriever()

    df = run_final(
        sample,
        retriever,
        calibration
    )

    summary = pd.DataFrame([
        summarize_ungated(df),
        summarize_gated(df)
    ])

    print("\n=== FINAL TEST RESULTS ===")

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nAbstained:")
    print(
        f"{len(df) - int(df['answered'].sum())}"
        f"/{len(df)}"
    )

    summary.to_csv(
        config.RESULTS_DIR
        / "final_test_summary.csv",
        index=False
    )

    df.to_csv(
        config.RESULTS_DIR
        / "final_test_per_question.csv",
        index=False
    )

    print("\nSaved:")
    print(
        config.RESULTS_DIR
        / "final_test_summary.csv"
    )
    print(
        config.RESULTS_DIR
        / "final_test_per_question.csv"
    )


if __name__ == "__main__":
    main()
