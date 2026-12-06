import sys
import pandas as pd

import config
from retrieve import Retriever
from rag import answer_with_rag
from evaluate import (
    normalize,
    is_yesno,
    load_eval_sample,
    run_rag,
    score,
    image_retrieval_hit,
    evidence_hit,
)

YESNO_ALPHA = 0.3
OPEN_ALPHA = 0.8
EVIDENCE_PER_IMAGE = 2


def is_yesno_question(question):
    q = normalize(question)
    first = q.split()[0] if q else ""

    return first in {
        "is",
        "are",
        "am",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "may",
        "might",
    }


def adaptive_alpha(question):
    if is_yesno_question(question):
        return YESNO_ALPHA
    return OPEN_ALPHA


def detector_accuracy(sample):
    correct = 0

    for example in sample:
        predicted_yesno = is_yesno_question(
            example["question"]
        )

        actual_yesno = is_yesno(
            example["gold"]
        )

        if predicted_yesno == actual_yesno:
            correct += 1

    return correct / len(sample)


def run_adaptive_rag(sample, retriever, k):
    rows = []

    for i, example in enumerate(sample, 1):
        alpha = adaptive_alpha(
            example["question"]
        )

        output = answer_with_rag(
            retriever,
            example["image"],
            example["question"],
            k=k,
            alpha=alpha,
            gate_threshold=-1.0,
            fusion="qa_score",
            candidate_k=config.CANDIDATE_K,
            evidence_per_image=EVIDENCE_PER_IMAGE,
        )

        retrieval = output["retrieval"]
        candidates = retrieval["candidates"]

        rows.append({
            "answer": output["answer"],
            "top1": retrieval["top1_similarity"],
            "semantic": retrieval.get("top1_semantic"),
            "combined": retrieval.get("top1_combined"),
            "margin": retrieval.get("combined_margin"),
            "image_hit": image_retrieval_hit(
                example["gold"],
                candidates,
            ),
            "evidence_hit": evidence_hit(
                example["gold"],
                candidates,
                EVIDENCE_PER_IMAGE,
            ),
            "alpha": alpha,
            "detected_type": (
                "yesno"
                if is_yesno_question(example["question"])
                else "open"
            ),
        })

        if i % 20 == 0:
            print(
                f"  adaptive {i}/{len(sample)}"
            )

    return rows


def run_k_sweep(sample, retriever):
    results = []

    for k in [1, 3, 5]:
        print(
            f"\nTesting V4 adaptive k={k}"
        )

        rows = run_adaptive_rag(
            sample,
            retriever,
            k,
        )

        result = score(
            sample,
            rows,
            f"V4 adaptive k={k}",
        )

        result["k"] = k
        results.append(result)

    return pd.DataFrame(results)


def main(run_sweep=False):
    sample = load_eval_sample(
        config.EVAL_SAMPLE_SIZE,
        config.EVAL_SEED,
        split=config.EVAL_SPLIT,
    )

    detected_yesno = sum(
        is_yesno_question(
            example["question"]
        )
        for example in sample
    )

    actual_yesno = sum(
        is_yesno(
            example["gold"]
        )
        for example in sample
    )

    print(
        f"Detected yes/no-style questions: "
        f"{detected_yesno}/{len(sample)}"
    )

    print(
        f"Actual yes/no answers: "
        f"{actual_yesno}/{len(sample)}"
    )

    print(
        f"Question-type detector accuracy: "
        f"{detector_accuracy(sample):.3f}"
    )

    print(
        f"Adaptive alpha: "
        f"yes/no={YESNO_ALPHA}, "
        f"open={OPEN_ALPHA}"
    )

    retriever = Retriever()

    print(
        "\nRunning V3b "
        "(fixed alpha=0.7)..."
    )

    v3b_rows = run_rag(
        sample,
        retriever,
        0.7,
        config.TOP_K,
        "qa_score",
        evidence_per_image=2,
    )

    print(
        "\nRunning V4 "
        "(adaptive alpha)..."
    )

    v4_rows = run_adaptive_rag(
        sample,
        retriever,
        config.TOP_K,
    )

    summary = pd.DataFrame([
        score(
            sample,
            v3b_rows,
            "V3b fixed alpha=0.7",
        ),
        score(
            sample,
            v4_rows,
            "V4 adaptive alpha",
        ),
    ])

    print(
        "\n=== V3b VS V4 ==="
    )

    print(
        summary.to_string(
            index=False
        )
    )

    summary.to_csv(
        config.RESULTS_DIR
        / "summary_v4_adaptive.csv",
        index=False,
    )

    per_question = []

    for i, example in enumerate(sample):
        per_question.append({
            "question": example["question"],
            "gold": example["gold"],
            "detected_type": v4_rows[i]["detected_type"],
            "adaptive_alpha": v4_rows[i]["alpha"],
            "V3b": v3b_rows[i]["answer"],
            "V4": v4_rows[i]["answer"],
            "V3b_image_hit": v3b_rows[i]["image_hit"],
            "V4_image_hit": v4_rows[i]["image_hit"],
            "V3b_evidence_hit": v3b_rows[i]["evidence_hit"],
            "V4_evidence_hit": v4_rows[i]["evidence_hit"],
            "V4_visual": round(
                v4_rows[i]["top1"],
                3,
            ),
            "V4_semantic": (
                round(
                    v4_rows[i]["semantic"],
                    3,
                )
                if v4_rows[i]["semantic"] is not None
                else None
            ),
            "V4_combined": (
                round(
                    v4_rows[i]["combined"],
                    3,
                )
                if v4_rows[i]["combined"] is not None
                else None
            ),
            "V4_margin": (
                round(
                    v4_rows[i]["margin"],
                    3,
                )
                if v4_rows[i]["margin"] is not None
                else None
            ),
        })

    pd.DataFrame(
        per_question
    ).to_csv(
        config.RESULTS_DIR
        / "per_question_v4_adaptive.csv",
        index=False,
    )

    if run_sweep:
        print(
            "\n=== V4 ADAPTIVE K SWEEP ==="
        )

        k_results = run_k_sweep(
            sample,
            retriever,
        )

        print(
            k_results.to_string(
                index=False
            )
        )

        k_results.to_csv(
            config.RESULTS_DIR
            / "v4_adaptive_k_validation.csv",
            index=False,
        )

    print(
        "\nResults saved in "
        f"{config.RESULTS_DIR}"
    )


if __name__ == "__main__":
    run_sweep = (
        len(sys.argv) > 1
        and sys.argv[1] == "k-sweep"
    )

    main(
        run_sweep=run_sweep
    )
