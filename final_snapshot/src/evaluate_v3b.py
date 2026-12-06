import sys
import json
import random
import string
import re
from collections import Counter

import pandas as pd

import config
from retrieve import Retriever
from rag import answer_with_rag
from baseline import answer_baseline


def normalize(s):
    s = (
        s or ""
    ).lower()

    s = "".join(
        ch
        for ch in s
        if ch not in string.punctuation
    )

    s = re.sub(
        r"\b(a|an|the)\b",
        " ",
        s
    )

    return " ".join(
        s.split()
    )


def exact_match(
    pred,
    gold
):
    return (
        1.0
        if normalize(pred)
        == normalize(gold)
        else 0.0
    )


def token_f1(
    pred,
    gold
):
    pred_tokens = normalize(
        pred
    ).split()

    gold_tokens = normalize(
        gold
    ).split()

    if (
        not pred_tokens
        or not gold_tokens
    ):
        return float(
            pred_tokens
            == gold_tokens
        )

    common = (
        Counter(
            pred_tokens
        )
        & Counter(
            gold_tokens
        )
    )

    same = sum(
        common.values()
    )

    if same == 0:
        return 0.0

    precision = (
        same
        / len(
            pred_tokens
        )
    )

    recall = (
        same
        / len(
            gold_tokens
        )
    )

    return (
        2
        * precision
        * recall
        / (
            precision
            + recall
        )
    )


def contains(
    pred,
    gold
):
    gold_normalized = (
        normalize(
            gold
        )
    )

    if not gold_normalized:
        return 0.0

    return (
        1.0
        if gold_normalized
        in normalize(pred)
        else 0.0
    )


def is_yesno(
    gold
):
    return (
        normalize(gold)
        in {
            "yes",
            "no"
        }
    )


def yesno_pred(
    pred
):
    tokens = normalize(
        pred
    ).split()

    if (
        "yes" in tokens
        and "no" not in tokens
    ):
        return "yes"

    if (
        "no" in tokens
        and "yes" not in tokens
    ):
        return "no"

    return None


def image_retrieval_hit(
    gold,
    candidates
):
    if is_yesno(gold):
        return None

    gold_normalized = (
        normalize(
            gold
        )
    )

    if not gold_normalized:
        return None

    for candidate in candidates:
        text = normalize(
            candidate[
                "description"
            ]
        )

        answers = " ".join(
            normalize(
                qa["answer"]
            )
            for qa
            in candidate[
                "qa_pairs"
            ]
        )

        if (
            gold_normalized
            in f"{text} {answers}"
        ):
            return True

    return False


def evidence_hit(
    gold,
    candidates,
    evidence_per_image
):
    if is_yesno(gold):
        return None

    gold_normalized = (
        normalize(
            gold
        )
    )

    if not gold_normalized:
        return None

    for candidate in candidates:
        qa_evidence = (
            candidate.get(
                "qa_evidence"
            )
        )

        if qa_evidence:
            evidence_items = (
                qa_evidence[
                    :evidence_per_image
                ]
            )

            evidence_text = " ".join(
                normalize(
                    item[
                        "question"
                    ]
                )
                + " "
                + normalize(
                    item[
                        "answer"
                    ]
                )
                for item
                in evidence_items
            )
        else:
            evidence_text = (
                normalize(
                    candidate[
                        "description"
                    ]
                )
            )

        if (
            gold_normalized
            in evidence_text
        ):
            return True

    return False


def load_eval_sample(
    n,
    seed,
    split=config.EVAL_SPLIT
):
    from PIL import Image

    with open(
        config.description_bank_path(
            split
        )
    ) as f:
        records = json.load(f)

    pairs = []

    for record in records:
        for qa in record[
            "qa_pairs"
        ]:
            pairs.append({
                "image_path":
                    record[
                        "image_path"
                    ],

                "question":
                    qa[
                        "question"
                    ],

                "gold":
                    qa[
                        "answer"
                    ]
            })

    random.Random(
        seed
    ).shuffle(
        pairs
    )

    if n is not None:
        pairs = pairs[:n]

    image_cache = {}

    for pair in pairs:
        image_path = pair[
            "image_path"
        ]

        if (
            image_path
            not in image_cache
        ):
            image_cache[
                image_path
            ] = Image.open(
                image_path
            ).convert(
                "RGB"
            )

        pair[
            "image"
        ] = image_cache[
            image_path
        ]

    print(
        f"Evaluation split: "
        f"{split}"
    )

    print(
        f"Evaluation sample: "
        f"{len(pairs)} questions."
    )

    return pairs


def run_baseline(
    sample
):
    rows = []

    for i, example in enumerate(
        sample,
        1
    ):
        answer = (
            answer_baseline(
                example[
                    "question"
                ]
            )
        )

        rows.append({
            "answer":
                answer,

            "top1":
                None,

            "semantic":
                None,

            "combined":
                None,

            "margin":
                None,

            "image_hit":
                None,

            "evidence_hit":
                None
        })

        if i % 20 == 0:
            print(
                f"  baseline "
                f"{i}/"
                f"{len(sample)}"
            )

    return rows


def run_rag(
    sample,
    retriever,
    alpha,
    k,
    fusion,
    evidence_per_image=1
):
    rows = []

    for i, example in enumerate(
        sample,
        1
    ):
        output = (
            answer_with_rag(
                retriever,
                example[
                    "image"
                ],
                example[
                    "question"
                ],
                k=k,
                alpha=alpha,
                gate_threshold=-1.0,
                fusion=fusion,
                candidate_k=(
                    config.CANDIDATE_K
                ),
                evidence_per_image=(
                    evidence_per_image
                )
            )
        )

        retrieval = (
            output[
                "retrieval"
            ]
        )

        candidates = (
            retrieval[
                "candidates"
            ]
        )

        rows.append({
            "answer":
                output[
                    "answer"
                ],

            "top1":
                retrieval[
                    "top1_similarity"
                ],

            "semantic":
                retrieval.get(
                    "top1_semantic"
                ),

            "combined":
                retrieval.get(
                    "top1_combined"
                ),

            "margin":
                retrieval.get(
                    "combined_margin"
                ),

            "image_hit":
                image_retrieval_hit(
                    example[
                        "gold"
                    ],
                    candidates
                ),

            "evidence_hit":
                evidence_hit(
                    example[
                        "gold"
                    ],
                    candidates,
                    evidence_per_image
                )
        })

        if i % 20 == 0:
            label = (
                f"{fusion}"
            )

            if (
                fusion
                == "qa_score"
            ):
                label += (
                    f"-e"
                    f"{evidence_per_image}"
                )

            print(
                f"  {label} "
                f"{i}/"
                f"{len(sample)}"
            )

    return rows


def score(
    sample,
    rows,
    name
):
    em_total = 0.0
    f1_total = 0.0
    contains_total = 0.0

    yesno_total = 0
    yesno_correct = 0

    open_total = 0
    open_correct = 0

    image_hits = []
    evidence_hits = []

    for example, row in zip(
        sample,
        rows
    ):
        prediction = (
            row[
                "answer"
            ]
        )

        gold = (
            example[
                "gold"
            ]
        )

        em_total += (
            exact_match(
                prediction,
                gold
            )
        )

        f1_total += (
            token_f1(
                prediction,
                gold
            )
        )

        contains_total += (
            contains(
                prediction,
                gold
            )
        )

        if is_yesno(gold):
            yesno_total += 1

            if (
                yesno_pred(
                    prediction
                )
                == normalize(
                    gold
                )
            ):
                yesno_correct += 1
        else:
            open_total += 1

            open_correct += (
                exact_match(
                    prediction,
                    gold
                )
            )

        if (
            row[
                "image_hit"
            ]
            is not None
        ):
            image_hits.append(
                row[
                    "image_hit"
                ]
            )

        if (
            row[
                "evidence_hit"
            ]
            is not None
        ):
            evidence_hits.append(
                row[
                    "evidence_hit"
                ]
            )

    n = len(sample)

    return {
        "System":
            name,

        "EM":
            round(
                em_total / n,
                3
            ),

        "F1":
            round(
                f1_total / n,
                3
            ),

        "Contains":
            round(
                contains_total / n,
                3
            ),

        "YesNo_Acc":
            (
                round(
                    yesno_correct
                    / yesno_total,
                    3
                )
                if yesno_total
                else None
            ),

        "OpenEnded_EM":
            (
                round(
                    open_correct
                    / open_total,
                    3
                )
                if open_total
                else None
            ),

        "OpenEnded_ImageHit":
            (
                round(
                    sum(
                        image_hits
                    )
                    / len(
                        image_hits
                    ),
                    3
                )
                if image_hits
                else None
            ),

        "OpenEnded_EvidenceHit":
            (
                round(
                    sum(
                        evidence_hits
                    )
                    / len(
                        evidence_hits
                    ),
                    3
                )
                if evidence_hits
                else None
            )
    }


def sweep_v3b_alpha(
    sample,
    retriever,
    alphas,
    k
):
    results = []

    for alpha in alphas:
        print(
            f"\nTesting "
            f"V3b alpha="
            f"{alpha}"
        )

        rows = run_rag(
            sample,
            retriever,
            alpha,
            k,
            "qa_score",
            evidence_per_image=2
        )

        result = score(
            sample,
            rows,
            f"V3b alpha={alpha}"
        )

        result[
            "alpha"
        ] = alpha

        results.append(
            result
        )

    return results


def sweep_v3b_k(
    sample,
    retriever,
    ks,
    alpha
):
    results = []

    for k in ks:
        print(
            f"\nTesting "
            f"V3b k={k}"
        )

        rows = run_rag(
            sample,
            retriever,
            alpha,
            k,
            "qa_score",
            evidence_per_image=2
        )

        result = score(
            sample,
            rows,
            f"V3b k={k}"
        )

        result[
            "k"
        ] = k

        results.append(
            result
        )

    return results


def main(
    run_sweeps=False
):
    sample = load_eval_sample(
        config.EVAL_SAMPLE_SIZE,
        config.EVAL_SEED,
        split=config.EVAL_SPLIT
    )

    retriever = Retriever()

    print(
        "\nRunning B0 "
        "(no retrieval)..."
    )

    baseline_rows = (
        run_baseline(
            sample
        )
    )

    print(
        "\nRunning B1 "
        "(image-only RAG)..."
    )

    image_rows = run_rag(
        sample,
        retriever,
        1.0,
        config.TOP_K,
        "image"
    )

    print(
        "\nRunning V1 "
        "(vector fusion)..."
    )

    vector_rows = run_rag(
        sample,
        retriever,
        config.FUSION_ALPHA,
        config.TOP_K,
        "vector"
    )

    print(
        "\nRunning V2 "
        "(whole-description score fusion)..."
    )

    score_rows = run_rag(
        sample,
        retriever,
        config.FUSION_ALPHA,
        config.TOP_K,
        "score"
    )

    print(
        "\nRunning V3a "
        "(best 1 QA fact per image)..."
    )

    v3a_rows = run_rag(
        sample,
        retriever,
        config.FUSION_ALPHA,
        config.TOP_K,
        "qa_score",
        evidence_per_image=1
    )

    print(
        "\nRunning V3b "
        "(best 2 QA facts per image)..."
    )

    v3b_rows = run_rag(
        sample,
        retriever,
        config.FUSION_ALPHA,
        config.TOP_K,
        "qa_score",
        evidence_per_image=2
    )

    summary = pd.DataFrame([
        score(
            sample,
            baseline_rows,
            "B0 baseline"
        ),
        score(
            sample,
            image_rows,
            "B1 image-only RAG"
        ),
        score(
            sample,
            vector_rows,
            "V1 vector fusion"
        ),
        score(
            sample,
            score_rows,
            "V2 description score fusion"
        ),
        score(
            sample,
            v3a_rows,
            "V3a best-1 QA evidence"
        ),
        score(
            sample,
            v3b_rows,
            "V3b best-2 QA evidence"
        )
    ])

    print(
        "\n=== SYSTEM COMPARISON ==="
    )

    print(
        summary.to_string(
            index=False
        )
    )

    summary.to_csv(
        config.RESULTS_DIR
        / "summary_v3a_v3b.csv",
        index=False
    )

    per_question = []

    for i, example in enumerate(
        sample
    ):
        per_question.append({
            "question":
                example[
                    "question"
                ],

            "gold":
                example[
                    "gold"
                ],

            "B0":
                baseline_rows[
                    i
                ][
                    "answer"
                ],

            "B1":
                image_rows[
                    i
                ][
                    "answer"
                ],

            "V1":
                vector_rows[
                    i
                ][
                    "answer"
                ],

            "V2":
                score_rows[
                    i
                ][
                    "answer"
                ],

            "V3a":
                v3a_rows[
                    i
                ][
                    "answer"
                ],

            "V3b":
                v3b_rows[
                    i
                ][
                    "answer"
                ],

            "V3a_image_hit":
                v3a_rows[
                    i
                ][
                    "image_hit"
                ],

            "V3b_image_hit":
                v3b_rows[
                    i
                ][
                    "image_hit"
                ],

            "V3a_evidence_hit":
                v3a_rows[
                    i
                ][
                    "evidence_hit"
                ],

            "V3b_evidence_hit":
                v3b_rows[
                    i
                ][
                    "evidence_hit"
                ],

            "V3_visual":
                round(
                    v3b_rows[
                        i
                    ][
                        "top1"
                    ],
                    3
                ),

            "V3_semantic":
                (
                    round(
                        v3b_rows[
                            i
                        ][
                            "semantic"
                        ],
                        3
                    )
                    if v3b_rows[
                        i
                    ][
                        "semantic"
                    ]
                    is not None
                    else None
                ),

            "V3_combined":
                (
                    round(
                        v3b_rows[
                            i
                        ][
                            "combined"
                        ],
                        3
                    )
                    if v3b_rows[
                        i
                    ][
                        "combined"
                    ]
                    is not None
                    else None
                ),

            "V3_margin":
                (
                    round(
                        v3b_rows[
                            i
                        ][
                            "margin"
                        ],
                        3
                    )
                    if v3b_rows[
                        i
                    ][
                        "margin"
                    ]
                    is not None
                    else None
                )
        })

    pd.DataFrame(
        per_question
    ).to_csv(
        config.RESULTS_DIR
        / "per_question_v3a_v3b.csv",
        index=False
    )

    if run_sweeps:
        print(
            "\n=== V3b ALPHA SWEEP ==="
        )

        alpha_results = (
            pd.DataFrame(
                sweep_v3b_alpha(
                    sample,
                    retriever,
                    [
                        0.0,
                        0.3,
                        0.5,
                        0.7,
                        0.8,
                        0.9,
                        1.0
                    ],
                    config.TOP_K
                )
            )
        )

        print(
            alpha_results.to_string(
                index=False
            )
        )

        alpha_results.to_csv(
            config.RESULTS_DIR
            / "v3b_alpha_validation.csv",
            index=False
        )

        print(
            "\n=== V3b K SWEEP ==="
        )

        k_results = (
            pd.DataFrame(
                sweep_v3b_k(
                    sample,
                    retriever,
                    [
                        1,
                        3,
                        5
                    ],
                    config.FUSION_ALPHA
                )
            )
        )

        print(
            k_results.to_string(
                index=False
            )
        )

        k_results.to_csv(
            config.RESULTS_DIR
            / "v3b_k_validation.csv",
            index=False
        )

    print(
        "\nResults saved in "
        f"{config.RESULTS_DIR}"
    )


if __name__ == "__main__":
    run_sweeps = (
        len(sys.argv) > 1
        and sys.argv[
            1
        ] == "sweeps"
    )

    main(
        run_sweeps=run_sweeps
    )
