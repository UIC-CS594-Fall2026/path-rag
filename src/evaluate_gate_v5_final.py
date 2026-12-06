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


def normalize(s):
    s = (s or "").lower()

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


def exact_match(pred, gold):
    return (
        1.0
        if normalize(pred)
        == normalize(gold)
        else 0.0
    )


def token_f1(pred, gold):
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
        Counter(pred_tokens)
        & Counter(gold_tokens)
    )

    same = sum(
        common.values()
    )

    if same == 0:
        return 0.0

    precision = (
        same
        / len(pred_tokens)
    )

    recall = (
        same
        / len(gold_tokens)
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


def is_yesno_answer(gold):
    return (
        normalize(gold)
        in {"yes", "no"}
    )


def yesno_pred(pred):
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


def is_yesno_question(question):
    q = normalize(
        question
    )

    first = (
        q.split()[0]
        if q
        else ""
    )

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
        "might"
    }


def adaptive_alpha(question):
    if is_yesno_question(
        question
    ):
        return YESNO_ALPHA

    return OPEN_ALPHA


def load_sample(
    n,
    seed
):
    from PIL import Image

    with open(
        config.description_bank_path(
            "validation"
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

    pairs = pairs[:n]

    image_cache = {}

    for pair in pairs:
        path = pair[
            "image_path"
        ]

        if path not in image_cache:
            image_cache[
                path
            ] = Image.open(
                path
            ).convert(
                "RGB"
            )

        pair[
            "image"
        ] = image_cache[
            path
        ]

    return pairs


def run_v4(
    sample,
    retriever
):
    rows = []

    for i, example in enumerate(
        sample,
        1
    ):
        alpha = adaptive_alpha(
            example[
                "question"
            ]
        )

        output = answer_with_rag(
            retriever,
            example[
                "image"
            ],
            example[
                "question"
            ],
            k=FINAL_K,
            alpha=alpha,
            gate_threshold=-1.0,
            fusion="qa_score",
            candidate_k=(
                config.CANDIDATE_K
            ),
            evidence_per_image=(
                EVIDENCE_PER_IMAGE
            )
        )

        retrieval = output[
            "retrieval"
        ]

        rows.append({
            "question":
                example[
                    "question"
                ],

            "gold":
                example[
                    "gold"
                ],

            "answer":
                output[
                    "answer"
                ],

            "question_type":
                (
                    "yesno"
                    if is_yesno_question(
                        example[
                            "question"
                        ]
                    )
                    else "open"
                ),

            "alpha":
                alpha,

            "visual":
                retrieval[
                    "top1_similarity"
                ],

            "semantic":
                retrieval[
                    "top1_semantic"
                ],

            "combined":
                retrieval[
                    "top1_combined"
                ],

            "margin":
                retrieval[
                    "combined_margin"
                ]
        })

        if i % 20 == 0:
            print(
                f"  V4 {i}/"
                f"{len(sample)}"
            )

    return pd.DataFrame(
        rows
    )


def add_quality(
    df
):
    df = df.copy()

    df[
        "EM"
    ] = [
        exact_match(
            pred,
            gold
        )
        for pred, gold
        in zip(
            df[
                "answer"
            ],
            df[
                "gold"
            ]
        )
    ]

    df[
        "F1"
    ] = [
        token_f1(
            pred,
            gold
        )
        for pred, gold
        in zip(
            df[
                "answer"
            ],
            df[
                "gold"
            ]
        )
    ]

    df[
        "yesno_correct"
    ] = [
        (
            float(
                yesno_pred(
                    pred
                )
                == normalize(
                    gold
                )
            )
            if is_yesno_answer(
                gold
            )
            else np.nan
        )
        for pred, gold
        in zip(
            df[
                "answer"
            ],
            df[
                "gold"
            ]
        )
    ]

    df[
        "open_em"
    ] = [
        (
            exact_match(
                pred,
                gold
            )
            if not is_yesno_answer(
                gold
            )
            else np.nan
        )
        for pred, gold
        in zip(
            df[
                "answer"
            ],
            df[
                "gold"
            ]
        )
    ]

    return df


def percentile_rank(
    values
):
    return (
        pd.Series(
            values
        )
        .rank(
            method="average",
            pct=True
        )
        .to_numpy()
    )


def add_gate_scores(
    df
):
    df = df.copy()

    df[
        "visual_rank"
    ] = 0.0

    df[
        "semantic_rank"
    ] = 0.0

    df[
        "combined_rank"
    ] = 0.0

    df[
        "margin_rank"
    ] = 0.0

    for question_type in [
        "yesno",
        "open"
    ]:
        mask = (
            df[
                "question_type"
            ]
            == question_type
        )

        df.loc[
            mask,
            "visual_rank"
        ] = percentile_rank(
            df.loc[
                mask,
                "visual"
            ]
        )

        df.loc[
            mask,
            "semantic_rank"
        ] = percentile_rank(
            df.loc[
                mask,
                "semantic"
            ]
        )

        df.loc[
            mask,
            "combined_rank"
        ] = percentile_rank(
            df.loc[
                mask,
                "combined"
            ]
        )

        df.loc[
            mask,
            "margin_rank"
        ] = percentile_rank(
            df.loc[
                mask,
                "margin"
            ]
        )

    df[
        "visual_gate_score"
    ] = df[
        "visual_rank"
    ]

    yesno_mask = (
        df[
            "question_type"
        ]
        == "yesno"
    )

    open_mask = (
        df[
            "question_type"
        ]
        == "open"
    )

    df.loc[
        yesno_mask,
        "multisignal_gate_score"
    ] = (
        df.loc[
            yesno_mask,
            "semantic_rank"
        ]
        + df.loc[
            yesno_mask,
            "combined_rank"
        ]
        + df.loc[
            yesno_mask,
            "margin_rank"
        ]
    ) / 3.0

    df.loc[
        open_mask,
        "multisignal_gate_score"
    ] = (
        df.loc[
            open_mask,
            "visual_rank"
        ]
        + df.loc[
            open_mask,
            "combined_rank"
        ]
        + df.loc[
            open_mask,
            "margin_rank"
        ]
    ) / 3.0

    return df


def selective_row(
    df,
    score_column,
    threshold
):
    answered = df[
        df[
            score_column
        ]
        >= threshold
    ]

    if len(answered) == 0:
        return None

    yesno = answered[
        answered[
            "yesno_correct"
        ].notna()
    ]

    open_rows = answered[
        answered[
            "open_em"
        ].notna()
    ]

    return {
        "gate":
            score_column,

        "threshold":
            round(
                float(
                    threshold
                ),
                3
            ),

        "coverage":
            round(
                len(answered)
                / len(df),
                3
            ),

        "answered":
            len(answered),

        "F1_answered":
            round(
                float(
                    answered[
                        "F1"
                    ].mean()
                ),
                3
            ),

        "EM_answered":
            round(
                float(
                    answered[
                        "EM"
                    ].mean()
                ),
                3
            ),

        "YesNo_Acc_answered":
            (
                round(
                    float(
                        yesno[
                            "yesno_correct"
                        ].mean()
                    ),
                    3
                )
                if len(
                    yesno
                )
                else None
            ),

        "OpenEnded_EM_answered":
            (
                round(
                    float(
                        open_rows[
                            "open_em"
                        ].mean()
                    ),
                    3
                )
                if len(
                    open_rows
                )
                else None
            )
    }


def build_curve(
    df,
    score_column
):
    thresholds = sorted(
        set(
            float(
                np.quantile(
                    df[
                        score_column
                    ],
                    q
                )
            )
            for q in np.linspace(
                0.0,
                0.9,
                10
            )
        )
    )

    rows = []

    for threshold in thresholds:
        row = selective_row(
            df,
            score_column,
            threshold
        )

        if row is not None:
            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def recommendation(
    curve,
    minimum_coverage=0.70
):
    eligible = curve[
        curve[
            "coverage"
        ]
        >= minimum_coverage
    ]

    if len(eligible) == 0:
        return None

    eligible = eligible.sort_values(
        [
            "F1_answered",
            "EM_answered",
            "coverage"
        ],
        ascending=[
            False,
            False,
            False
        ]
    )

    return eligible.iloc[0]


def main():
    print(
        "Running V4 confidence experiment"
    )

    print(
        f"Architecture: "
        f"yes/no alpha="
        f"{YESNO_ALPHA}, "
        f"open alpha="
        f"{OPEN_ALPHA}, "
        f"K={FINAL_K}, "
        f"evidence/image="
        f"{EVIDENCE_PER_IMAGE}"
    )

    sample = load_sample(
        config.EVAL_SAMPLE_SIZE,
        config.EVAL_SEED
    )

    retriever = Retriever()

    df = run_v4(
        sample,
        retriever
    )

    df = add_quality(
        df
    )

    df = add_gate_scores(
        df
    )

    base_f1 = float(
        df[
            "F1"
        ].mean()
    )

    base_em = float(
        df[
            "EM"
        ].mean()
    )

    print(
        f"\nUngated V4: "
        f"F1={base_f1:.3f}, "
        f"EM={base_em:.3f}, "
        f"coverage=1.000"
    )

    visual_curve = build_curve(
        df,
        "visual_gate_score"
    )

    multisignal_curve = build_curve(
        df,
        "multisignal_gate_score"
    )

    curve = pd.concat(
        [
            visual_curve,
            multisignal_curve
        ],
        ignore_index=True
    )

    print(
        "\n=== VISUAL-ONLY GATE ==="
    )

    print(
        visual_curve.to_string(
            index=False
        )
    )

    print(
        "\n=== ADAPTIVE MULTI-SIGNAL GATE ==="
    )

    print(
        multisignal_curve.to_string(
            index=False
        )
    )

    visual_best = recommendation(
        visual_curve,
        minimum_coverage=0.70
    )

    multi_best = recommendation(
        multisignal_curve,
        minimum_coverage=0.70
    )

    print(
        "\n=== BEST WITH COVERAGE >= 0.70 ==="
    )

    if visual_best is not None:
        print(
            "\nVisual-only:"
        )

        print(
            visual_best.to_string()
        )

    if multi_best is not None:
        print(
            "\nMulti-signal:"
        )

        print(
            multi_best.to_string()
        )

    output_rows = []

    if visual_best is not None:
        output_rows.append(
            visual_best.to_dict()
        )

    if multi_best is not None:
        output_rows.append(
            multi_best.to_dict()
        )

    df.to_csv(
        config.RESULTS_DIR
        / "v5_gate_per_question.csv",
        index=False
    )

    curve.to_csv(
        config.RESULTS_DIR
        / "v5_gate_curves.csv",
        index=False
    )

    pd.DataFrame(
        output_rows
    ).to_csv(
        config.RESULTS_DIR
        / "v5_gate_recommendation.csv",
        index=False
    )

    print(
        "\nSaved:"
    )

    print(
        config.RESULTS_DIR
        / "v5_gate_per_question.csv"
    )

    print(
        config.RESULTS_DIR
        / "v5_gate_curves.csv"
    )

    print(
        config.RESULTS_DIR
        / "v5_gate_recommendation.csv"
    )


if __name__ == "__main__":
    main()
