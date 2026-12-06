import config
from retrieve import Retriever
from llm import chat
from baseline import answer_baseline


SYSTEM = (
    "You are a careful pathology assistant. "
    "Answer using only the retrieved evidence below. "
    "If the question can be answered yes or no, answer exactly 'yes' or 'no'. "
    "Otherwise answer with a short phrase. "
    "If the evidence does not support an answer, say 'unsure'."
)


def build_prompt(
    question,
    candidates,
    compact=False,
    evidence_per_image=1
):
    lines = []

    for i, candidate in enumerate(
        candidates,
        1
    ):
        if (
            compact
            and candidate.get(
                "qa_evidence"
            )
        ):
            evidence_items = (
                candidate[
                    "qa_evidence"
                ][
                    :evidence_per_image
                ]
            )

            for j, evidence in enumerate(
                evidence_items,
                1
            ):
                lines.append(
                    f"[{i}.{j}] "
                    f"Question: "
                    f"{evidence['question']} "
                    f"Answer: "
                    f"{evidence['answer']}"
                )
        else:
            lines.append(
                f"[{i}] "
                f"{candidate['description']}"
            )

    context = "\n".join(
        lines
    )

    return (
        f"Retrieved evidence:\n"
        f"{context}\n\n"
        f"Question: {question}\n"
        f"Answer using only the evidence above."
    )


def answer_with_rag(
    retriever,
    image,
    question,
    k=config.TOP_K,
    alpha=config.FUSION_ALPHA,
    gate_threshold=config.GATE_THRESHOLD,
    fusion="qa_score",
    candidate_k=config.CANDIDATE_K,
    evidence_per_image=1
):
    retrieval = (
        retriever.retrieve(
            image,
            question,
            k=k,
            alpha=alpha,
            gate_threshold=gate_threshold,
            fusion=fusion,
            candidate_k=candidate_k,
            qa_top_n=max(
                2,
                evidence_per_image
            )
        )
    )

    if not retrieval[
        "confident"
    ]:
        answer = (
            answer_baseline(
                question
            )
        )

        return {
            "answer":
                answer,

            "used_retrieval":
                False,

            "retrieval":
                retrieval
        }

    prompt = build_prompt(
        question,
        retrieval[
            "candidates"
        ],
        compact=(
            fusion == "qa_score"
        ),
        evidence_per_image=(
            evidence_per_image
        )
    )

    answer = chat(
        SYSTEM,
        prompt
    )

    return {
        "answer":
            answer,

        "used_retrieval":
            True,

        "retrieval":
            retrieval
    }


if __name__ == "__main__":
    import json
    import random
    from PIL import Image

    with open(
        config.description_bank_path(
            "test"
        )
    ) as f:
        test = json.load(f)

    rec = random.choice([
        r
        for r in test
        if r["qa_pairs"]
    ])

    qa = rec["qa_pairs"][0]

    question = qa[
        "question"
    ]

    gold = qa[
        "answer"
    ]

    image = Image.open(
        rec["image_path"]
    ).convert(
        "RGB"
    )

    retriever = Retriever()

    print(
        "QUESTION:",
        question
    )

    print(
        "GOLD:",
        gold
    )

    print(
        "\nBASELINE:\n",
        answer_baseline(
            question
        )
    )

    for evidence_per_image in [
        1,
        2
    ]:
        out = answer_with_rag(
            retriever,
            image,
            question,
            fusion="qa_score",
            evidence_per_image=(
                evidence_per_image
            )
        )

        print(
            f"\nV3 "
            f"evidence_per_image="
            f"{evidence_per_image}:\n",
            out["answer"]
        )

        print(
            "\nRetrieved evidence:"
        )

        for candidate in (
            out[
                "retrieval"
            ][
                "candidates"
            ]
        ):
            print(
                f"visual="
                f"{candidate['similarity']:.3f} "
                f"semantic="
                f"{candidate['semantic_score']:.3f}"
            )

            for evidence in (
                candidate.get(
                    "qa_evidence",
                    []
                )[
                    :evidence_per_image
                ]
            ):
                print(
                    f"  Q="
                    f"{evidence['question']} "
                    f"A="
                    f"{evidence['answer']} "
                    f"score="
                    f"{evidence['score']:.3f}"
                )
