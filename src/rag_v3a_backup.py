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


def build_prompt(question, candidates, compact=False):
    lines = []

    for i, candidate in enumerate(candidates, 1):
        if (
            compact
            and candidate.get("best_qa_question")
            and candidate.get("best_qa_answer")
        ):
            lines.append(
                f"[{i}] "
                f"Question: {candidate['best_qa_question']} "
                f"Answer: {candidate['best_qa_answer']}"
            )
        else:
            lines.append(
                f"[{i}] {candidate['description']}"
            )

    context = "\n".join(lines)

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
    candidate_k=config.CANDIDATE_K
):
    retrieval = retriever.retrieve(
        image,
        question,
        k=k,
        alpha=alpha,
        gate_threshold=gate_threshold,
        fusion=fusion,
        candidate_k=candidate_k
    )

    if not retrieval["confident"]:
        answer = answer_baseline(question)

        return {
            "answer": answer,
            "used_retrieval": False,
            "retrieval": retrieval
        }

    prompt = build_prompt(
        question,
        retrieval["candidates"],
        compact=(fusion == "qa_score")
    )

    answer = chat(
        SYSTEM,
        prompt
    )

    return {
        "answer": answer,
        "used_retrieval": True,
        "retrieval": retrieval
    }


if __name__ == "__main__":
    import json
    import random
    from PIL import Image

    with open(config.description_bank_path("test")) as f:
        test = json.load(f)

    rec = random.choice([
        r
        for r in test
        if r["qa_pairs"]
    ])

    qa = rec["qa_pairs"][0]

    question = qa["question"]
    gold = qa["answer"]
    image = Image.open(
        rec["image_path"]
    ).convert("RGB")

    retriever = Retriever()

    print("QUESTION:", question)
    print("GOLD:", gold)
    print(
        "\nBASELINE:\n",
        answer_baseline(question)
    )

    out = answer_with_rag(
        retriever,
        image,
        question,
        fusion="qa_score"
    )

    print(
        f"\nV3 RAG "
        f"(used_retrieval={out['used_retrieval']}, "
        f"visual={out['retrieval']['top1_similarity']:.3f}, "
        f"semantic={out['retrieval']['top1_semantic']:.3f}):\n",
        out["answer"]
    )

    print("\nRetrieved evidence:")

    for candidate in out["retrieval"]["candidates"]:
        print(
            f"visual={candidate['similarity']:.3f} "
            f"semantic={candidate['semantic_score']:.3f} "
            f"Q={candidate.get('best_qa_question')} "
            f"A={candidate.get('best_qa_answer')}"
        )
