import os
import sys
import json
import random

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "src"
    )
)

from PIL import Image
import streamlit as st

import config
from retrieve import Retriever
from rag import build_prompt, SYSTEM
from llm import chat
from baseline import answer_baseline


st.set_page_config(
    page_title="Pathology Image RAG",
    layout="wide"
)


@st.cache_resource
def get_retriever():
    return Retriever()


@st.cache_data
def load_test_records():
    with open(
        config.description_bank_path("test")
    ) as f:
        return json.load(f)


def pick_random_test():
    records = load_test_records()

    record = random.choice([
        r
        for r in records
        if r["qa_pairs"]
    ])

    qa = random.choice(
        record["qa_pairs"]
    )

    return {
        "image": Image.open(
            record["image_path"]
        ).convert("RGB"),
        "question": qa["question"],
        "gold": qa["answer"],
        "image_id": record["image_id"]
    }


st.title("🔬 Pathology Image RAG")

st.caption(
    "Compare image-only, vector fusion, description-score fusion, "
    "and QA-chunk retrieval with compact evidence."
)

st.sidebar.header(
    "Retrieval settings"
)

fusion_label = st.sidebar.selectbox(
    "Retrieval method",
    [
        "V3 QA-chunk fusion",
        "V2 description score fusion",
        "B1 image only",
        "V1 vector fusion"
    ]
)

fusion_map = {
    "V3 QA-chunk fusion": "qa_score",
    "V2 description score fusion": "score",
    "B1 image only": "image",
    "V1 vector fusion": "vector"
}

fusion = fusion_map[
    fusion_label
]

alpha = st.sidebar.slider(
    "Fusion α",
    0.0,
    1.0,
    float(config.FUSION_ALPHA),
    0.1
)

k = st.sidebar.slider(
    "Top-K retrieved",
    1,
    5,
    int(config.TOP_K)
)

gate = st.sidebar.slider(
    "Visual gate threshold",
    0.0,
    1.0,
    float(config.GATE_THRESHOLD),
    0.01
)

st.sidebar.header(
    "Query image"
)

if st.sidebar.button(
    "🎲 Load random test image"
):
    st.session_state.query = (
        pick_random_test()
    )

    if "results" in st.session_state:
        del st.session_state.results


uploaded = st.sidebar.file_uploader(
    "Or upload an image",
    type=[
        "png",
        "jpg",
        "jpeg"
    ]
)

if uploaded is not None:
    st.session_state.query = {
        "image": Image.open(
            uploaded
        ).convert("RGB"),
        "question": "",
        "gold": None,
        "image_id": "uploaded"
    }

    if "results" in st.session_state:
        del st.session_state.results


if "query" not in st.session_state:
    st.info(
        "Load a random test image or upload one from the sidebar."
    )
    st.stop()


query_data = st.session_state.query

left, right = st.columns(
    [1, 2]
)


with left:
    st.subheader(
        "Query image"
    )

    st.image(
        query_data["image"],
        use_container_width=True
    )

    question = st.text_input(
        "Question",
        value=query_data["question"]
    )

    effective_question = (
        question.strip()
        or "Describe this pathology image."
    )

    run = st.button(
        "Run",
        type="primary"
    )

    if query_data["gold"]:
        st.caption(
            f"Dataset gold answer: "
            f"**{query_data['gold']}**"
        )


if run:
    retriever = get_retriever()

    retrieval = retriever.retrieve(
        query_data["image"],
        effective_question,
        k=k,
        alpha=alpha,
        gate_threshold=gate,
        fusion=fusion,
        candidate_k=config.CANDIDATE_K
    )

    rag_answer = chat(
        SYSTEM,
        build_prompt(
            effective_question,
            retrieval["candidates"],
            compact=(fusion == "qa_score")
        )
    )

    baseline_answer = answer_baseline(
        effective_question
    )

    st.session_state.results = {
        "retrieval": retrieval,
        "rag": rag_answer,
        "baseline": baseline_answer,
        "gate": gate,
        "alpha": alpha,
        "k": k,
        "fusion": fusion,
        "fusion_label": fusion_label
    }


with right:
    if "results" in st.session_state:
        results = st.session_state.results
        retrieval = results["retrieval"]

        st.subheader(
            "System output"
        )

        if retrieval["confident"]:
            st.success(
                f"Visual gate passed: "
                f"{retrieval['top1_similarity']:.3f} "
                f">= {results['gate']:.2f}"
            )
        else:
            st.warning(
                f"Visual gate failed: "
                f"{retrieval['top1_similarity']:.3f} "
                f"< {results['gate']:.2f}"
            )

        answer_col, baseline_col = (
            st.columns(2)
        )

        with answer_col:
            st.markdown(
                "**RAG answer**"
            )
            st.info(
                results["rag"]
            )

        with baseline_col:
            st.markdown(
                "**Baseline answer**"
            )
            st.write(
                results["baseline"]
            )

        st.caption(
            f"{results['fusion_label']} | "
            f"α = {results['alpha']} | "
            f"K = {results['k']} | "
            f"Gate = {results['gate']:.2f}"
        )

        if query_data["gold"]:
            st.caption(
                f"Gold answer: "
                f"{query_data['gold']}"
            )


if "results" in st.session_state:
    st.divider()

    st.subheader(
        "Retrieved evidence"
    )

    candidates = (
        st.session_state.results[
            "retrieval"
        ][
            "candidates"
        ]
    )

    columns = st.columns(
        len(candidates)
    )

    for column, candidate in zip(
        columns,
        candidates
    ):
        with column:
            st.image(
                candidate["image_path"],
                use_container_width=True
            )

            st.caption(
                f"Visual: "
                f"{candidate['similarity']:.3f}"
            )

            if (
                candidate.get(
                    "semantic_score"
                )
                is not None
            ):
                st.caption(
                    f"Semantic: "
                    f"{candidate['semantic_score']:.3f}"
                )

            st.caption(
                f"Combined: "
                f"{candidate['combined_score']:.3f}"
            )

            if (
                results["fusion"]
                == "qa_score"
                and candidate.get(
                    "best_qa_question"
                )
            ):
                st.markdown(
                    "**Selected evidence**"
                )
                st.write(
                    candidate[
                        "best_qa_question"
                    ]
                )
                st.write(
                    candidate[
                        "best_qa_answer"
                    ]
                )
            else:
                st.write(
                    candidate[
                        "description"
                    ]
                )
