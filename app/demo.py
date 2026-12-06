import os
import sys
import json
import random
import re
import string

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import config
from retrieve_v5 import Retriever
from rag import answer_with_rag
from baseline import answer_baseline

YESNO_ALPHA = 0.3
OPEN_ALPHA = 0.8
FINAL_K = 1
EVIDENCE_PER_IMAGE = 2
GATE_THRESHOLD = 0.396

st.set_page_config(page_title="Pathology Image RAG", page_icon="🔬", layout="wide")


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_yesno_question(question):
    q = normalize(question)
    first = q.split()[0] if q else ""
    return first in {
        "is", "are", "am", "was", "were", "do", "does", "did",
        "can", "could", "has", "have", "had", "will", "would",
        "should", "may", "might"
    }


def adaptive_alpha(question):
    return YESNO_ALPHA if is_yesno_question(question) else OPEN_ALPHA


@st.cache_resource
def get_retriever():
    return Retriever()


@st.cache_data
def load_test_records():
    with open(config.description_bank_path("test")) as f:
        return json.load(f)


@st.cache_data
def load_validation_calibration():
    path = config.RESULTS_DIR / "v5_gate_per_question.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing calibration file: {path}")

    validation = pd.read_csv(path)
    calibration = {}

    for question_type in ["yesno", "open"]:
        part = validation[validation["question_type"] == question_type]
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
    return np.searchsorted(sorted_values, value, side="right") / len(sorted_values)


def confidence_score(question_type, retrieval, calibration):
    values = calibration[question_type]

    visual_rank = validation_percentile(
        retrieval["top1_similarity"],
        values["visual"]
    )
    semantic_rank = validation_percentile(
        retrieval["top1_semantic"],
        values["semantic"]
    )
    combined_rank = validation_percentile(
        retrieval["top1_combined"],
        values["combined"]
    )
    margin_rank = validation_percentile(
        retrieval["combined_margin"],
        values["margin"]
    )

    if question_type == "yesno":
        score = (semantic_rank + combined_rank + margin_rank) / 3.0
    else:
        score = (visual_rank + combined_rank + margin_rank) / 3.0

    return {
        "score": float(score),
        "visual_rank": float(visual_rank),
        "semantic_rank": float(semantic_rank),
        "combined_rank": float(combined_rank),
        "margin_rank": float(margin_rank)
    }


def pick_random_test():
    records = load_test_records()
    record = random.choice([r for r in records if r["qa_pairs"]])
    qa = random.choice(record["qa_pairs"])

    return {
        "image": Image.open(record["image_path"]).convert("RGB"),
        "question": qa["question"],
        "gold": qa["answer"],
        "image_id": record["image_id"]
    }


def clear_results():
    if "results" in st.session_state:
        del st.session_state["results"]


st.title(" Pathology Image RAG")


with st.sidebar:
    st.header("Final architecture")
    st.markdown(
        "**Yes/No α:** 0.3  \n"
        "**Open-ended α:** 0.8  \n"
        "**Top-K:** 1  \n"
        "**QA facts:** 2  \n"
        "**Confidence threshold:** 0.396"
    )

    st.divider()
    st.header("Query image")

    if st.button("Load random test example", use_container_width=True):
        st.session_state.query = pick_random_test()
        clear_results()

    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded is not None:
        uploaded_key = (uploaded.name, uploaded.size)
        if st.session_state.get("uploaded_key") != uploaded_key:
            st.session_state.uploaded_key = uploaded_key
            st.session_state.query = {
                "image": Image.open(uploaded).convert("RGB"),
                "question": "",
                "gold": None,
                "image_id": "uploaded"
            }
            clear_results()

if "query" not in st.session_state:
    st.info("Load a random test example or upload a pathology image to begin.")
    st.stop()

query_data = st.session_state.query
input_col, output_col = st.columns([0.85, 1.45], gap="large")

with input_col:
    st.subheader("Input")
    st.image(query_data["image"], use_container_width=True)

    question = st.text_input(
        "Pathology question",
        value=query_data["question"],
        placeholder="Ask a question about the image"
    )

    run = st.button("Run final RAG", type="primary", use_container_width=True)

    if query_data["gold"] is not None:
        st.caption(f"Dataset gold answer: **{query_data['gold']}**")

if run:
    effective_question = question.strip()

    if not effective_question:
        st.error("Enter a question before running the system.")
    else:
        with st.spinner("Retrieving evidence and generating answers..."):
            retriever = get_retriever()
            question_type = "yesno" if is_yesno_question(effective_question) else "open"
            alpha = adaptive_alpha(effective_question)

            output = answer_with_rag(
                retriever,
                query_data["image"],
                effective_question,
                k=FINAL_K,
                alpha=alpha,
                gate_threshold=-1.0,
                fusion="qa_score",
                candidate_k=config.CANDIDATE_K,
                evidence_per_image=EVIDENCE_PER_IMAGE
            )

            retrieval = output["retrieval"]
            calibration = load_validation_calibration()
            confidence = confidence_score(question_type, retrieval, calibration)
            answered = confidence["score"] >= GATE_THRESHOLD
            baseline = answer_baseline(effective_question)

            st.session_state.results = {
                "question": effective_question,
                "question_type": question_type,
                "alpha": alpha,
                "retrieval": retrieval,
                "rag": output["answer"],
                "baseline": baseline,
                "confidence": confidence,
                "answered": answered
            }

with output_col:
    if "results" in st.session_state:
        results = st.session_state.results
        retrieval = results["retrieval"]
        confidence = results["confidence"]

        st.subheader("Final system output")

        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{confidence['score']:.3f}")
        c2.metric(
            "Question type",
            "Yes/No" if results["question_type"] == "yesno" else "Open-ended"
        )
        c3.metric("Adaptive α", f"{results['alpha']:.1f}")

        if results["answered"]:
            st.success(
                f"ANSWER — confidence {confidence['score']:.3f} ≥ {GATE_THRESHOLD:.3f}"
            )
            st.markdown("#### RAG answer")
            st.info(results["rag"])
        else:
            st.warning(
                f"ABSTAIN — confidence {confidence['score']:.3f} < {GATE_THRESHOLD:.3f}"
            )
            st.info(
                "The system does not return a final pathology answer because "
                "the retrieved evidence is below the frozen confidence threshold."
            )
            with st.expander("Show gated RAG prediction"):
                st.write(results["rag"])

        st.markdown("#### No-retrieval baseline")
        st.write(results["baseline"])

        if query_data["gold"] is not None:
            st.markdown(f"**Gold answer:** {query_data['gold']}")

        st.divider()
        st.subheader("Retrieval and confidence trace")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Visual", f"{retrieval['top1_similarity']:.3f}")
        m2.metric("Semantic", f"{retrieval['top1_semantic']:.3f}")
        m3.metric("Combined", f"{retrieval['top1_combined']:.3f}")
        m4.metric("Top-1/Top-2 margin", f"{retrieval['combined_margin']:.3f}")

        with st.expander("Validation-calibrated percentiles"):
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Visual percentile", f"{confidence['visual_rank']:.3f}")
            p2.metric("Semantic percentile", f"{confidence['semantic_rank']:.3f}")
            p3.metric("Combined percentile", f"{confidence['combined_rank']:.3f}")
            p4.metric("Margin percentile", f"{confidence['margin_rank']:.3f}")

if "results" in st.session_state:
    st.divider()
    results = st.session_state.results
    candidate = results["retrieval"]["candidates"][0]

    st.subheader("Retrieved evidence")
    image_col, evidence_col = st.columns([0.7, 1.3], gap="large")

    with image_col:
        st.markdown("**Top-1 retrieved training image**")
        st.image(candidate["image_path"], use_container_width=True)
        st.caption(f"Image ID: {candidate['image_id']}")
        st.caption(
            f"Visual: {candidate['similarity']:.3f} | "
            f"Semantic: {candidate['semantic_score']:.3f} | "
            f"Combined: {candidate['combined_score']:.3f}"
        )

    with evidence_col:
        st.markdown("**QA evidence passed to the generator**")
        evidence = candidate.get("qa_evidence", [])[:EVIDENCE_PER_IMAGE]

        if evidence:
            for i, item in enumerate(evidence, 1):
                with st.container(border=True):
                    st.markdown(f"**Evidence {i}**")
                    st.write(f"Q: {item['question']}")
                    st.write(f"A: {item['answer']}")
                    st.caption(f"QA semantic score: {item['score']:.3f}")
        else:
            st.write(candidate["description"])

    with st.expander("Full stored image description"):
        st.write(candidate["description"])
