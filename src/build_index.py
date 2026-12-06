import json
import sys
from PIL import Image

import config
from embedder import PLIPEmbedder
from vector_db import VectorDatabase


def build(split="train", batch_size=32, max_images=None):
    with open(config.description_bank_path(split)) as f:
        records = json.load(f)

    if max_images:
        records = records[:max_images]

    print(f"Building indexes for {len(records)} images (split='{split}') ...")

    embedder = PLIPEmbedder()
    image_db = VectorDatabase(config.EMBED_DIM)
    text_db = VectorDatabase(config.EMBED_DIM)
    qa_db = VectorDatabase(config.EMBED_DIM)

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]

        images = [
            Image.open(r["image_path"]).convert("RGB")
            for r in batch
        ]

        image_vecs = embedder.encode_images(images)
        description_vecs = embedder.encode_texts(
            [r["description"] for r in batch]
        )

        image_metas = [{
            "image_id": r["image_id"],
            "image_path": r["image_path"],
            "description": r["description"],
            "qa_pairs": r["qa_pairs"],
            "split": r["split"],
        } for r in batch]

        image_db.add_batch(image_vecs, image_metas)
        text_db.add_batch(description_vecs, image_metas)

        qa_texts = []
        qa_metas = []

        for r in batch:
            for qa in r["qa_pairs"]:
                question = (qa["question"] or "").strip()
                answer = (qa["answer"] or "").strip()
                qa_texts.append(f"{question}? {answer}")
                qa_metas.append({
                    "image_id": r["image_id"],
                    "image_path": r["image_path"],
                    "question": question,
                    "answer": answer,
                    "split": r["split"],
                })

        if qa_texts:
            qa_vecs = embedder.encode_texts(
                qa_texts,
                batch_size=batch_size
            )
            qa_db.add_batch(qa_vecs, qa_metas)

        print(
            f"  indexed {min(start + batch_size, len(records))}/{len(records)} images, "
            f"{len(qa_db)} QA chunks"
        )

    image_db.save(config.DB_DIR / "image_db.pkl")
    text_db.save(config.DB_DIR / "text_db.pkl")
    qa_db.save(config.DB_DIR / "qa_db.pkl")

    print(
        f"\nSaved image_db ({len(image_db)} vectors), "
        f"text_db ({len(text_db)} vectors), "
        f"qa_db ({len(qa_db)} vectors)."
    )

    probe = image_db.vectors[0]

    print("\nImage sanity search:")
    for rank, (idx, score, meta) in enumerate(
        image_db.search(probe, k=3),
        1
    ):
        print(
            f"  #{rank} sim={score:.3f} "
            f"id={meta['image_id']} "
            f"{meta['description'][:70]}..."
        )

    qa_probe = qa_db.vectors[0]

    print("\nQA sanity search:")
    for rank, (idx, score, meta) in enumerate(
        qa_db.search(qa_probe, k=3),
        1
    ):
        print(
            f"  #{rank} sim={score:.3f} "
            f"id={meta['image_id']} "
            f"Q={meta['question'][:60]} "
            f"A={meta['answer'][:40]}"
        )

    return image_db, text_db, qa_db


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build(split="train", max_images=limit)
