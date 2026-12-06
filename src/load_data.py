import json
import hashlib
from datasets import load_dataset

import config


def image_id_for(pil_image):
    rgb = pil_image.convert("RGB")
    digest = hashlib.md5(rgb.tobytes()).hexdigest()
    return digest[:12]


def load_and_group(split):
    print(f"Loading PathVQA split = '{split}' from Hugging Face ...")
    dataset = load_dataset(config.HF_DATASET, split=split)
    print(f"  {len(dataset)} raw question-answer rows in this split.")

    groups = {}

    for i, row in enumerate(dataset):
        image = row["image"]
        question = (row["question"] or "").strip()
        answer = (row["answer"] or "").strip()

        img_id = image_id_for(image)

        if img_id not in groups:
            path = config.IMAGES_DIR / f"{img_id}.png"
            if not path.exists():
                image.convert("RGB").save(path)
            groups[img_id] = {"image_path": str(path), "qa_set": set()}

        groups[img_id]["qa_set"].add((question, answer))

        if (i + 1) % 1000 == 0:
            print(f"  processed {i + 1} rows, {len(groups)} unique images so far")

    records = []
    for img_id, info in groups.items():
        qa_pairs = [{"question": q, "answer": a} for (q, a) in sorted(info["qa_set"])]
        records.append({
            "image_id": img_id,
            "image_path": info["image_path"],
            "split": split,
            "qa_pairs": qa_pairs,
        })

    out_path = config.grouped_path(split)
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

    total_qa = sum(len(r["qa_pairs"]) for r in records)
    print(f"\nDone. {len(records)} unique images, {total_qa} QA pairs after dedup.")
    example = max(records, key=lambda r: len(r["qa_pairs"]))
    print(f"\nExample image {example['image_id']} has {len(example['qa_pairs'])} questions:")
    for qa in example["qa_pairs"][:5]:
        print(f"    Q: {qa['question']}")
        print(f"    A: {qa['answer']}")
    print(f"Saved grouped data -> {out_path}")
    return records


if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        load_and_group(split)
        print("-" * 60)