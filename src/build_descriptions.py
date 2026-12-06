import json
import config


def clean(text):
    """Tidy spacing/capitalization so lines read well. The dataset is already
    lowercased, so we capitalize the first letter for readability."""
    text = " ".join(text.split())          
    return text[:1].upper() + text[1:] if text else text


def qa_to_fact(question, answer):
    """Turn one QA pair into a single faithful fact line: 'Question? Answer.'
    We do NOT rewrite it into invented prose — we keep it true to the data."""
    q = clean(question).rstrip("?")
    a = clean(answer).rstrip(".")
    return f"{q}? {a}."


def build_description(qa_pairs):
    """Combine all of an image's QA pairs into one text block."""
    facts = [qa_to_fact(qa["question"], qa["answer"]) for qa in qa_pairs]

    lead = None
    for qa in qa_pairs:
        q = qa["question"].lower()
        if ("what" in q) and any(w in q for w in ["organ", "tissue", "shown", "seen"]):
            lead = f"This image shows {clean(qa['answer']).rstrip('.')}."
            break

    lines = ([lead] if lead else []) + facts
    return " ".join(lines)


def build_bank(split):
    in_path = config.grouped_path(split)
    with open(in_path) as f:
        records = json.load(f)

    for r in records:
        r["description"] = build_description(r["qa_pairs"])

    out_path = config.description_bank_path(split)
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"[{split}] built {len(records)} descriptions -> {out_path}")
    for r in records[:3]:
        print(f"\n  image {r['image_id']} ({len(r['qa_pairs'])} QAs):")
        print(f"    {r['description']}")
    print("-" * 60)
    return records


if __name__ == "__main__":
    for split in ["train", "validation", "test"]:
        build_bank(split)