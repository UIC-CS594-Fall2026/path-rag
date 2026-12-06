from llm import chat

SYSTEM = ("You are a pathology assistant. Answer the question as best you can, "
          "based on general pathology knowledge. Keep the answer short.")


def answer_baseline(question):
    """B0: no retrieval, no image — the model answers 'blind'."""
    return chat(SYSTEM, f"Question: {question}\nAnswer:")