from openai import OpenAI
import config


_client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)


def chat(system, user, temperature=0.0, max_tokens=300):
    """Send one system+user prompt, return the model's text reply.
    temperature=0.0 keeps answers stable so experiments are repeatable."""
    resp = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


if __name__ == "__main__":

    print(chat("You are concise.", "Say 'connection works' and nothing else."))