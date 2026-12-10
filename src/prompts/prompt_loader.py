# src/prompts/loader.py
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent

@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")

def build_user_prompt(context: str, question: str) -> str:
    template = load_prompt('prompt.md')
    return template.replace("{context}", context).replace("{question}", question)

if __name__ == "__main__":
    # Example usage
    context = "This is some context."
    question = "What is the answer?"
    prompt = build_user_prompt(context, question)
    print(prompt)