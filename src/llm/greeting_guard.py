# src\llm\greeting_guard.py

import re

STANDBY_REPLY = (
    "Hello! 👋 I'm 9jaLawya. What's on your mind? "
    "I'm here to help you understand Nigerian law and your rights in plain language."
)

_GREETINGS = {
    "hi", "hey", "hello", "hola", "yo", "sup", "howdy", "hiya", "heya",
    "hi there", "hey there", "hello there",
    "good morning", "good afternoon", "good evening", "good day",
    "morning", "afternoon", "evening",
    "whats up", "what is up", "wassup", "whatsup", "wazzup",
    "how are you", "how are you doing", "how are u", "how r u",
    "how do you do", "hows it going", "how is it going",
    "how far", "wetin dey", "wetin dey happen",
    "hi how are you", "hello how are you", "hey how are you",
}

_MAX_WORDS = 6  # anything longer is treated as a real query


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("'", "").replace("’", "")   # what's -> whats
    text = re.sub(r"[^a-z0-9\s]", " ", text)         # drop punctuation/emoji
    text = re.sub(r"(.)\1{2,}", r"\1", text)         # heyyyy -> hey, hiii -> hi
    return re.sub(r"\s+", " ", text).strip()


def is_greeting(text: str) -> bool:
    norm = _normalize(text)
    if not norm or len(norm.split()) > _MAX_WORDS:
        return False
    return norm in _GREETINGS


def canned_reply(text: str) -> str | None:
    """Return the standby text if `text` is a pure greeting, else None."""
    return STANDBY_REPLY if is_greeting(text) else None