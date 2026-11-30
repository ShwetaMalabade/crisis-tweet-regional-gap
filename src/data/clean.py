"""Tweet text normalisation (CLAUDE.md section 2.3, steps 2-3)."""
from __future__ import annotations

import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
USER_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
SPACE_RE = re.compile(r"\s+")


def split_hashtag(tag: str) -> str:
    """'KeralaFloods' -> 'kerala floods'; 'NepalEQ2015' -> 'nepal eq 2015'; 'flood' -> 'flood'."""
    parts = CAMEL_RE.findall(tag.replace("_", " "))
    return " ".join(p.lower() for p in parts) if parts else tag.lower()


def clean_text(text: str, url_token: str = "<URL>", user_token: str = "<USER>") -> str:
    """Replace URLs and mentions with placeholder tokens and split hashtags into words."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(f" {url_token} ", text)
    text = USER_RE.sub(f" {user_token} ", text)
    text = HASHTAG_RE.sub(lambda m: " " + split_hashtag(m.group(1)) + " ", text)
    return SPACE_RE.sub(" ", text).strip()
