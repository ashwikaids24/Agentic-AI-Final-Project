"""Gemini LLM helper using environment variables only."""

import json
import re
from typing import Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI

from config import GEMINI_MODEL, get_google_api_key


def get_gemini_llm(temperature: float = 0.1) -> Optional[ChatGoogleGenerativeAI]:
    """Return ChatGoogleGenerativeAI configured via GOOGLE_API_KEY env var, or None."""
    api_key = get_google_api_key()
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        temperature=temperature,
    )


def parse_json_response(raw_text: str) -> Any:
    """Extract and parse JSON from an LLM response, stripping markdown fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise
