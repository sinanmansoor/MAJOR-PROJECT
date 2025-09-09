"""
Google AI Studio (Gemini) client wrapper.

- Reads API key from env var GOOGLE_API_KEY (or pass explicitly).
- Provides a simple generate_reply() that conditions on detected emotion.
- Defaults to a fast, low-cost model: "gemini-1.5-flash".

Usage:
    from google_ai_client import GoogleAIClient

    client = GoogleAIClient()  # or GoogleAIClient(api_key="...")
    reply = client.generate_reply(
        user_text="I feel overwhelmed with exams.",
        emotion={
            "primary": "sad",
            "confidence": 0.82,
            # optional nuance
            "valence": -0.55,
            "arousal": 0.30,
        },
        personalization={"likes": ["lofi music", "tea"], "name": "User"}
    )
    print(reply)
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

try:
    import google.generativeai as genai
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "google-generativeai is required. Install with `pip install google-generativeai`."
    ) from e


_DEFAULT_MODEL = "gemini-2.0-flash"


class GoogleAIClient:
    """Thin wrapper for Google AI Studio (Gemini) text generation.

    Parameters
    ----------
    api_key : Optional[str]
        API key for Google Generative AI. If None, reads from env GOOGLE_API_KEY.
    model : str
        Model name to use, default "gemini-1.5-flash" for speed/cost.
    style : Optional[str]
        A brief style preamble injected into the prompt to shape tone.
    """

    def __init__(
        self,
    api_key: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        style: Optional[str] = None,
    ) -> None:
        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "Missing GOOGLE_API_KEY. Set it in your environment or pass api_key explicitly."
            )
        genai.configure(api_key=key)
        self._model_name = model
        self._model = genai.GenerativeModel(model)
        self._style = style or (
            "You are a gentle, caring assistant inspired by Baymax. Be calm, brief, and supportive. "
            "Use soft interjections occasionally (e.g., 'hmm', 'oh I see'). "
            "Offer one practical suggestion and one reflective question. Avoid medical advice."
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def _build_prompt(
        self,
        user_text: str,
        emotion: Dict[str, Any],
        personalization: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        # Render a compact, structured instruction block.
        lines = [
            f"SYSTEM STYLE: {self._style}",
            "INSTRUCTIONS:",
            "- Respond in 2-3 short sentences.",
            "- Be empathetic, non-judgmental, and practical.",
            "- If sadness or distress is high for long, gently suggest reaching out to a trusted person or professional.",
        ]

        def _fmt_dict(d: Optional[Dict[str, Any]], name: str) -> str:
            if not d:
                return f"{name}: {{}}"
            # simple flat-ish rendering for readability
            items = ", ".join(f"{k}={v!r}" for k, v in d.items())
            return f"{name}: {{{items}}}"

        lines.append(_fmt_dict(emotion, "EMOTION"))
        lines.append(_fmt_dict(personalization, "PERSONALIZATION"))
        lines.append(_fmt_dict(context, "CONTEXT"))
        lines.append("USER:")
        lines.append(user_text.strip())
        lines.append("ASSISTANT:")
        return "\n".join(lines)

    def generate_reply(
        self,
        user_text: str,
        emotion: Dict[str, Any],
        personalization: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
        safety_settings: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a response from Gemini conditioned on emotion and context.

        Returns the response text, or raises an exception on error.
        """
        prompt = self._build_prompt(user_text, emotion, personalization, context)
        # safety_settings can be passed if needed; the SDK accepts dicts for blocklists, etc.
        response = self._model.generate_content(prompt, safety_settings=safety_settings)
        # Prefer .text; fallback to candidates if needed
        if hasattr(response, "text") and response.text:
            return response.text.strip()
        # Fallback path if .text isn't populated
        try:
            for c in (response.candidates or []):
                parts = getattr(c, "content", None)
                if parts and getattr(parts, "parts", None):
                    txt = "".join(getattr(p, "text", "") for p in parts.parts)
                    if txt:
                        return txt.strip()
        except Exception:
            pass
        return ""  # empty string if nothing usable


def from_env(model: str = _DEFAULT_MODEL) -> GoogleAIClient:
    """Convenience constructor using GOOGLE_API_KEY from the environment."""
    return GoogleAIClient(model=model)
