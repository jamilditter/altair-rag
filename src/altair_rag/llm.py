from __future__ import annotations

from .config import get_settings


class LLM:
    """Thin wrapper so the pipeline can be tested with a stub."""

    def __init__(self, model: str | None = None):
        self.model = model or get_settings().llm_model
        self._client = None

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
