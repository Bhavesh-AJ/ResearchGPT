"""Ollama client — handles both streaming and non-streaming generation."""
from __future__ import annotations
import logging
from ollama import Client
from config import CONFIG

logger = logging.getLogger(__name__)

def list_local_models() -> list[str]:
    """Return model names currently pulled in Ollama. Falls back to default on error."""
    try:
        client = Client(host=CONFIG.ollama_host)
        result = client.list()
        # SDK >= 0.3 returns an object with .models list
        models = result.models if hasattr(result, "models") else result.get("models", [])
        names = []
        for m in models:
            name = m.model if hasattr(m, "model") else m.get("name", "")
            if name:
                names.append(name)
        return sorted(names) if names else [CONFIG.default_model]
    except Exception:
        return [CONFIG.default_model]

def generate_with_ollama(
    prompt: str,
    model: str = CONFIG.default_model,
    temperature: float = 0.2,
    stream: bool = False,
) -> str:
    """Generate a response from a local Ollama model."""
    try:
        client = Client(host=CONFIG.ollama_host)
        if stream:
            collected = []
            for chunk in client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature},
                stream=True,
            ):
                delta = chunk.message.content if hasattr(chunk, "message") else ""
                if delta:
                    collected.append(delta)
            return "".join(collected).strip()
        else:
            response = client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature},
            )
            # SDK >= 0.3 returns typed objects; older versions return dicts
            if hasattr(response, "message"):
                return response.message.content.strip()
            return response["message"]["content"].strip()
    except Exception as exc:
        logger.exception("Ollama generation failed")
        raise RuntimeError(
            f"Ollama request failed for model '{model}'. "
            "Make sure Ollama is running (`ollama serve`) and the model is pulled "
            f"(`ollama pull {model}`)."
        ) from exc
