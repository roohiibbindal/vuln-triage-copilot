"""Local LLM backends. No paid API is required.

transformers - runs a small instruct model (default Qwen2.5-0.5B-Instruct) in-process on CPU.
ollama       - calls a local Ollama server (e.g. qwen2.5:1.5b, 4-bit quantised GGUF).
none         - no model; the caller uses its deterministic fallback report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import requests

from vulntriage.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    backend: str
    model: str


class LLMBackend(Protocol):
    name: str
    model: str

    def generate(self, system: str, user: str, max_new_tokens: int) -> Generation: ...


class TransformersBackend:
    name = "transformers"

    def __init__(self, model: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = model
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
        self.lm.eval()

    def generate(self, system: str, user: str, max_new_tokens: int) -> Generation:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        t0 = time.time()
        with self._torch.no_grad():
            out = self.lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                   do_sample=False, pad_token_id=self.tok.eos_token_id)
        new = out[0, ids.shape[1]:]
        return Generation(self.tok.decode(new, skip_special_tokens=True), int(ids.shape[1]), int(len(new)),
                          time.time() - t0, self.name, self.model)


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str, url: str):
        self.model, self.url = model, url.rstrip("/")

    def available(self) -> bool:
        try:
            return requests.get(f"{self.url}/api/tags", timeout=3).ok
        except requests.RequestException:
            return False

    def generate(self, system: str, user: str, max_new_tokens: int) -> Generation:
        t0 = time.time()
        resp = requests.post(
            f"{self.url}/api/chat",
            json={"model": self.model, "stream": False, "format": "json",
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                  "options": {"temperature": 0, "num_predict": max_new_tokens}},
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        return Generation(data["message"]["content"], int(data.get("prompt_eval_count", 0)),
                          int(data.get("eval_count", 0)), time.time() - t0, self.name, self.model)


def make_backend(cfg: dict) -> LLMBackend | None:
    backend = (cfg.get("backend") or "none").lower()
    try:
        if backend == "transformers":
            return TransformersBackend(cfg["hf_model"])
        if backend == "ollama":
            b = OllamaBackend(cfg["ollama_model"], cfg["ollama_url"])
            if not b.available():
                log.warning("Ollama not reachable at %s; reports will use the fallback template", cfg["ollama_url"])
                return None
            return b
    except Exception as exc:  # missing weights / no network: degrade instead of failing the API
        log.error("could not initialise LLM backend %s: %s", backend, exc)
    return None
