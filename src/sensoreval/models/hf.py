"""Local Hugging Face causal LMs with greedy decoding.

A hand-written KV-cache greedy loop is used instead of `model.generate`, because `generate` calls
`torch.isin` on integer tensors, which MPS rejects on macOS < 14. Greedy decoding with no sampling
makes runs deterministic on a given machine and library version.
"""

from __future__ import annotations

import time
from typing import Any

from ..core import Item
from .base import Completion, Messages, Model


class HFModel(Model):
    def __init__(self, model_id: str, *, device: str = "auto", dtype: str = "auto", name: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.name = name or f"hf/{model_id.split('/')[-1]}"
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dtype == "auto":
            dtype = "float16" if device in ("cuda", "mps") else "float32"
        self.device = device
        self.dtype = dtype
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype)).to(device).eval()
        eos = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                eos.add(tid)
        self.eos_ids = {e for e in eos if e is not None}

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Item | None = None, context: dict[str, Any] | None = None) -> Completion:
        torch = self.torch
        t0 = time.time()
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.device)
        out_ids: list[int] = []
        with torch.no_grad():
            out = self.model(input_ids=ids, use_cache=True)
            past = out.past_key_values
            for step in range(max_tokens):
                nxt = int(out.logits[0, -1].float().argmax())
                if nxt in self.eos_ids:
                    break
                out_ids.append(nxt)
                if stop and step % 4 == 3:
                    text = self.tok.decode(out_ids, skip_special_tokens=True)
                    if any(s in text for s in stop):
                        break
                out = self.model(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=past, use_cache=True)
                past = out.past_key_values
        text = self.tok.decode(out_ids, skip_special_tokens=True)
        if stop:
            cut = min((text.index(s) + len(s) for s in stop if s in text), default=None)
            if cut is not None:
                text = text[:cut]
        return Completion(text=text, input_tokens=int(ids.shape[1]), output_tokens=len(out_ids),
                          latency_s=time.time() - t0)

    def close(self) -> None:
        del self.model
        if self.device == "mps":
            self.torch.mps.empty_cache()
        elif self.device == "cuda":
            self.torch.cuda.empty_cache()
