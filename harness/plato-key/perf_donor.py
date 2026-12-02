"""Exact intermediate Qwen2 key extraction for calls which only need a donor key."""

from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model
from transformers.modeling_utils import no_init_weights

from capture import verify_model


class KeyOnlyDonor:
    """Read the registered FP32 residual without computing the donor's answer."""

    def __init__(self, checkpoint: Path, layer: int, threads: int = 1):
        # Token IDs, block layout and storage keys are specific to the pinned donor.
        verify_model("donor", checkpoint)
        torch.set_num_threads(threads)
        config = Qwen2Config.from_pretrained(checkpoint, local_files_only=True)
        if not 0 <= layer < config.num_hidden_layers:
            raise ValueError("Donor layer outside the checkpoint")
        self.layer = layer
        config.num_hidden_layers = layer + 1
        config.vocab_size = 1  # Supply input embeddings directly to the backbone.
        config._attn_implementation = "eager"
        with no_init_weights():
            self.backbone = Qwen2Model(config).eval()
        self.backbone.embed_tokens = nn.Identity()
        self.backbone.norm = nn.Identity()  # The registered output is pre-final-norm.
        with safe_open(checkpoint / "model.safetensors", framework="pt") as archive:
            self.embeddings = archive.get_tensor("model.embed_tokens.weight")
            parameters = {
                name: archive.get_tensor(f"model.{name}").float()
                for name in self.backbone.state_dict()
            }
        self.backbone.load_state_dict(parameters, assign=True, strict=True)

    @torch.inference_mode()
    def batch(self, rows):
        if not rows:
            return np.empty((0, self.embeddings.shape[1]), dtype=np.float32)
        infos = [r["donor"] for r in rows]
        lengths = torch.tensor([len(info["ids"]) for info in infos])
        ids = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)
        for i, info in enumerate(infos):
            ids[i, : lengths[i]] = torch.as_tensor(info["ids"])
        mask = torch.arange(ids.shape[1])[None] < lengths[:, None]
        # The original BF16 weights are represented exactly in FP32. Only cast
        # the selected token rows; the remaining embedding table stays mapped.
        embeds = nn.functional.embedding(ids, self.embeddings).float()
        residual = self.backbone(
            inputs_embeds=embeds, attention_mask=mask, use_cache=False
        ).last_hidden_state
        return residual[
            torch.arange(len(rows)), [info["pos"] for info in infos]
        ].numpy()

    def extract(self, rows, batch_size=32, bucket=False):
        """Return keys in original order. Bucketing is optional due to FP rounding."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        output = np.empty((len(rows), self.embeddings.shape[1]), dtype=np.float32)
        order = list(range(len(rows)))
        if bucket:
            order.sort(key=lambda i: len(rows[i]["donor"]["ids"]))
        for start in range(0, len(rows), batch_size):
            indices = order[start : start + batch_size]
            output[indices] = self.batch([rows[i] for i in indices])
        return output
