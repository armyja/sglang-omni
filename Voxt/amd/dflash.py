"""Greedy DFlash for the pinned Qwen3-ASR 1.7B draft. All block work stays on HIP."""

import json
import sys

import torch as t
import torch.nn.functional as F
from engine import norm, pack_decoder, rotate
from safetensors import safe_open


def verified_prefix(proposals, predictions):
    """Include the first correction (or bonus) from the target as the next anchor."""
    for i, proposed in enumerate(proposals):
        if proposed != predictions[i]:
            return predictions[: i + 1]
    return predictions


class DFlash:
    def __init__(self, target, directory):
        cfg = json.loads((directory / "config.json").read_text("utf8"))
        if (
            directory.name != "23a0db8ae3f0724ccb7227c969a57651ddade2e0"
            or cfg["block_size"] != 8
            or cfg["aux_hidden_state_layer_ids"] != [2, 14, 25]
            or cfg["mask_token_id"] != 151705
            or cfg["draft_vocab_size"] != 48000
            or cfg["sliding_window_non_causal"]
            or cfg["sample_from_anchor"]
        ):
            raise ValueError("expected the pinned Qwen3-ASR 1.7B DFlash snapshot")
        self.w = w = {}
        device = target.device
        with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as f:
            mapping = f.get_tensor("d2t") + t.arange(48000)
            if mapping.min() < 0 or mapping.max() >= len(target.w["model.embed_tokens.weight"]):
                raise ValueError("invalid draft vocabulary mapping")
            self.mapping = mapping.to(device)
            for k in f.keys():
                if k.endswith(".weight"):
                    w["model." + k] = f.get_tensor(k).to(device, target.dtype)
        pack_decoder(w, 5)
        # Project the same context into K and V for all draft layers in one GEMM.
        self.project = t.cat([w[f"model.layers.{i}.qkv.weight"][2048:] for i in range(5)])
        self.knorm = t.stack([w[f"model.layers.{i}.self_attn.k_norm.weight"] for i in range(5)])
        self.kv = t.zeros_like(target.kv[:5])
        self.cs, self.sn = target.cs, target.sn
        self.mask = t.full((7,), 151705, device=device, dtype=t.long)
        self.steps = t.arange(8, device=device)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):
                self.round(target)
        target.sync()
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=stream):
            self.out = self.round(target)
        target.sync()
        print("DFlash HIP graph captured (block 8, draft FP16)", file=sys.stderr)

    def context(self, aux, positions):
        x = norm(
            F.linear(t.cat(aux, -1), self.w["model.fc.weight"]), self.w["model.hidden_norm.weight"]
        )
        k, v = F.linear(x, self.project).view(len(x), 5, 2, 8, 128).unbind(2)
        k = F.rms_norm(k, (128,), eps=1e-6) * self.knorm[:, None, :]
        cs = self.cs.index_select(0, positions)[:, None]
        sn = self.sn.index_select(0, positions)[:, None]
        k = rotate(k, cs, sn)
        self.kv.index_copy_(3, positions, t.stack((k, v), 2).permute(1, 2, 3, 0, 4))

    def prefill(self, aux, offset):
        self.context([x[:offset] for x in aux], t.arange(offset, device=self.kv.device))

    def round(self, target):
        positions = target.index + self.steps
        emb = target.w["model.embed_tokens.weight"]
        masked = F.embedding(t.cat((target.token, self.mask)), emb)
        ids = target.step(masked, self.kv, positions, 7, draft=self.w)
        proposals = self.mapping.index_select(0, ids)
        candidates = F.embedding(t.cat((target.token, proposals)), emb)
        aux = []
        predictions, close = target.step(candidates, target.kv, positions, 8, aux=aux)
        # Replace provisional draft K/V with target context. Only the verified
        # prefix advances the cursor. The next block overwrites the rejected
        # suffix in both caches before absolute causal masking can expose it.
        self.context(aux, positions)
        return t.cat((proposals, predictions, close.long()))

    def verify(self, target, tokens, accepted, offset, cancel):
        self.graph.replay()
        ids = self.out.tolist()
        block = verified_prefix(ids[:7], ids[7:15])
        # FP16 block GEMMs and a single GEMV can disagree at near ties. Stop
        # speculation there. Rebuild at most one block of recent K/V on the
        # single-token graph to limit the influence of earlier rounding.
        for i, token in enumerate(block):
            if ids[15 + i]:
                recent = (tokens[max(accepted, len(tokens) - 8) :] + block[:i])[-8:]
                start = offset + i + 1 - len(recent)
                for j, value in enumerate(recent):
                    if cancel():
                        raise InterruptedError
                    target.index.fill_(start + j)
                    target.token.fill_(value)
                    target.graph.replay()
                single = target.next.item()

                return block[:i] + [single]
            if token in (151643, 151645):
                return block[: i + 1]
        return block
