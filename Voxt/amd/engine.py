"""Single-stream Qwen3-ASR 1.7B MLX affine8 -> dense torch. Voxt Swift layout."""

import json
import math
import os
import sys
from time import perf_counter as now

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

LANGUAGES = dict(
    zip(
        "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs tl fa el hu mk ro".split(),
        "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian Greek Hungarian Macedonian Romanian".split(),
        strict=True,
    )
)
CODES = {name.lower(): code for code, name in LANGUAGES.items()}


def tokenizer(model):
    bpe = models.BPE.from_file(str(model / "vocab.json"), str(model / "merges.txt"))
    tok = Tokenizer(bpe)
    tok.decoder = decoders.ByteLevel()
    tok.normalizer = normalizers.NFC()
    pat = Regex(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pat, "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    added = json.loads((model / "tokenizer_config.json").read_text(encoding="utf8"))[
        "added_tokens_decoder"
    ]
    tok.add_special_tokens([added[k]["content"] for k in sorted(added, key=int)])
    assert all(tok.token_to_id(v["content"]) == int(k) for k, v in added.items())
    return tok


def filters():
    step = math.log(6.4) / 27
    mel = t.linspace(0, 15 + math.log(8) / step, 130)
    hz = t.where(mel < 15, mel * (200 / 3), 1000 * ((mel - 15) * step).exp())
    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    f = t.arange(201) * 40
    return t.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)).clamp_min(0) * 2 / (hi - lo)


def norm(x, w):
    return F.rms_norm(x, (x.size(-1),), w, 1e-6)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + t.cat((-b, a), -1) * sin


def pack_decoder(w, layers):
    for i in range(layers):
        key = f"model.layers.{i}."
        w[key + "qkv.weight"] = t.cat([w.pop(key + f"self_attn.{c}_proj.weight") for c in "qkv"])
        w[key + "gu"] = t.cat([w.pop(key + f"mlp.{c}_proj.weight") for c in ("gate", "up")])


class ASR:
    @t.inference_mode()
    def __init__(self, model, draft=None):
        # ROCm's PyTorch front end uses the cuda device namespace.
        self.device = device = "cuda"
        self.dtype = t.float16
        t.set_num_threads(3)
        if not t.version.hip or not t.cuda.is_available():
            raise RuntimeError("Voxt AMD requires a working HIP build of PyTorch")
        p = t.cuda.get_device_properties(0)
        if "gfx1101" not in p.gcnArchName:
            raise RuntimeError("Voxt AMD was validated with gfx1101")
        print(
            "HIP", os.getpid(), t.__version__, t.version.hip, p.name, p.gcnArchName, file=sys.stderr
        )
        self.tok = tokenizer(model)
        self.filters = filters()
        self.hann = t.hann_window(400)
        self.w = w = {}
        assert json.loads((model / "config.json").read_text())["quantization"] == dict(
            bits=8, group_size=64, mode="affine"
        )
        with safe_open(model / "model.safetensors", framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith((".scales", ".biases")):
                    continue
                raw = f.get_tensor(k)
                if raw.dtype != t.uint32:
                    w[k] = raw.to(device, self.dtype)
                    continue
                sc = f.get_tensor(k[:-6] + "scales")
                bi = f.get_tensor(k[:-6] + "biases")
                y = t.empty((len(raw), raw.size(1) * 4), device=device, dtype=self.dtype)
                for i in range(0, len(raw), 4096):
                    j = slice(i, i + 4096)
                    q = raw[j].view(t.uint8).to(device, t.float32).reshape(len(raw[j]), -1, 64)
                    z = t.addcmul(
                        bi[j].to(device, t.float32)[..., None],
                        sc[j].to(device, t.float32)[..., None],
                        q,
                    )
                    y[j].copy_(z.flatten(1))
                w[k] = y
        pack_decoder(w, 28)
        for i in range(24):
            key = f"audio_tower.layers.{i}."
            for suffix in ("weight", "bias"):
                w[key + "qkv." + suffix] = t.cat(
                    [w.pop(key + f"self_attn.{c}_proj." + suffix) for c in "qkv"]
                )
        assert {v.device.type for v in w.values()} == {device}
        ang = t.outer(t.arange(4096).float(), 1e6 ** (-t.arange(64) / 64)).repeat(1, 2)[:, None, :]
        self.cs, self.sn = [f(ang).to(device, self.dtype) for f in (t.cos, t.sin)]
        pos = t.outer(t.arange(13).float(), 10000 ** (-t.arange(512) / 511))
        self.pos = t.cat((pos.sin(), pos.cos()), 1).to(device, self.dtype)
        self.sync()
        print("weights", sum(x.numel() for x in w.values()), "elements", file=sys.stderr)
        self.graph = None
        self.capture()
        self.draft = None
        if draft:
            from dflash import DFlash

            self.draft = DFlash(self, draft)

    def capture(self):
        self.kv = t.zeros((28, 2, 8, 1152, 128), device=self.device, dtype=self.dtype)
        self.index = t.zeros(1, device=self.device, dtype=t.long)
        self.token = t.zeros_like(self.index)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())

        def decode():
            x = F.embedding(self.token, self.w["model.embed_tokens.weight"])
            return self.step(x, self.kv, self.index)

        with t.cuda.stream(stream):
            for _ in range(3):
                decode()
        self.sync()
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=stream):
            self.next = decode()
        self.sync()
        print("HIP graph captured", file=sys.stderr)

    def sync(self):
        t.cuda.synchronize()

    def audio(self, raw):
        a = t.from_numpy(np.frombuffer(raw, "<i2").astype("f") / 32768)
        power = t.stft(a, 400, 160, window=self.hann, return_complex=True).abs().square()
        mel = (self.filters @ power).clamp_min(1e-10).log10()
        mel = (t.maximum(mel, mel.max() - 8) + 4) / 4
        frames = mel.shape[1]
        r = frames % 100
        # Keep Voxt's Swift placeholder count, including its extra tail slots.
        tokens = (r + 7) // 8 + frames * 13 // 100
        block = min(frames, 100)
        x = (
            F.pad(mel, (0, -frames % block))
            .view(128, -1, block)
            .transpose(0, 1)
            .unsqueeze(-1)
            .to(self.device, self.dtype)
        )
        w = self.w
        for i in range(1, 4):
            k = f"audio_tower.conv2d{i}"
            # OHWI weights, stride 2. GEMM avoids vendor convolution autotuning for variable durations.
            patches = (
                F.pad(x, (0, 0, 1, 1, 1, 1))
                .unfold(1, 3, 2)
                .unfold(2, 3, 2)
                .permute(0, 1, 2, 4, 5, 3)
            )
            x = F.gelu(F.linear(patches.flatten(3), w[k + ".weight"].flatten(1), w[k + ".bias"]))
        x = (
            F.linear(x.permute(0, 2, 3, 1).flatten(2), w["audio_tower.conv_out.weight"])
            + self.pos[: x.size(2)]
        )
        keep = min(tokens, len(x) * x.size(1))
        x = x.flatten(0, 1)[:keep]

        def linear(x, key):
            return F.linear(x, w[key + ".weight"], w.get(key + ".bias"))

        def ln(x, key):
            return F.layer_norm(x, (1024,), w[key + ".weight"], w[key + ".bias"])

        mask = None
        if keep > 104:
            win = t.arange(keep, device=self.device) // 104
            mask = win[:, None] == win
        for i in range(24):
            k = f"audio_tower.layers.{i}."
            q, k1, v = (
                linear(ln(x, k + "self_attn_layer_norm"), k + "qkv")
                .view(keep, 3, 16, 64)
                .permute(1, 2, 0, 3)
            )
            y = F.scaled_dot_product_attention(q, k1, v, attn_mask=mask)
            x = x + linear(y.transpose(0, 1).flatten(1), k + "self_attn.out_proj")
            x = x + linear(F.gelu(linear(ln(x, k + "final_layer_norm"), k + "fc1")), k + "fc2")
        x = linear(
            F.gelu(linear(ln(x, "audio_tower.ln_post"), "audio_tower.proj1")), "audio_tower.proj2"
        )
        return x, tokens

    def step(self, x, cache, offset, rows=1, *, aux=None, draft=None):
        n = len(x)
        w = self.w if draft is None else draft
        static = isinstance(offset, t.Tensor)
        if static:
            cs, sn = self.cs.index_select(0, offset), self.sn.index_select(0, offset)
            valid = t.arange(cache.size(3), device=x.device) <= offset[:, None]
        else:
            cs, sn = self.cs[offset : offset + n], self.sn[offset : offset + n]
        for i in range(len(cache)):
            if aux is not None and i in (2, 14, 25):
                aux.append(x)
            p = f"model.layers.{i}."
            a = p + "self_attn."
            q, k, v = (
                F.linear(norm(x, w[p + "input_layernorm.weight"]), w[p + "qkv.weight"])
                .view(n, 32, 128)
                .split((16, 8, 8), 1)
            )
            q = rotate(norm(q, w[a + "q_norm.weight"]), cs, sn).transpose(0, 1)
            k = rotate(norm(k, w[a + "k_norm.weight"]), cs, sn).transpose(0, 1)
            v = v.transpose(0, 1)
            if static:
                kk, vv = cache[i]
                kk.index_copy_(1, offset, k)
                vv.index_copy_(1, offset, v)
                scores = t.bmm(q.reshape(8, 2 * n, 128), kk.transpose(1, 2)) * (128**-0.5)
                scores = scores.view(16, n, -1).masked_fill(~valid, -math.inf)
                y = t.bmm(scores.softmax(-1).view(8, 2 * n, -1), vv).reshape(16, n, 128)
            else:
                if offset:
                    assert n == 1  # Multi-row cached verification uses absolute positions above.
                    oldk, oldv = cache[i]
                    k, v = t.cat((oldk, k), 1), t.cat((oldv, v), 1)
                cache[i] = k, v
                y = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1, enable_gqa=True)
            x = x + F.linear(y.transpose(0, 1).reshape(n, 2048), w[a + "o_proj.weight"])
            gate, up = F.linear(
                norm(x, w[p + "post_attention_layernorm.weight"]), w[p + "gu"]
            ).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, w[p + "mlp.down_proj.weight"])
        head = "model.embed_tokens.weight" if draft is None else "model.lm_head.weight"
        logits = F.linear(norm(x[-rows:], w["model.norm.weight"]), w[head])
        if static and n > 1 and draft is None:
            scores, ids = logits.topk(2)
            return ids[:, 0], (scores[:, 0] - scores[:, 1]) <= 0.0625
        return logits.argmax(-1)

    @t.inference_mode()
    def transcribe(
        self,
        raw,
        prompt="",
        limit=256,
        cancel=lambda: False,
        guess="",
        language="",
        guessed_language="",
    ):
        start = now()
        if not raw or len(raw) % 2 or len(raw) > 32000 * 65:
            raise ValueError("invalid 16 kHz PCM length")
        if len(raw) < 800:
            raw = raw.ljust(800, b"\x00")
        limit = max(1, min(limit, 1900))
        audio, n = self.audio(raw)
        pre = self.tok.encode("<|im_start|>system\n").ids
        user = self.tok.encode("<|im_end|>\n<|im_start|>user\n<|audio_start|>").ids
        forced = "language " + LANGUAGES[language] + "<asr_text>" if language in LANGUAGES else ""
        end = self.tok.encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n" + forced).ids
        # Preserve audio, prompt framing and the decode budget even for a very large dictionary.
        room = 4096 - len(pre) - len(user) - n - len(end) - limit
        pre += self.tok.encode(prompt).ids[:room] + user
        if not forced:
            # A previous language is a proposal only. Verify the label and separator as well.
            guess = (
                "language " + LANGUAGES[guessed_language] + "<asr_text>" + guess
                if guess and guessed_language in LANGUAGES
                else ""
            )
        guesses = self.tok.encode(guess).ids[: min(limit - 1, 384)]
        ids = t.tensor(pre + [151676] * n + end + guesses, device=self.device)
        emb = self.w["model.embed_tokens.weight"]
        x = F.embedding(ids, emb)
        x[len(pre) : len(pre) + len(audio)] = audio
        if len(x) - len(guesses) + limit > 4096:
            raise ValueError("context too large")
        assert x.device == audio.device == emb.device
        self.sync()
        a = now()
        cache = [None] * 28
        tokens = []
        if cancel():
            raise InterruptedError
        aux = [] if self.draft is not None else None
        predicted = self.step(x, cache, 0, len(guesses) + 1, aux=aux).tolist()
        for expect, got in zip(guesses, predicted):
            if got != expect or (got >= 151643 and (forced or got != 151704)):
                break
            tokens.append(got)
        accepted = len(tokens)
        offset = len(x) - len(guesses) + accepted
        if offset < len(x):
            cache = [(k[:, :offset], v[:, :offset]) for k, v in cache]
        token = predicted[accepted]
        first = now()
        graph = (
            self.graph is not None and offset < self.kv.size(3) and token not in (151643, 151645)
        )
        if graph:
            for i, (k, v) in enumerate(cache):
                self.kv[i, 0, :, :offset].copy_(k)
                self.kv[i, 1, :, :offset].copy_(v)
        pending = []
        rounds = proposed = hits = 0
        while len(tokens) < limit:
            if cancel():
                raise InterruptedError
            if token in (151643, 151645):
                break
            tokens.append(token)
            # Abort pathological silence/repetition before it occupies the worker for seconds.
            if len(tokens) >= 32 and tokens[-8:] * 4 == tokens[-32:]:
                del tokens[-24:]
                break
            if len(tokens) == limit:
                break
            if pending:
                token = pending.pop()
                continue
            if graph and offset < self.kv.size(3):
                self.index.fill_(offset)
                self.token.fill_(token)
                if (
                    self.draft is not None
                    and offset + 8 <= self.kv.size(3)
                    and limit - len(tokens) >= 8
                ):
                    if not rounds:
                        self.draft.prefill(aux, offset)
                    block = self.draft.verify(self, tokens, accepted, offset, cancel)
                    rounds += 1
                    proposed += 7
                    hits += len(block) - 1
                    offset += len(block)
                    pending = block[::-1]
                    token = pending.pop()
                    continue
                self.graph.replay()
                token = self.next.item()
            else:
                if graph:
                    cache = [(k, v) for k, v in self.kv]
                    graph = False
                token = self.step(emb[token : token + 1], cache, offset).item()
            offset += 1
        body = tokens
        if not forced:
            language = ""
            if 151704 in tokens:
                sep = tokens.index(151704)
                label = self.tok.decode(tokens[:sep]).strip().removeprefix("language ").lower()
                language = CODES.get(label, "")
                body = tokens[sep + 1 :]
        text = self.tok.decode(body, skip_special_tokens=True)
        return dict(
            text=text,
            language=language,
            tokens=len(tokens),
            accepted=accepted,
            rounds=rounds,
            proposed=proposed,
            hits=hits,
            stop=token in (151643, 151645),
            audio=round(a - start, 4),
            prefill=round(first - a, 4),
            decode=round(now() - first, 4),
            sec=round(now() - start, 4),
        )
