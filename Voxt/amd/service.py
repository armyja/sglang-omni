"""Supervised, loopback-only Voxt ASR and VAD. Audio stays in memory."""

import json
import os
import site
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
config = json.loads((here / "runtime.json").read_text("utf-8-sig"))
cache = Path(config["cache"])
if not cache.is_absolute() or not Path(config["site"]).is_absolute():
    raise ValueError("absolute paths required")
cache.mkdir(exist_ok=True, parents=True)
for key in "TEMP TMP HF_HOME TORCH_HOME XDG_CACHE_HOME MIOPEN_USER_DB_PATH MIOPEN_CUSTOM_CACHE_DIR TORCHINDUCTOR_CACHE_DIR".split():
    os.environ[key] = str(cache)
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
site.addsitedir(config["site"])
sys.path.insert(0, str(here))
import argparse
import asyncio as aio
import base64
import io
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

active = 0
last_request = 0.0


@web.middleware
async def local_only(req, handler):
    global active, last_request
    # Browsers must not be able to use this unauthenticated local service.
    if (
        req.remote != "127.0.0.1"
        or req.headers.get("Origin")
        or req.host.split(":")[0] != "127.0.0.1"
    ):
        raise web.HTTPForbidden()
    active += 1
    try:
        return await handler(req)
    finally:
        active -= 1
        last_request = time.monotonic()


def reserve_gpu(path):
    """Optionally cooperate with a workstation scheduler's one-byte Windows lock."""
    import msvcrt

    lock = open(path, "r+b")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        print(
            json.dumps(
                {"event": "failed", "reason": "GPU busy. Try again when the other job finishes."}
            ),
            flush=True,
        )
        raise SystemExit(1)
    return lock


async def supervised(wait_dir):
    if not wait_dir:
        await aio.to_thread(sys.stdin.readline)
        return

    # Do not retain a warm model when another job is queued. Go starts a
    # fresh process on demand. No active request is interrupted.
    stopped = threading.Event()

    def read_command():
        try:
            os.read(sys.stdin.fileno(), 4096)
        finally:
            stopped.set()

    threading.Thread(target=read_command, daemon=True).start()
    ready = time.monotonic()
    while not stopped.is_set():
        if not active and time.monotonic() - max(ready, last_request) > 5:
            if any(Path(wait_dir).glob("*.wait")):
                return
        await aio.sleep(0.25)


async def fields_from(req):
    # Request.post() spools uploads to temporary files. Keep PCM in RAM instead.
    if not req.content_length or req.content_length > 4 * 1024**2:
        raise web.HTTPBadRequest()
    fields = {}
    async for part in await req.multipart():
        fields[part.name] = await part.read() if part.name == "file" else await part.text()
    return fields


def wav(field):
    with wave.open(io.BytesIO(field)) as f:
        if f.getparams()[:3] != (1, 2, 16000) or f.getnframes() > 1040000:
            raise web.HTTPBadRequest()
        return f.readframes(f.getnframes())


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-80, 80)))


class Silero:
    """The FP32 Silero snapshot uses [output, kernel, input] convolution weights."""

    def __init__(self):
        self.context = np.zeros(64, dtype="f")
        self.hidden = self.cell = np.zeros(128, dtype="f")

    def feed(self, a):
        if len(a) == 0:
            return []
        window = np.lib.stride_tricks.sliding_window_view
        x = np.concatenate((self.context, np.pad(a, (0, -len(a) % 512))))
        self.context = x[-64:].copy()
        x = np.pad(window(x, 576)[::512], ((0, 0), (0, 64)), mode="reflect")
        x = window(x, 256, axis=1)[:, ::128] @ vw["stft_conv.weight"][:, :, 0].T
        re, im = np.split(x, 2, axis=-1)
        x = np.sqrt(re * re + im * im)
        for i, stride in enumerate([1, 2, 2, 1], 1):
            x = window(np.pad(x, ((0, 0), (1, 1), (0, 0))), 3, axis=1)[:, ::stride]
            x = x.transpose(0, 1, 3, 2).reshape(len(x), x.shape[1], -1)
            weight = vw[f"conv{i}.weight"]
            x = np.maximum(0, x @ weight.reshape(len(weight), -1).T + vw[f"conv{i}.bias"])
        outputs = []
        for gates in x[:, 0] @ vw["lstm.Wx"].T + vw["lstm.bias"]:
            i, f, g, o = np.split(gates + self.hidden @ vw["lstm.Wh"].T, 4)
            self.cell = sigmoid(f) * self.cell + sigmoid(i) * np.tanh(g)
            self.hidden = sigmoid(o) * np.tanh(self.cell)
            outputs.append(self.hidden)
        return sigmoid(
            np.maximum(0, outputs) @ vw["final_conv.weight"][0, 0] + vw["final_conv.bias"]
        ).tolist()


async def vad(req):
    fields = await fields_from(req)
    a = np.frombuffer(wav(fields["file"]), "<i2").astype("f") / 32768
    threshold = float(fields["threshold"])
    min_voice, min_silence, pad = [
        16 * int(fields[k])
        for k in ("min_speech_duration_ms", "min_silence_duration_ms", "speech_pad_ms")
    ]
    speech = []
    start = end = None

    def add(last):
        if last - start < min_voice:
            return
        left, right = max(0, start - pad), min(len(a), last + pad)
        if speech and speech[-1]["end"] >= left:
            speech[-1]["end"] = right
        else:
            speech.append(dict(start=left, end=right))

    for idx, p in enumerate(Silero().feed(a)):
        pos = idx * 512
        if p >= threshold:
            if start is None:
                start = pos
            end = None
        elif start is not None and p < max(threshold - 0.15, 0.01):
            if end is None:
                end = pos
            if pos - end >= min_silence:
                add(end)
                start = end = None
    if start is not None:
        add(len(a))
    return web.json_response(dict(timestamps=speech))


async def vad_stream(req):
    ws = web.WebSocketResponse()
    await ws.prepare(req)
    s = Silero()
    async for msg in ws:
        if not isinstance(msg.data, bytes) or len(msg.data) != 2048:
            break
        p = s.feed(np.frombuffer(msg.data, "<f4"))[-1]
        await ws.send_json(dict(probability=p))
    return ws


pool = ThreadPoolExecutor(1)
sessions = {}


async def infer(raw, prompt, limit, cancel, guess, language, guessed_language=""):
    def job():
        if cancel.is_set():
            raise InterruptedError
        return engine.transcribe(
            raw, prompt, limit, cancel.is_set, guess, language, guessed_language
        )

    try:
        result = await aio.get_running_loop().run_in_executor(pool, job)
    except aio.CancelledError:
        cancel.set()
        raise
    return result


async def final(req):
    fields = await fields_from(req)
    raw = wav(fields["file"])
    if fields.get("audio_layout") != "voxt_swift":
        raise web.HTTPBadRequest()
    session = sessions.get(fields.get("realtime_session"))
    if session:
        session.pause.set()
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(req)
    cancel = threading.Event()
    future = aio.create_task(
        infer(
            raw,
            fields.get("prompt", ""),
            min(1800, int(fields.get("max_new_tokens", 256))),
            cancel,
            fields.get("guessed_text", ""),
            fields.get("language", ""),
        )
    )
    try:
        while not future.done():
            if not (await aio.wait([future], timeout=0.25))[0]:
                await response.write(b":\n\n")
        r = future.result()
        data = dict(
            type="transcript.text.done",
            text=r["text"],
            generation_metadata=dict(
                generated_token_count=r["tokens"],
                finish_reason="stop" if r["stop"] else "length",
                language=r["language"],
            ),
        )
        await response.write(("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode())
        return response
    finally:
        cancel.set()
        if not future.done():
            future.cancel()
        if session and "realtime_piece_end" in fields:
            session.pause = threading.Event()


class Session:
    def __init__(self, ws, language):
        self.language = language
        self.ws = ws
        self.raw = bytearray()
        self.pause = threading.Event()
        self.wake = aio.Event()
        self.done = False
        self.sid = uuid.uuid4().hex

    async def preview(self):
        pos = idx = segment = 0
        next_at = 16000
        guess = guessed_language = sent = ""
        fixed = []
        while True:
            await self.wake.wait()
            self.wake.clear()
            end = len(self.raw)
            if self.pause.is_set() or (end < next_at and not self.done):
                continue
            cut = min(end, pos + 960000)
            complete = cut == pos + 960000 or self.done
            raw = bytes(self.raw[pos:cut])
            previous = guess
            if len(raw) >= 800 and np.max(np.abs(np.frombuffer(raw, "<i2").astype("i"))) > 128:
                try:
                    r = await infer(
                        raw,
                        "",
                        min(512, 24 + int(len(raw) / 3200)),
                        self.pause,
                        guess,
                        self.language,
                        guessed_language,
                    )
                except InterruptedError:
                    continue
                guess, guessed_language = r["text"], r["language"]
            if self.pause.is_set():
                continue
            # Give a single unstable character one more chance at the start.
            # Never withhold the end of a segment, even if its text is unchanged.
            unstable = (
                len(raw) < 28800
                and not sent
                and guess != previous
                and sum(ch.isalnum() for ch in guess) < 2
            )
            if guess and (complete or (not unstable and guess != sent)):
                idx += 1
                sent = guess
                await self.ws.send_json(
                    dict(
                        type="transcription.segment",
                        event_index=idx,
                        segment_id=segment,
                        text=guess,
                        is_final=complete,
                    )
                )
            # Schedule against consumed samples. If inference falls behind,
            # the next wake reads the latest audio, never a queue of stale cuts.
            early = cut - pos < 44800 or not guess.strip("嗯呃啊。 ，")
            next_at = cut + (6400 if early else 16000)
            if complete:
                fixed.append(guess)
                guess = guessed_language = sent = ""
                segment += 1
                # Drop consumed audio so long sessions do not retain the recording.
                del self.raw[:cut]
                pos = 0
                if self.done and cut == end:
                    await self.ws.send_json(
                        dict(type="transcription.completed", text="".join(fixed))
                    )
                    return
                next_at = 16000
                self.wake.set()


async def realtime(req):
    ws = web.WebSocketResponse()
    await ws.prepare(req)
    ev = await ws.receive_json()
    if ev["type"] != "session.update" or ev["session"].get("input_audio_format") != "pcm16":
        await ws.send_json(dict(type="error", error={"code": "invalid_session"}))
        return ws
    s = Session(ws, ev["session"].get("language", ""))
    sessions[s.sid] = s
    await ws.send_json(dict(type="transcription_session.updated", session_id=s.sid))
    task = aio.create_task(s.preview())
    try:
        async for packet in ws:
            data = packet.json()
            if data["type"] == "input_audio_buffer.append":
                s.raw.extend(base64.b64decode(data["audio"], validate=True))
                if len(s.raw) > 32000 * 90:
                    break
            elif data["type"] == "transcription.done":
                s.done = True
            s.wake.set()
    finally:
        s.pause.set()
        sessions.pop(s.sid, None)
        task.cancel()
        await aio.gather(task, return_exceptions=True)
    return ws


async def main():
    global engine, vw
    p = argparse.ArgumentParser()
    p.add_argument("--supervised", action="store_true", required=True)
    for flag in [
        "model-kind",
        "model-directory",
        "draft-model-path",
        "host",
        "port",
        "startup-timeout-s",
        "first-decode-ms",
        "decode-interval-ms",
        "max-segment-seconds",
        "cache-limit-mb",
    ]:
        p.add_argument("--" + flag)
    args = p.parse_args()
    if args.host != "127.0.0.1" or args.port != "0":
        p.error("requires a local, dynamic port")
    directory = Path(args.model_directory).resolve(strict=True)
    app = web.Application(client_max_size=4 * 1024**2, middlewares=[local_only])
    if args.model_kind == "qwen3_asr":
        if directory.name != "a8379a2e2f9e313c9292cdf1af4055ab56d50d55":
            p.error("expected the pinned Qwen3 ASR 1.7B 8-bit snapshot")
        # Hold the file until the interpreter exits and frees device memory.
        if config.get("gpu_lock"):
            global gpu_lock
            gpu_lock = reserve_gpu(config["gpu_lock"])
        from engine import ASR

        draft = Path(args.draft_model_path).resolve(strict=True) if args.draft_model_path else None
        engine = ASR(directory, draft)
        app.add_routes(
            [web.post("/v1/audio/transcriptions", final), web.get("/v1/realtime", realtime)]
        )
    else:
        if (
            args.draft_model_path
            or args.model_kind != "silero_vad"
            or directory.name != "2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06"
        ):
            p.error("expected the pinned Silero v6 snapshot")
        from safetensors.numpy import load_file

        vw = {
            k.removeprefix("vad_16k."): v
            for k, v in load_file(directory / "model.safetensors").items()
        }
        app.add_routes(
            [web.post("/v1/vad/speech_timestamps", vad), web.get("/v1/vad/stream", vad_stream)]
        )
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=1)
    await runner.setup()
    await web.TCPSite(runner, args.host, 0).start()
    print(
        json.dumps(
            dict(
                event="ready",
                host=args.host,
                port=runner.addresses[0][1],
                model_name=args.model_kind,
                server_pid=os.getpid(),
            )
        ),
        flush=True,
    )
    await supervised(config.get("wait_dir") if args.model_kind == "qwen3_asr" else None)
    await runner.cleanup()
    pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    aio.run(main())
