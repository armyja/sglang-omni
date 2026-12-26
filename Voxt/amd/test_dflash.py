"""Offline HIP parity check. Only reads the two snapshots and project WAVs."""

import argparse
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dflash import verified_prefix
from engine import ASR


def audio(name):
    with wave.open(
        str(Path(__file__).resolve().parents[1] / "testdata/eval" / (name + ".wav"))
    ) as f:
        assert f.getparams()[:3] == (1, 2, 16000)
        return f.readframes(f.getnframes())


def run(target, directory):
    assert verified_prefix([3, 5], [2, 5, 6]) == [2]
    assert verified_prefix([3, 5], [3, 4, 6]) == [3, 4]
    assert verified_prefix([3, 5], [3, 5, 6]) == [3, 5, 6]
    engine = ASR(target, directory)
    draft = engine.draft
    assert draft is not None
    rounds = hits = 0
    for name in ("zh-plain-1", "mix-1", "dict-1", "dict-2", "zh-filler-2"):
        pcm = audio(name)
        for language in ("zh", ""):
            engine.draft = None
            base = engine.transcribe(pcm, language=language)
            engine.draft = draft
            result = engine.transcribe(pcm, language=language)
            assert all(base[k] == result[k] for k in ("text", "language", "tokens", "stop")), name
            hits += result["hits"]
            rounds += result["rounds"]
    assert rounds > 0 and hits > 0
    # Abort inside a speculative block, then reuse both caches at new offsets.
    calls = iter((False, False, True))
    try:
        engine.transcribe(audio("mix-1"), cancel=lambda: next(calls))
    except InterruptedError:
        pass
    else:
        raise AssertionError("cancellation ignored")
    for limit in (1, 8, 9, 10, 16):
        pcm = audio("zh-plain-1")
        engine.draft = None
        base = engine.transcribe(pcm, language="zh", limit=limit)
        engine.draft = draft
        result = engine.transcribe(pcm, language="zh", limit=limit)
        assert base["text"] == result["text"] and result["tokens"] <= limit
    pcm = audio("mix-2")
    early = engine.transcribe(pcm[:32000])
    full = engine.transcribe(pcm)
    for hint in (early["language"], "fr"):
        result = engine.transcribe(pcm, guess=early["text"], guessed_language=hint)
        assert result["text"] == full["text"] and result["language"] == full["language"]
    print(f"parity OK, {hits} matching proposals in {rounds} blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()
    run(args.target.resolve(strict=True), args.draft.resolve(strict=True))
