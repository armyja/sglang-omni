# Voxt for Windows on Radeon

This branch starts from the Voxt Windows beta built at `7dd81f3590a0f1a94cf59bed495ff5984633c938`. It is an experimental single-user Windows x64 build for a Radeon RX 7800 XT (gfx1101). It retains Voxt's supervised loopback protocol, model library, helper and native UI.

## Supported path

The `.amd.4` build backports the dictation shortcut change from [#6038](https://github.com/sgl-project/sglang-omni/pull/6038) and the live recording bar changes from [#6135](https://github.com/sgl-project/sglang-omni/pull/6135). A short selection no longer adds a dictionary entry when dictation starts. Normal insertion still applies to the active selection. The multiline bar waits for measured line breaks, keeps its height when the model revises the last words and respects Reduce Motion. The model and final transcript are unchanged.

- The existing MLX-community Qwen3-ASR 1.7B 8-bit snapshot (a8379a2e2f9e313c9292cdf1af4055ab56d50d55) is expanded once to FP16 on the GPU. The encoder, prefill, KV cache and decoder run on PyTorch HIP. Single-token decoding replays a HIP graph for the first 1152 slots and uses eager HIP for longer sequences. The decoder has a 4096-slot budget. Very large dictionaries are truncated to fit.
- Audio preprocessing and tokenization run on the CPU. Silero VAD v6 (2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06) runs in a separate NumPy FP32 process. Speech inference requires a working HIP runtime. There is no CPU ASR fallback.
- Voxt uses WebSocket PCM previews, buffered or live results, offline speech detection, streaming VAD and HTTP/SSE finalization. A final can verify an existing guess and receive dictionary hints. Audio is held in memory. The server binds to a dynamic loopback port and rejects browser origins. Only use on a trusted single-user host.
- The optional speed-up model is wilsonzheng0327/Qwen3-ASR-1.7B-dflash at `23a0db8ae3f0724ccb7227c969a57651ddade2e0`. Its BF16 snapshot runs in FP16 on HIP. Use the Speed-up model switch on the Qwen3-ASR 1.7B card. Turning it off keeps the draft on disk. A missing or rejected draft falls back to the target on HIP. Other ASR snapshots are unsupported. Remote providers remain separate.
- The draft reads layer inputs 2, 14 and 25 from the target. One graph proposes seven tokens from a masked causal block and verifies the block against the target. The first mismatch ends acceptance. The next block overwrites the rejected suffix of both caches. Near the cache or token limit, decoding continues one target token at a time. FP16 reduction order can differ across block sizes. The parity test covers short Chinese and mixed English clips. It does not guarantee identical text across hardware or languages.
- The first preview uses 500 ms of audio, with 200 ms updates near the start and 500 ms between later attempts. An isolated, unstable first character can wait for the next cut. Identical partial results are suppressed, while final events are always delivered. Auto-language previews verify the prior language and transcript as a prefix against the new audio. A pending final can interrupt a preview.

## Local build

In amd.2 an installed draft is enabled by default. A saved switch overrides this default. With no installed draft only the target runs. A gap of at most 1/16 between the best two FP16 verification logits triggers a single-token check with up to eight recent positions rebuilt on the original graph. This bounds the extra work for close calls and fixed a capitalization difference on the mixed-language fixtures.

Use PowerShell 7 and the toolchain in `Voxt/go.mod`. The tested runtime uses Python 3.12.16, torch 2.14.0+rocm10.1.0 for Windows, NumPy 2.5.5, aiohttp 3.14.5, safetensors 0.8.0 and tokenizers 0.23.3. Supply a trusted local installation. The base interpreter must be able to load the ROCm packages via the specified site-packages directory. No weights, credentials, machine-specific config or third-party binaries are included.

Run from `Voxt` in a clean checkout with the desired build and download caches already configured. Replace the example paths with your own.

```powershell
./scripts/build-amd.ps1 -Python 'D:\runtime\python.exe' -Site 'D:\runtime\Lib\site-packages' -Cache 'D:\Voxt\cache'
$dist = Resolve-Path './build/amd/windows-amd64'
go version -m "$dist\Voxt.exe"
```

Use the unpacked build. MyGo's generic Setup does not contain the machine-local `omni/bin/runtime.json` written after packaging. Keep the interpreter, packages and runtime configuration writable only by trusted users. The optional `gpu_lock` points to a pre-existing file whose first byte is locked exclusively while the speech model is resident. With `wait_dir` configured, an idle worker yields when a scheduler creates a `*.wait` file. A busy GPU lock fails the load, and Voxt can retry on the next request.

## Storage

Voxt resolves an absolute Windows directory junction or symlink at the model-library root before validating the snapshots. The standard location is `%APPDATA%\SGLang Omni\models`, unless a shared folder is selected. Stop clients first. When relocating, copy the **entire** hub including hidden metadata, hard links, blobs and snapshots. Verify contents and file identities before renaming the original folder or creating a junction. Never delete the only good copy. The cache path in runtime.json is independent of the weights. Settings and history do not move with the hub.

## Verification

```powershell
go test -tags voxt_amd ./internal/actnow ./internal/omni ./internal/settings ./app -run 'Test(ModelRootJunction|RunsOnWindows|RadeonRuntime|RadeonDraftSwitch|DraftRefused|DraftDeleted|Locate|FasterOn)$'
# In a Python environment with the HIP packages above, set both paths to the pinned snapshot directories.
python -B amd/test_dflash.py $TargetSnapshot $DraftSnapshot
$smoke = New-Item -ItemType Directory -Path (Join-Path $dist 'isolated-smoke')
Copy-Item testdata/eval/mix-1.wav "$smoke\sample.wav"
$env:VOXTNEW_SMOKE_MODELS = 'asr.accurate'
& "$dist\Voxt.exe" --smoke $smoke.FullName | Out-Host
```

Smoke mode uses a separate data folder, the regular model hub, the bundled helper and the app's own local provider. It checks one second of silence and, if supplied, a nonempty result for sample.wav. It reports the result hash and elapsed time. Confirm the GPU name and HIP graph capture in the runtime log and GPU engine activity for the matching process. This check does not exercise microphone capture, injection into another app, a remote enhancer, or text accuracy by itself.

The normal Windows build without the build tag retains its native backend. Its multi-model selection and 0.6B tests require the native model set and must be evaluated separately from the Radeon-specific tests.
