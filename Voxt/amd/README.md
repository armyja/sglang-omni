# Voxt for Windows on Radeon

This branch starts from the Voxt Windows beta built at `7dd81f3590a0f1a94cf59bed495ff5984633c938`. It is an experimental single-user Windows x64 build for a Radeon RX 7800 XT (gfx1101). It retains Voxt's supervised loopback protocol, model library, helper and native UI.

## Supported path

- The existing MLX-community Qwen3-ASR 1.7B 8-bit snapshot (a8379a2e2f9e313c9292cdf1af4055ab56d50d55) is expanded once to FP16 on the GPU. The encoder, prefill, KV cache and decoder run on PyTorch HIP. Single-token decoding replays a HIP graph for the first 1152 slots and uses eager HIP for longer sequences. The decoder has a 4096-slot budget. Very large dictionaries are truncated to fit.
- Audio preprocessing and tokenization run on the CPU. Silero VAD v6 (2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06) runs in a separate NumPy FP32 process. Speech inference requires a working HIP runtime. There is no CPU ASR fallback.
- Voxt uses WebSocket PCM previews, buffered or live results, offline speech detection, streaming VAD and HTTP/SSE finalization. A final can verify an existing guess and receive dictionary hints. Audio is held in memory. The server binds to a dynamic loopback port and rejects browser origins. Only use on a trusted single-user host.
- This build does not implement DFlash or other ASR checkpoints. Remote providers remain separate. Chinese and mixed Chinese/English are the validation targets. The other Qwen language hints, extended meetings, and identical output to the CUDA implementation are unverified.

## Local build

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
go test -tags voxt_amd ./internal/actnow ./internal/omni -run 'Test(ModelRootJunction|RunsOnWindows|RadeonRuntime)$'
$smoke = New-Item -ItemType Directory -Path (Join-Path $dist 'isolated-smoke')
Copy-Item testdata/eval/mix-1.wav "$smoke\sample.wav"
$env:VOXTNEW_SMOKE_MODELS = 'asr.accurate'
& "$dist\Voxt.exe" --smoke $smoke.FullName | Out-Host
```

Smoke mode uses a separate data folder, the regular model hub, the bundled helper and the app's own local provider. It checks one second of silence and, if supplied, a nonempty result for sample.wav. It reports the result hash and elapsed time. Confirm the GPU name and HIP graph capture in the runtime log and GPU engine activity for the matching process. This check does not exercise microphone capture, injection into another app, a remote enhancer, or text accuracy by itself.

The normal Windows build without the build tag retains its native backend. Its multi-model selection, 0.6B loading and DFlash tests require the native model set and must be evaluated separately from the Radeon-specific tests.
