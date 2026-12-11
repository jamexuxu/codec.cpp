codec.cpp
===

Neural audio codec inference in C/C++

The main goal of codec.cpp is to enable neural audio codec inference with minimal setup and state-of-the-art performance on a wide range of hardware — locally and in the cloud. Supports Mimi, DAC, WavTokenizer with quantization and multi-backend GPU acceleration.


## Quick Start

### 1. Convert Models to GGUF

```bash
cd scripts

# From HuggingFace
python convert-to-gguf.py --model-id kyutai/mimi --output mimi.gguf

# From local checkpoint
python convert-to-gguf.py --input-dir ./mimi-checkpoint --output mimi.gguf

# Float precision (F32 / F16 / BF16 / AUTO = the checkpoint's; default F16, never wider than the checkpoint)
python convert-to-gguf.py --model-id kyutai/mimi --output mimi-bf16.gguf --outtype BF16

# With quantization (Q4_K_M, Q5_K_M, Q8_0)
python convert-to-gguf.py --model-id kyutai/mimi --output mimi-q4.gguf --quantization Q4_K_M

# A bundled LM-side adaptor (lm.* tensors) has its own settings
python convert-to-gguf.py --model-id Qwen/Qwen3-TTS-Tokenizer-12Hz --lm-source Qwen/Qwen3-TTS-12Hz-0.6B-Base \
    --output qwen3-tts-codec.gguf --lm-outtype F16 --lm-quantization Q8_0

# Requantize any GGUF per tensor
python scripts/quantize-gguf.py in.gguf out.gguf --type Q8_0 --tensor-type 'codebook=F32'
```

codec.cpp computes every tensor at the type stored in the GGUF, so precision is
chosen here: converters store F32 where a computation needs it.

### 2. Decode Audio

```bash
codec-cli decode --model mimi.gguf --codes input.npy --out output.wav

# With GPU acceleration (if built with CUDA/Vulkan/Metal)
codec-cli decode --model mimi.gguf --codes input.npy --out output.wav --use-gpu
```

### 3. Python

```python
import codec_cpp
ctx = codec_cpp.Model("mimi.gguf").context()
audio, sr = ctx.decode(ctx.encode(pcm, 24000))
```

`pip install .` builds libcodec and installs the `codec_cpp` package; see [python/README.md](python/README.md).

## Text-to-speech

`tts-cli` runs TTS models end to end: a text-to-speech-token model (run by the
bundled llama.cpp) plus a codec GGUF (run by codec.cpp). Ready-made GGUFs are
on [Hugging Face](https://huggingface.co/BricksDisplay); each model card lists
which two files to download. Supported models: [docs/model_status.md](docs/model_status.md#tts-tts-cli-synthesize).

Prebuilt packages for Linux (x64 CPU / Vulkan, arm64), Windows (x64 CPU /
Vulkan), macOS (arm64, Metal) and Android (arm64, Vulkan) are attached to each
[release](https://github.com/mybigday/codec.cpp/releases): unpack and run
`bin/tts-cli` (libraries are found in `lib/`; on Windows every DLL sits next to
`tts-cli.exe`). They need an AVX2 CPU on x86-64 and armv8.2-a with dotprod on
arm64 (e.g. not a Raspberry Pi 4); Linux packages need glibc 2.35 or newer,
Vulkan packages the system Vulkan loader (part of the GPU driver). Other
platforms, older CPUs and CUDA / ROCm / SYCL build from source.

Build (clone with `--recursive`: it fetches the llama.cpp that runs the
text-side model; codec.cpp adds the architectures upstream llama.cpp lacks):

```bash
git clone --recursive https://github.com/mybigday/codec.cpp
cd codec.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # GPU: add -DGGML_CUDA=ON / -DGGML_VULKAN=ON / -DGGML_METAL=ON
cmake --build build -j 4
```

Give `-j` a number: a bare `-j` starts every compile at once and exhausts
memory. Each job takes up to about 1 GB; four jobs fit in 8 GB. With Ninja
(`-G Ninja`), also set `CMAKE_BUILD_PARALLEL_LEVEL=4`: the bundled llama.cpp
builds as a nested project that otherwise uses every core.

Synthesize:

```bash
tts-cli synthesize --backbone MODEL.gguf --model CODEC.gguf \
    --text "Hello there." --output out.wav
```

| Option | What it does |
|---|---|
| `--voice NAME` | use a builtin voice; list them with `tts-cli voices --model CODEC.gguf` |
| `--ref-audio FILE.wav` | clone the voice in a short clip (models that support it) |
| `--ref-text TEXT` | transcript of `--ref-audio`, for models that use one |
| `--save-speaker FILE.gguf` / `--speaker-file FILE.gguf` | save a voice once, reuse it later |
| `--seed N` | repeatable output |
| `--temp F`, `--top-k N`, `--top-p F`, `--min-p F`, `--repeat-penalty F`, ... | llama.cpp's sampling flags; unset ones come from the backbone file (`general.sampling.*`, the model card's), then llama.cpp's defaults |
| `--max-frames N` | cap the output length |
| `--gpu` | run on the GPU backend the build has (CUDA / Vulkan / Metal) |
| `--n-threads N` | CPU threads |
| `--override-kv KEY=TYPE:VALUE` | change a setting stored in the codec file (keys are listed in [docs/models](docs/models)) |

Run `tts-cli` without arguments for the full list. Model-specific text
input rules (language tags, phonemes) are on each model card.

### OpenAI-compatible server

`tts-server` loads one model pair and serves OpenAI's
[`POST /v1/audio/speech`](https://platform.openai.com/docs/api-reference/audio/createSpeech),
so the `openai` SDKs and other compatible clients can use it:

```bash
tts-server --backbone MODEL.gguf --model CODEC.gguf --port 8080   # also --gpu, --n-threads, --parallel N, --api-key KEY

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"model": "tts", "input": "Hello there.", "voice": "NAME", "response_format": "wav"}' -o out.wav
```

How it differs from OpenAI's API:

- `response_format` defaults to `mp3` if that encoder is built. `wav` and `pcm` are always available.
  `mp3`, `opus`, `aac` and `flac` each need their encoder at build time:
  `-DCODEC_TTS_SERVER_MP3=ON` (libmp3lame), `_OPUS` (libopus + libogg),
  `_AAC` (libfdk-aac) or `_FLAC` (libFLAC). Asking for a format the build
  lacks returns a 400 error.
- `voice` takes model speaker names, unique custom voice names or custom IDs (`GET /v1/audio/voices` lists
  them). Use `--default-voice NAME_OR_ID` to select the default; `--override-kv
  <arch>.spk.default=str:NAME` changes the default. Speakers saved with
  `tts-cli --save-speaker` can be served with `--speaker-file FILE.gguf`.
- Custom voices, as in OpenAI's
  [custom voices](https://developers.openai.com/api/docs/guides/custom-voices),
  for models that clone (`--ref-audio` in tts-cli). With `--voice-dir DIR`
  the server serves the voices stored there; adding `--allow-voice-create`
  also enables `POST /v1/audio/voices` (multipart `name` + `audio_sample`, a
  recording of at most 30 s, plus an optional `ref_text` transcript, which models
  such as Qwen3-TTS and CosyVoice use). It answers
  `{"object": "audio.voice", "id": "voice_...", ...}`, stores the voice as
  `DIR/<id>.gguf`, and requests use it with `"voice": {"id": "voice_..."}`.
  `GET /v1/audio/voices` lists them under `custom` and `data`. Names and string IDs also work.
  `DELETE /v1/audio/voices/{id}` removes a custom voice. The local consent API
  (`POST/GET /v1/audio/voice_consents`, `GET/POST/DELETE /v1/audio/voice_consents/{id}`)
  stores recordings and metadata; supplied consent IDs must exist. Use
  `--require-voice-consent` to require a record for new voices. This is local
  record management, not a verification of speaker identity or consent phrase.
  With FFmpeg enabled, uploads also accept MP3, AAC, Ogg, FLAC, MP4 and WebM.
- `instructions` works only on models with an instruct mode (CosyVoice), and
  is passed through as the model expects it (CosyVoice-300M-Instruct: end it
  with `<|endofprompt|>`). With `-DCODEC_TTS_SERVER_TEMPO=ON` and FFmpeg
  development libraries, `speed` supports 0.25–4.0 using streaming pitch-preserving tempo adjustment.
  MOSS-TTS-Realtime supports reference audio but has no free-form instruct mode.
- Sampling (an extension): llama-server's request fields (`temperature`,
  `top_k`, `top_p`, `min_p`, `repeat_last_n`, `repeat_penalty`,
  `presence_penalty`, `frequency_penalty`, `dry_*`, `samplers`, `seed`) override
  the server's `--temp` / `--top-k` / ... flags, which override the backbone
  file's `general.sampling.*` (the model card's), then llama.cpp's defaults.
- Every response is 24 kHz mono, matching OpenAI's formats (`pcm` is raw
  16-bit little-endian).

#### Realtime voice sessions and incremental text (MOSS-TTS-Realtime)

The ordinary `/v1/audio/speech` remains stateless. For live conversations,
`GET /v1/audio/capabilities` reports `sessions`, `incremental_text` and
`context_size`. These are codec.cpp extensions, separate from OpenAI's API.

Create one session per conversation with `POST /v1/audio/sessions` and a JSON
body such as `{"voice":"yj"}` (or the custom voice ID/object). The returned
`id` is bound to that voice until deletion. Submit complete replies using
`POST /v1/audio/sessions/{id}/speech` with the usual speech options (except
`voice`), plus `user_text` and an optional unique `turn_id`:

```json
{"turn_id":"1","user_text":"How are you?","input":"I'm doing well, thanks!","response_format":"mp3"}
```

For incremental replies, open the same endpoint with
`{"turn_id":"2","user_text":"Tell me more.","incremental":true,"response_format":"pcm","stream_format":"sse"}`.
On a separate HTTP connection, send ordered JSON requests to
`POST /v1/audio/sessions/{id}/text`:

```json
{"turn_id":"2","delta":"Here is the first part of the answer. "}
{"turn_id":"2","delta":"And here is the rest.","done":true}
```

Each line is a separate request. `done:true` (with or without a final delta)
ends input. The audio response can start before `done`; SSE carries
`speech.audio.delta` and `speech.audio.done` or an `error` event. Wait for
the turn to become active (`GET /v1/audio/sessions/{id}`) before sending
text if the speech connection has not yet returned headers. A turn ID must
be unique within a session; clients should send deltas in order and must
not blindly retry an append after an ambiguous network failure.

`GET /v1/audio/sessions/{id}` reports active state, completed turns and
context rows. `cache_reused` describes the last successful turn. Cancel an
active turn using `POST .../{id}/cancel`, wait for it to finish, then retry
or use `POST .../{id}/reset` to clear history. `DELETE .../{id}` frees an
idle session. Reset/delete and concurrent speech requests return 409 while
a turn is active. Sessions are in memory (up to eight, idle expiry after
15 minutes, checked on access/creation); waiting for text times out after
45 seconds. They do not survive a server restart.

The runner preserves the actual assistant text/audio embedding rows; if
the same backbone slot is available it reuses the KV cache, otherwise it
replays the committed rows. MOSS's text-only user turn is supported; this
extension does not accept user recordings. `--context-size 4096..32768`
sets the load-time context budget (default 4096); the per-turn audio limit
is `--max-frames` (default 512 for MOSS). A turn that exceeds the budget
fails instead of silently committing truncated history. Use a new session
for a different voice or reset once the context fills. Historical message
replays should use the ordinary stateless speech endpoint.

`--parallel N` (llama-server's `-np`, default 1) serves N requests at once.
The model files load once; each of the N slots gets its own codec and
backbone contexts, so memory grows by those contexts (the backbone's KV
cache, the codec's graph buffers) per slot, not by the weights. Further
requests wait for a free slot in arrival order. Each running request uses
`--n-threads` CPU threads, so on CPU keep N × threads within the cores. A
request gives the same audio whether it ran alone or beside others.

Responses stream: audio is sent as it is generated, with chunked transfer
encoding, or as `speech.audio.delta` / `speech.audio.done` events with
`"stream_format": "sse"`. Two settings shape it:

- `--segment-bytes N` (default 160, about 10 seconds of speech): long input
  is synthesized a piece at a time, since TTS models get worse on long text.
  Pieces end at sentence ends and always at blank lines; a sentence longer
  than N is split at commas, then spaces, and kept whole if it has neither.
  `0` sends the whole input to the model at once. (`tts-cli synthesize`
  takes the same option, off by default.) Tags written into the text, such
  as MOSS-TTSD's `[S1]` or CosyVoice's language tags, stay with the piece
  they are in, so repeat them per sentence or use `0`.
- `--stream-chunk-ms N` (default 1000): on models whose decoder can run on
  partial output (CSM, LFM2-Audio, MOSS-TTSD, MOSS-TTS-Realtime, NeuTTS,
  OuteTTS), audio is sent in pieces of about this length while a segment is
  still being generated. Other models (CosyVoice, Chatterbox, KittenTTS,
  Soprano, Pocket-TTS) send each segment when it is done. `0` sends whole
  segments for every model. With NeuTTS, MOSS-TTSD and OuteTTS 0.2 / 0.3,
  whose decoders look at the whole segment, the streamed audio differs
  slightly from the non-streamed one.

A request that fails before any audio is ready gets an error status as
usual. One that fails after audio has started ends early: with an `error`
event under SSE, or as a cut-off body otherwise. Keep `--segment-bytes` on
when streaming: with `0`, each chunk re-decodes everything generated so far.

## Build with GPU Acceleration

### CUDA (NVIDIA)
```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build -j 4
codec-cli --model model.gguf --codes in.npy --out out.wav --use-gpu
```

### Vulkan (Cross-platform)
```bash
cmake -B build -DGGML_VULKAN=ON
cmake --build build -j 4
```

### Metal (macOS)
```bash
cmake -B build -DGGML_METAL=ON
cmake --build build -j 4
```

### SYCL (Intel GPUs)
```bash
cmake -B build -DGGML_SYCL=ON
cmake --build build -j 4
```

### OpenCL
```bash
cmake -B build -DGGML_OPENCL=ON
cmake --build build -j 4
```

### CANN (Ascend)
```bash
cmake -B build -DGGML_CANN=ON
cmake --build build -j 4
```

### HIP/ROCm (AMD GPUs)
```bash
cmake -B build -DGGML_HIP=ON
cmake --build build -j 4
```

### MUSA
```bash
cmake -B build -DGGML_MUSA=ON
cmake --build build -j 4
```

### WebGPU
```bash
cmake -B build -DGGML_WEBGPU=ON
cmake --build build -j 4
```

### zDNN
```bash
cmake -B build -DGGML_ZDNN=ON
cmake --build build -j 4
```

### VirtGPU
```bash
cmake -B build -DGGML_VIRTGPU=ON
cmake --build build -j 4
```

### Multiple backends (fallback chain)
```bash
cmake -B build -DGGML_CUDA=ON -DGGML_VULKAN=ON
cmake --build build -j 4
# Runtime auto-selects: CUDA > Vulkan > CPU
```

### CPU-only (default)
```bash
cmake -B build
cmake --build build -j 4
codec-cli --model model.gguf --codes in.npy --out out.wav
```

## License

MIT

Third-party code bundled in this repository:

- [pocketfft](https://github.com/mreineck/pocketfft) (header-only FFT, used by the host ISTFT) — BSD-3-Clause, see `src/third_party/pocketfft/LICENSE.md`.

---

<p align="center">
  <a href="https://bricks.tools">
    <img width="90px" src="https://avatars.githubusercontent.com/u/17320237?s=200&v=4">
  </a>
  <p align="center">
    Built and maintained by <a href="https://bricks.tools">BRICKS</a>.
  </p>
</p>
