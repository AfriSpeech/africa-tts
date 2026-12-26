# Offline, embedded and on-device deployment

The default `pip install africa-tts` path needs Python and PyTorch. For desktop apps, mobile
apps, screen readers, kiosks, Raspberry Pi and other devices that should ship without a Python
runtime, use one of the native runtimes below. Every option can run fully offline once the model,
voices and G2P data are on the device.

## Recommended default

If the requirement is **offline, no Python, inside your own application, low repeated-request
latency**, use **`libaudiocpp` C API** with the **40M Turbo GGUF**. That is the single standard
path for Linux, Windows, macOS and 64-bit Raspberry Pi/ARM64.

- Use **`audiocpp_cli`** only for scripts, testing or a first prototype. It is a separate process
  per request and reloads the model each time, so it is not the in-process path.
- Use **`sherpa-onnx`** when the target is Android/iOS or you specifically want an ONNX runtime. It
  is an alternative runtime with its own bundle and front end, not another dependency you need to
  add on desktop/Linux/Raspberry Pi.
- Use **PyTorch `africa-tts`** when Python is acceptable and maximum audio fidelity matters.
- Use **`africa-tts-server`** when you need an HTTP/OpenAI-compatible API or multiple clients.

## Choose a runtime

| Runtime | Best for | Model format | Language/runtime | Notes |
|---|---|---|---|---|
| `africa-tts` (PyTorch) | Desktop and server; highest fidelity | fp32 PyTorch | Python | About 440 MB download; streaming; CPU or GPU |
| `audiocpp_cli` | Scripts, tests, first prototypes | GGUF `q8_0` | Native CLI; no Python needed | A process per request; weights reload each call; writes 24 kHz WAV |
| `libaudiocpp` C API | **Default for offline/in-process apps and devices** | GGUF `q8_0` | C ABI: C/C++, C#, Rust, Go, Swift, Python `ctypes`, Java/JNA, … | Keeps model and session warm; lowest overhead for repeated speech |
| `sherpa-onnx` | Android/iOS and other ONNX runtimes | int8/fp32 ONNX | C/C++, Kotlin/Java, Python, … | 209 MB bundle; small C G2P front end; Android wrapper not yet device-tested |
| `africa-tts-server` | Local HTTP/OpenAI-compatible API, multi-client use | GGUF via audio.cpp | Python | Convenience server around `audiocpp_cli`; not needed inside a single app |

For maximum audio fidelity, use the PyTorch package or server on a machine that can carry it.
For installation-free devices and applications, the GGUF path is the standard portable route:
`libaudiocpp` for in-process apps and `audiocpp_cli` for scripts/prototypes. Android and iOS apps
should use the sherpa-onnx path in [`mobile/`](../mobile/README.md).

## Platform matrix (audio.cpp / GGUF)

The audio.cpp project publishes native binaries and C API libraries separately for each target.
Pick the archive matching the OS, CPU and accelerator; do not copy an x86-64 binary to an ARM
device.

| Target | Availability | Recommended archive / action |
|---|---|---|
| Linux x86-64 | Prebuilt | `bin-ubuntu-x64-cpu` (or `cpu-portable` for older CPUs); CUDA/Vulkan variants also exist |
| Windows x86-64 | Prebuilt | `bin-windows-x64-cpu-portable.zip` for widest CPU support; CUDA 12.4/13.3 and Vulkan variants also exist |
| macOS Apple Silicon | Prebuilt | `bin-macos-arm64-metal.tar.gz` |
| macOS Intel | Prebuilt | `bin-macos-x64-cpu.tar.gz` |
| Linux ARM64 / Raspberry Pi (64-bit OS) | Build from source | No Linux ARM64 prebuilt in audio.cpp v0.9.9; build `audiocpp_cli` or `libaudiocpp` for aarch64 |
| Android / iOS | Not the audio.cpp path | Use the [sherpa-onnx bundle and C front end](../mobile/README.md) |

Download binaries and C libraries from
[audio.cpp releases](https://github.com/0xShug0/audio.cpp/releases). The C API library archives are
named `audio-<tag>-lib-<platform>-<backend>` and contain `include/audiocpp.h` plus `libs/`.

### Raspberry Pi and other low-power Linux devices

- Use a **64-bit** OS (Raspberry Pi OS aarch64 on Pi 4/5 or equivalent). 32-bit ARMv7 is not a
  tested target.
- Build on the device, or cross-compile with the upstream audio.cpp CMake build for your aarch64
  toolchain. The CPU backend is sufficient; no GPU is required.
- Start with the **40M Turbo** GGUF (82 MB) and the default language voice. Keep the 110M
  Standard model as an optional desktop-quality mode.
- Prefer the **C API** over `audiocpp_cli` on slow devices. The CLI reloads the model for every
  request; an in-process session gives much better repeated-request latency.
- Chunk text at sentence or paragraph boundaries and synthesize asynchronously so playback can
  start while the next sentence is prepared. Measure real-time factor on the actual device.

## Offline bundle

A minimal self-contained bundle looks like this:

```text
africa-tts-offline/
  bin/
    audiocpp_cli                 # or audiocpp_cli.exe on Windows
    libaudiocpp.so               # only for the C API route (or .dll/.dylib)
  include/
    audiocpp.h                   # C API only
  models/
    africa-tts-40m-q8_0.gguf     # 82 MB Turbo model
  voices/
    twi.wav
    hau.wav
    yor.wav
    ...
  g2p/
    <native africa-g2p data>     # only when using the native front end
  espeak-ng-data/                # only if English via espeak-ng is needed
```

Download the model and voices once on a connected machine:

```bash
# 40M Turbo (recommended default for embedded devices)
huggingface-cli download AfriSpeech/africa-tts-40m \
  --include "gguf/africa-tts-40m-q8_0.gguf" "voices/*" \
  --local-dir africa-tts-offline

# 110M Standard (higher-fidelity optional GGUF)
huggingface-cli download AfriSpeech/africa-tts \
  --include "gguf/africa-tts-q8_0.gguf" "voices/*" \
  --local-dir africa-tts-offline-110m
```

The 40M repository ships `gguf/africa-tts-40m-q8_0.gguf` and 93 default voices in
`voices/` (about 17 MB total). The 110M repository ships `gguf/africa-tts-q8_0.gguf` and its
default voices. Voices are 24 kHz mono WAV clips; `voices/<lang>.wav` is the default voice for an
ISO 639-3 language code. A user-supplied 3–10 s clean clip can be used as a custom reference voice.

No Hugging Face token is required for either public model. For `africa-tts-server`, point it at the
local files with:

```bash
export AFRICA_TTS_GGUF=/path/to/africa-tts-40m-q8_0.gguf
export AFRICA_TTS_VOICES_DIR=/path/to/voices
export AFRICA_TTS_AUDIOCPP_CLI=/path/to/audiocpp_cli
```

`audiocpp_cli` and the C API do not need those environment variables: pass the model path, voice
path/PCM and boundary directly. `africa-g2p` also uses local files and needs no network.

## Text → IPA

Africa TTS models take IPA tokens, not raw text. Convert text before calling `audiocpp_cli` or the
C API:

```bash
# Python CLI (install once: pip install africa-g2p, plus [english] for English)
africa-g2p twi "Akwaaba! Yɛfrɛ me Kofi." --ipa
# a kʷ aː b a! j e f r e m e k o f i.
```

For a no-Python device, build the native [africa-g2p](https://github.com/AfriSpeech/africa-g2p)
front end (`afrig2p`) and ship its language data tables. The small C front end in
[`mobile/frontend/`](../mobile/frontend/) is also usable on its own for text → IPA.

English uses **espeak-ng 1.51** (GPL-3.0-or-later) in the native front end; if you cannot ship
GPL code, build with `-DATT_WITH_ESPEAK=OFF` and handle English separately. African languages do
not need espeak. Check the G2P project's licence and data licences for your distribution.

Python's `africa_tts` front end additionally handles number expansion, punctuation/capitalisation
and automatic English/French code-switching. If your application needs those behaviours, run the
same Python front end or vendor a compatible native front end on the device.

## Synthesize with the CLI

```bash
IPA="$(africa-g2p twi 'Akwaaba! Yɛfrɛ me Kofi.' --ipa)"
./bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model models/africa-tts-40m-q8_0.gguf \
  --backend cpu \
  --text "$IPA" \
  --voice-ref voices/twi.wav \
  --threads 4 \
  --request-option temperature=0.3 \
  --out out.wav
```

The output is 24 kHz mono 16-bit PCM WAV. `--backend` is `cpu` on devices without GPU support;
desktop/Linux builds also offer CUDA, Vulkan and Metal backends. `temperature=0.3` matches the
models' training/serving default.

## Synthesize with the C API

The C API is the standard in-process interface for apps and low-power devices. It keeps the model
loaded and the session warm, and can be called from any language with C FFI support. See
[`AUDIO_CPP.md`](AUDIO_CPP.md#6-c-api) for a complete example, build commands and voice-loading notes.

## Performance and quality

- **Quality:** PyTorch fp32 is the reference quality. GGUF `q8_0` and ONNX int8 are quantized and
  can sound less natural, especially on long or expressive sentences; test on your target content
  and voices.
- **Speed:** benchmark on the actual device. On a 4-vCPU x86-64 machine, PyTorch and sherpa-onnx
  both ran above real time (about 2.4–2.5×); see [`BENCHMARKS.md`](BENCHMARKS.md). Embedded CPUs and
  Raspberry Pi will be slower; begin with 40M Turbo, more threads and sentence-level chunking.
- **Latency:** `audiocpp_cli` pays process startup and model-load cost on every request. The C API
  amortises that cost across requests; sherpa-onnx and PyTorch also support streaming.
- **Interruptions:** for interactive playback, synthesize sentence chunks and drop stale chunks
  when the user stops. The CLI can be terminated as a process; an in-process integration should
  use a streaming/worker design that supports discarding in-flight audio.

## Licence summary

- This repository's code: MIT (`LICENSE`).
- Africa TTS model weights and default voices: CC-BY-NC-4.0 for non-commercial use. Commercial use
  is CC-BY-4.0 after review; request a licence at <https://afrispeech.org/access>.
- `africa-g2p`: see its package/repository licence (Apache-2.0 as of the version used here).
- espeak-ng, when included for English: GPL-3.0-or-later.
- audio.cpp: see its upstream `LICENSE` in the downloaded archive/repository.

Include attribution to AfriSpeech and link to the licence when redistributing models or voices.
