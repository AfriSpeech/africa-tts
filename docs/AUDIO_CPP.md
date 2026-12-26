# Deploying Africa TTS with audio.cpp (C++ / GGUF)

> **Mainstream engine vs. quantized GGUF**
> - **Mainstream:** `pip install africa-tts` uses PyTorch fp32 on CPU or GPU. It is the
>   default, highest-fidelity engine and runs at about 2.4× real time on a standard 4-vCPU CPU.
> - **audio.cpp (GGUF):** standalone C++/C inference without Python or PyTorch. Models are
>   `q8_0` quantized: the 110M model is about 144 MB and the 40M Turbo model about 82 MB.
>   Quantization introduces some audio-quality degradation compared with unquantized PyTorch;
>   test on your target voices and content.

For offline, in-process applications on Linux, Windows, macOS and 64-bit Raspberry Pi/ARM64,
**use the `libaudiocpp` C API** (section 6) with the 40M Turbo GGUF. Use `audiocpp_cli` for
scripts, tests and prototypes; it is a separate process per request, not an in-process engine.
See [OFFLINE.md](OFFLINE.md) for the full platform and runtime guide.

---

## 1. Runtime choices

| Interface | Use when | Notes |
|---|---|---|
| `audiocpp_cli` | Scripts, tests and prototypes | One process per request; reloads weights each time; writes a WAV |
| `libaudiocpp` C API | **Default for offline in-process apps and devices** | Keeps model/session warm; callable from C, C++, C#, Rust, Go, Swift, Python `ctypes`, Java/JNA |
| `africa-tts-server` | Local HTTP/OpenAI-compatible API, multi-client use | Python wrapper around the same GGUF runtime; not needed in a single embedded app |
| [sherpa-onnx](../mobile/README.md) | Android/iOS and other ONNX runtimes (alternative) | 209 MB bundle; C G2P front end; tested end-to-end in Python, Android wrapper not yet device-tested |

All audio.cpp paths take **IPA**, not raw text. Convert first with `africa-g2p` or the native C
front end (section 4).

---

## 2. Download model and voices

Pre-quantized GGUFs and bundled voices are public on Hugging Face; no token is needed.

```bash
# 40M Turbo: recommended default for embedded/low-power devices (GGUF ~82 MB)
huggingface-cli download AfriSpeech/africa-tts-40m \
  --include "gguf/africa-tts-40m-q8_0.gguf" "voices/*" \
  --local-dir africa-tts-offline

# 110M Standard: higher-fidelity optional GGUF (~144 MB)
huggingface-cli download AfriSpeech/africa-tts \
  --include "gguf/africa-tts-q8_0.gguf" "voices/*" \
  --local-dir africa-tts-offline-110m
```

Direct URLs:

```bash
# 40M Turbo
wget https://huggingface.co/AfriSpeech/africa-tts-40m/resolve/main/gguf/africa-tts-40m-q8_0.gguf
wget https://huggingface.co/AfriSpeech/africa-tts-40m/resolve/main/voices/twi.wav

# 110M Standard
wget https://huggingface.co/AfriSpeech/africa-tts/resolve/main/gguf/africa-tts-q8_0.gguf
wget https://huggingface.co/AfriSpeech/africa-tts/resolve/main/voices/twi.wav
```

Voices are 24 kHz mono WAV clips in `voices/<iso639-3>.wav`; `twi.wav` is the default Twi voice.
The 40M repository includes 93 default voices (about 17 MB total). A custom 3–10 s clean clip in
the same format can be used as the reference voice.

---

## 3. Get audio.cpp

### Prebuilt binaries and libraries

Download from [audio.cpp releases](https://github.com/0xShug0/audio.cpp/releases). Pick the archive
for your OS, CPU and backend:

- **Linux x86-64:** `audio-<tag>-bin-ubuntu-x64-cpu-portable.tar.gz` (or the non-portable CPU
  archive when your CPU supports AVX2); CUDA and Vulkan variants are also published.
- **Windows x86-64:** `audio-<tag>-bin-windows-x64-cpu-portable.zip` (no AVX requirement);
  CUDA 12.4/13.3 and Vulkan portable archives are also published.
- **macOS:** `audio-<tag>-bin-macos-arm64-metal.tar.gz` (Apple Silicon) or
  `audio-<tag>-bin-macos-x64-cpu.tar.gz` (Intel).
- **C API library:** archives named `audio-<tag>-lib-<platform>-<backend>` contain
  `include/audiocpp.h` and `libs/` (Windows also includes `audiocpp.lib`).
- **Linux ARM64 / Raspberry Pi:** no prebuilt Linux ARM64 asset in v0.9.9; build from source
  for aarch64 (see section 3.1).

### Build from source

```bash
git clone https://github.com/0xShug0/audio.cpp.git
cd audio.cpp

# CLI
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target audiocpp_cli

# Optional in-process C API shared library
cmake -B build-capi -S . -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_BUILD_C_API=ON
cmake --build build-capi -j --target audiocpp
```

The CLI is at `build/bin/audiocpp_cli` (`build\bin\audiocpp_cli.exe` on Windows). The C API library
is `build-capi/libaudiocpp.so` (or `.dylib` / `audiocpp.dll`). When using the C API, keep the
bundled shared libraries from `libs/` beside the library/executable; backend plugins are
discovered beside the C API library.

### 3.1 Raspberry Pi and other ARM64 Linux devices

Use a **64-bit** OS (Raspberry Pi OS aarch64 on Pi 4/5 or equivalent); 32-bit ARMv7 is not a
tested target. Build on the device or cross-compile with an aarch64 CMake toolchain. The CPU
backend is sufficient; no GPU is needed. Start with the 40M Turbo model and prefer the C API for
repeated synthesis because the CLI reloads the model on every invocation. See
[OFFLINE.md](OFFLINE.md#raspberry-pi-and-other-low-power-linux-devices).

---

## 4. Convert text to IPA

The models read International Phonetic Alphabet tokens. Use [africa-g2p](https://github.com/AfriSpeech/africa-g2p)
(Python and native C) or the C front end in [`mobile/frontend/`](../mobile/frontend/).

### Python CLI

```bash
pip install africa-g2p            # add [english] for English
africa-g2p twi "Akwaaba! Yɛfrɛ me Kofi." --ipa
# a kʷ aː b a! j e f r e m e k o f i.
```

### Native C CLI (no Python)

```bash
# Build native afrig2p from https://github.com/AfriSpeech/africa-g2p/tree/main/native
echo "Akwaaba! Yɛfrɛ me Kofi." | ./build/afrig2p -d data/twi.afg2p -m ipa
```

English in the native C front end requires espeak-ng **1.51** (GPL-3.0-or-later); build with
`-DATT_WITH_ESPEAK=OFF` if you cannot ship GPL code. African languages do not need espeak.
Python's `africa_tts` front end additionally handles numbers, punctuation restoration and
automatic English/French code-switching; the standalone audio.cpp interfaces expect already
prepared IPA.

---

## 5. Synthesize with the CLI

```bash
IPA="$(africa-g2p twi 'Akwaaba! Yɛfrɛ me Kofi.' --ipa)"

./build/bin/audiocpp_cli \
  --task tts \
  --family pocket_tts \
  --model /path/to/africa-tts-40m-q8_0.gguf \
  --backend cpu \
  --text "$IPA" \
  --voice-ref /path/to/voices/twi.wav \
  --threads 4 \
  --request-option temperature=0.3 \
  --out output.wav
```

Replace the model with `africa-tts-q8_0.gguf` to use the 110M Standard model. Output is 24 kHz
mono 16-bit PCM WAV. `--backend` is `cpu`, `cuda`, `vulkan`, `metal` or `best` depending on the
build; `temperature=0.3` matches the models' serving default.

---

## 6. C API

`include/audiocpp.h` is a C ABI over the same engine as the CLI. Use the header and library from
the **same release archive** (or the same source build). Check the ABI major version once at load
time: a caller built against a different major must not use the library.

```c
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "audiocpp.h"

/* Load a mono 16-bit PCM WAV (the bundled voices are 24 kHz mono PCM16). */
static float *load_pcm16_wav(const char *path, size_t *frames, int *rate) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char riff[12], chunk[8];
    if (fread(riff, 1, 12, f) != 12 || memcmp(riff, "RIFF", 4) || memcmp(riff + 8, "WAVE", 4)) {
        fclose(f); return NULL;
    }
    int channels = 0, bits = 0;
    float *out = NULL;
    while (fread(chunk, 1, 8, f) == 8) {
        uint32_t len = chunk[4] | (chunk[5] << 8) | (chunk[6] << 16) | ((uint32_t)chunk[7] << 24);
        if (!memcmp(chunk, "fmt ", 4)) {
            unsigned char fmt[16];
            if (fread(fmt, 1, 16, f) != 16) break;
            channels = fmt[2] | (fmt[3] << 8);
            *rate = fmt[4] | (fmt[5] << 8) | (fmt[6] << 16) | ((uint32_t)fmt[7] << 24);
            bits = fmt[14] | (fmt[15] << 8);
            if (len > 16) fseek(f, len - 16, SEEK_CUR);
        } else if (!memcmp(chunk, "data", 4)) {
            if (channels != 1 || bits != 16) break;
            size_t n = len / 2;
            int16_t *raw = malloc(len);
            out = malloc(n * sizeof(float));
            if (!raw || !out || fread(raw, 1, len, f) != len) {
                free(raw); free(out); out = NULL; break;
            }
            for (size_t i = 0; i < n; i++) out[i] = raw[i] / 32768.0f;
            free(raw);
            *frames = n;
            break;
        } else {
            fseek(f, len + (len & 1), SEEK_CUR);
        }
    }
    fclose(f);
    return out;
}

static int ok(audiocpp_status status, const char *what) {
    if (status == AUDIOCPP_OK) return 1;
    fprintf(stderr, "%s failed: %s\n", what, audiocpp_last_error());
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf voice.wav ipa out.wav\n", argv[0]);
        return 2;
    }
    if ((audiocpp_abi_version() >> 16) != AUDIOCPP_ABI_VERSION_MAJOR) {
        fprintf(stderr, "incompatible audio.cpp C ABI\n");
        return 1;
    }

    size_t voice_frames = 0;
    int voice_rate = 0;
    float *voice = load_pcm16_wav(argv[2], &voice_frames, &voice_rate);
    if (!voice) { fprintf(stderr, "could not read PCM16 mono voice WAV\n"); return 1; }

    audiocpp_registry *registry = NULL;
    audiocpp_model *model = NULL;
    audiocpp_session *session = NULL;
    audiocpp_request *request = NULL;
    audiocpp_result *result = NULL;

    if (!ok(audiocpp_registry_create(NULL, &registry), "registry")) return 1;

    audiocpp_model_config model_config = { "pocket_tts", NULL, NULL, NULL };
    if (!ok(audiocpp_model_load(registry, argv[1], &model_config, NULL, &model), "model")) return 1;

    audiocpp_backend_config backend = { "cpu", 0, 4 };
    if (!ok(audiocpp_session_create(model, "tts", "offline", &backend, NULL, &session), "session")) return 1;

    request = audiocpp_request_create();
    if (!ok(audiocpp_request_set_text(request, argv[3], NULL), "text")) return 1;
    if (!ok(audiocpp_request_set_voice_audio(request, voice, voice_frames, voice_rate, 1), "voice")) return 1;
    if (!ok(audiocpp_request_set_option(request, "temperature", "0.3"), "temperature")) return 1;
    if (!ok(audiocpp_session_run(session, request, &result), "run")) return 1;

    const float *samples = NULL;
    size_t frames = 0;
    int rate = 0, channels = 0;
    if (!ok(audiocpp_result_audio(result, &samples, &frames, &rate, &channels), "result audio")) return 1;

    FILE *out = fopen(argv[4], "wb");
    if (out) {
        uint32_t data_bytes = (uint32_t)(frames * channels * 2), riff_size = 36 + data_bytes;
        uint32_t fmt_size = 16, sample_rate = (uint32_t)rate, byte_rate = sample_rate * channels * 2;
        uint16_t tag = 1, ch = (uint16_t)channels, block_align = ch * 2, bits = 16;
        fwrite("RIFF", 1, 4, out); fwrite(&riff_size, 4, 1, out);
        fwrite("WAVEfmt ", 1, 8, out); fwrite(&fmt_size, 4, 1, out);
        fwrite(&tag, 2, 1, out); fwrite(&ch, 2, 1, out);
        fwrite(&sample_rate, 4, 1, out); fwrite(&byte_rate, 4, 1, out);
        fwrite(&block_align, 2, 1, out); fwrite(&bits, 2, 1, out);
        fwrite("data", 1, 4, out); fwrite(&data_bytes, 4, 1, out);
        for (size_t i = 0; i < frames * channels; i++) {
            float v = samples[i]; if (v > 1.0f) v = 1.0f; if (v < -1.0f) v = -1.0f;
            int16_t pcm = (int16_t)(v * 32767.0f);
            fwrite(&pcm, 2, 1, out);
        }
        fclose(out);
        printf("wrote %zu frames at %d Hz, %d channel(s)\n", frames, rate, channels);
    }

    audiocpp_result_free(result);
    audiocpp_request_free(request);
    audiocpp_session_free(session);
    audiocpp_model_free(model);
    audiocpp_registry_free(registry);
    free(voice);
    return 0;
}
```

Compile on Linux against a release library archive:

```bash
gcc -O2 -I/path/to/audio-lib/include africa_tts_demo.c \
  -L/path/to/audio-lib/libs -laudiocpp \
  -Wl,-rpath,'$ORIGIN/libs' -o africa_tts_demo

LD_LIBRARY_PATH=/path/to/audio-lib/libs ./africa_tts_demo \
  africa-tts-40m-q8_0.gguf voices/twi.wav "$IPA" out.wav
```

On Windows, link `audiocpp.lib` and place `audiocpp.dll` plus the other DLLs from `libs/` beside
your executable. From other languages, load the same shared library through its C ABI (for example
`ctypes` in Python, P/Invoke in C#, JNA in Java, or a small C wrapper). One handle is not
thread-safe; use separate sessions on separate threads.

The model advertises offline and streaming TTS support via
`audiocpp_model_supports(model, "tts", "offline")` / `"streaming"`. The offline call above is the
simplest integration; check the model capability and upstream streaming API if you need
incremental audio.

---

## 7. Converting custom checkpoints to GGUF

If you train or fine-tune your own Africa TTS checkpoint, convert `model.safetensors` to GGUF
using `audiocpp_gguf`:

```bash
cmake --build build -j --target audiocpp_gguf

./build/bin/audiocpp_gguf \
    --input /path/to/model.safetensors \
    --root /path/to/model_directory \
    --output africa-tts-q8_0.gguf \
    --type q8_0 \
    --family pocket_tts
```

`model_directory` must contain `config.yaml`, `model.safetensors`, and the SentencePiece
`tokenizer.model`.
