# HA LLM Inference

This app runs `llama-server` (llama.cpp) with the fine-tuned Home Assistant
model [qwen2.5-3b-homeassistant-GGUF](https://huggingface.co/mkenfenheuer/qwen2.5-3b-homeassistant-GGUF).
The "HA LLM Agent (local)" integration talks to the server at
`http://local-ha-llm-inference:8080`. For an app from a Git repository the
host name is `<prefix>-ha-llm-inference`, shown on the info page of the app.

## Language

`language` selects the language of the model: German (`de`), English
(`en`), Spanish (`es`), French (`fr`), Italian (`it`) or Dutch (`nl`). Every
language has its own model in the Hugging Face repository
`mkenfenheuer/qwen2.5-3b-homeassistant-GGUF` (`<language>/` folder,
listed in `models.json`); the app downloads the one of the selected
language. German models stay in `/share/ha_llm/`, other languages go to
`/share/ha_llm/<language>/`. Set the same language in the integration.

## Model quality

`model_quality` selects the quantization of the official model:

| Option | File | Size | GPU memory | Use |
|--------|------|------|------------|-----|
| `standard` | Q4_K_M | 1.9 GB | about 2300 MiB | CPU, or a 6 GB GPU shared with HA TTS and HA Whisper |
| `high` (default) | Q6_K | 2.5 GB | about 2800 MiB | recommended |
| `maximum` | Q8_0 | 3.3 GB | about 3600 MiB | GPUs with enough memory |
| `full` | F16 | 6.2 GB | about 6800 MiB | GPUs with 8 GB or more for the model alone |

Higher quality picks the right device more reliably when several names are
alike. In the public acceptance house, the German v31 passes 57 of 58 turns
as `standard` and all 58 as `high` and `maximum`. On the CPU, `standard`
answers fastest. Changing the option downloads the other file on the next
start and deletes the previous one. Models that exist in only one
quantization so far are loaded in that one.

## Model

On the first start the app downloads the GGUF file (1.9 to 3.3 GB) from Hugging Face
to `/share/ha_llm/` and checks its SHA-256. An interrupted download resumes on
the next start. After that the server starts without a download.

With `auto_update` (default: on) the app checks on start and every
`update_interval` hours (default: 6) whether Hugging Face has a new model
(`models.json`). It downloads a new model while the server keeps running,
checks the SHA-256, restarts the server with it and deletes the old one. The
first request afterwards takes as long as after a restart. A new model
temporarily needs twice the disk space (two files of the chosen quality).

A custom model can be set with `model_path` or `model_url`, automatic updates
are off then. Example: `/share/ha_llm/custom.gguf`. For a private Hugging Face
repository enter the token in `hf_token`.

## GPU

The app uses a GPU of the host if it finds one, otherwise the CPU. The log
shows which one on start:

- **NVIDIA** (amd64, Maxwell and newer) through CUDA. The host needs the
  NVIDIA driver: Home Assistant OS in the `nvidia` (Turing and newer) or
  `nvidia-legacy` (Maxwell to Volta) variant. It isn't officially released
  yet, test images are at
  [mKenfenheuer/operating-system](https://github.com/mKenfenheuer/operating-system/releases).
- **AMD and Intel** through Vulkan (Mesa). The drivers are part of the
  kernel, this works with today's Home Assistant OS.
- **ARM** (aarch64) through Vulkan, if Mesa supports the GPU (like V3D on the
  Raspberry Pi 5), untested.

The app gets the GPU through the `video` option. With an NVIDIA GPU it uses
CUDA, otherwise Vulkan.

`gpu_layers` (default 99) sets how many layers of the model run on the GPU.
The model has 36 layers and needs about 2300 MiB of GPU memory with a context
of 8192 tokens. With 0 only the CPU computes.

`gpu_memory` (MiB, default 0 = no limit) is a budget for the GPU memory. The
app then keeps at most this much and puts the remaining layers on the CPU
(llama.cpp `--fit`). It replaces `gpu_layers`. Use it if several apps share a
small GPU: the budgets of all apps together must fit into the GPU memory.
Example for a 6 GB GPU with all three apps of this repository: HA LLM
Inference 2300 MiB, HA TTS 2600 MiB, HA Whisper 900 to 1100 MiB (no budget
option, its memory is fixed by the model).

If another app holds the GPU memory, loading fails. The app then waits until
the other app has finished loading and tries again, three times. After that it
starts with fewer layers on the GPU and at last on the CPU, and says so in the
log. A restart of the app tries the GPU again.

Tested with a GeForce RTX 3090 (CUDA, 210 tokens per second) and a Radeon
RX 6900 XT (Vulkan, 130 tokens per second).

## License

The model is based on Qwen2.5-3B-Instruct (Qwen RESEARCH LICENSE AGREEMENT)
and only licensed for non-commercial use. Built with Qwen.
