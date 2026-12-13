# Evaluating MiniCPM-o 4.5 for real-time conversational avatars

Take-home evaluation of [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) ([paper](https://arxiv.org/abs/2604.27393)), an open-source full-duplex vision, audio and speech model, as the "brain" of a talking avatar that can see the user.

## Layout

| Path | Contents |
|---|---|
| `docs/` | Paper and model-card summary, test plan, final report |
| `bench/` | Latency, grounding and conversation benchmark scripts |
| `data/` | Test clips and prompts (scripted video/audio scenarios) |
| `results/` | Raw measurements and scored outputs |
| `tools/` | Utilities (e.g., `scan_hidden_text.py`, a source-integrity scanner) |

## Setup

Model weights and the virtual environment live outside the repo (default `C:\livex_minicpm`, override with `MINICPM_HOME`).

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
hf download openbmb/MiniCPM-o-4_5-gguf MiniCPM-o-4_5-Q4_K_M.gguf ...   # see docs for the full list
```

## Status

Work in progress. See `docs/01_paper_and_model_card_summary.md`.
