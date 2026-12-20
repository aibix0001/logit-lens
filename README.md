# Lens

A local logit-lens and attention-head explorer for GPT-2 small. Every number on
screen comes from a real forward pass on your prompt. There is no sample data.

- **Heads view**: where a head looks from a token (QK), and what each attended
  token pushes up or down in the output (OV), with automatic head classes.
- **Lens view**: the top next-token prediction read off the residual stream after
  every layer, with the logit lens or a pretrained tuned lens. It can also decode
  each layer's attention output and MLP output on their own, as centred logits.
  The residual stream can be shown as softmax (with temperature), log-softmax,
  logits or centred logits.
- **Papers sidebar**: each concept with a short definition and a deep link to the
  paper section that explains it.

## Requirements

- Linux with an Nvidia GPU and a CUDA 13 driver (built and tested on aarch64,
  driver 580, PyTorch 2.14.1+cu130). Another CUDA version needs another PyTorch
  index in `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/) and Node.js 22 (only to build the front end).

## Run

```bash
uv sync
npm --prefix frontend install
npm --prefix frontend run build
uv run python -m lens serve
```

Then open `http://<gpu-machine>:8700/` in a browser on any machine that can reach
it. The first start downloads GPT-2 small and the tuned lens from Hugging Face and
measures the head scores (about 45 s); later starts use `.cache/`.

**The backend listens on all network interfaces and has no authentication.** Run it
only on a network you trust, or bind it with `--host 127.0.0.1`.

## Configuration

| Setting | Flag | Environment | Default |
|---|---|---|---|
| Interface | `--host` | `LENS_HOST` | `0.0.0.0` |
| Port | `--port` | `LENS_PORT` | `8700` |
| Torch device | `--device` | `LENS_DEVICE` | `cuda` |
| Longest prompt in tokens | | `LENS_MAX_TOKENS` | `64` |
| Prompts kept in the cache | | `LENS_RUN_CACHE_SIZE` | `8` |

Head class thresholds and display thresholds: `config/thresholds.toml`.
Paper references: `data/concepts.json`.

## Commands

```bash
uv run python -m lens serve             # backend + front end
uv run python -m lens classify          # measure the head scores again, print the classes
uv run python -m lens ioi-report        # compare the classes with the IOI paper
uv run python -m lens verify-concepts   # check every paper link and section heading (needs internet)
uv run pytest                           # needs the GPU
```

Front-end development with hot reload: `npm --prefix frontend run dev` (proxies
`/api` to `LENS_BACKEND`, default `http://127.0.0.1:8700`).

More: [documentation/](documentation/README.md).
