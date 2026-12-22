# Lens

A library of how large language models work, with live experiments. Every concept
has a card: what it is, what to know first, and the paper section and the code
where it is shown. Every reference is checked against its source. Where a real run
is possible, an exhibit shows the concept on a model: every number there comes from
a real forward pass on your prompt. There is no sample data.

The exhibits today run on GPT-2 small:

- **Heads view**: where a head looks from a token (QK), and what each attended
  token pushes up or down in the output (OV), with automatic head classes.
- **Lens view**: the top next-token prediction read off the residual stream after
  every layer, with the logit lens or a pretrained tuned lens. It can also decode
  each layer's attention output and MLP output on their own, as centred logits.
  The residual stream can be shown as softmax (with temperature), log-softmax,
  logits or centred logits.
- **Generation**: the model writes one token per step. Each step is recorded as
  sub-steps (input, attention and MLP of every layer, decode, pick, append) that
  can be played or stepped through. Temperature 0 picks the most probable token;
  above 0 the token is sampled, optionally cut by top-k, top-p and min-p; the page
  shows which tokens each setting cuts. A panel shows what a KV cache would hold.
- **Visual view**: the same sub-steps as an animated scene for people who do not
  know the model: one tower of layer blocks per token, arrows for attention, the
  picked token moving to the next input place.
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

## Run in a container

The image holds the built front end, the Python environment, GPT-2 small and the
tuned lens. A start needs no download. The host needs Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and a CUDA 13 driver; the image is built for the machine's architecture.

```bash
docker compose up -d --build
```

Then open `http://<gpu-machine>:8700/`. `LENS_HOST_PORT` sets another host port.
Without Compose:

```bash
docker build -t logit-lens .
docker run -d --gpus all -p 8700:8700 -v lens-data:/data logit-lens
```

- The server listens on port 8700 in the container and runs as user 1000.
- `/data` holds the measured head scores. Without a volume they are measured again
  at each new container, which takes up to a minute.
- The `LENS_*` variables of the table below also work in the container, except
  that the image holds only the default model.
- The health check asks `/api/meta`.

The container has no authentication either: publish it only on a network you
trust, or put a reverse proxy that controls access before it.

## Configuration

| Setting | Flag | Environment | Default |
|---|---|---|---|
| Interface | `--host` | `LENS_HOST` | `0.0.0.0` |
| Port | `--port` | `LENS_PORT` | `8700` |
| Torch device | `--device` | `LENS_DEVICE` | `cuda` |
| Default token limit, prompt plus generated | | `LENS_MAX_TOKENS` | `64` |
| Largest token limit a request may ask for | | `LENS_MAX_TOKENS_CAP` | `96` |
| Sequences kept in the cache | | `LENS_RUN_CACHE_SIZE` | `8` |

Head class thresholds and display thresholds: `config/thresholds.toml`.
Paper references: `data/concepts.json`.

## Commands

```bash
uv run python -m lens serve             # backend + front end
uv run python -m lens classify          # measure the head scores again, print the classes
uv run python -m lens ioi-report        # compare the classes with the IOI paper
uv run python -m lens verify-concepts   # check every paper link and section heading (needs internet)
uv run python -m lens verify-library    # check the library: structure and every reference (needs internet)
uv run pytest                           # needs the GPU
```

Front-end development with hot reload: `npm --prefix frontend run dev` (proxies
`/api` to `LENS_BACKEND`, default `http://127.0.0.1:8700`).

The smaller exhibits (tokenizer, attention from scratch, KV cache, quantisation, LoRA, training a tiny model, steering, prompting on a remote model, features of a sparse autoencoder): [documentation/reference/exhibits.md](documentation/reference/exhibits.md).
How to write and check a card: [documentation/reference/library.md](documentation/reference/library.md).
More: [documentation/](documentation/README.md).
