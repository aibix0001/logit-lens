---
title: "Container image for the Lens server"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#10"]
related_mrs: ["!10"]
---

## What changed

- New `Dockerfile`: front-end build stage, then the backend on the uv image for
  Python 3.12 with the locked dependencies, GPT-2 small and the tuned lens.
- New `.dockerignore` and `compose.yaml` (one service: GPU, port, volume `/data`).
- README section "Run in a container"; the architecture reference describes the image.
- No change to the app.

## Why

The owner wants the server to run as a container behind the reverse proxy of the
host, under its own host name. The deployment itself is done by the housekeeping
project of the host; this repository delivers the image and says what it needs.

## How

- The model and the tuned lens are loaded once during the build, through the same
  code as at a start, so the image holds exactly the files a start reads. The image
  then sets `HF_HUB_OFFLINE=1`.
- The head scores stay out of the image. They are measured on the GPU at the first
  start and kept in the volume, so the numbers on screen come from the machine that
  serves them.
- Base image tags were taken from the uv Docker guide, the GPU reservation from
  Docker's Compose GPU guide.

## Checks

- `docker build` on the target machine (aarch64, driver 580, CUDA 13): image 6.8 GB.
- Container with the GPU and `--network none`: healthy, `/api/meta` answers, the
  GPU is found, `/data/head_scores.json` is written, the process runs as user 1000.
- Service started through `compose.yaml` on another host port, headless Firefox
  through the LAN address: the 11 filter reference rows match between page and
  `api/step`, the greedy pick is " Mary", the checks of !8 and !9 pass, no console
  messages.
- Stop takes 2 s with exit code 0. A restart with the volume answers after 8 s.
