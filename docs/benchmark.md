# Benchmark guide

Run these commands from the repository root on a Jetson, either in the direct
environment or in the Docker shell below. This is a flash I/O microbenchmark,
not an accuracy benchmark: it begins frame appending with an empty KV cache.
A benchmark integration supplies prompt prefill and decoding.

This repository does not include the paper's task-level accuracy harness.

## Key terms

- Importance is the mean absolute activation over the tokens in that forward.
- A read pattern costs the sum of T[s] over its maximal runs of selected rows,
  and selection maximises importance per unit of that cost.
- Reordering permutes the neuron order in the weights and in the activation
  alike, so outputs do not change. It counts how often a neuron falls in the
  top 50% by importance during calibration, then places frequently active rows
  adjacent.

The end-to-end path creates its inputs, profiles the drive, runs top-k and
chunk policies, and compares their measured I/O latency. This example uses the
0.5B checkpoint. The model download is roughly 2 GB and flash mode writes an
additional weight dump.

## Run the benchmark

```bash
# 0. Prepare the Jetson host and choose the flash device to measure.
sudo scripts/preflight.sh --level paper
export FLASH_DIR=/path/on/your/flash-device/vlmflash

# 1. Prepare the clip, device-specific latency table, and reorder map.
python3 scripts/make_clip.py --output out/clip.mp4
python3 scripts/profile_flash.py --blob "$FLASH_DIR/dummy.dat" --threads 8 \
    --blob-mb 128 --step-kb 1 --iters 10 --max-kb 512 \
    --output out/table.json
python3 scripts/reorder.py --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
    --video out/clip.mp4 --output out/orders.npz

# 2. Measure top-k and chunk with the full language backbone on flash.
python3 scripts/run.py --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
    --video out/clip.mp4 --frames 8 --sparsity 0.3 0.5 0.7 \
    --sparsity-profile configs/teal-llava-onevision-0.5b.json \
    --profile out/table.json --params orin-agx \
    --orders out/orders.npz --offload-dir "$FLASH_DIR/offloaded" \
    --offload-threads 8 --repeats 30 \
    --output out/results.json

# 3. Compare latency at matched retained-importance proxies.
python3 scripts/analyze_gain.py out/results.json

# 4. Restore the host state after the timed phase.
sudo scripts/preflight.sh --restore
```

With Docker, run step 0 on the host, then start a shell and continue at step 1:

```bash
docker run --rm --runtime nvidia -it \
    -v "$FLASH_DIR:/flash" -v "$PWD/out:/opt/vlmflash/out" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    vlmflash:jetson bash

# inside the container
export FLASH_DIR=/flash
```

Run step 4 on the host when using Docker.

## What each step produces

### 1. Prepare the inputs

`make_clip.py`, `profile_flash.py`, and `reorder.py` write `out/clip.mp4`,
`out/table.json`, and `out/orders.npz`. The table is specific to the flash
device and reader-thread count. See [flash-device profiling](../scripts/README.md)
for the table controls, saturation criterion, and validation.

Use a representative video instead of the synthetic clip for a reported run.

### 2. Measure both policies

`run.py` consumes the Step 1 outputs, the model, and the flash directory. It
writes `out/results.json` and the weight dump under `--offload-dir`.

- `--offload-dir` enables measured flash reads. It streams the language-model
  backbone; the vision encoder, LM head and runtime KV cache remain resident.
- `--sparsity-profile` spreads each sparsity level over layers and projections.
  Without it every projection gets the same level.
- `--offload-scope full-backbone` is the default. `projections` leaves other
  backbone weights resident and is only useful for isolating projection reads.
- `--policy` defaults to both. The shown sparsities also add chunk points that
  bracket every top-k retained-importance target.
- `--repeats 30` records repeat samples and reports their median. Use
  `--repeats 1` only for a short installation check.

Without `--offload-dir`, weights remain in memory and read cost is estimated.
Run `python3 scripts/run.py --help` for optional flags.

### 3. Analyze the result

`analyze_gain.py` reads `out/results.json` and compares top-k with chunk at
matched total-importance and first-layer q/k/v-importance proxies. Neither is
accuracy: total importance aggregates retained activation mass across the sparse
backbone, while first-layer q/k/v uses layer 0 before sparse approximation can
affect later activations. The first-layer comparison needs uniform sparsity and
is skipped with `--sparsity-profile`, which sets layer 0 separately.

Each configuration records estimated sparse, measured sparse, common-backbone,
and total latency. The analyzer uses the recorded measured latency; it does not
rerun the latency model. Raw repeat samples and 95% BCa intervals are stored
alongside the medians.

Example output from a 30-repeat AGX Orin run with a Samsung 990 Pro and an
8-frame synthetic clip follows. Device profiles and absolute latency vary.

```
at equal import%:
 top-k sp  import%  topk ms  chunk ms  speedup (95% BCa)
     0.70     49.8   633.61    104.80    6.05x [5.94, 6.12]
     0.50     69.0   669.88    128.90    5.20x [5.12, 5.23]
     0.30     84.4   551.51    153.58    3.59x [3.57, 3.61]

at equal first-layer qkv import%:
 top-k sp  first-layer qkv import%  topk ms  chunk ms  speedup (95% BCa)
     0.70                      67.2   633.61    108.40    5.85x [5.74, 5.91]
     0.50                      80.8   669.88    124.99    5.36x [5.28, 5.40]
     0.30                      90.4   551.51    153.91    3.58x [3.56, 3.61]
```
