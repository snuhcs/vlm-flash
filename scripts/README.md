# Flash-device profiling

This document prepares the latency table and chunk parameters used by the
[benchmark guide](../docs/benchmark.md). Run every command from the repository
root, with the blob on the flash device you will measure.

## 0. Prepare the Jetson host

Apply the paper-comparable controls before a timed measurement. Run this on the
host, not inside Docker.

```bash
sudo scripts/preflight.sh --level paper
```

`paper` pins clocks, disables swap, and drops the page cache. Restore the host
after the timed work:

```bash
sudo scripts/preflight.sh --restore
```

## 1. Profile the flash device

`profile_flash.py` measures contiguous-read latency by request size and writes
a latency table. Its input blob must be on the target drive; its output is the
`out/table.json` consumed by the tuner and benchmark.

```bash
python3 scripts/profile_flash.py --blob /flash/dummy.dat \
    --output out/table.json \
    --device-name "Jetson Orin Nano" --flash-name "SK Hynix P31" \
    --threads 6 --blob-mb 128 --step-kb 1 --iters 10 --max-kb 512
```

This normally takes 10--20 minutes. Six reader threads are the paper's Fig. 4
AGX profiling setting and must match the later validation and flash run.
Saturation is the first request size reaching 99% of the observed peak
throughput. If throughput is still rising near `--max-kb`, profile again with a
larger limit.

## 2. Validate the latency table

`validate_latency_model.py` reads synthetic random and contiguous masks from
the same drive and compares their measured latency with the table estimate. It
needs no model. Its terminal output includes the per-pattern ratio and overall
correlation.

```bash
python3 scripts/validate_latency_model.py --blob /flash/dummy.dat \
    --profile out/table.json --threads 6 --iters 30 \
    --output out/validation.json
```

The table can have proportional error for scattered reads. This check verifies
the contiguity-to-latency ordering used for chunk selection; the benchmark
itself reports actual full-backbone reads.

Example output:

```
mask                         rows   est_ms  real_ms  ratio
random d=0.02                2706    42.97    23.64   0.55
random d=0.50               65519   500.12   313.69   0.63
chunks 48KB gap 32KB        78624    32.50    34.80   1.07
chunks 192KB gap 512KB      35712     6.89     6.80   0.99

Pearson r = 0.9973 (R^2 = 0.9946) over 21 patterns
```

## 3. Tune chunk parameters

`tune_chunk_params.py` searches window settings for the model weight shapes
under the selection-overhead budget from the paper. It consumes the device's
latency table and writes a parameter file for `run.py --params` or
`load_chunk_params()`.

```bash
python3 scripts/tune_chunk_params.py --profile out/table.json \
    --shapes 18944x3584 3584x18944 --output out/tuned.json
```

Tune the shapes you will run on the same target device: selection overhead
decides which settings are feasible, and the selected range follows the
device's measured saturation point. The windows from the paper's Table 2 come
with the package as `--params orin-agx` and `--params orin-nano`; use a tuned
output for a different model or parameter study.

## 4. Layer-wise sparsity for another model

`configs/teal-*.json` covers the paper's models. For another one, run
[TEAL](https://github.com/FasterDecoding/TEAL) profiling and convert its lookup
directory:

```bash
python3 scripts/import_teal.py --lookup lookup/my-model/profiled \
    --model my-model --output configs/teal-my-model.json
```

## Run the full device suite

`measure_all.sh` profiles, validates, and tunes in sequence, records the
machine state, and can compare reader-thread counts. Run preflight on the host
first. In Docker, mount both the flash directory and that preflight state.

```bash
docker build -f Dockerfile.jetson -t vlmflash:jetson .
docker run --rm --runtime nvidia -v "$FLASH_DIR:/flash" \
    -v "$PREFLIGHT_STATE:/run/vlmflash/preflight.state:ro" \
    -e BLOB_DIR=/flash -e FLASH_NAME="your-drive-name" \
    -e VLMFLASH_PREFLIGHT_STATE=/run/vlmflash/preflight.state \
    vlmflash:jetson scripts/measure_all.sh
```

Set `FLASH_DIR` to a directory on the target flash device. Set
`PREFLIGHT_STATE` to the state file written by `preflight.sh`, normally
`/var/tmp/vlmflash-preflight.state`. On filesystems without `O_DIRECT`, such as
tmpfs, the scripts warn and the results are not meaningful.
