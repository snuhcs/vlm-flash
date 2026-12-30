<div align="center">

# VLM in a flash: <br>I/O-Efficient Sparsification of Vision-Language Model via Neuron Chunking

**Kichang Yang**<sup>†,1</sup> · **Seonjun Kim**<sup>†,1</sup> · **Minjae Kim**<sup>1</sup> · **Nairan Zhang**<sup>2</sup> · **Chi Zhang**<sup>3</sup> · **Youngki Lee**<sup>1</sup>

<sup>†</sup> Equal Contribution
<br>
<sup>1</sup> Seoul National University · <sup>2</sup> Meta · <sup>3</sup> Amazon

NeurIPS 2025 · [arXiv:2511.18692](https://arxiv.org/abs/2511.18692)

</div>

Flash-offloaded inference streams weights from flash on every forward, and
activation sparsification chooses which weight rows to read. Top-k selection
scatters those reads; Neuron Chunking selects contiguous chunks, scoring each
by importance per unit of profiled read latency. The paper reports up to 5.76x
lower I/O latency on a Jetson AGX Orin at comparable accuracy.

## Documentation

- [Installation](docs/installation.md): Linux workstations and Jetson, with
  Docker or a direct Jetson environment.
- [Flash-device profiling](scripts/README.md): profile and validate the target
  flash device, then tune chunk parameters before a benchmark.
- [Benchmark guide](docs/benchmark.md): preflight, flash profiling, end-to-end
  measurement, and gain analysis on Jetson.

## In your own code

Load the model and inputs as usual, then attach VLMFlash before the forward
passes you want to sparsify.

### Load your model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
dtype = torch.float16 if device == "cuda" else torch.float32
model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
inputs = tokenizer("Explain neuron chunking in one sentence.", return_tensors="pt").to(device)
```

### Attach VLMFlash

This basic call applies 30% sparsity to the default projection set. It omits
`include`, so VLMFlash uses `DEFAULT_INCLUDE`.

```python
import vlmflash

table = vlmflash.LatencyTable.load("orin-agx")
# The paper's candidate windows for each weight shape (Table 2).
params = vlmflash.load_chunk_params("orin-agx")
policy = vlmflash.ChunkPolicy(table, params)
handle = vlmflash.attach(model, policy=policy, sparsity=0.3)
# Stream the language-model weights; the vision encoder, LM head and KV cache
# remain resident.
vlmflash.offload(handle, "/path/on/flash-device/vlmflash/offloaded")

with torch.no_grad(), vlmflash.enabled(collect=True) as records:
    output = model(**inputs)

# Fraction of projection rows retained across this forward.
retained_rows = sum(r.num_selected for r in records) / sum(r.num_rows for r in records)
# Total measured flash-read time, including the other streamed weights.
read_ms = handle.read_io_us(records) / 1000
print(f"retained projection rows: {retained_rows:.1%}")
print(f"measured flash read time: {read_ms:.2f} ms")

# Optional: restore the original model before using it without VLMFlash.
# handle.detach()
```

Both bundled names, `orin-agx` and `orin-nano`, hold the paper's settings. For
another device, build a latency table and tune the windows as described in
[flash-device profiling](scripts/README.md). Without tuned windows,
`ChunkPolicy(table)` uses one generic setting for every shape. On the AGX that
takes 26 ms per selection on the largest 7B matrix, against 1.4 ms with the
paper's window.

### Match the paper's setup

The paper also spreads the sparsity over layers with TEAL profiling and reorders
neurons offline. `configs/teal-*.json` holds the layer-wise levels for its five
models, and `scripts/reorder.py` writes the neuron order.

```python
# `model` is LLaVA-OneVision-7B here.
handle = vlmflash.attach(
    model,
    policy=policy,
    sparsity=vlmflash.layerwise_sparsity("configs/teal-llava-onevision-7b.json", 0.4),
    orders=vlmflash.load_orders("out/orders.npz"),
)
```

The profile and the order must come from the model you attach to.

### Configure the attached projections

Replace the `attach()` call above with either of these forms when one sparsity
level or the default projection set is not what you need.

`include` is a regular expression matched against each module's qualified name.
When omitted, it uses `DEFAULT_INCLUDE`:
`r"^(?!.*vision).*layers\.\d+\.(self_attn|mlp)\.\w+_proj$"`. This matches
`*_proj` linear modules under `self_attn` or `mlp` in decoder layers and
excludes names containing `vision`.

```python
# Keep 50% of attention rows and 70% of MLP rows in every default projection.
def sparsity_for(name):
    return 0.5 if ".self_attn." in name else 0.3

handle = vlmflash.attach(model, policy=policy, sparsity=sparsity_for)
```

```python
# This include regex attaches only layer-0 q/k/v attention projection weights.
handle = vlmflash.attach(
    model,
    policy=policy,
    sparsity=0.3,
    include=r"layers\.0\.self_attn\.(q|k|v)_proj$",  # only layer-0 q/k/v
)
```

## What is where

```
src/vlmflash/
  policy.py, latency.py    selection and latency table
  linear.py, offload.py    model attachment and flash streaming
  reorder.py               hot-cold reordering
  profiles/, chunk_params/ bundled AGX and Nano tables and windows
scripts/
  run.py, analyze_gain.py  model run and end-to-end gain analysis
  profile_flash.py         drive latency table construction
  reorder.py               hot-cold calibration
  import_teal.py           layer-wise sparsity from TEAL output
  preflight.sh, measure_all.sh
configs/                   layer-wise sparsity and chunk windows
Dockerfile.jetson          complete Jetson environment
```

## Citation

```bibtex
@inproceedings{yang2025vlm,
  title     = {VLM in a Flash: I/O-Efficient Sparsification of Vision-Language Model via Neuron Chunking},
  author    = {Kichang Yang and Seonjun Kim and Minjae Kim and Nairan Zhang and Chi Zhang and Youngki Lee},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
}
```
