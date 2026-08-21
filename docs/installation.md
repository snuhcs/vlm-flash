# Installation

Run the commands below from the repository root.

Use a workstation for accuracy evaluation and a Jetson for flash I/O
measurement. You can run accuracy benchmarks on a Jetson, but they will be
much slower.

## Linux workstation

You need Python 3.10 or newer, enough GPU memory for the model, and either
[uv](https://docs.astral.sh/uv/) or `pip`.

### With uv

```bash
uv sync
source .venv/bin/activate
```

### With pip

This installs CUDA 12.4 PyTorch. Use the matching PyTorch command for another
CUDA version.

```bash
python3 -m pip install --user virtualenv
python3 -m virtualenv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -e .
```

## Jetson

You need a writable flash filesystem with `O_DIRECT` support, GPU memory for
the selected model, and space for its weight dump.

### Docker

Docker requires the NVIDIA runtime.

```bash
docker build -f Dockerfile.jetson -t vlmflash:jetson .
```

For a benchmark container invocation, continue with the
[benchmark guide](benchmark.md).

### Direct Jetson environment

You need Python 3.10 or newer, NVIDIA's Jetson-compatible PyTorch and
torchvision builds for the host Python, a C++ compiler, Python development
headers, Ninja, and either [uv](https://docs.astral.sh/uv/) or `pip`.

```bash
sudo apt-get install build-essential python3-dev ninja-build
```

#### With uv

```bash
uv venv --python /usr/bin/python3 --system-site-packages
source .venv/bin/activate
uv sync
```

#### With pip

```bash
python3 -m pip install --user virtualenv
python3 -m virtualenv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
python3 -m pip install --ignore-installed ninja
```

## Confirm the installation

After a workstation or direct-Jetson install:

```bash
python3 -c "import vlmflash; print(vlmflash.__version__)"
# 0.1.0
```

For the Docker image:

```bash
docker run --rm --runtime nvidia vlmflash:jetson \
    python3 -c "import vlmflash; print(vlmflash.__version__)"
# 0.1.0
```
