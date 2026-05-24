# MNIST CPU Benchmark

CPU-only training timings for an MLP and a compact CNN on augmented MNIST, with
a focus on scheduling behavior on Intel hybrid desktop processors.

## Core Finding

On an Intel Core i9-13900K, an unpinned PyTorch CPU workload can move between
fast performance cores (P-cores) and slower efficiency cores (E-cores). In the
initial MLP run, epoch time increased from an average of `1.824 s` over epochs
1-5 to `2.315 s` over epochs 16-20, a `26.9%` slowdown.

Pinning the same workload to the P-core logical CPU set (`0-15`) eliminated the
observed drift and substantially improved full-run performance:

| Model | Unpinned 20-Epoch Mean | P-Core-Pinned 20-Epoch Mean | Improvement |
| --- | ---: | ---: | ---: |
| MLP `784-512-256-10` | `2.144 s/epoch` | `1.334 s/epoch` | `37.8%` faster |
| CNN `Conv32-Conv64-FC128-10` | `8.090 s/epoch` | `5.128 s/epoch` | `36.6%` faster |

Supporting diagnostics isolated the mechanism:

| Placement | MLP Training Time |
| --- | ---: |
| Original unpinned run, epochs 1-5 mean | `1.824 s/epoch` |
| Original unpinned run, epochs 16-20 mean | `2.315 s/epoch` |
| Unpinned diagnostic, 10-epoch mean | `2.219 s/epoch` |
| P-core-pinned diagnostic, 10-epoch mean | `1.259 s/epoch` |
| E-core-pinned diagnostic, 5-epoch mean | `2.535 s/epoch` |

The P-core-pinned diagnostic was `43.3%` faster than the equivalent unpinned
diagnostic and remained stable (`1.300 s` for epoch 1; `1.239 s` for epoch
10). This makes CPU placement the leading explanation, rather than progressive
thermal throttling or model behavior.

## 20-Epoch Results

Both measurements used `8` PyTorch compute threads and `4` data-loader
workers. The pinned run restricted the full process, including inherited
data-loader workers, to logical CPUs `0-15`.

| Placement | Model | Mean Train / Epoch | Median Train / Epoch | Total Train Time | Final Test Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Unpinned | MLP `784-512-256-10` | `2.144 s` | `2.194 s` | `42.889 s` | `98.92%` |
| P-core pinned | MLP `784-512-256-10` | `1.334 s` | `1.377 s` | `26.675 s` | `98.65%` |
| Unpinned | CNN `Conv32-Conv64-FC128-10` | `8.090 s` | `7.883 s` | `161.808 s` | `99.43%` |
| P-core pinned | CNN `Conv32-Conv64-FC128-10` | `5.128 s` | `5.102 s` | `102.553 s` | `99.43%` |

The raw result files are in [`results/`](results/), including the full unpinned
and P-core-pinned 20-epoch runs.

## Benchmark Setup

- Host: `ben`
- CPU: Intel Core i9-13900K, 8 P-cores / 16 threads and 16 E-cores
- Framework: PyTorch `2.12.0+cpu`, torchvision `0.27.0+cpu`
- Dataset: MNIST, 60,000 training and 10,000 test images
- Batch size: `128`
- Optimizer: Adam, learning rate `0.001`
- Loss: cross-entropy
- Training transform: `RandomAffine(degrees=10, translate=(0.05, 0.05))`,
  tensor conversion, MNIST normalization
- Evaluation transform: tensor conversion and MNIST normalization

Models:

- MLP: `784 -> 512 -> 256 -> 10`, ReLU hidden activations
- CNN: convolution `1 -> 32`, max pool, convolution `32 -> 64`, max pool,
  fully connected `3136 -> 128 -> 10`

## Run It

Create a virtual environment and install the CPU-only dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

From this repository directory, run the stable P-core benchmark used on this
host:

```bash
.venv/bin/python mnist_cpu_benchmark.py \
  --epochs 20 \
  --threads 8 \
  --workers 4 \
  --cpu-affinity 0-15 \
  --data-dir ../../data/mnist \
  --output results/mnist_cpu_benchmark_pcores.json
```

`--cpu-affinity` applies process affinity before data-loader workers start, so
training computation and preprocessing workers inherit the same restriction.
Core numbering differs by CPU and operating system; inspect `lscpu -e` before
using a P-core affinity set on another host.

## Datasets

Dataset downloads are intentionally kept outside the repository in
`../../data/`:

| Directory | Dataset | Source |
| --- | --- | --- |
| `../../data/mnist/` | MNIST | Downloaded by torchvision |
| `../../data/cifar-100/` | CIFAR-100 Python archive | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) |
| `../../data/tiny-imagenet-200/` | Tiny ImageNet 200 | [Stanford CS231n](https://cs231n.stanford.edu/tiny-imagenet-200.zip) |
| `../../data/chess/` | Lichess standard-rated games, January 2013, PGN/Zstandard | [Lichess database](https://database.lichess.org/) |

Datasets are not committed to Git.

Local downloaded contents:

| Dataset | Local Contents | Archive SHA-256 |
| --- | --- | --- |
| CIFAR-100 | Python archive and extracted `train` / `test` batches | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` |
| Tiny ImageNet 200 | `100,000` train, `10,000` validation, `10,000` test JPEG images | `6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821` |
| Lichess standard rated 2013-01 | `121,332` games in decompressed PGN form | `aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635` |
