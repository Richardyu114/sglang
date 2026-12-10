# Kimi-K3.1-Pro on MI325X (gfx942) evaluation guide

How to serve `moonshotai/Kimi-K3.1-Pro` on 8 x AMD Instinct MI325X (gfx942) with
SGLang and AITER at TP8, and how to test the server. The checkpoint (93
layers, 1454 GiB) needs the 8 GPUs of a node.

| Repo | Version |
|:---|:---|
| [sglang](https://github.com/Richardyu114/sglang) | branch `kimi-k31-pro-gfx942`, on `v1.0.0` |
| [aiter](https://github.com/Richardyu114/aiter) | branch `kimi-k31-pro-gfx942`, on `v0.1.31.post1` |
| [pyhip](https://github.com/Richardyu114/pyhip) | branch `kimi-k31-pro-gfx942`, on `tingqli/pyhip` `xiaomi-355-opt`; AITER installs it as a dependency |

The routed experts run as W4A8: the MXFP4 weights as stored, and 8-bit
activations. AITER names the mode `a8w4`, and that name appears in the kernels
and in the logs. The [enablement record](kimi-k3.1-pro-enablement.md) has what
each part of a layer runs, what was changed in each repository and why, and
the kernel measurements.

## 1. Prepare docker image

### gfx942

```bash
docker run -it --name kimi-k31-gfx942 --ipc=host --network=host --privileged --security-opt seccomp=unconfined --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem --entrypoint /bin/bash -v /path/to/workspace:/workspace -v /path/to/models:/models rocm/sgl-dev:v0.5.23-rocm10-mi30x-20261130
```

The image has ROCm 10.0.0, torch 2.11.0 and triton 3.8.0. Everything below runs
inside the container and expects the checkpoint at `/models/Kimi-K3.1-Pro`.

## 2. Environment setup

### Clean up pre-installed environment

```bash
python3 -m pip uninstall -y sglang sglang-kernel amd-aiter flydsl pyhip
rm -rf /sgl-workspace/sglang /sgl-workspace/aiter
```

### Install sglang

```bash
cd /workspace
git clone -b kimi-k31-pro-gfx942 https://github.com/Richardyu114/sglang.git
cd sglang

# Compile sgl-kernel
pip install --upgrade pip
cd python/sglang/kernels/aot
rm -f pyproject.toml && mv pyproject_rocm.toml pyproject.toml
python setup_rocm.py install

# Install sglang python package along with diffusion support
cd ../../../..
rm -rf python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml
pip install -e "python[all_hip]"
```

These are the commands of SGLang's
[install from source on AMD GPUs](https://docs.sglang.io/docs/hardware-platforms/amd_gpu#install-from-source),
with the branch in place of the release tag and the `pyproject_rocm.toml` line
of `docker/rocm.Dockerfile` added. The install leaves the checkout modified:
the two `pyproject.toml` swaps, and generated `*.hip`, `*_hip.h` and
`*_hip.cuh` files under `python/sglang/kernels/aot`. Do not commit them.

### Install AITER

```bash
cd /workspace
git clone --recursive -b kimi-k31-pro-gfx942 https://github.com/Richardyu114/aiter.git
cd aiter
python3 -m pip install -e .
```

These are the commands of the AITER
[README](https://github.com/ROCm/aiter/tree/v0.1.31.post1#installation), with
the branch in place of the release tag and without its Triton step: the image
has its own Triton. The install also clones and builds the pyhip branch, so it
needs access to GitHub. There is no separate pyhip step.

### Install FlyDSL

```bash
python3 -m pip install flydsl==0.5.5
```

AITER `v0.1.31.post1` requires this version, so its install has already put it
in place.

### Install MoRI

**Optional, only install it when using EP mode with MoRI all-to-all collective.**

```bash
python3 -m pip uninstall -y amd_mori
cd /workspace
git clone --recursive -b v1.2.5 https://github.com/ROCm/mori.git
cd mori
SYSDEPS="${ROCM_HOME}/lib/rocm_sysdeps"
CMAKE_PREFIX_PATH="${SYSDEPS}" CPATH="${SYSDEPS}/include:${CPATH}" LIBRARY_PATH="${SYSDEPS}/lib:${LIBRARY_PATH}" pip install .
python tools/verify_install.py
```

MoRI has no wheel for ROCm 10, so it is built from source with the commands of
its [README](https://github.com/ROCm/mori/blob/v1.2.5/README.md#from-source).
The three variables in front of `pip install .` are the search paths that
`docker/rocm.Dockerfile` sets for the same build. The recursive clone takes
about ten minutes, and the last command ends with `verify_install: OK`.

### Install EvalScope

Install it for the accuracy and performance tests.

```bash
python3 -m venv --upgrade-deps /workspace/evalscope-venv
/workspace/evalscope-venv/bin/pip install "evalscope[perf,deep-swe]==1.15.1"
/workspace/evalscope-venv/bin/evalscope --version
```

[EvalScope](https://github.com/modelscope/evalscope) is the client of the
accuracy tests (`evalscope eval`, which `run_gpqa.sh` calls) and of the load
tests (`evalscope perf`). The last command prints `evalscope 1.15.1`. It has a
virtual environment of its own, about 2 GB, because in the serving environment
it would replace datasets, fsspec and openai. Call it by its path.

### Check the installation

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
python3 -m pip list | grep -E "^(sglang|sglang-kernel|amd-aiter|flydsl|pyhip|amd[-_]mori) "
python3 -c "import sglang, aiter, flydsl, pyhip.contrib.flydsl.a8w4; print(sglang.__version__, flydsl.__version__)"
```

Expected, at the branch heads of 2026-12-09: sglang
`0.0.0.dev22860+gaa9aca0b6.d<install date>`, sglang-kernel 0.4.11, amd-aiter
`0.1.1.dev4824+g3e84e1616`, flydsl 0.5.5, pyhip `1.0.1.dev449+g308233811`, and
amd_mori 1.2.5 if MoRI was installed. The development versions end in the
commit they were built from. The second command prints the sglang and FlyDSL
versions, and fails if the pyhip package that AITER's backend imports is
missing.

## 3. Serve the full model on 8 GPUs

### Launch server

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
./launch_tp8_server.sh
```

The defaults are all 8 GPUs, TP8, the full model and W4A8 experts. The server
stays in the foreground and copies its log to `logs/`; send requests from a
second shell. It is up when it logs `The server is fired up and ready to roll!`.
The first start takes about 20 minutes, because AITER and FlyDSL build their
kernels while the decode graphs are captured; a later start takes about 4. The
settings are environment variables:

| Variable | Default | Meaning |
|:---|:---|:---|
| `GPUS` | `0,1,2,3,4,5,6,7` | the 8 HIP device numbers |
| `MODEL_PATH` | `/models/Kimi-K3.1-Pro` | checkpoint directory |
| `PORT` | `30000` | HTTP port |
| `LOG_DIR` | `logs/` next to the script | where the server log goes |
| `EXTRA_ARGS` | empty | appended to the `sglang serve` command; a repeated flag overrides the launcher's |
| `SGLANG_ADMIN_API_KEY` | `kimi-k31-admin` | the server's admin key |
| `AITER_USE_PYHIP_A8W4_MOE` | `1` | which AITER kernels run the W4A8 experts: `1` its pyhip backend, `0` its own |

AITER lays the expert weights out at load for one of its two kernel sets, so
`AITER_USE_PYHIP_A8W4_MOE` holds for a server start. By kernel time
([enablement record](kimi-k3.1-pro-enablement.md), section 3.4):

- The pyhip backend runs the experts of a 16384-token prefill chunk in 56% of
  the time, which is why the launcher takes it.
- AITER's own kernels, FlyDSL up to 512 tokens per call and assembly above,
  take 0.8 to 1.5 ms less of a decode step at 1 to 3 running requests. From 4
  running requests the two are within 0.5 ms of each other.

SGLang refuses `/start_profile` and `/stop_profile` on a server without an
admin key, so the launcher sets one. With a key, `/flush_cache` answers 401
without it. The `utils/` scripts that flush the cache send it. SGLang's own
clients read the same variable, or take `--admin-api-key`:

```bash
export SGLANG_ADMIN_API_KEY=kimi-k31-admin
python3 -m sglang.benchmark.serving --backend sglang --flush-cache --profile ...
```

The default is not a secret. Where others can reach the port, export a key of
your own before the launch and in the shell of the clients.

Cached tokens are reported without `--enable-cache-report`: as
`usage.prompt_tokens_details.cached_tokens` by `/v1/chat/completions` and as
`meta_info.cached_tokens` by `/generate`.

What limits a benchmark:

- Running requests: 50, which is what the 150 KDA state slots allow at 3 slots
  per running request. SGLang lowers a larger `--max-running-requests` to 50
  with a warning.
- The KV cache: 1,227,968 tokens (memory budget below), enough for 8 requests
  of 128K input and 2K output tokens at once. Requests that do not fit wait in
  the queue.
- Cached prefixes: a state slot that a running request holds cannot keep a
  cached prefix. With 8 running requests 126 slots are left for prefixes; with
  50 none is, and the prefixes of earlier requests are evicted.

For more than 50 running requests raise the state pool with the two limits, by
3 slots per request, for example
`EXTRA_ARGS="--max-running-requests 64 --cuda-graph-max-bs-decode 64 --max-mamba-cache-size 192"`.
The 42 added slots take 2.2 GB per GPU from the KV cache, about 0.14 M tokens.

The launcher is the MI355X Low-Latency recipe of the cookbook page
(`docs/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.mdx`), which has no
gfx942 recipe, with three differences: the parts that do nothing on gfx942 are
left out, it admits 50 running requests where the recipe has 4, and it passes
`--mem-fraction-static 0.90` where the recipe has 0.85 (memory budget below).

### What to read in the server log

Check these lines, in the order they appear. The log's GB are GiB.

| Log line | What to check |
|:---|:---|
| `Setting KV cache dtype to fp8_e4m3 for Kimi-K3.1.` | the KV cache is FP8: SGLang sets it for this model and rejects any other `--kv-cache-dtype` |
| `[AR] Using AiterCustomAllreduce (AMD default)` | all-reduce runs on AITER for buffers up to 64 MiB, on RCCL above |
| `Load weight begin. avail mem=...` | 248.5 to 249.0 GB, of the 256 GB of an MI325X |
| `Load weight end. ... mem usage=...` | weights per GPU: 195.89 GB |
| `Mamba Cache is allocated. ... conv_state size: ..., ssm_state size: ...` | the KDA state pool: 0.27 GB and 7.63 GB for the launcher's 150 slots |
| `KV Cache is allocated. dtype: torch.float8_e4m3fnuz, #tokens: ...` | the token capacity of the KV cache: 1227968 tokens in 19.43 GB |
| `KDA kernel dispatcher: decode=TritonKDAKernel, ...` | KDA runs the Triton kernels |
| `[dense-decode] DSA dual-graph enabled` | DSA decode has its dense and its sparse graph |
| `[aiter] [fused_moe] using pyhip a8w4_moe '...' for ('gfx942', 3584, 384, 896, 16, 'situv2')` | W4A8 experts on AITER's pyhip backend. Once per rank for each kernel config, at the first expert call that uses it |
| `[aiter] import [module_deepgemm_opus] under ...` | the BF16 GEMM rows for this model are in use: AITER loaded the kernels they name |
| `Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 50], ... mem usage=...` | the decode graphs for up to 50 running requests, and the memory they took: 0.83 GB |
| `max_total_num_tokens=1227968, ..., max_running_requests=50, context_len=1048576, ...` | the KV cache capacity in tokens and the limit on running requests |

With `AITER_USE_PYHIP_A8W4_MOE=0` the `fused_moe` line is absent and AITER
names its own expert kernels, once per padded token count:

| Log line | What to check |
|:---|:---|
| `using 2stage (kernelName1='flydsl_moe1_afp8_wfp4_bf16_..._g942...'` | W4A8 experts on the tuned FlyDSL kernels |
| `using 1stage (kernelName1='...pertokenMXfp4Fp8_g1u1_novs_situv2_32x192E'` | W4A8 experts on the assembly kernel; appears with the first prefill of more than 512 tokens |

Expert lines that name other kernels mean W4A8 is not in use. A line
`no tuned FlyDSL config for ('gfx942', 304, ..., 3584, 384, 896, 16, ...)` means
AITER did not find its tuned configs for the TP8 shard shape. AITER's
`not found tuned config in ..., will use default config!` is expected: it is
logged for every BF16 GEMM shape AITER has no row for, which is most of them.

### Memory budget

Per GPU, in the GiB that the server log calls GB, on the rank with the least
memory; the others have up to 0.4 GB more.

| Per GPU | GB |
|:---|---:|
| HBM of an MI325X, [AMD's specification](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) | 256 |
| Available when the weight load begins | 248.5 |
| Weights | 195.9 |
| Kept outside weights and pools by `--mem-fraction-static 0.90` | 24.9 |
| KDA state pool, 150 slots | 7.9 |
| KV cache | 19.4 |

The fraction applies to the memory available when the weight load begins: 0.10
of 248.5 GB stay outside the weights and the pools, for activations and graphs.
The KV cache costs 17 KB per token, 708 bytes for each of the 24 DSA layers, so
its 19.43 GB hold 1,227,968 tokens (`max_total_num_tokens`), shared by all
requests and the prefix cache. Each 0.01 of the fraction moves 2.5 GB, about
0.16 M tokens, between that room and the KV cache; `EXTRA_ARGS` changes it.
With the recipe's 0.85 the cache holds 440,960 tokens, 3 requests of 128K.

Of the 24.9 GB kept outside, the decode graphs take 0.83 GB. With 8 requests of
128K input and 2K output tokens running at once, `rocm-smi` showed 10.2 GB per
GPU still free at the peak; that reading counts the blocks torch keeps cached
as used.

## 4. Test the server

Run these from this directory, with the server up.

### Quick checks

| Command | What it does |
|:---|:---|
| `python3 utils/smoke_test.py` | a chat, a streamed chat, a completion with logprobs and an image request; `[PASS]` when tokens come back |
| `python3 utils/check_prefill_decode.py` | scores each generated token again as prefill input and reports the KL divergence between the two paths, with and without cache hits; the average is 1e-3 to 4e-3 on the full model |

### Multimodal test

```bash
python3 test_multimodal.py | tee logs/test_multimodal.log
```

The script sends five requests to `/v1/chat/completions`, four of them with
images of `test_images/` inline, and prints each question with the complete
answer. A case is `[PASS]` when the answer names what the images show. The run
takes about 40 seconds. Expected:

| Case | Images | Question | Answer |
|:---|:---|:---|:---|
| `text_only` | none | What is 17 + 25? Reply with just the number. | `42` |
| `single_image` | `man_ironing_on_back_of_suv.png` | Describe this image in a sentence. | names the ironing and the vehicle, for example "A man in a yellow shirt irons clothes on an ironing board attached to the back of a yellow SUV on a city street as a taxi passes by." |
| `two_images` | `man_ironing_on_back_of_suv.png`, `sgl_logo.png` | I have two very different images. Please describe them. | describes both: the man ironing behind the SUV, and the "SGL" logo |
| `ocr` | `ocr-text.png` | Reply with exactly the title at the top of the image. | `SGLang Documentation` |
| `stream_image` | `sgl_logo.png` | Which three letters does this logo show? Reply with just the letters. | `SGL`, streamed |

The last line is `test_multimodal: 5/5 cases passed`, and `single_image`
reports `image_tokens=302`, the prompt tokens its image adds. The wording of
the two descriptions changes from run to run: the requests use the model
card's sampling, temperature 1.0 and top-p 0.95.

<details>
<summary>Complete output of the run of 2026-12-09, for reference (<code>logs/test_multimodal.log</code>)</summary>

```text
[PASS] text_only: prompt_tokens=99 reasoning_chars=104 1.6s
  images: none
  question: What is 17 + 25? Reply with just the number.
  answer:
    42
[PASS] single_image: prompt_tokens=394 image_tokens=302 reasoning_chars=804 7.9s
  images: man_ironing_on_back_of_suv.png
  question: Describe this image in a sentence.
  answer:
    A man in a yellow shirt irons clothes on an ironing board attached to the back of a yellow SUV on a city street as a taxi passes by.
[PASS] two_images: prompt_tokens=2643 reasoning_chars=3887 22.5s
  images: man_ironing_on_back_of_suv.png, sgl_logo.png
  question: I have two very different images. Please describe them.
  answer:
    1. **Street photograph:** A bald man in a yellow long-sleeved shirt irons a blue garment on an ironing board rigged to the back of a yellow SUV. He appears to be balancing at the rear of the vehicle in a busy downtown street. A motion-blurred yellow taxi passes on the left, while tall buildings and colorful banners fill the background, giving the scene a humorous, chaotic feel.

    2. **Logo graphic:** A wide digital logo spells **“SGL”** in large, slanted serif letters. The **S** and **G** are orange, while the **L** is pale peach; all have thick dark-red outlines and layered drop shadows. To the left is a matching network-style icon connecting two circular nodes to a rounded square containing a **`</>`** coding symbol. The design uses a warm orange, red, and cream palette against a black background.

    Overall, the first is a candid, comedic real-world scene, while the second is a polished technology-themed illustration.
[PASS] ocr: prompt_tokens=420 reasoning_chars=197 1.5s
  images: ocr-text.png
  question: Reply with exactly the title at the top of the image.
  answer:
    SGLang Documentation
[PASS] stream_image: prompt_tokens=2344 reasoning_chars=157 1.5s
  images: sgl_logo.png
  question: Which three letters does this logo show? Reply with just the letters.
  answer:
    SGL
test_multimodal: 5/5 cases passed
```

</details>

### GPQA-Diamond accuracy

```bash
./run_gpqa.sh
```

The script runs EvalScope (section 2) on the 198 multiple-choice questions of
GPQA-Diamond, 16 at a time, with the model card's sampling: reasoning effort
max, temperature 1.0 and top-p 0.95. The first run downloads the questions
from ModelScope. `./run_gpqa.sh --limit 8` answers only the first 8, to check
the setup.

EvalScope ends with its `Overall report table` and `Overall perf table`.
Expected, at the branch heads of 2026-12-09:

| Model | Dataset | Metric | Subset | Num | Correct | Score |
|:---|:---|:---|:---|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | Accuracy | default | 198 | 187 | 94.4% |

| Model | Dataset | Num | Avg Lat | Avg TTFT | Avg TPOT | Avg Thpt | Avg In | Avg Out |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | 198 | 198.831 s | 677.1 ms | 34.1 ms | 30.47 tok/s | 344 | 6058 |

The official score is 94.2. With 198 questions sampled at temperature 1.0,
the score of one run moves by about 1.7 points (one standard deviation).

The run took 63 minutes 37 seconds, for 1.2 M generated tokens. Half of the
answers are shorter than 2,400 tokens, but six were longer than 32,000 and
the longest was 118,706 tokens, 55 minutes on its own request. The server
decoded 16 requests at a time for the first 35 minutes; the rest was the tail
of those long answers. The duration therefore follows the longest answer and
changes from run to run.

EvalScope writes the files of a run to `logs/gpqa/<timestamp>/`: the answers
with their reasoning in `predictions/`, the score of each question in
`reviews/`, and the report in `reports/`.

## 5. Speculative decoding

Not run on gfx942. Kimi-K3.1-Pro has no NextN layer, so SGLang serves it with
DFLASH and a separate draft model, `RadixArk/Kimi-K3.1-Dflash2-Preview` (BF16,
2.78 B parameters, about 5.6 GB). SGLang downloads the draft from Hugging Face,
or takes a local path. The cookbook's flags for AMD, verified on MI350X and
MI355X, to pass through `EXTRA_ARGS`:

```bash
--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Kimi-K3.1-Dflash2-Preview --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype fp8_e4m3 --speculative-draft-attention-backend triton --enable-linear-replayssm-spec --speculative-use-block-verification
```

## 6. Notes

### Limits

- TP only. EP is not available for this model on gfx942; this is from reading
  the code, EP has not been run. AITER's kernels for W4A16 experts refuse an
  expert mask, its tuned gfx942 W4A8 configs are for the TP shard shapes, and
  its pyhip backend serves TP ranks only.
- W4A8 is enabled on MI325X only; AITER leaves its gfx942 W4A8 kernels off on
  MI300X. An MI300X also has too little memory for the full model at TP8.
- `/v1/responses` is disabled in this install. `pyproject_other.toml` pins
  openai 2.6.1, which lacks a type that endpoint imports. Chat and completions
  are not affected.

### Troubleshooting

- `No module named sglang.launch_server` or `No module named 'build_targets'`,
  or an `aiter` without its functions: Python was started in `/workspace`. The
  image's `PYTHONPATH` ends with a colon, which puts the current directory on
  the import path of every Python, `sglang serve` included, and the `sglang`
  and `aiter` folders there are the clones. Run from another directory.
- AITER compiles each kernel module on first use, keeps it in `aiter/jit/` and
  does not rebuild a module that is already there. After moving a checkout
  that has builds to another AITER version, delete them:
  `rm -rf /workspace/aiter/aiter/jit/build /workspace/aiter/aiter/jit/*.so`.
- `cannot import name 'shuffle_moe_a8w4_gfx942' from 'aiter.ops.shuffle'` at
  the end of the weight load: the installed AITER is not the fork branch.
  SGLang hands the W4A8 experts to that AITER function to lay them out.
- `AITER_SITUV2_A8W4=1 is ignored`: the experts run as W4A16, not W4A8
  ([enablement record](kimi-k3.1-pro-enablement.md), section 4), and
  `AITER_USE_PYHIP_A8W4_MOE` has no effect. AITER enables its gfx942 W4A8
  kernels on MI325X only.
- `AITER_USE_PYHIP_A8W4_MOE=1 is ignored, the experts keep AITER's own a8w4
  kernels: ...`: AITER could not use its pyhip backend and names the reason.
  The server runs, on AITER's own kernels. For `pyhip is not importable`
  repeat the AITER install, which brings pyhip. `expert parallelism is not
  served` means the server was started with EP.
- `FlyDSL fp8_mqa_logits unavailable; DSA prefill indexer uses Triton`: the
  indexer scores of a prefill run the Triton kernel, about nine times slower
  on long inputs. Check the FlyDSL install.
- `W1 / W1 scale are relaid for the gfx942 a8w4 stage 1`, with
  `AITER_USE_PYHIP_A8W4_MOE=0`: AITER picked a kernel that cannot read the
  W4A8 weight layout. It does so for an expert shard shape it has no tuned
  config for, so look for a `no tuned FlyDSL config` line above it.
  `v0.1.31.post1` has tuned configs for TP8 and TP6, and none for other TP
  sizes.
- AITER warns at startup when NUMA balancing is on
  (`cat /proc/sys/kernel/numa_balancing`). The runs behind this guide had it
  on.
