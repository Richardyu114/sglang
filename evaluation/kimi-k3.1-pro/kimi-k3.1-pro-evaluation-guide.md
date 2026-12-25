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

Decoding is speculative by default: DFLASH with the draft model
`RadixArk/Kimi-K3.1-Dflash2-Preview` (section 5).

## 1. Prepare docker image

### gfx942

```bash
docker run -it --name kimi-k31-gfx942 --ipc=host --network=host --privileged --security-opt seccomp=unconfined --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem --entrypoint /bin/bash -v /path/to/workspace:/workspace -v /path/to/models:/models -v /var/run/docker.sock:/var/run/docker.sock -v /usr/bin/docker:/usr/bin/docker rocm/sgl-dev:v0.5.23-rocm10-mi30x-20261130
```

The image has ROCm 10.0.0, torch 2.11.0 and triton 3.8.0. Everything below runs
inside the container and expects the checkpoint at `/models/Kimi-K3.1-Pro` and
the DFLASH draft, 5.6 GB, at `/models/Kimi-K3.1-Dflash2-Preview`:

```bash
hf download RadixArk/Kimi-K3.1-Dflash2-Preview --local-dir /models/Kimi-K3.1-Dflash2-Preview
```

The last two `-v` mounts give the container the docker of the host. Only the
DeepSWE test of section 4 uses it; without that test they can be left out.

### Host settings for the DeepSWE test (optional)

Only the DeepSWE test of section 4 needs these. It starts a container per
task on the docker of the host.

- The two `docker` mounts of the `docker run` above.
- More inotify instances: on the default of 128 the tests of some tasks fail
  with `EMFILE`. It is a setting of the host kernel, which a reboot of the
  host resets. Before a DeepSWE run:

  ```bash
  echo 8192 > /proc/sys/fs/inotify/max_user_instances
  ```

- More open files in the task containers: the tests of one task stop at the
  1024 that the docker of this host starts a container with. Before a
  DeepSWE run, once EvalScope is installed (section 2):

  ```bash
  sed -i 's/main: {}/main: {ulimits: {nofile: {soft: 65536, hard: 524288}}}/' /workspace/evalscope-venv/lib/python3*/site-packages/pier/environments/docker/docker-compose-base.yaml
  ```

- Disk on the docker host: about 4 GB of images per running task.
  `run_deepswe.sh` removes the images of the finished tasks.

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

### Install EvalScope

Install it for the accuracy tests.

```bash
python3 -m venv --upgrade-deps /workspace/evalscope-venv
/workspace/evalscope-venv/bin/pip install "evalscope[deep-swe]==1.15.1"
/workspace/evalscope-venv/bin/evalscope --version
```

[EvalScope](https://github.com/modelscope/evalscope) is the client of the
accuracy tests: `run_gpqa.sh` calls `evalscope eval`, and the `deep-swe` extra
is for its DeepSWE benchmark. The last command prints `evalscope 1.15.1`. It
has a virtual environment of its own, about 2 GB, because in the serving
environment it would replace datasets, fsspec and openai. Call it by its path.
The performance test of section 4 does not use it: it runs SGLang's own
benchmark in the serving environment.

### Check the installation

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
python3 -m pip list | grep -E "^(sglang|sglang-kernel|amd-aiter|flydsl|pyhip) "
python3 -c "import sglang, aiter, flydsl, pyhip.contrib.flydsl.a8w4; print(sglang.__version__, flydsl.__version__)"
```

Expected: sglang-kernel 0.4.11, flydsl 0.5.5, and development versions of
sglang, amd-aiter and pyhip that carry the commit they were built from after
`+g`, the heads of the three branches. The second command prints the sglang and FlyDSL
versions, and fails if the pyhip package that AITER's backend imports is
missing.

## 3. Serve the full model on 8 GPUs

### Switch off NUMA balancing

```bash
cat /proc/sys/kernel/numa_balancing
echo 0 > /proc/sys/kernel/numa_balancing
```

Run the second command when the first prints 1. AITER asks for it: while NUMA
balancing is on, every start logs
`[aiter] WARNING: NUMA balancing is enabled, which may cause errors`. It is a
setting of the host kernel, which the container of section 1 can write because
it runs with `--privileged`, and it is back at 1 after a reboot of the host.

### Launch server

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
./launch_tp8_server.sh
```

The defaults are all 8 GPUs, TP8, the full model and W4A8 experts. The server
stays in the foreground and copies its log to `logs/`; send requests from a
second shell. It is up when it logs `The server is fired up and ready to roll!`.
The first start takes about 20 minutes, because AITER and FlyDSL build their
kernels while the decode graphs are captured; a later start takes about 5. The
settings are environment variables:

| Variable | Default | Meaning |
|:---|:---|:---|
| `GPUS` | `0,1,2,3,4,5,6,7` | the 8 HIP device numbers |
| `MODEL_PATH` | `/models/Kimi-K3.1-Pro` | checkpoint directory |
| `PORT` | `30000` | HTTP port |
| `LOG_DIR` | `logs/` next to the script | where the server log goes |
| `EXTRA_ARGS` | empty | appended to the `sglang serve` command; a repeated flag overrides the launcher's |
| `SGLANG_ADMIN_API_KEY` | `kimi-k31-admin` | the server's admin key |
| `DFLASH` | `1` | decoding: `1` speculative, with DFLASH (section 5), `0` one token at a time |
| `DRAFT_MODEL_PATH` | `/models/Kimi-K3.1-Dflash2-Preview` | the DFLASH draft's checkpoint directory |
| `PREFILL_DECODE_INTERVAL` | `5`, or `16` with `DFLASH=0` | decode steps between two prefill batches; a DFLASH step gives about 3 tokens per request |
| `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING` | `1` | the draft's KV cache: `1` holds one attention window per request, `0` a row for every token of the target's KV cache |
| `AITER_USE_PYHIP_A8W4_MOE` | `1` | which AITER kernels run the W4A8 experts: `1` its pyhip backend, `0` its own |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT` | `1` | MoE in prefill calls of 4096 or more tokens: `1` runs the router and the experts' input projection on each rank's 1/8 of the rows, `0` on all of them |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM` | `1` | the same calls: `1` leaves the MoE output on each rank's rows until the next layer has read it, `0` gathers it in every layer |
| `SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL` | `1` | which kernel runs the DSA sparse attention in prefill: `1` AITER's FlyDSL kernel, `0` SGLang's Triton kernels |

AITER lays the expert weights out at load for one of its two kernel sets, so
`AITER_USE_PYHIP_A8W4_MOE` holds for a server start. By kernel time
([enablement record](kimi-k3.1-pro-enablement.md), section 3.4):

- The pyhip backend runs the experts of a 16384-token prefill chunk in 56% of
  the time, which is why the launcher takes it.
- AITER's own kernels, FlyDSL up to 512 tokens per call and assembly above,
  take 0.8 to 1.5 ms less of a decode step at 1 to 3 running requests. From 4
  running requests the two are within 0.5 ms of each other.

The last three switches speed up prefill and leave decode as it is. SGLang's own
default for them and for the draft KV ring is `0`; the launcher turns them on. Total token throughput at
0% cached against the same server with the switch at `0`, for 32K and 128K input
and 1K output ([enablement record](kimi-k3.1-pro-enablement.md), section 13.4):

- The two row-sharded MoE switches together: +5.8% and +9.0%.
- The FlyDSL sparse attention kernel: +2.8% and +3.1%.

One more variable is set by SGLang itself, for this model on gfx942:
`AITER_CUSTOM_AG_MAX_SIZE=2097152`, the largest all-gather, in bytes per rank,
that AITER runs. RCCL runs the larger ones, which at 8 ranks it does in less
time ([enablement record](kimi-k3.1-pro-enablement.md), section 9.4). A value
exported before the launch takes its place.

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
- The KV cache: 1,089,728 tokens, or 1,221,568 with `DFLASH=0` (memory budget
  below), enough for 8 requests of 128K input and 2K output tokens at once.
  Requests that do not fit wait in the queue.
- Cached prefixes: a state slot that a running request holds cannot keep a
  cached prefix. With 8 running requests 126 slots are left for prefixes; with
  50 none is, and the prefixes of earlier requests are evicted.

For more than 50 running requests raise the state pool with the two limits, by
3 slots per request, for example
`EXTRA_ARGS="--max-running-requests 64 --cuda-graph-max-bs-decode 64 --max-mamba-cache-size 192"`.
That takes about 2.8 GB per GPU from the KV cache, 0.17 M tokens; with
`DFLASH=0` 2.2 GB, 0.14 M tokens.

The launcher is the MI355X Low-Latency recipe of the cookbook page
(`docs/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.mdx`), which has no
gfx942 recipe, with these differences:

- The parts that do nothing on gfx942 are left out.
- It admits 50 running requests where the recipe has 4.
- `--mem-fraction-static` is 0.905, or 0.90 with `DFLASH=0`, where the recipe
  has 0.85, and `SGLANG_ROCM_RUNTIME_RESERVE_GB` is 10 where the recipe has 6
  (memory budget below).
- DFLASH verifies blocks of 5 tokens where the recipe has 8, with
  `--prefill-decode-interval 5` where the recipe has 16 (section 5).

It also spells out `--page-size 64` and `--hybrid-cache-checkpoints-level 2`,
the values SGLang takes for this model without the flags, because the prefix
cache follows from them.
`--linear-attn-prefill-backend triton` and `--linear-attn-decode-backend triton`
are placeholders: `triton` is what SGLang takes without them, and on gfx942 that
backend runs AITER's FlashKDA for prefill and the fused HIP kernel for decode.
`--mamba-ssm-dtype float32` is likewise what SGLang takes without the flag,
spelled out because both of those kernels take an FP32 KDA state only.

### What to read in the server log

Check these lines, in the order they appear. The log's GB are GiB.

| Log line | What to check |
|:---|:---|
| `Setting KV cache dtype to fp8_e4m3 for Kimi-K3.1.` | the KV cache is FP8: SGLang sets it for this model and rejects any other `--kv-cache-dtype` |
| `DFLASH draft KV ring: on.` | the draft keeps one attention window of KV per request |
| `[AR] Using AiterCustomAllreduce (AMD default)` | all-reduce runs on AITER for buffers up to 64 MiB, on RCCL above |
| `[aiter] Custom allreduce rank 0: ... cutoffs AR 67108864 (...), AG 2097152, RS 67108864 (...) bytes.` | the size up to which AITER runs each collective. `AG 2097152`: the all-gathers of a prefill, above 2 MiB per rank, run on RCCL |
| `Load weight begin. avail mem=...` | 248.5 to 249.0 GB, of the 256 GB of an MI325X |
| `Load weight end. ... mem usage=...` | weights per GPU: 195.99 GB, then 1.76 GB for the draft |
| `Mamba Cache is allocated. ... conv_state size: ..., ssm_state size: ...` | the KDA state pool: 0.27 GB and 7.63 GB for the launcher's 150 slots, and 0.45 GB of `intermediate_conv_window_cache` with DFLASH |
| `GDN ReplaySSM ring buffers allocated (record_len=8, ...)` | the record that takes the KDA state back to the last accepted token: 1.43 GB in all |
| `KV Cache is allocated. dtype: torch.float8_e4m3fnuz, #tokens: ...` | the token capacity of the KV cache: 1089728 tokens in 17.25 GB, or 1221568 in 19.33 GB with `DFLASH=0`; then 52544 rows in 0.14 GB for the draft |
| `KDA kernel dispatcher: decode=TritonKDAKernel, ...` | the KDA backend. On gfx942 its prefill runs AITER's FlashKDA (the next line) and its decode runs SGLang's fused HIP kernel, which has no log line of its own |
| `KDA prefill runs AITER's FlashKDA (gfx942).` | every prefill batch runs KDA on AITER's FlashKDA kernels, which are compiled at this point. A warning in its place means the AITER checkout does not have them, and prefill runs the slower Triton `chunk_kda` kernels |
| `[dense-decode] DSA dual-graph enabled` | DSA decode has its dense and its sparse graph |
| `KDA chain verify: HIP kda_verify_gfx950, 5 tokens` | DFLASH verifies the KDA layers with one HIP kernel per layer |
| `[aiter] [fused_moe] using pyhip a8w4_moe '...' for ('gfx942', 3584, 384, 896, 16, 'situv2')` | W4A8 experts on AITER's pyhip backend. Once per rank for each kernel config, at the first expert call that uses it |
| `[aiter] import [module_deepgemm_opus] under ...` | the BF16 GEMM rows for this model are in use: AITER loaded the kernels they name |
| `Capture target verify CUDA graph end. bs=[1, 2, 3, ..., 48, 50], ... mem usage=...` | the decode graphs for up to 50 running requests, and the memory they took: 3.38 GB; a second line for the draft's, 0.20 GB. With `DFLASH=0` one line, `Capture target decode ...`: 0.82 GB |
| `max_total_num_tokens=1089728, ..., max_running_requests=50, context_len=1048576, ...` | the KV cache capacity in tokens and the limit on running requests |
| `DSA indexer: prefill logits/top-k rows split across attn-TP (tp=8) for extends of at least 1024 rows` | each rank scores its share of a prefill's rows in the DSA indexer, an eighth of the scoring work. Logged after startup, once per rank, at the first prefill batch of 1024 tokens or more with a sequence longer than 2048 tokens |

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

| Per GPU | With DFLASH | `DFLASH=0` |
|:---|---:|---:|
| HBM of an MI325X, [AMD's specification](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) | 256 | 256 |
| Available when the weight load begins | 248.5 | 248.5 |
| Weights | 196.0 | 196.0 |
| DFLASH draft: 1.76 of weights, 0.14 of KV | 1.9 | |
| Kept outside weights and pools by `--mem-fraction-static`, 0.905 and 0.90 | 23.6 | 24.9 |
| KDA state pool, 150 slots; with DFLASH also the 1.43 of the record that takes the state back and 0.45 of conv windows | 9.8 | 7.9 |
| KV cache | 17.3 | 19.3 |

The fraction applies to the memory available when the weight load begins: 0.095
or 0.10 of 248.5 GB stay outside the weights and the pools, for activations and
graphs. The KV cache costs 17 KB per token, 708 bytes for each of the 24 DSA
layers, so its 17.25 GB hold 1,089,728 tokens (`max_total_num_tokens`), shared
by all requests and the prefix cache; 8 requests of 128K input and 2K output
take 1,064,960. Each 0.01 of the fraction moves 2.5 GB, about 0.16 M tokens,
between that room and the KV cache; `EXTRA_ARGS` changes it.

Of the 23.6 GB kept outside, the graphs take 3.6 GB. In the 128K groups of the
performance test, the driver's counters of the fullest GPU, read every second,
showed about 9 GB free most of the time and 2.5 GB at the lowest reading;
they count the blocks torch keeps cached as used.

The launcher's `SGLANG_ROCM_RUNTIME_RESERVE_GB=10` caps what torch holds on a
GPU, in use and cached together, at 245.98 GB, 10 GB less than the HBM; with
the launcher's `garbage_collection_threshold:0.95`, torch then returns cached
blocks to the driver once it holds more than 233.7 GB. The reserve takes no
memory by itself and does not change the pool sizes above. What it keeps free
is for the ROCm runtime and RCCL, whose allocations do not go through torch.
The row split of the DSA indexer needs it: without it, concurrent long prompts
abort the server (Troubleshooting).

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
| `single_image` | `man_ironing_on_back_of_suv.png` | Describe this image in a sentence. | names the ironing and the vehicle, for example "A man in a yellow shirt irons clothes on a board attached to the back of a yellow SUV on a city street as another taxi passes by." |
| `two_images` | `man_ironing_on_back_of_suv.png`, `sgl_logo.png` | I have two very different images. Please describe them. | describes both: the man ironing behind the SUV, and the "SGL" logo |
| `ocr` | `ocr-text.png` | Reply with exactly the title at the top of the image. | `SGLang Documentation` |
| `stream_image` | `sgl_logo.png` | Which three letters does this logo show? Reply with just the letters. | `SGL`, streamed |

The last line is `test_multimodal: 5/5 cases passed`, and `single_image`
reports `image_tokens=302`, the prompt tokens its image adds. The wording of
the two descriptions changes from run to run: the requests use the model
card's sampling, temperature 1.0 and top-p 0.95.

<details>
<summary>Complete output of the run of 2026-12-24, with DFLASH, for reference (<code>logs/test_multimodal.log</code>)</summary>

```text
[PASS] text_only: prompt_tokens=99 reasoning_chars=134 4.3s
  images: none
  question: What is 17 + 25? Reply with just the number.
  answer:
    42
[PASS] single_image: prompt_tokens=394 image_tokens=302 reasoning_chars=988 4.2s
  images: man_ironing_on_back_of_suv.png
  question: Describe this image in a sentence.
  answer:
    A man in a yellow shirt irons clothes on a board attached to the back of a yellow SUV on a city street as another taxi passes by.
[PASS] two_images: prompt_tokens=2643 reasoning_chars=5230 24.4s
  images: man_ironing_on_back_of_suv.png, sgl_logo.png
  question: I have two very different images. Please describe them.
  answer:
    1. **Street photograph:** A balding man in a yellow long-sleeved shirt irons a blue garment on an ironing board rigged to the rear of a yellow SUV. He appears to be riding on the back of the vehicle in an unusual “extreme ironing” stunt. A motion-blurred yellow taxi passes on the left, while tall buildings, trees, and colorful banners fill the city background.

    2. **Digital logo:** A wide, vector-style graphic displays the letters **“SGL”** in large, rounded shapes. The **S** and **G** are orange with thick dark-red outlines, while the **L** is pale peach. Offset shadows give the letters a layered, three-dimensional appearance. To the left is a branching-node icon connected to a rounded box containing `</>`, suggesting coding or version control. The design sits on a white background.
[PASS] ocr: prompt_tokens=420 reasoning_chars=109 0.7s
  images: ocr-text.png
  question: Reply with exactly the title at the top of the image.
  answer:
    SGLang Documentation
[PASS] stream_image: prompt_tokens=2344 reasoning_chars=319 1.4s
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
GPQA-Diamond, 32 at a time, with the model card's sampling: reasoning effort
max, temperature 1.0 and top-p 0.95. The first run downloads the questions
from ModelScope. `./run_gpqa.sh --limit 8` answers only the first 8, to check
the setup.

EvalScope ends with its `Overall report table` and `Overall perf table`.
Expected, from a run of 2026-12-23 that was the first load of a freshly started
server, with DFLASH:

| Model | Dataset | Metric | Subset | Num | Correct | Score |
|:---|:---|:---|:---|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | Accuracy | default | 198 | 186 | 93.9% |

| Model | Dataset | Num | Avg Lat | Avg TTFT | Avg TPOT | Avg Thpt | Avg In | Avg Out |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | 198 | 151.01 s | 2597.2 ms | 25.5 ms | 39.08 tok/s | 344 | 5901 |

The official score is 94.2. The answers are sampled at temperature 1.0, so the
score changes from run to run; with `DFLASH=0` the same questions gave 181 to
186 in six runs. The run took 27 minutes 23 seconds, for 1.17 M generated
tokens. Half of the answers are shorter than 2,400 tokens, but eight were longer
than 32,000, the longest 90,540. The duration follows the longest answers.
`Avg TTFT` includes the first batch of a freshly started server, 31 requests
that wait about 14 s once; the median is 0.39 s. A decode step gave a request
2.92 tokens on average (`accept len` in the server log).

EvalScope writes the files of a run to `logs/gpqa/<timestamp>/`: the answers
with their reasoning in `predictions/`, the score of each question in
`reviews/`, and the report in `reports/`.

### DeepSWE

The test needs the host settings of section 1. In the container, before the
run:

```bash
# The docker compose plugin, once per container
mkdir -p /usr/local/lib/docker/cli-plugins
curl -fL -o /usr/local/lib/docker/cli-plugins/docker-compose https://github.com/docker/compose/releases/download/v5.7.2/docker-compose-linux-x86_64
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
docker compose version
# /workspace under the path it has on the docker host (section 1); repeat it
# after a restart of the container
mkdir -p /path/to/workspace
mount --bind /workspace /path/to/workspace
```

Then:

```bash
# The server on port 80: the task containers reach ports 80 and 443 only
PORT=80 ./launch_tp8_server.sh
# In a second shell, from this directory under its path on the docker host
cd /path/to/workspace/sglang/evaluation/kimi-k3.1-pro
./run_deepswe.sh
```

The script runs EvalScope's `deep_swe` benchmark: the 113 tasks of
[DeepSWE](https://github.com/datacurve-ai/deep-swe) v1.1, 8 at a time, with
[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6 as the
agent and the model card's sampling (reasoning effort max, temperature 1.0,
top-p 0.95). A task counts when all of its hidden tests pass.

- `./run_deepswe.sh --limit 2` runs 2 tasks, to check the setup.
- `CONCURRENCY` changes the 8.
- `API_URL` changes the address at which the task containers call the
  server: `http://172.17.0.1/v1`, the docker bridge of the host.

EvalScope ends with its `Overall report table`. From the run of 2026-12-25, on
a fresh install, with DFLASH:

| Model | Dataset | Metric | Subset | Num | Correct | Score |
|:---|:---|:---|:---|---:|---:|---:|
| Kimi-K3.1-Pro | DeepSWE | Accuracy | test | 112 | 85 | 75.9% |

`Num` is the tasks with a result: a task that ends without one is left out of
the score (`score computed from 112/113 successful samples; 1 errored`). The
section Troubleshooting has the causes, and how far the score moves from run
to run. The run took 5 hours 14 minutes, with the images of the tasks pulled
ahead. A decode step gave a request 2.75 tokens on average.

The model card's 75.5 was measured with Claude Code as the agent.

The files of a run are in `logs/deepswe/<timestamp>/`: the report in
`reports/`, and in `deep_swe_jobs/<task>/<trial>/` the agent's trajectory
(`agent/`), its patch (`artifacts/`) and the output of the tests
(`verifier/`).

### Performance

```bash
# All 36 groups
./run_perf.sh
# Two of them
ISL_LIST=32768 OSL_LIST=512 CACHE_LIST="0 90" ./run_perf.sh
# Continue a run: its finished groups are skipped
OUT=logs/perf/<time> ./run_perf.sh
# The table of the groups finished so far
python3 summary_csv.py logs/perf/<time>
```

The script runs SGLang's own benchmark, `python3 -m sglang.benchmark.serving`,
over 36 groups: input lengths (ISL) of 32K, 64K and 128K tokens, output
lengths (OSL) of 512, 1K and 2K tokens, and cache hits of 0, 30, 60 and 90% of
the input. A group is 64 requests at concurrency 8 with the model card's
sampling, and every request generates exactly OSL tokens. `REQUESTS`,
`CONCURRENCY` and `WARMUP` change the 64, the 8 and the 4 warmup requests.

- Prompts: real requests of SWE-bench Lite, each an issue of Django with
  source files of the repository and the instruction to write a patch, laid
  out to ISL tokens. The requests of a group share their first cache% x ISL
  tokens, files of the repository, and differ after them. The first run
  downloads the text from Hugging Face, 16 MB.
- Warmup: before the groups of an ISL, 4 requests of that length.
- Cache: a group starts from a flushed cache. For a cache hit above 0, two
  requests with the group's shared part come first, one after the other: the
  first puts the shared part into the cache, the second leaves a KDA state at
  its end, and the measured requests resume from that state.

The warmup and the two requests ahead of a group are not measured. The run
ends by printing `logs/perf/<time>/summary.csv`, one row per group; the
benchmark's result and output of every run are in `bench/` next to it. It also
reads the server's log (the newest `logs/server_tp8_*.log`, or `SERVER_LOG`)
and lists in `late_compiles.txt` the groups during which the server compiled a
Triton kernel: such a compile stalls the requests in flight, and the group's
row includes the stall.

| ISL/OSL | Target cache | Actual cache | TTFT mean (s) | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | TPOT P99 (ms) | Output tok/s | Total tok/s |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K/512 | 0% | 0.2% | 6.28 | 10.28 | 48.4 | 59.5 | 67.4 | 130.7 | 8514.8 |
| 32K/512 | 30% | 30.0% | 3.91 | 7.22 | 36.0 | 42.4 | 49.1 | 180.6 | 11768.3 |
| 32K/512 | 60% | 60.0% | 2.18 | 4.07 | 26.8 | 32.5 | 37.1 | 254.8 | 16608.0 |
| 32K/512 | 90% | 89.8% | 0.86 | 1.88 | 18.0 | 21.6 | 23.9 | 395.7 | 25790.5 |
| 32K/1K | 0% | 0.2% | 6.10 | 9.75 | 29.7 | 35.3 | 44.7 | 221.4 | 7326.6 |
| 32K/1K | 30% | 30.0% | 3.55 | 4.33 | 25.3 | 29.8 | 34.9 | 274.4 | 9077.9 |
| 32K/1K | 60% | 60.0% | 1.96 | 2.93 | 20.1 | 23.1 | 25.5 | 359.2 | 11885.2 |
| 32K/1K | 90% | 89.8% | 0.83 | 1.89 | 15.5 | 17.9 | 19.6 | 476.0 | 15750.2 |
| 32K/2K | 0% | 0.2% | 5.16 | 7.34 | 22.7 | 26.9 | 32.4 | 310.2 | 5286.3 |
| 32K/2K | 30% | 30.0% | 3.68 | 7.15 | 19.9 | 23.5 | 29.8 | 355.4 | 6057.0 |
| 32K/2K | 60% | 60.0% | 1.93 | 3.47 | 16.9 | 19.6 | 21.8 | 434.6 | 7407.2 |
| 32K/2K | 90% | 89.8% | 0.75 | 1.81 | 14.6 | 16.1 | 17.7 | 524.6 | 8941.4 |
| 64K/512 | 0% | 0.1% | 13.15 | 17.71 | 74.8 | 89.0 | 95.2 | 79.2 | 10229.6 |
| 64K/512 | 30% | 30.0% | 8.03 | 13.52 | 58.4 | 67.7 | 73.5 | 107.0 | 13823.8 |
| 64K/512 | 60% | 60.0% | 4.34 | 7.42 | 40.9 | 49.8 | 57.0 | 160.3 | 20701.4 |
| 64K/512 | 90% | 89.9% | 1.46 | 2.43 | 20.7 | 24.6 | 28.0 | 331.6 | 42836.9 |
| 64K/1K | 0% | 0.1% | 11.03 | 13.68 | 46.9 | 54.5 | 59.0 | 137.7 | 8959.8 |
| 64K/1K | 30% | 30.0% | 7.73 | 13.01 | 36.4 | 43.9 | 48.9 | 180.6 | 11754.0 |
| 64K/1K | 60% | 60.0% | 4.46 | 6.17 | 26.9 | 32.0 | 33.1 | 252.5 | 16432.4 |
| 64K/1K | 90% | 89.9% | 1.23 | 2.33 | 17.3 | 19.9 | 22.1 | 421.3 | 27419.4 |
| 64K/2K | 0% | 0.1% | 10.78 | 17.69 | 30.8 | 35.2 | 40.7 | 219.2 | 7243.0 |
| 64K/2K | 30% | 30.0% | 6.76 | 8.84 | 25.9 | 29.7 | 39.8 | 268.4 | 8868.5 |
| 64K/2K | 60% | 60.0% | 4.08 | 6.91 | 21.0 | 24.2 | 28.5 | 339.7 | 11225.6 |
| 64K/2K | 90% | 89.9% | 1.21 | 2.21 | 15.6 | 17.3 | 19.1 | 478.6 | 15814.0 |
| 128K/512 | 0% | 0.0% | 48.12 | 55.08 | 96.1 | 111.6 | 123.8 | 41.5 | 10662.5 |
| 128K/512 | 30% | 30.0% | 21.61 | 25.43 | 95.3 | 113.8 | 121.5 | 57.7 | 14846.1 |
| 128K/512 | 60% | 60.0% | 9.90 | 14.23 | 66.9 | 79.8 | 87.5 | 92.1 | 23689.9 |
| 128K/512 | 90% | 90.0% | 2.76 | 6.14 | 27.9 | 34.9 | 38.3 | 235.9 | 60661.1 |
| 128K/1K | 0% | 0.0% | 23.78 | 35.30 | 79.0 | 90.7 | 98.1 | 77.8 | 10048.6 |
| 128K/1K | 30% | 30.0% | 16.19 | 25.15 | 59.9 | 68.8 | 75.6 | 104.7 | 13514.2 |
| 128K/1K | 60% | 60.0% | 10.01 | 16.26 | 40.5 | 50.0 | 54.1 | 158.3 | 20439.0 |
| 128K/1K | 90% | 90.0% | 2.28 | 3.34 | 21.4 | 24.7 | 27.8 | 333.6 | 43060.7 |
| 128K/2K | 0% | 0.0% | 21.59 | 29.67 | 48.5 | 58.2 | 74.3 | 133.7 | 8698.4 |
| 128K/2K | 30% | 30.0% | 14.33 | 22.79 | 38.8 | 45.3 | 56.6 | 172.5 | 11223.0 |
| 128K/2K | 60% | 60.0% | 9.07 | 15.13 | 28.4 | 33.6 | 41.1 | 241.5 | 15709.7 |
| 128K/2K | 90% | 90.0% | 2.17 | 3.24 | 18.1 | 20.2 | 26.5 | 399.2 | 25966.7 |

TTFT is the time to the first chunk with text, reasoning included, and TPOT is
(latency - TTFT) / (output tokens - 1), both taken at the client. The actual
cache hit is cached / input tokens as the server reports them; in the 0%
groups most requests still take their first 64 tokens, which all prompts have
in common, from the cache. `summary.csv` has the same columns, with the two
cache columns named `目标 cache` and `实际 cache`.

The table is the default `./run_perf.sh` against the default launcher, DFLASH
included, with NUMA balancing off, measured on 2026-12-23 on a fresh install.
The 36 groups, with one warmup per ISL, took 4 hours 2 minutes. No Triton
kernel took a second or more to compile after the server was up; such a compile
is logged as
`Triton kernel '<name>' took <n> s to compile after serving started`.

A decode step gives a request 3.0 to 3.2 tokens (`accept_length` in the results
in `bench/`), and the median ITL of the groups is 8.7 to 17.7 ms per token. TPOT
is above it because the prefill chunks of the other requests run between a
request's decode steps: fewer at a higher cache hit, and spread over more tokens
at a longer output. At 128K/512 with 0% cache the prefill is the bottleneck:
three or four of the 8 requests decode, one is in prefill and two or three wait
in the queue, and TTFT includes the wait.

The benchmark's logs in `bench/` carry one
`Calling super().encode with {'add_special_tokens': False}` warning per
request, from the model's tokenizer; it does not change the results.

### Profiler traces

```bash
./run_profile.sh
```

The script runs the same benchmark with `--profile`: 4 warmup requests, a
cache flush, then 4 profiled requests of 32K input and 16 output tokens at
concurrency 2, on prompts of the performance test without a shared part.
`ISL`, `OSL`, `REQUESTS`, `CONCURRENCY` and `WARMUP` change the load, and
further arguments go to the benchmark. The server writes one trace per TP
rank to `logs/profile/<time>/traces/`, about 130 MB each at the defaults; open
one in <https://ui.perfetto.dev>.

## 5. Speculative decoding

The launcher decodes with DFLASH: in each step the draft model proposes 4
tokens, and the target verifies them with the current token in one forward
pass. A step gives a request about 3 tokens. The draft,
`RadixArk/Kimi-K3.1-Dflash2-Preview` (BF16, 2.78 B parameters), is read from
`DRAFT_MODEL_PATH`. To serve without it:

```bash
DFLASH=0 ./launch_tp8_server.sh
```

The launcher's flags for it, next to the draft KV ring (section 3):

| Flag | Meaning |
|:---|:---|
| `--speculative-algorithm DFLASH`, `--speculative-draft-model-path` | the algorithm and the draft's checkpoint |
| `--speculative-dflash-block-size 5` | tokens verified per request and step, the block size the draft is configured with; the cookbook's AMD recipe for 1 to 4 requests has 8 |
| `--speculative-draft-kv-cache-dtype fp8_e4m3`, `--speculative-draft-attention-backend triton` | the draft's KV cache and its attention kernel |
| `--speculative-use-block-verification` | verifies the tokens of a block jointly, which accepts more of them than one by one |
| `--enable-linear-replayssm-spec`, `--linear-replayssm-cache-len 8` | takes the KDA state back to the last accepted token from a record of 8 tokens; without it each verified token keeps a whole state, about 13 GB per GPU at 50 running requests |
| `--prefill-decode-interval 5`, `--mem-fraction-static 0.905` | section 3 |

Against the same code with `DFLASH=0`, on the groups of section 4 with 1K
output:

| ISL/OSL, cache | Output tok/s | TPOT mean (ms) | TTFT mean (s) | TTFT P90 (s) |
|:---|---:|---:|---:|---:|
| 32K/1K, 0% | 167.5 to 221.4 (+32%) | 41.6 to 29.7 | 6.07 to 6.10 | 6.58 to 9.75 |
| 32K/1K, 90% | 276.6 to 476.0 (+72%) | 27.5 to 15.5 | 1.30 to 0.83 | 2.60 to 1.89 |
| 128K/1K, 0% | 68.9 to 77.8 (+13%) | 94.1 to 79.0 | 21.27 to 23.78 | 23.39 to 35.30 |
| 128K/1K, 90% | 222.8 to 333.6 (+50%) | 33.6 to 21.4 | 2.24 to 2.28 | 3.74 to 3.34 |

TTFT P90 rises at 0% cache because requests no longer finish evenly spaced: two
that finish close together leave the second new prompt waiting for the first.

Requests that a server with DFLASH treats differently:

- `frequency_penalty`, `presence_penalty` and `repetition_penalty` have no
  effect, and `min_tokens` holds for the first token only. SGLang's main has
  the fixes (#47020, #51788); this branch does not.
- `min_p` above 0 and requests for hidden states are rejected.

## 6. Notes

### Limits

- TP only. EP is not available for this model on gfx942; this is from reading
  the code, EP has not been run. AITER's kernels for W4A16 experts refuse an
  expert mask, its tuned gfx942 W4A8 configs are for the TP shard shapes, and
  its pyhip backend serves TP ranks only.
- W4A8 is enabled on MI325X only; AITER leaves its gfx942 W4A8 kernels off on
  MI300X. An MI300X also has too little memory for the full model at TP8.
- DFLASH does not start with attention DCP on gfx942.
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
- `HSA_STATUS_ERROR_OUT_OF_RESOURCES` with `Available Free mem : 0 MB`, then
  `CUDA error: too many resources requested for launch`, while several long
  prompts are in prefill: torch's cache has taken the whole GPU, and the ROCm
  runtime found no memory for an allocation of its own. The launcher prevents
  it with `SGLANG_ROCM_RUNTIME_RESERVE_GB=10`; a server started another way
  needs the variable too
  ([enablement record](kimi-k3.1-pro-enablement.md), section 5.5).
- `amd-smi` shows nearly all of a GPU's memory used for a few seconds at the
  end of the weight load, two or three times: this is expected. SGLang returns
  torch's cache to the driver after each layer's expert weights are laid out,
  and the driver counts a returned block as used until it has reclaimed it, a
  second or two later. On a layer-truncated server with the same weights per
  GPU, `amd-smi` showed 245 to 253 GiB then while the process held no more
  than 209 GiB ([enablement record](kimi-k3.1-pro-enablement.md),
  section 3.6).
- `FlyDSL fp8_mqa_logits unavailable; DSA prefill indexer uses Triton`: the
  indexer scores of a prefill run the Triton kernel, about nine times slower
  on long inputs. Check the FlyDSL install.
- `W1 / W1 scale are relaid for the gfx942 a8w4 stage 1`, with
  `AITER_USE_PYHIP_A8W4_MOE=0`: AITER picked a kernel that cannot read the
  W4A8 weight layout. It does so for an expert shard shape it has no tuned
  config for, so look for a `no tuned FlyDSL config` line above it.
  `v0.1.31.post1` has tuned configs for TP8 and TP6, and none for other TP
  sizes.
- `[aiter] WARNING: NUMA balancing is enabled, which may cause errors` at
  startup: NUMA balancing is on. Switch it off before the launch, section 3.
- The DeepSWE score differs from the one above: it changes from run to run,
  because the agent's steps are sampled at temperature 1.0 and top-p 0.95. Two runs of the
  same code scored within 2 points of each other, but 30 of 110 tasks passed in
  only one of them. The standard deviation of one run is about 3 points, so two
  runs a few points apart do not show a regression.
- `toomanyrequests: Rate exceeded` in a DeepSWE run: the registry limits the
  pulls and refused the image of a task, which then has no result. Pull the
  image by hand (`docker pull`, with the `docker_image` of
  `logs/deepswe/deep-swe/tasks/<task>/task.toml`) and continue the run, which
  runs only the tasks without a result and gives the score of all:
  `./run_deepswe.sh --use-cache "$PWD/logs/deepswe/<timestamp>"`.
- `VerifierTimeoutError: Verifier execution timed out after 1800.0 seconds` in a
  DeepSWE run: the hidden tests of a task did not end within their 30 minutes,
  and the task has no result. In the run above the agent's patch made the tests
  of `koota-query-predicates` hang.
- `EMFILE: too many open files, watch`, or `mongod` with `Aborted (core dumped)`,
  in the test output of a DeepSWE task (`verifier/`): the inotify limit or the
  open-file limit of section 1 is not raised. The inotify limit is back at its
  default after a reboot of the host.
