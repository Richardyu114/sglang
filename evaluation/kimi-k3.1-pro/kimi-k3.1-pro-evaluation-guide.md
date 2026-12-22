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
docker run -it --name kimi-k31-gfx942 --ipc=host --network=host --privileged --security-opt seccomp=unconfined --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem --entrypoint /bin/bash -v /path/to/workspace:/workspace -v /path/to/models:/models -v /var/run/docker.sock:/var/run/docker.sock -v /usr/bin/docker:/usr/bin/docker rocm/sgl-dev:v0.5.23-rocm10-mi30x-20261130
```

The image has ROCm 10.0.0, torch 2.11.0 and triton 3.8.0. Everything below runs
inside the container and expects the checkpoint at `/models/Kimi-K3.1-Pro`.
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

### Install MORI (optional)

Only for `SGLANG_ENABLE_ROCM_K3_MORI_SDMA=1` (section 3), which runs two
collectives of the prefill on the SDMA engines. Skip it otherwise.

```bash
python3 -m pip uninstall -y amd_mori
cd /workspace
git clone --recursive -b v1.2.5 https://github.com/ROCm/mori.git
cd mori
SYSDEPS="${ROCM_HOME}/lib/rocm_sysdeps"
CMAKE_PREFIX_PATH="${SYSDEPS}" CPATH="${SYSDEPS}/include:${CPATH}" LIBRARY_PATH="${SYSDEPS}/lib:${LIBRARY_PATH}" pip install .
python tools/verify_install.py
```

The image ships MORI v1.2.4; the SDMA path was tested with v1.2.5. MORI has no
wheel for ROCm 10, so it is built from source with the commands of its
[README](https://github.com/ROCm/mori/blob/v1.2.5/README.md#from-source). The
three variables in front of `pip install .` are the search paths that
`docker/rocm.Dockerfile` sets for the same build. The recursive clone takes
about ten minutes, and the last command ends with `verify_install: OK`.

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

Expected, at the branch heads of 2026-12-11: sglang
`0.0.0.dev22864+g365809c7a.d<install date>`, sglang-kernel 0.4.11, amd-aiter
`0.1.1.dev4824+g3e84e1616`, flydsl 0.5.5 and pyhip `1.0.1.dev449+g308233811`.
The development versions end in the commit they were built from. The second
command prints the sglang and FlyDSL versions, and fails if the pyhip package
that AITER's backend imports is missing. With MORI installed,
`python3 -c "import mori; print(mori.__version__)"` prints 1.2.5.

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
The first start takes about 18 minutes, because AITER and FlyDSL build their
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
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT` | `1` | MoE in prefill calls of 4096 or more tokens: `1` runs the router and the experts' input projection on each rank's 1/8 of the rows, `0` on all of them |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM` | `1` | the same calls: `1` leaves the MoE output on each rank's rows until the next layer has read it, `0` gathers it in every layer |
| `SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL` | `1` | which kernel runs the DSA sparse attention in prefill: `1` AITER's FlyDSL kernel, `0` SGLang's Triton kernels |
| `SGLANG_ENABLE_ROCM_K3_MORI_SDMA` | `0` | two collectives of the row-sharded MoE: `1` on MORI's SDMA engines while the shared and the routed experts compute, `0` on RCCL |
| `MORI_SHMEM_HEAP_SIZE` | `640MiB` | with MORI on: its heap on each GPU, taken from the KV cache |

AITER lays the expert weights out at load for one of its two kernel sets, so
`AITER_USE_PYHIP_A8W4_MOE` holds for a server start. By kernel time
([enablement record](kimi-k3.1-pro-enablement.md), section 3.4):

- The pyhip backend runs the experts of a 16384-token prefill chunk in 56% of
  the time, which is why the launcher takes it.
- AITER's own kernels, FlyDSL up to 512 tokens per call and assembly above,
  take 0.8 to 1.5 ms less of a decode step at 1 to 3 running requests. From 4
  running requests the two are within 0.5 ms of each other.

The two `ROW_SHARDED` switches and the FlyDSL one speed up prefill and leave
decode as it is. SGLang's own default for them is `0`; the launcher turns them
on. Total token throughput at 0% cached against the same server with the switch
at `0`, for 32K and 128K input and 1K output
([enablement record](kimi-k3.1-pro-enablement.md), section 13.4):

- The two row-sharded MoE switches together: +5.8% and +9.0%.
- The FlyDSL sparse attention kernel: +2.8% and +3.1%.

MORI SDMA comes on top of these and is off by default. It needs the MORI install
of section 2:

```bash
SGLANG_ENABLE_ROCM_K3_MORI_SDMA=1 ./launch_tp8_server.sh
```

Every rank then logs `MORI SDMA enabled` at startup. `MORI SDMA disabled, using
RCCL: <reason>` names what is missing; the server runs, on RCCL. A 16384-token
prefill batch takes 1216 ms instead of 1289 ms (-5.7%), and the KV cache holds
1,179,072 tokens instead of 1,221,568 (2026-12-19, by server traces;
[enablement record](kimi-k3.1-pro-enablement.md), section 14). Do not combine it
with speculative decoding (section 5): together they leave almost no free GPU
memory at 128K input.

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
- The KV cache: 1,221,568 tokens (memory budget below), enough for 8 requests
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
gfx942 recipe, with four differences: the parts that do nothing on gfx942 are
left out, it admits 50 running requests where the recipe has 4, it passes
`--mem-fraction-static 0.90` where the recipe has 0.85, and it sets
`SGLANG_ROCM_RUNTIME_RESERVE_GB=10` where the recipe has 6 (memory budget
below for the last two).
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
| `[AR] Using AiterCustomAllreduce (AMD default)` | all-reduce runs on AITER for buffers up to 64 MiB, on RCCL above |
| `[aiter] Custom allreduce rank 0: ... cutoffs AR 67108864 (...), AG 2097152, RS 67108864 (...) bytes.` | the size up to which AITER runs each collective. `AG 2097152`: the all-gathers of a prefill, above 2 MiB per rank, run on RCCL |
| `Load weight begin. avail mem=...` | 248.5 to 249.0 GB, of the 256 GB of an MI325X |
| `Load weight end. ... mem usage=...` | weights per GPU: 195.99 GB |
| `Mamba Cache is allocated. ... conv_state size: ..., ssm_state size: ...` | the KDA state pool: 0.27 GB and 7.63 GB for the launcher's 150 slots |
| `KV Cache is allocated. dtype: torch.float8_e4m3fnuz, #tokens: ...` | the token capacity of the KV cache: 1221568 tokens in 19.33 GB |
| `KDA kernel dispatcher: decode=TritonKDAKernel, ...` | the KDA backend. On gfx942 its prefill runs AITER's FlashKDA (the next line) and its decode runs SGLang's fused HIP kernel, which has no log line of its own |
| `KDA prefill runs AITER's FlashKDA (gfx942).` | every prefill batch runs KDA on AITER's FlashKDA kernels, which are compiled at this point. A warning in its place means the AITER checkout does not have them, and prefill runs the slower Triton `chunk_kda` kernels |
| `[dense-decode] DSA dual-graph enabled` | DSA decode has its dense and its sparse graph |
| `[aiter] [fused_moe] using pyhip a8w4_moe '...' for ('gfx942', 3584, 384, 896, 16, 'situv2')` | W4A8 experts on AITER's pyhip backend. Once per rank for each kernel config, at the first expert call that uses it |
| `[aiter] import [module_deepgemm_opus] under ...` | the BF16 GEMM rows for this model are in use: AITER loaded the kernels they name |
| `Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 50], ... mem usage=...` | the decode graphs for up to 50 running requests, and the memory they took: 0.82 GB |
| `max_total_num_tokens=1221568, ..., max_running_requests=50, context_len=1048576, ...` | the KV cache capacity in tokens and the limit on running requests |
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

| Per GPU | GB |
|:---|---:|
| HBM of an MI325X, [AMD's specification](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) | 256 |
| Available when the weight load begins | 248.5 |
| Weights | 196.0 |
| Kept outside weights and pools by `--mem-fraction-static 0.90` | 24.9 |
| KDA state pool, 150 slots | 7.9 |
| KV cache | 19.3 |

The fraction applies to the memory available when the weight load begins: 0.10
of 248.5 GB stay outside the weights and the pools, for activations and graphs.
The KV cache costs 17 KB per token, 708 bytes for each of the 24 DSA layers, so
its 19.33 GB hold 1,221,568 tokens (`max_total_num_tokens`), shared by all
requests and the prefix cache. Each 0.01 of the fraction moves 2.5 GB, about
0.16 M tokens, between that room and the KV cache; `EXTRA_ARGS` changes it.
With the recipe's 0.85 the cache holds about 0.43 M tokens, 3 requests of 128K.

Of the 24.9 GB kept outside, the decode graphs take 0.82 GB. In the 128K
groups of the performance test, the driver's counters of the fullest GPU, read
every second, showed about 10 GB free most of the time and 6.8 GB at the
lowest reading; they count the blocks torch keeps cached as used.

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
GPQA-Diamond, 32 at a time, with the model card's sampling: reasoning effort
max, temperature 1.0 and top-p 0.95. The first run downloads the questions
from ModelScope. `./run_gpqa.sh --limit 8` answers only the first 8, to check
the setup.

EvalScope ends with its `Overall report table` and `Overall perf table`.
Expected, from a run of 2026-12-22 that was the first load of a freshly started
server (the report file has 0.9394):

| Model | Dataset | Metric | Subset | Num | Correct | Score |
|:---|:---|:---|:---|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | Accuracy | default | 198 | 186 | 93.9% |

| Model | Dataset | Num | Avg Lat | Avg TTFT | Avg TPOT | Avg Thpt | Avg In | Avg Out |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Kimi-K3.1-Pro | GPQA-Diamond | 198 | 242.27 s | 1989.8 ms | 39.6 ms | 27.61 tok/s | 344 | 6690 |

The official score is 94.2. The answers are sampled at temperature 1.0, so the
score changes from run to run. The run took 64 minutes 30 seconds, for 1.32 M
generated tokens. Half of the answers are shorter than 2,400 tokens, but eight
were longer than 32,000; one of them repeated itself up to the `max_tokens`
limit of 131,072 and counts as wrong. The duration follows the longest answers.
`Avg TTFT` includes the first batch of a freshly started server, which waits
about 9 s once; on a server that has already served long prompts it is about
0.55 s.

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

EvalScope ends with its `Overall report table`. The run of 2026-12-14, on a
fresh install:

| Tasks with a result | Passed | Score |
|---:|---:|---:|
| 110 | 86 | 78.2% |

The score is that of one run, which took 7 h 28 min. Three tasks ended
without a result and are left out of it (`score computed from 110/113
successful samples; 3 errored`): the registry refused the pull of their
images (`toomanyrequests: Rate exceeded`). With the three counted as failed,
the score is 86 / 113 = 76.1%. The model card's 75.5 was measured with
Claude Code as the agent.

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
| 32K/512 | 0% | 0.2% | 6.95 | 7.65 | 62.8 | 66.9 | 67.6 | 104.1 | 6785.6 |
| 32K/512 | 30% | 30.0% | 4.70 | 5.47 | 51.7 | 54.1 | 55.3 | 130.7 | 8515.2 |
| 32K/512 | 60% | 60.0% | 2.20 | 3.36 | 41.3 | 42.7 | 42.8 | 174.5 | 11374.8 |
| 32K/512 | 90% | 89.8% | 1.34 | 2.51 | 29.3 | 30.9 | 31.1 | 248.1 | 16171.2 |
| 32K/1K | 0% | 0.2% | 6.93 | 9.17 | 45.1 | 49.2 | 50.6 | 153.4 | 5074.7 |
| 32K/1K | 30% | 30.0% | 4.59 | 5.43 | 38.8 | 39.9 | 40.1 | 184.0 | 6088.7 |
| 32K/1K | 60% | 60.0% | 2.18 | 3.29 | 33.6 | 34.3 | 34.4 | 223.1 | 7381.3 |
| 32K/1K | 90% | 89.8% | 1.31 | 2.55 | 27.6 | 28.4 | 28.4 | 275.9 | 9127.6 |
| 32K/2K | 0% | 0.2% | 7.04 | 10.26 | 35.5 | 36.6 | 38.1 | 204.6 | 3487.0 |
| 32K/2K | 30% | 30.0% | 4.67 | 5.46 | 32.4 | 33.2 | 33.3 | 230.2 | 3922.6 |
| 32K/2K | 60% | 60.0% | 2.19 | 3.34 | 29.8 | 30.2 | 30.2 | 259.0 | 4414.1 |
| 32K/2K | 90% | 89.8% | 1.32 | 2.74 | 26.8 | 27.3 | 27.3 | 291.1 | 4961.3 |
| 64K/512 | 0% | 0.1% | 12.63 | 14.65 | 104.0 | 114.9 | 117.6 | 61.7 | 7967.1 |
| 64K/512 | 30% | 30.0% | 7.85 | 9.98 | 81.0 | 85.1 | 85.2 | 82.4 | 10637.3 |
| 64K/512 | 60% | 60.0% | 4.82 | 7.44 | 57.2 | 60.2 | 60.2 | 119.2 | 15396.8 |
| 64K/512 | 90% | 89.9% | 1.75 | 3.14 | 33.6 | 35.1 | 35.1 | 214.2 | 27673.5 |
| 64K/1K | 0% | 0.1% | 12.54 | 15.32 | 65.2 | 68.7 | 71.6 | 102.4 | 6666.0 |
| 64K/1K | 30% | 30.0% | 7.73 | 9.62 | 53.5 | 55.6 | 55.7 | 130.1 | 8466.8 |
| 64K/1K | 60% | 60.0% | 4.88 | 6.84 | 41.6 | 43.2 | 43.2 | 171.5 | 11161.9 |
| 64K/1K | 90% | 89.9% | 1.72 | 3.13 | 29.9 | 30.7 | 30.7 | 252.4 | 16426.5 |
| 64K/2K | 0% | 0.1% | 12.62 | 14.67 | 45.7 | 48.4 | 49.0 | 153.5 | 5072.6 |
| 64K/2K | 30% | 30.0% | 7.75 | 9.72 | 39.9 | 40.9 | 40.9 | 182.4 | 6026.4 |
| 64K/2K | 60% | 60.0% | 4.86 | 6.76 | 33.9 | 34.7 | 34.7 | 219.7 | 7259.3 |
| 64K/2K | 90% | 89.9% | 1.69 | 3.45 | 28.0 | 28.5 | 28.5 | 276.6 | 9139.7 |
| 128K/512 | 0% | 0.0% | 63.98 | 63.64 | 113.9 | 117.8 | 118.0 | 32.9 | 8452.7 |
| 128K/512 | 30% | 30.0% | 29.93 | 27.70 | 116.6 | 122.0 | 122.0 | 45.2 | 11619.5 |
| 128K/512 | 60% | 60.0% | 10.37 | 11.94 | 89.3 | 94.2 | 95.5 | 72.4 | 18629.0 |
| 128K/512 | 90% | 90.0% | 2.47 | 4.02 | 42.8 | 44.2 | 44.3 | 167.2 | 42987.2 |
| 128K/1K | 0% | 0.0% | 23.82 | 26.18 | 105.5 | 112.1 | 112.3 | 61.5 | 7944.6 |
| 128K/1K | 30% | 30.0% | 16.25 | 19.11 | 82.2 | 86.7 | 86.7 | 80.8 | 10433.8 |
| 128K/1K | 60% | 60.0% | 10.36 | 11.90 | 58.0 | 61.3 | 61.5 | 116.5 | 15041.7 |
| 128K/1K | 90% | 90.0% | 2.44 | 3.79 | 34.6 | 35.3 | 35.4 | 215.6 | 27833.5 |
| 128K/2K | 0% | 0.0% | 24.01 | 26.89 | 66.2 | 69.6 | 69.7 | 101.8 | 6623.0 |
| 128K/2K | 30% | 30.0% | 16.13 | 19.89 | 54.5 | 56.7 | 56.7 | 127.3 | 8280.1 |
| 128K/2K | 60% | 60.0% | 10.33 | 11.77 | 42.4 | 44.0 | 44.2 | 167.8 | 10914.2 |
| 128K/2K | 90% | 90.0% | 2.46 | 3.93 | 30.6 | 31.0 | 31.0 | 251.1 | 16333.0 |

TTFT is the time to the first chunk with text, reasoning included, and TPOT is
(latency - TTFT) / (output tokens - 1), both taken at the client. The actual
cache hit is cached / input tokens as the server reports them; in the 0%
groups most requests still take their first 64 tokens, which all prompts have
in common, from the cache. `summary.csv` has the same columns, with the two
cache columns named `目标 cache` and `实际 cache`.

The table is the default `./run_perf.sh` with NUMA balancing off, measured on
2026-12-15. The 36 groups, with one warmup per ISL, took 5 hours 33
minutes.

A fresh install still compiles a few Triton kernels at their first use after
the server is up, and logs each one that takes a second or more as
`Triton kernel '<name>' took <n> s to compile after serving started`. Each of
the three server starts compiled kernels of the DSA sparse attention during
its groups, 3.9 to 4.6 s each time. Five of these compiles fell into measured
groups, and the rows include the stall: 32K/1K, 32K/2K, 64K/512, 64K/1K and
64K/2K, each with 0% cache.

The decode step takes 25.6 to 26.8 ms at 8 running requests, the median ITL of
every group but one. TPOT is above it because the prefill chunks of the other
requests run between a request's decode steps: fewer at a higher cache hit,
and spread over more tokens at a longer output. At 128K/512 with 0% cache the
prefill is the bottleneck: with `--prefill-decode-interval 16` the 512 tokens
of a request last 32 prefill chunks, the prefill of four 128K prompts. Four of
the 8 requests decode, at a median ITL of 23 ms, while one is in prefill and
three wait in the queue, and TTFT includes the wait. Reference lines, not
final: a TPOT mean of 50 ms and a TPOT P90 of 70 ms.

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
rank to `logs/profile/<time>/traces/`, about 110 MB each at the defaults; open
one in <https://ui.perfetto.dev>.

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
