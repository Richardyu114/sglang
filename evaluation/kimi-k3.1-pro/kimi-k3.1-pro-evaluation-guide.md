# Kimi-K3.1-Pro on MI325X (gfx942) evaluation guide

How to serve `moonshotai/Kimi-K3.1-Pro` on 8 x AMD Instinct MI325X (gfx942) with
SGLang and AITER at TP8. The checkpoint (93 layers, 1454 GiB) needs the 8 GPUs
of a node.

Code:

| Repo | Version | Changes |
|:---|:---|:---|
| [sglang](https://github.com/Richardyu114/sglang) | branch `kimi-k31-pro-gfx942`, on `v1.0.0` | the expert weight layout the gfx942 kernels read, W4A8 experts on MI325X, AITER's FlyDSL kernel for the DSA indexer of a prefill, the latent up projection of a long prefill split by columns across the ranks, kernel rows for five of this model's BF16 GEMMs at decode batch sizes on MI325X, this directory |
| [aiter](https://github.com/Richardyu114/aiter) | branch `kimi-k31-pro-gfx942`, on `v0.1.31.post1`, the head of `release/v0.1.31` | pyhip as a second kernel backend for the W4A8 experts on gfx942: the install dependency, the weight layout at load, and the dispatch in `fused_moe` |
| [pyhip](https://github.com/Richardyu114/pyhip) | branch `kimi-k31-pro-gfx942`, on `tingqli/pyhip` `xiaomi-355-opt` | its `a8w4` MoE kernels at this model's shard width. AITER installs it as a dependency, like FlyDSL |

The [enablement record](kimi-k3.1-pro-enablement.md) has what each part of a
layer runs, what was changed in each repository and why, and what was
measured.

The routed experts run as W4A8: the MXFP4 weights as stored, and 8-bit
activations. The model's quantization-aware training used MXFP4 weights and
MXFP8 activations. This GPU multiplies FP8 in the E4M3 FNUZ encoding, not the
OCP one of MXFP8. AITER's own kernels round the experts' input to the MXFP8
values and hold them as E4M3 FNUZ; its pyhip backend rounds it to FP8 with one
FP32 scale per token ([enablement record](kimi-k3.1-pro-enablement.md),
section 3.5). AITER names the mode `a8w4`, activations first, and that name
appears in the kernels and in the logs. SGLang reaches the experts through
AITER only, and AITER has two kernel sets for them:

- its pyhip backend, the `a8w4` kernels of the pyhip package, which the
  launcher turns on. They are the faster ones for the prefill of long inputs.
- its own: FlyDSL up to 512 tokens per call and assembly above. They are the
  faster ones for a decode step of 1 to 3 requests.

What has been verified, and where:

| Item | State |
|:---|:---|
| W4A8 expert kernels at the TP8 shard shape, both sets | pass on one MI325X ([enablement record](kimi-k3.1-pro-enablement.md), section 3.7) |
| Serving path (KDA, DSA, experts, caches) | checked with layer-truncated models on fewer GPUs ([enablement record](kimi-k3.1-pro-enablement.md), the table at its top) |
| Full model at TP8 on 8 x MI325X | not run yet |
| Accuracy | not run: needs the full model |
| DFLASH speculative decoding | not run |

Section 3 is therefore the procedure for the first 8-GPU run, with the log
lines that tell whether it went right.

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
python3 -m pip uninstall -y sglang sglang-kernel amd-aiter flydsl pyhip amd_mori
rm -rf /sgl-workspace/sglang /sgl-workspace/aiter
```

`pyhip` is in the list so that a repeat of this section fetches its branch
again with the AITER install.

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
with the branch in place of the release tag and one added line: the kernel
package takes `pyproject_rocm.toml`, as `docker/rocm.Dockerfile` does. Its
default `pyproject.toml` is the CUDA one and declares `torch==2.14.1` as a
requirement, which `setup_rocm.py install` then tries to download. The image
pins its ROCm torch for every pip command (`PIP_CONSTRAINT`), so the second
install keeps it.

The install leaves the checkout modified: the two `pyproject.toml` swaps, and
generated `*.hip`, `*_hip.h` and `*_hip.cuh` files under
`python/sglang/kernels/aot`. Do not commit them.

### Install AITER

```bash
cd /workspace
git clone --recursive -b kimi-k31-pro-gfx942 https://github.com/Richardyu114/aiter.git
cd aiter
python3 -m pip install -e .
```

These are the commands of the AITER
[README](https://github.com/ROCm/aiter/tree/v0.1.31.post1#installation), with
the branch in place of the release tag and without its Triton step. The image
has its own Triton, 3.8.0 built for its ROCm 10, and its environment already
tells the AITER install to keep it. The branch is `v0.1.31.post1` plus the
pyhip backend; the release already has AITER's own gfx942 W4A8 kernels with
their tuned configs for the TP8 shard shape.

The SGLang branch needs this AITER branch for W4A8 experts, with either kernel
set: it has AITER lay the expert weights out at load, through
`aiter.ops.shuffle.shuffle_moe_a8w4_gfx942`, and the release does not have that
function.

The install also brings pyhip. AITER lists it as a dependency, the way it lists
FlyDSL, and pip clones the fork branch above and builds the package, so this
step needs access to GitHub. There is no separate pyhip step, and nothing else
in this guide calls pyhip. AITER's pyhip backend is off unless
`AITER_USE_PYHIP_A8W4_MOE=1` is set; the launcher of section 3 sets it.

### Install FlyDSL

```bash
python3 -m pip install flydsl==0.5.5
```

FlyDSL 0.5.5 is the latest release and the version AITER `v0.1.31.post1`
requires, so the AITER install has already put it in place.

### Install MoRI

**Optional, only install it when using EP mode with MoRI all-to-all collective.**

```bash
cd /workspace
git clone --recursive -b v1.2.5 https://github.com/ROCm/mori.git
cd mori
SYSDEPS="${ROCM_HOME}/lib/rocm_sysdeps"
CMAKE_PREFIX_PATH="${SYSDEPS}" CPATH="${SYSDEPS}/include:${CPATH}" LIBRARY_PATH="${SYSDEPS}/lib:${LIBRARY_PATH}" pip install .
python tools/verify_install.py
```

MoRI has no wheel for ROCm 10: the PyPI wheel for the image's Python 3.12 is
built against ROCm 7.14. So it is built from source, with the commands of the
MoRI [README](https://github.com/ROCm/mori/blob/v1.2.5/README.md#from-source)
at v1.2.5, the latest release; the image ships v1.2.4. The recursive clone takes
about ten minutes, and the last command ends with `verify_install: OK`.

The three variables in front of `pip install .` are the search paths that
`docker/rocm.Dockerfile` sets for its own MoRI build on ROCm 10. The image's
ROCm keeps libdrm and NUMA under `lib/rocm_sysdeps`, and without them the build
stops at `'libdrm/drm.h' file not found`. The TP serving in this guide does not
call MoRI.

### Check the installation

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
python3 -m pip list | grep -E "^(sglang|sglang-kernel|amd-aiter|flydsl|pyhip|amd[-_]mori) "
python3 -c "import sglang, aiter, flydsl, pyhip.contrib.flydsl.a8w4; print(sglang.__version__, flydsl.__version__)"
```

Expected: sglang 1.0.0, sglang-kernel 0.4.11, an amd-aiter `0.1.31.post2.dev`
version (the branch is past the `v0.1.31.post1` tag), flydsl 0.5.5, a pyhip
development version, and amd_mori 1.2.5 if MoRI was installed. The second
command imports the pyhip package that AITER's backend imports. A server whose
AITER cannot import it still starts: it logs
`AITER_USE_PYHIP_A8W4_MOE=1 is ignored` and runs AITER's own W4A8 kernels, so
check it here.

## 3. Serve the full model on 8 GPUs

### Launch server

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
./launch_tp8_server.sh
```

The defaults are all 8 GPUs, TP8, the full model and W4A8 experts. The server
stays in the foreground and copies its log to `logs/`. Send requests from a
second shell. The settings are environment variables:

| Variable | Default | Meaning |
|:---|:---|:---|
| `GPUS` | `0,1,2,3,4,5,6,7` | the 8 HIP device numbers |
| `MODEL_PATH` | `/models/Kimi-K3.1-Pro` | checkpoint directory |
| `PORT` | `30000` | HTTP port |
| `LOG_DIR` | `logs/` next to the script | where the server log goes |
| `EXTRA_ARGS` | empty | appended to the `sglang.launch_server` command; a repeated flag overrides the launcher's |
| `AITER_USE_PYHIP_A8W4_MOE` | `1` | which AITER kernels run the W4A8 experts: `1` its pyhip backend, `0` its own. It is an AITER setting whose default is `0`; the launcher sets `1` |

AITER lays the expert weights out at load for one of its two kernel sets, so
the choice holds for a server start, not per call. By kernel time
([enablement record](kimi-k3.1-pro-enablement.md), section 3.4):

- AITER's own kernels take 0.8 to 1.5 ms less of a decode step at 1 to 3
  running requests. They suit short prompts at low concurrency.
- From 4 running requests the two are within 0.5 ms of each other per decode
  step.
- The pyhip backend runs the experts of a 16384-token prefill chunk in 56% of
  the time, which is why the launcher takes it.

The launcher admits up to 50 running requests and captures decode graphs for
batches of 1, 2, 4, 8, 12, 16, 24, 32, 40, 48 and 50. 50 is what its KDA state
pool allows: a running request holds 3 of the 150 state slots, and SGLang
lowers a larger `--max-running-requests` to 50 with a warning. Two things limit
a benchmark before that number does:

- The KV cache. The estimated 0.63 M tokens of the memory budget below hold
  about 4 requests of 128K tokens at once, 9 of 64K or 18 of 32K. Further
  requests wait in the queue.
- Cached prefixes. A state slot that a running request holds cannot keep a
  cached prefix. With 8 running requests 126 slots are left for prefixes; with
  50 none is, and the prefixes of earlier requests are evicted.

For more than 50 running requests raise the state pool with the two limits, by
3 slots per request, for example
`EXTRA_ARGS="--max-running-requests 64 --cuda-graph-max-bs-decode 64 --max-mamba-cache-size 192"`.
A layer-truncated server started this way admitted 64 running requests and
captured graphs up to a batch of 64, which took 0.94 GB per GPU. A request's 3
slots take about 0.16 GB per GPU from the KV cache, the room of about 10 K
tokens; the 42 slots this example adds take 2.2 GB, about 0.14 M tokens.

The launcher is the MI355X Low-Latency recipe of the cookbook page
(`docs/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.mdx`) without the parts
that do nothing on gfx942, and with 50 running requests where the recipe has 4.
The cookbook has no gfx942 recipe. Of the recipe's environment variables the
launcher sets these:

| Variable | Effect on gfx942 |
|:---|:---|
| `SGLANG_USE_AITER=1` | SGLang calls AITER's kernels: the routed experts, and the norm, routing and quantization kernels around them |
| `SGLANG_AITER_K3_OPT=1` | a rank's expert shard is padded to a multiple of 128, not 256: the TP8 shard stays 384 wide, where 512 would take a third more expert memory |
| `AITER_SITUV2_A8W4=1` | W4A8 experts. It is the cookbook's switch for MI350X and MI355X; this branch makes it work on MI325X |
| `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.95` | torch starts freeing its unused cached blocks at 95% of the memory it may use |
| `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` | one KDA state slot less per running request |
| `HSA_USERPTR_FOR_PAGED_MEM=0` | ROCm runtime setting: host memory that HIP allocates is GTT memory instead of registered user pages |

W4A8 needs an MI325X: AITER enables its gfx942 W4A8 kernels on that part only.
If the log has `AITER_SITUV2_A8W4=1 is ignored`, the experts are not running as
W4A8 but as W4A16 ([enablement record](kimi-k3.1-pro-enablement.md),
section 4), and `AITER_USE_PYHIP_A8W4_MOE` has no effect.

| Left out | Why |
|:---|:---|
| `--enable-amd-monokernel`, `SGLANG_AMD_MONO_K31_WIDE=1` | the `sgl-amd-mono` package has gfx950 kernels only |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT=1`, `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM=1` | SGLang enables the row-sharded path on gfx950 only |
| `SGLANG_ROCM_RUNTIME_RESERVE_GB=6` | SGLang applies this reserve on gfx950 only |
| `--cuda-graph-backend-prefill breakable`, `--cuda-graph-bs-prefill ...` | the prefill CUDA graph has not been tried on gfx942 |
| `AITER_FLYDSL_FORCE=1` | already AITER's default |

### What to read in the server log

The first start is slow: the 1454 GiB checkpoint comes off the disk, and AITER
and FlyDSL build their kernels while the decode graphs are captured. The server
is up when it logs `The server is fired up and ready to roll!`. Check these
lines, in the order they appear (the log's GB are GiB):

| Log line | What to check |
|:---|:---|
| `Setting KV cache dtype to fp8_e4m3 for Kimi-K3.1.` | the KV cache is FP8; see section 5 |
| `Load weight begin. avail mem=...` | about 250 GB on an idle MI325X |
| `Load weight end. ... mem usage=...` | weights per GPU; expect about 195 GB |
| `Mamba Cache is allocated. ... conv_state size: ..., ssm_state size: ...` | the KDA state pool; about 0.3 GB and 7.6 GB for the launcher's 150 slots |
| `KV Cache is allocated. dtype: torch.float8_e4m3fnuz, #tokens: ...` | the token capacity of the KV cache |
| `KDA kernel dispatcher: decode=TritonKDAKernel, ...` | KDA runs the Triton kernels |
| `[dense-decode] DSA dual-graph enabled` | DSA decode has its dense and its sparse graph |
| `[aiter] [fused_moe] using pyhip a8w4_moe '...' for ('gfx942', 3584, 384, 896, 16, 'situv2')` | W4A8 experts on AITER's pyhip backend. Once per rank for each kernel config, at the first expert call that uses it |
| `[aiter] import [module_deepgemm_opus] under ...` | the BF16 GEMM rows for this model are in use: AITER loaded the kernels they name |
| `Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 50], ... mem usage=...` | the decode graphs for up to 50 running requests, and the memory they took |
| `max_total_num_tokens=..., max_running_requests=50, context_len=1048576, ...` | the KV cache capacity in tokens against the context length, and the limit on running requests; see the memory budget below |

With `AITER_USE_PYHIP_A8W4_MOE=0` that line is absent and AITER names its own
expert kernels, once per padded token count:

| Log line | What to check |
|:---|:---|
| `using 2stage (kernelName1='flydsl_moe1_afp8_wfp4_bf16_..._g942...'` | W4A8 experts on the tuned FlyDSL kernels |
| `using 1stage (kernelName1='...pertokenMXfp4Fp8_g1u1_novs_situv2_32x192E'` | W4A8 experts on the assembly kernel; appears with the first prefill of more than 512 tokens |

Expert lines that name other kernels mean W4A8 is not in use. A line
`no tuned FlyDSL config for ('gfx942', 304, ..., 3584, 384, 896, 16, ...)` means
AITER did not find its tuned configs for the TP8 shard shape.

AITER also logs `not found tuned config in ..., will use default config!` for
every BF16 GEMM shape it has no row for, which is most of them and is
expected. With the rows SGLang adds for this model no such line names `N:7168, K:3584`
or `N:7168, K:1536` up to `M:16`, `N:2112, K:7168` up to `M:8`,
`N:4096, K:1536` up to `M:32` or `N:2304, K:1536` up to `M:50`.

With the server up, `utils/smoke_test.py` and `utils/check_prefill_decode.py`
check it; the head of each file says how to run it.

### Memory budget

These figures are estimates for the first 8-GPU run. They come from the
checkpoint layout and from layer-truncated runs; none has been measured at
TP8.

| Per GPU | GB |
|:---|---:|
| Free on an idle MI325X | 250.6 |
| Weights | 195 |
| Kept outside weights and pools by `--mem-fraction-static 0.85` | 37.7 |
| Left for the pools | 18 |
| KDA state pool, 150 slots | 7.9 |
| KV cache | 10 |

The weights are more than the checkpoint size divided by 8 (182 GB). Every rank
holds 13.5 GB in full: the vision tower, and each layer's router and the two
projections around its experts. The W4A8 weight layout of the pyhip backend
adds about 2 GB: it keeps an exponent per output channel beside the weights,
1.4 GB over the 92 layers, and its preparation leaves about 0.4 GB held when
the pools are sized. AITER's own W4A8 layout adds nothing
([enablement record](kimi-k3.1-pro-enablement.md), section 3.6).

The KV cache costs 17 KB per token, 708 bytes for each of the 24 DSA layers. So
10 GB is about 0.63 M tokens, shared by all requests and the prefix cache, and
less than the model's 1,048,576-token context. Read the real figure from
`max_total_num_tokens`. To get more, raise the fraction through `EXTRA_ARGS`:
each 0.01 moves 2.5 GB, about 0.16 M tokens, from the room kept for activations
and graphs to the KV cache. `--mem-fraction-static 0.90` would give about 1.4 M
tokens and keep 25 GB outside; it has not been tried.

How much of the 37.7 GB kept outside is used was measured on layer-truncated
servers. The decode graphs for batches up to 50 took 0.82 GB per GPU, against
0.29 GB for batches up to 4, and the same at 12 and at 24 layers. With 64 long
prompts sent at once and 50 of them running, 17 to 20 GB of that room were
still free at the peak; with 4 running, 22 GB.

## 4. Speculative decoding

Not run on gfx942. Kimi-K3.1-Pro has no NextN layer, so SGLang serves it with
DFLASH and a separate draft model, `RadixArk/Kimi-K3.1-Dflash2-Preview` (BF16,
2.78 B parameters, about 5.6 GB). The draft is not part of the
`/models/Kimi-K3.1-Pro` checkpoint; SGLang downloads it from Hugging Face, or
takes a local path. The cookbook's flags for AMD, to pass through `EXTRA_ARGS`:

```bash
--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Kimi-K3.1-Dflash2-Preview --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype fp8_e4m3 --speculative-draft-attention-backend triton --enable-linear-replayssm-spec --speculative-use-block-verification
```

The cookbook verified these on MI350X and MI355X.

## 5. Notes

### What runs on gfx942

| Part | Kernels | Server log |
|:---|:---|:---|
| KDA (69 layers) | Triton; the Gluon KDA kernels are for gfx950 and gfx1250 | `KDA kernel dispatcher: decode=TritonKDAKernel, ...` |
| Gated DSA (24 layers) | Triton sparse MLA, a dense and a sparse decode graph; the indexer scores of a prefill on AITER's FlyDSL kernel | `[dense-decode] DSA dual-graph enabled` |
| Routed experts | AITER `fused_moe`, on its pyhip backend or on its own kernels; see section 3 | `[fused_moe] using pyhip a8w4_moe ...`, or `flydsl_moe1_...` |
| BF16 GEMMs | hipBLASLt; AITER's opus kernels for five shapes at decode batch sizes | `[aiter] import [module_deepgemm_opus]` |
| All-reduce | AITER for buffers up to 64 MiB, RCCL above | `[AR] Using AiterCustomAllreduce (AMD default)` |

### KV cache dtype

The KV cache of the DSA layers is FP8, and it is not a choice. For Kimi-K3.1
SGLang turns `--kv-cache-dtype auto` into `fp8_e4m3` and rejects any other
value, because the model's reference cache format is FP8. That is why neither
the cookbook nor the launcher passes the flag. On ROCm the tensor dtype is
`torch.float8_e4m3fnuz`, and the Triton kernels dequantize the rows to BF16 for
the dot products. The KDA layers keep no KV cache: their recurrent state is a
separate FP32 pool, sized by `--max-mamba-cache-size`.

### Limits

- TP only. EP is not available for this model on gfx942; this is from reading
  the code, EP has not been run. AITER's kernels for W4A16 experts refuse an
  expert mask, its tuned gfx942 W4A8 configs are for the TP shard shapes, and
  its pyhip backend serves TP ranks only: with EP, AITER logs
  `AITER_USE_PYHIP_A8W4_MOE=1 is ignored` and keeps its own kernels.
- W4A8 is enabled on MI325X only; AITER leaves its gfx942 W4A8 kernels off on
  MI300X. An MI300X also has too little memory for the full model at TP8.
- `/v1/responses` is disabled in this install. `pyproject_other.toml` pins
  openai 2.6.1, which lacks a type that endpoint imports. Chat and completions
  are not affected.
- SGLang v1.0.0 pins an older AITER in its Dockerfile. This guide was checked
  with the AITER fork branch, which is `v0.1.31.post1` plus the pyhip backend.

### Troubleshooting

- `No module named sglang.launch_server`, or an `aiter` without its functions:
  Python was started with `-c` or `-m` in `/workspace`. sglang and aiter are
  editable installs behind an import hook, and Python prefers a folder named
  `sglang` or `aiter` in the current directory, which there is the clone.
- `Using the Python TreeCore: the Rust TreeCore toolchain is unavailable` at
  the first start: from a source checkout SGLang fetches the Rust toolchain
  that `rust/rust-toolchain.toml` pins and builds its radix tree when a server
  first needs it. The TP ranks that find the toolchain not ready run the same
  prefix cache in Python for that run. From the second start every rank logs
  `Tree Core: RustUnifiedTreeCore`, so restart once before taking measurements.
- AITER compiles each kernel module on first use, keeps it in `aiter/jit/` and
  does not rebuild a module that is already there. After moving a checkout
  that has builds to another AITER version, delete them:
  `rm -rf /workspace/aiter/aiter/jit/build /workspace/aiter/aiter/jit/*.so`.
- `cannot import name 'shuffle_moe_a8w4_gfx942' from 'aiter.ops.shuffle'` at
  the end of the weight load: the installed AITER is not the fork branch.
  SGLang hands the W4A8 experts to that AITER function to lay them out.
- `AITER_USE_PYHIP_A8W4_MOE=1 is ignored, the experts keep AITER's own a8w4
  kernels: ...`: AITER could not use its pyhip backend and names the reason.
  The server runs, on AITER's own kernels. For `pyhip is not importable`
  repeat the AITER install, which brings pyhip. `expert parallelism is not
  served` means the server was started with EP, which this guide does not
  cover.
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
