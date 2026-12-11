# Kimi-K3.1-Pro 在 MI325X（gfx942）上的使能记录

为了在 8 张 AMD Instinct MI325X（gfx942）上以 TP8 部署
`moonshotai/Kimi-K3.1-Pro` 所做的工作：一层里每个部分跑哪些 kernel，在哪个仓库
改了什么、为什么改，以及测到了什么。
[评测指南](kimi-k3.1-pro-evaluation-guide.md)是部署的操作步骤；本文记录这些选择
背后的依据。

代码：

| 仓库 | 版本 | 改动 |
|:---|:---|:---|
| [sglang](https://github.com/Richardyu114/sglang) | 分支 `kimi-k31-pro-gfx942`，基于 `v1.0.0` | `mxfp4.py`：gfx942 kernel 读取的专家权重布局、MI325X 上的 W4A8 专家；W4A8 的权重布局由 AITER 的 `shuffle_moe_a8w4_gfx942` 给出，SGLang 里没有 pyhip。`dsa_indexer.py`、`dsa_indexer_hip.py`：prefill 的 DSA indexer 打分改用 AITER 的 FlyDSL kernel（5.1 节）；打分和 top-k 按行拆分到各个 rank，`distributed/bootstrap_rocm.py` 是它需要的显存预留（5.5 节）。`kimi_k3.py`、`kimi_k3_amd/moe.py`、`layer_boundary/residual/attn_bank.py`：长 prefill 的 latent 上投影拆分到各个 rank，2048 到 4095 个 token 的调用按列，4096 个及以上按行（第 7 节）。`kimi_k3_amd/kimi_k31_bf16_tuned_gemm.csv`：decode batch 大小下五个 BF16 GEMM 在 MI325X 上的 kernel 行；`kimi_k3_amd/env_defaults.py`、`arg_groups/model_hook.py`：在 gfx942 上也把这张表交给 AITER（第 6 节）。以及本目录 |
| [aiter](https://github.com/Richardyu114/aiter) | 分支 `kimi-k31-pro-gfx942`，基于 `v0.1.31.post1` | 把 pyhip 接成 gfx942 上 W4A8 专家的第二个 kernel 后端：安装依赖、加载时的权重布局入口、`fused_moe` 里的分发（3.3 节） |
| [pyhip](https://github.com/Richardyu114/pyhip) | 分支 `kimi-k31-pro-gfx942`，基于 `tingqli/pyhip` `xiaomi-355-opt` 的 `05142fb` | 它的 `a8w4` MoE kernel 支持本模型的分片宽度（3.3 节）。由 AITER 作为依赖安装，和 FlyDSL 一样 |

下面的 kernel 数字都是 2026-12-07 到 2026-12-10 在一台空闲节点的一张 MI325X 上测的，
环境是 ROCm 10.0.0、torch 2.11.0+rocm10.0.0 和 FlyDSL 0.5.5。写明来自裁剪 server 的
数字是下表第三行那个 server 的读数。

这些数字是什么、不是什么：

| 层级 | 状态 |
|:---|:---|
| 单卡上、一个 TP8 rank 形状下的 kernel | 已测量；第 3 到 8 节 |
| 单卡上 SGLang 的路由专家层，每种专家模式 | 已检查；3.7 节 |
| SGLang 的改动在运行中的 server 里 | 每项改动都在一个裁剪过的 server 里跑过：只保留模型的前 12 层（5.5 节和 7.2 节是前 48 层），只用一部分 GPU。它能启动并生成（`smoke_test.py`），并通过 `check_logprobs.py` 和 `check_prefill_decode.py`。这个 server 不是实际部署：它的一个 rank 持有每个被拆分维度的八分之一以上，所以它覆盖的是 SGLang 的代码路径，而不是 TP8 rank 形状下的 kernel（第 6 节的五个 GEMM 形状它只有三个）。本文用到它的读数只有两处，都写明了：5.5 节的显存，和 7.2 节两种尾段的对照（TTFT 的相对差，以及一份 trace 里 collective 的耗时）。7.2 节另有一组在它用的那几张 GPU 之间、server 之外测的 all-gather 计时 |
| 8 卡上的完整模型 | 跑过，结果在评测指南里：加载和显存、多模态检查、GPQA-Diamond，以及性能测试的全部 36 组。本文没有任何一项是 serving 层面的测量 |

本文用到的脚本在本目录的 `utils/` 下，每个文件的开头写了用法。命令都从本目录
运行：

| 脚本 | 用在哪里 |
|:---|:---|
| `bench_moe_modes.py` | 3.4 节：三种专家模式的 kernel 耗时 |
| `check_moe_layer.py` | 3.7 节：SGLang 的路由专家层对照 torch 参考实现 |
| `test_aiter_moe_k31.py` | `check_moe_layer.py` 用它的参考实现；单独运行时，它把 SGLang 的权重准备抄在脚本里，直接调用 `aiter.fused_moe` |
| `bench_mqa_logits.py` | 5.1 节：indexer 打分的两个 kernel |
| `bench_gemm_cold.py` | 第 6 节：冷权重上的 BF16 GEMM 计时 |
| `check_gemm_graph.py` | 第 6 节：BF16 GEMM 的 kernel 行在 CUDA graph 重放下的检查 |
| `bench_colsplit_tail.py` | 7.1 节：latent 上投影不拆和按列拆分的尾段 |
| `bench_rowshard_tail.py` | 7.2 节：按行分片的读取和尾段，对照按列拆分 |
| `bench_prefill_chunk.py` | 8.1 节：一个 prefill chunk 的 BF16 GEMM 和 KDA |
| `smoke_test.py`、`check_prefill_decode.py`、`check_logprobs.py` | 对运行中的 server 的检查，上表里的裁剪 server 用的就是它们 |

3.3 节的入口开销、3.5 和 3.6 节、5.2 到 5.4 节和 6.3 节的测量脚本不在仓库里；
5.5 节和 7.2 节在裁剪 server 上开关两条路径用的 hook 和发请求的脚本也不在，
7.2 节经 SGLang 给两种 all-gather 计时的脚本同样不在。
第 6 节的 tuner 是 AITER 自己的 `csrc/gemm_a16w16/gemm_a16w16_tune.py`。

## 1. 模型和 TP8 rank 的形状

来自 checkpoint 的 `config.json`：

| | |
|:---|:---|
| 层数 | 93。第 0 层是 dense MLP；其余 92 层有路由专家。69 层的注意力是 KDA，24 层是带门控的 DSA（稀疏 MLA）：第 4、8、...、92 层 |
| Hidden size | 7168 |
| KDA | 96 个 head x 128；4 个 token 的短卷积；每个 head 一个 128 x 128 的 FP32 递归状态 |
| DSA | 96 个 head；`q_lora_rank` 1536，`kv_lora_rank` 512，每个 query head 有 128 维 content 和 64 维 RoPE，value head 128；一个 32 个 head x 128 的 indexer 选出一个 token 要关注的 2048 个缓存位置；一个输出门 |
| MoE | 896 个路由专家，每个 token 选 16 个，sigmoid router，权重重新归一化；2 个共享专家。路由专家工作在 3584 维的 latent 空间里：前面是一个下投影，后面是一个 RMSNorm 和一个上投影。每个专家的中间维度是 3072 |
| 激活函数 | SiTU v2，beta 4.0，linear beta 25.0 |
| 量化 | 只有路由专家：MXFP4 权重（4 bit 元素，每 32 个元素一个 2 的幂 scale），训练时用 MXFP8 激活。其余都是 BF16 |
| KV cache | FP8；SGLang 对这个模型不接受其他 dtype |
| 上下文、词表 | 1,048,576 个 token；163,840 |
| Checkpoint | 1454 GiB |

TP8 的一个 rank 持有每个被拆分维度的八分之一：

| 部分 | 一个 rank 上 |
|:---|:---|
| 路由专家，gate 和 up | `[896, 768, 3584]`，打包存储为 `[896, 768, 1792]` 字节 |
| 路由专家，down | `[896, 3584, 384]`，打包存储为 `[896, 3584, 192]` 字节 |
| 共享专家 | 2 个共享专家在 checkpoint 里是一个 MLP：gate、up 各 `[6144, 7168]`，down `[7168, 6144]`。一个 rank 上是 gate 和 up `[1536, 7168]`，down `[7168, 768]` |
| 注意力 head | 12 |
| Router、latent 下投影和上投影、indexer | 完整的，每个 rank 都有 |

专家分片宽 384 个通道，不是 256 的倍数。`SGLANG_AITER_K3_OPT=1` 让 SGLang 把它
补齐到 128 的倍数，所以仍然是 384。如果补齐到 512，专家会多占三分之一的显存，
每张 GPU 的权重约 250 GB 而不是 194 GB，和各种 cache 放在一起就放不下了。所以
下面两套 W4A8 kernel 都必须原样跑 384。

## 2. 一层里跑什么

`T` 是一次调用的 token 数：decode 的 batch，或者最多 16384 个 token 的一个
prefill chunk。形状都是一个 TP8 rank 的。kernel 名是 torch profiler 在 serving
路径上显示的名字；分支切换到的那些 kernel（第 5、6 节）用的是 kernel 构建时的
名字。

### 一层的 MoE 部分

| 步骤 | 计算 | Kernel | 精度 |
|:---|:---|:---|:---|
| 输入 | `[T, 7168]`：all-reduce 之后的注意力输出，再经过残差相加、attention-residual 聚合和 RMSNorm | Triton `_agg_kernel` | BF16 |
| 前置 GEMM | `[T, 7168]` 乘一个合并的 `[6016, 7168]` 权重；输出按列切成三块：共享专家的 gate 和 up 两半（各 `[T, 768]`，合起来 `[T, 1536]`）、router logits `[T, 896]` 和 latent 输入 `[T, 3584]` | hipBLASLt | BF16 |
| 共享专家 | gate 半边过 SiTU 后乘 up 半边，`[T, 768]`；再乘 `[7168, 768]`，得到本 rank 的部分和 `[T, 7168]` | `sglang::situ_and_mul_kernel`；hipBLASLt | BF16 |
| 路由 | logits 转 FP32，sigmoid 加 bias，取 top 16，重新归一化：权重和 id `[T, 16]` | `aiter::topk_reg_kernel` | FP32 |
| 路由专家 | 按专家给 token 排序，把 latent 输入量化成 FP8，带 SiTU 的 gate/up GEMM，down GEMM，对 16 个专家加权求和：部分和 `[T, 3584]` | 第 3 节 | W4A8 |
| All-reduce | latent 和共享两个部分和合在一次调用里，一个 `T x 10752` 个值的扁平 buffer | AITER；buffer 超过 64 MiB 时用 RCCL | BF16 |
| Latent norm、上投影 | 对 `[T, 3584]` 做 RMSNorm；乘 `[7168, 3584]`，得到 `[T, 7168]` | `aiter::add_rmsnorm_quant_kernel`；8 个 token 以内用 AITER opus，以上用 hipBLASLt | BF16 |
| 合并 | 上投影后的路由输出 + 共享输出 + 残差流 | `sglang::add3_kernel` | BF16 |

前置 GEMM 取代了读同一个输入的三个 GEMM：共享专家的 gate/up 投影、router gate
和 latent 下投影。这里的 gate/up 是共享专家自己的，和路由专家的 gate/up（第 3 节）
不是一回事。2 个共享专家在 checkpoint 里就是一个带 SiTU 的 MLP，中间维度是
2 x 3072 = 6144：两个专家读同一个输入、输出相加，等于把它们的通道并排放进一个
MLP。它的输入投影输出 gate 和 up 两半，一个 rank 持有两半各八分之一，
768 + 768 = 1536 行。所以表里“共享专家”那一行算的是两个专家合在一起的 6144 个
通道里本 rank 的 768 个，8 个 rank 的部分和相加之后才是两个共享专家的完整输出。
router 和 latent 下投影的行在每个 rank 上都是完整的。

这张表是每次调用少于 2048 个 token 时的流程。2048 到 4095 个 token 的调用，最后
三行变成两次 all-reduce、中间夹着上投影，每个 rank 只算上投影八分之一的列。4096 个
token 及以上的调用，“输入”那一行和最后三行只在本 rank 八分之一的行上算，all-reduce
换成 reduce-scatter 和 all-gather。两者都在第 7 节，那里有各种流程的图。

### 哪些被量化

只有路由专家。checkpoint 的 `quantization_config` 把其余部分列在 `ignore` 下
（`shared_experts`、`block_sparse_moe.gate`、`routed_expert_(up|down)_proj`、
`self_attn`、第 0 层的 MLP、`lm_head`、视觉模块），所以这些权重是 BF16，按 BF16
GEMM 运行。模型线性层的 BF16 GEMM 走 AITER 的 `tuned_gemm`。AITER 在这张 GPU 上
没有这些形状的行，于是交给 torch，也就是 hipBLASLt；其中五个在 decode batch
大小下由 SGLang 分支提供了行（第 6 节），下面的表里把它们写作“AITER opus”。
SGLang 自己构造的合并 GEMM，即 MoE 前置 GEMM 和共享专家的下投影，直接调用
torch。

### KDA 层（93 层中的 69 层）

| 步骤 | 形状 | Prefill | Decode |
|:---|:---|:---|:---|
| 输入投影，q、k、v 和 g 合并 | `[T, 7168]` 乘 `[6144, 7168]`：q、k、v 各 12 个 head x 128，g `[T, 1536]` | hipBLASLt | hipBLASLt |
| 门控投影 | `f_a` 和 `b` 合并：`[T, 7168]` 到 `[T, 144]`；`f_b`：`[T, 128]` 到 `[T, 1536]` | hipBLASLt | hipBLASLt |
| 短卷积，kernel 大小 4 | q、k、v `[T, 4608]`；状态 `[slots, 3, 4608]` | Triton `_causal_conv1d_fwd_kernel` | Triton `_causal_conv1d_update_kernel` |
| Delta rule | 递归状态 `[slots, 12, 128, 128]`，FP32 | `chunk_kda` 的 Triton kernel | Triton `fused_sigmoid_gating_delta_rule_update_kernel` |
| 带门控的输出 norm | `[T, 12, 128]` | Triton `layer_norm_gated_fwd_kernel` | 相同 |
| 输出投影 | `[T, 1536]` 乘 `[7168, 1536]`，然后 all-reduce | hipBLASLt | 8 个 token 以内用 AITER opus |

prefill 时 `chunk_kda` 依次是：`l2norm_fwd_kernel` 两次、
`kda_gate_chunk_cumsum_vector_kernel`、`chunk_kda_fwd_kernel_intra_sub_chunk`、
`chunk_kda_fwd_kernel_inter_solve_fused`、`_recompute_w_u_fwd_kernel`、
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`、`chunk_gla_fwd_kernel_o`。

### DSA 层（93 层中的 24 层）

| 步骤 | 形状 | Prefill | Decode |
|:---|:---|:---|:---|
| q、kv 和 rope 投影（合并）及 norm | `[T, 7168]` 到 `[T, 2112]`：q 1536、kv 512、rope 64 | hipBLASLt；`aiter::fused_qk_rmsnorm_kernel` | 8 个 token 以内用 AITER opus；`aiter::fused_qk_rmsnorm_kernel` |
| q 上投影 | `[T, 1536]` 到 `[T, 2304]`，12 个 head x 192 | hipBLASLt | 8 个 token 以内用 AITER opus |
| Indexer key | `[T, 7168]` 到 `[T, 128]`，FP32 的 LayerNorm，以 FP8 存入 index cache | hipBLASLt；torch LayerNorm；`aiter::indexer_k_quant_and_cache` | GEMM 用 `aiter::wv_splitk_small_fp16_bf16_kernel`，其余相同 |
| Indexer 打分，仅当缓存 token 超过 2048 个 | query `[T, 1536]` 到 `[T, 4096]`，32 个 head x 128，量化成 FP8；head 权重 `[T, 7168]` 到 `[T, 32]`；logits `[T, cached tokens]` | hipBLASLt 两次；TileLang `act_quant_kernel`；`aiter::cp_gather_indexer_k_quant_cache_kernel`；FlyDSL `fp8_mqa_logits_H32_D128_bkv128_mfma_r<R>_w<W>_nocl_flydsl`（5.1 节） | 8 个 token 以内用 AITER opus，以及 `aiter::wv_splitk_small_fp16_bf16_kernel`；TileLang `act_quant_kernel`；Triton `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` |
| Top-k | 得分最高的 2048 个位置，以 cache 下标表示，`[T, 2048]` | `sgl::dsa_topk::coop_topk_kernel` | decode graph 下的 `coop_mb_hist0`、`coop_mb_hist1`、`coop_mb_scatter`、`coop_mb_refine` |
| q absorb、KV 存储 | `[12, T, 128]` 与 `[12, 128, 512]` 的 `bmm`；新的 KV 行以 FP8 写入 | hipBLASLt；Triton `set_mla_kv_buffer_fp8_quant_kernel` | 相同 |
| 稀疏 MLA 注意力 | 每个 token 最多关注 2048 个缓存位置 | 每次调用超过 304 个 token 时用 Triton `_sparse_mla_fwd_split_dim_kernel`（5.3 节） | Triton `_sparse_mla_split_k_kernel`，然后 `_sparse_mla_reduce_kernel` |
| v absorb | `[12, T, 512]` 与 `[12, 512, 128]` 的 `bmm` | hipBLASLt | hipBLASLt |
| 输出门和投影 | 门 `[T, 7168]` 到 `[T, 1536]`；投影 `[T, 1536]` 到 `[T, 7168]`，然后 all-reduce | hipBLASLt；`sglang::mla_output_gate_kernel`；hipBLASLt | 相同 |

缓存 token 不超过 2048 个时，indexer 只计算并存储它的 key，top-k kernel 把所有
位置都填进 index 表。decode 对这两种情况各有一个 CUDA graph（server 日志里的
`DSA dual-graph enabled`）。

## 3. 路由专家：W4A8

### 3.1 一个开关后面的两套 kernel

路由专家按 W4A8 运行：MXFP4 权重按存储的原样使用，激活是 8 bit，模型训练时用的
也是这个。`AITER_SITUV2_A8W4=1` 选择这种模式；它是 cookbook 给 MI350X 和 MI355X
的开关，SGLang 分支让它在 MI325X 上也能用。有两套 kernel 可以承担：

| | AITER `a8w4` | pyhip `a8w4` |
|:---|:---|:---|
| 选择方式 | `AITER_USE_PYHIP_A8W4_MOE=0`，AITER 的默认值 | `AITER_USE_PYHIP_A8W4_MOE=1` |
| Kernel | 每次调用 512 个 token 以内是两个 FlyDSL stage，以上是一个汇编 kernel；从 AITER 的调优 CSV 里选 | 两个 FlyDSL kernel（`tp2k`）或一个融合的 FlyDSL kernel（`tp1k`）；从该包自己的调优 CSV 里选 |
| 激活 | 专家的输入取 MXFP8 的值；down GEMM 的输入在每次调用 512 个 token 以内是 BF16，以上是 FP8 | 两个 GEMM 的输入都是 FP8 加 FP32 scale，一个是每个 token 行一个 scale，一个是每行每 128 列一个 scale（3.3 和 3.5 节） |
| 入口 | `aiter.fused_moe` | `aiter.fused_moe`，它按权重的布局把调用交给 AITER 的 pyhip 后端（`aiter/ops/pyhip/moe_a8w4.py`） |
| 专家权重 | AITER 给它的 gfx942 W4A8 stage 1 用的布局 | 加载时改写成只有这套 kernel 能读的布局，每层每个 rank 大 15 MB（3.6 节） |
| 依赖 | AITER | AITER；pyhip 是它的安装依赖，和 FlyDSL 一样 |

- 两套 kernel 都在 AITER 后面，SGLang 里没有 pyhip：加载时它调用 AITER 的
  `shuffle_moe_a8w4_gfx942` 拿到专家权重的布局，每次前向调用 `aiter.fused_moe`。
  开关是 AITER 的环境变量，由 AITER 在加载权重时读取。
- `launch_tp8_server.sh` 会设置 `AITER_USE_PYHIP_A8W4_MOE=1`，除非该变量已经设置。
  AITER 自己的默认值是 0，所以用其他方式启动的 server 跑的是 AITER 自己的
  kernel。
- 权重在加载时按一套 kernel 重排，两种布局同时放不进显存。所以这个选择是每次
  启动 server 定一次，而不是每次调用定一次：开了 pyhip 之后，AITER 更快的那些
  调用大小也由 pyhip 的 kernel 来跑。
- 两套都需要 MI325X。AITER 只在这个型号上启用它的 gfx942 W4A8 kernel，在其他
  型号上 SGLang 会给出警告并回退到 W4A16（第 4 节）；专家不按 W4A8 运行时，
  这个开关不起作用。
- 开了开关而 pyhip 的 kernel 用不了时，server 照常启动，跑 AITER 自己的
  kernel：没装 pyhip、它的 kernel 不支持这个专家形状，或者这一层是 expert
  parallelism（EP）的一个 rank 时，AITER 在加载时给出警告
  `AITER_USE_PYHIP_A8W4_MOE=1 is ignored, the experts keep AITER's own a8w4 kernels: ...`，
  权重保持 AITER 的布局。pyhip 后端只接了给 TP rank 的入口，EP 没有接，也没有
  跑过。
- 权重一旦按 pyhip 的布局重排，就没有回退：AITER 自己的 kernel 读不了这种
  布局，所以 pyhip 的 kernel 不支持的调用会以 `NotImplementedError` 报错，而
  不是静默换一条路径（3.3 节）。

两套都不直接乘 OCP MXFP8 的字节。gfx942 的 FP8 矩阵指令接受的是 E4M3 FNUZ
元素，最大值 240，而不是 MXFP8 用的 OCP E4M3，最大值 448。每个 OCP E4M3 值都是
某个 E4M3 FNUZ 值的一半，所以把 scale 取大一个 2 的幂，FNUZ 就能表示同一组值，
另外多出 +-240。下文的“MXFP8”指的就是这组值，以 E4M3 FNUZ 存放。

### 3.2 AITER 的 W4A8 kernel：如何选择和调优

`aiter.fused_moe` 在它的调优行里查这次调用。key 是 GPU（`gfx942`，304 个
compute unit）、向上取整到 2 的幂的 token 数、分片形状（3584、384、896 个专家、
top 16）、激活函数和各个 dtype。本模型的行在
`aiter/configs/model_configs/kimik3_a8w4_tuned_fmoe.csv` 里，它自带宽度 384 和
512（即 TP8 和 TP6）的 gfx942 行：

| 每次调用的 token 数 | Stage 1 | Stage 2 |
|:---|:---|:---|
| 1 | `flydsl_moe1_afp8_wfp4_bf16_t16x32x256_g942_kw2_qi` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2` |
| 2 | `flydsl_moe1_afp8_wfp4_bf16_t16x32x256_g942_kw2_qi` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_persist` |
| 3 到 4 | `flydsl_moe1_afp8_wfp4_bf16_t16x32x128_g942_kw2_qi` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_xcd4` |
| 5 到 8 | `flydsl_moe1_afp8_wfp4_bf16_t16x64x128_g942_qi` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_xcd4` |
| 9 到 32 | `flydsl_moe1_afp8_wfp4_bf16_t16x64x128_g942_kw2` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_xcd4_persist` |
| 33 到 64 | `flydsl_moe1_afp8_wfp4_bf16_t16x64x128_g942_kw2` | `flydsl_moe2_abf16_wfp4_bf16_t16x128x128_atomic_persist` |
| 65 到 128 | `flydsl_moe1_afp8_wfp4_bf16_t16x128x256_g942` | `flydsl_moe2_abf16_wfp4_bf16_t16x128x128_atomic_persist` |
| 129 到 256 | `flydsl_moe1_afp8_wfp4_bf16_t16x128x128_g942_kw2` | `flydsl_moe2_abf16_wfp4_bf16_t16x128x128_atomic_persist` |
| 257 到 512 | `flydsl_moe1_afp8_wfp4_bf16_t16x128x128_g942_kw2` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_xcd4_persist` |
| 513 及以上 | `fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x192`，汇编，两个 stage 在一个 kernel 里（行里 `run_1stage=1`） | 无 |

- `t` 后面的三个数是 tile 大小：每个专家块的行数，然后是 N 和 K 方向的 tile。
- 带 `_qi` 的 stage 1 自己量化输入。其他行会先在前面启动 AITER 的量化 kernel
  （`aiter::dynamic_per_group_scaled_quant`）。
- 日志对每个补齐后的 token 数只报一次选择：
  `[fused_moe] using 2stage (kernelName1='flydsl_moe1_afp8_wfp4_bf16_..._g942...'`
  或 `using 1stage (kernelName1='...pertokenMXfp4Fp8_g1u1_novs_situv2_32x192E'`。
  出现 `no tuned FlyDSL config for ('gfx942', 304, ...)` 说明没找到这些行。

要调优一个形状，AITER 的 tuner 会给每一对候选 kernel 计时，并写出同样格式的行：

```bash
cd /workspace/aiter
cat > /tmp/kimi_tp8_untuned_fmoe.csv <<'EOF'
token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1
1,3584,384,896,16,ActivationType.Situv2,torch.bfloat16,torch.float8_e4m3fnuz,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0
EOF
HIP_VISIBLE_DEVICES=0 python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i /tmp/kimi_tp8_untuned_fmoe.csv -o /tmp/kimi_tp8_tuned_fmoe.csv --batch 1 -v
```

- 每个要调优的 token 数一行。`--batch 1` 让每个形状一完成就保存。不设
  `HIP_VISIBLE_DEVICES` 时 tuner 会铺到所有 GPU 上。
- 256 个 token 以内，一个形状在一张 GPU 上大约要 11 分钟（180 个候选 kernel），
  再往上更久。
- tuner 还会在 AITER 源码树里写一份逐候选的记录
  `aiter/configs/profile_fmoe.csv`。用完把它移走。
- AITER 读取 `aiter/configs/tuned_fmoe.csv` 以及 `aiter/configs/model_configs/`
  下每个 `*tuned_fmoe.csv` 里的调优行。在进程启动前设置
  `AITER_CONFIG_FMOE=<file>`，它就改读这个文件。

自带的行在本机上重新调优过，结论是保留：

- 512 个 token 以内，tuner 选出的 stage 1 tile 和自带的行相同，耗时与它们相差在
  2% 以内。
- 从 1024 个 token 起，tuner 复现不了自带的行：它不为 SiTU v2 生成 1-stage 汇编
  候选，所以结果是最好的一对 FlyDSL stage。这一对比自带行的汇编 kernel 慢，
  1024 个 token 时是 816 对 693 us，16384 个 token 时是 7968 对 6795 us。

所以对这个形状，自带的表就是 AITER 能给出的最好结果，3.4 节的对比用的也是它。

### 3.3 pyhip 的 `a8w4` kernel：改了什么、为什么改

[`contrib/flydsl/a8w4`](https://github.com/Richardyu114/pyhip/tree/kimi-k31-pro-gfx942/src/contrib/flydsl/a8w4)
是 pyhip 里一个用 FlyDSL 为 MiMo-V2.6-Flash 写的 gfx942 W4A8 MoE kernel 包：
kernel、权重准备、一个 tuner 及其调优表、一个 torch 参考实现和测试。在上游，
它由 serving 框架直接调用，接受 256 的倍数的分片宽度。这里由 AITER 调用它
（见下文“AITER 如何调用它”），SGLang 不接触这个包。fork 分支改了这些，
kernel 的量化方式则保持上游的原样：

| 改动 | 位置 | 原因 |
|:---|:---|:---|
| 128 的奇数倍的分片宽度，例如 384 | `weights.py`、`_vendor/a8w4_ops.py`、`kernels/tp_gemm1.py`、`kernels/tp_gemm2.py`、`kernels/tp_fmoe.py`、`moe.py` | TP8 的分片宽 384。AITER 的 scale shuffle 把一行的 scale 组补齐到 8 的倍数，所以在 384 下 down 权重每行带 16 个组，其中 4 个是补齐的，而该包把它们当成 12 个来索引。在这样的宽度下，down GEMM 跑 128 宽的 K tile。 |
| 结果可以写进调用方的 buffer（`out=`） | `moe.py`、`kernels/ep_gemm.py`、`kernels/ep_small.py` | SGLang 把它的 all-reduce 要读的 buffer 交给这一层。会检查这个 buffer 的形状、dtype 以及是否与输入重叠。 |
| 四个权重张量自描述 | `weights.py`：`is_prepared`、`weight_dict` | 两个 scale 张量现在都以各自的逐通道指数结尾，所以准备好的权重正好是四个张量，可以作为 `aiter.fused_moe` 的 `w1, w2, w1_scale, w2_scale` 传递。 |
| 权重每次只准备几个专家 | `weights.py`：`_prepare`、`PREP_CHUNK_BYTES` | 这个变换要占用大约十倍于输入的临时显存，而 server 运行它时每一层的专家都已经在 GPU 上。对整个张量做时，一层的峰值比起始高 10.4 GiB；按 64 MiB 一块来做，峰值是 2.4 GiB，结果的字节相同（3.6 节）。 |
| 这个形状的调优行 | `configs/a8w4_moe_tuned.csv`，`tune.py` 里的 case `kimi-k3.1-pro-tp8` | 37 个 token 数，覆盖该包在这个形状下提供的全部 6 个配置。1 到 8 的每个数都有自己的一行，因为它们是 8 个并发请求时的 decode batch 大小。 |
| 测试 | `tests/test_a8w4_moe.py` | 384、调用方的 buffer、权重的往返和分块准备。单卡上 115 个通过，3 个跳过（3.7 节）。经由 `aiter.fused_moe` 的测试在 AITER 一侧。 |

fork 分支里没有为 AITER 写的集成代码：怎么调用这个包由 AITER 一侧决定。

**kernel 的量化方式**是上游的。两个 GEMM 的输入都是 FP8 加 FP32 scale，
MXFP4 权重在读取时解码成 FP8：

| 操作数 | 共用一个 scale 的值 | Scale |
|:---|:---|:---|
| 专家的输入 `x`，即 gate/up GEMM 的输入 | 一个 token 行，3584 个值 | FP32：该行的最大绝对值 / 240 |
| 激活函数的输出，即 down GEMM 的输入 | 一行里的 128 列 | FP32：该组的最大绝对值 / 240 |
| MXFP4 权重 | 32 个值，按存储的原样 | 存储的 2 的幂，表示成所在输出通道里最大的那个，加上在它之下最多 11 个 binade 的距离 |

两个激活 scale 都由每次调用的数据算出。两个 kernel 的配置（`tp2k`）和融合的配置
（`tp1k`）用的是同一条规则。两种组大小是由指令集和 kernel 划分工作的方式决定的：

- *`x` 每个 token 行一个 scale。* 这个 scale 是整个点积的一个因子，
  所以 gate/up kernel 沿 K 累加原始的 FP8 乘积，每个输出只乘一次，乘的是该行的
  scale 和该通道的权重因子。一行只量化一次，由 GEMM 前面的一个小 kernel 完成，
  再被它的全部 16 个专家读取。上游的 README 没有说 TP rank 为什么用行 scale，
  但它给出了另一种做法的代价：该包给 EP rank 用的入口也接受以 FP8 送入、
  每 128 列一个 scale 的 `x`，从 512 个 token 起这样的调用要多花
  3% 到 8% 的时间，因为 gate/up GEMM 在每个组的开头都要重新缩放。行 scale
  是为速度做的选择，这是本文对此的解读。
- *down GEMM 的输入每行每 128 列一个 scale。* 128 列是 gate/up GEMM 的
  一个 N tile，也就是一个 work group 的份额。这个 tile 取自己的
  输出在激活函数之后的最大值，并用这个 scale 把它们写成 FP8，所以两个 GEMM
  之间没有量化 kernel，也不用对中间结果再扫一遍；上游的 README 给的
  就是这个理由。down GEMM 把每个组的部分和乘上该组的 scale：它为每个组
  保留一个累加器，而融合的 kernel 在每个组的边界处对一个累加器重新缩放。384 的
  分片有 3 个组。
- *FP32，不是 2 的幂。* gfx942 没有接受 block scale 的矩阵指令，所以不管
  scale 取什么值，它都是对累加器的一次 FP32 乘法。最大绝对值 / 240 让每个组的
  最大元素正好落在最大的 FP8 值上。
- *量化算的是 `x × (1 / scale)`。* 倒数先算好，乘完再饱和到 +-240、取整成
  FP8 码；激活函数的输出先舍入成 BF16 再量化。BF16 只有 8 位尾数，
  `240 × x / 最大值` 经常正好落在两个 FP8 码的中点上，这些元素取哪个码由
  `1 / scale` 的舍入方向决定，同一行里方向一致，与 `x / scale` 再向偶数取整的
  结果不同。实测 16384 行随机 BF16 输入（每行 3584 个值）里，有 343 行、共
  10942 个码与 `x / scale` 的结果不同；按 `x × (1 / scale)` 算则逐位相同。
  单个元素的舍入误差大小不变；但要逐元素对照 kernel 的输出，参考实现必须用
  同样的算术，AITER 一侧的 op 测试就是这样做的（3.7 节）。
- *权重不重新量化。* 只要指数放得下，一个 E2M1 值乘一个 2 的幂就是一个 E4M3 值。
  加载时，该包取每个输出通道最大的 scale 码，把每个组的 scale 字节改写成
  它在这个最大值之下的距离，以 binade 计，上限为 11。在 kernel 里，
  这个字节选出一张 8 字节的表，每 4 个元素做一次字节置换，把每个 4 bit 元素变成
  它的值乘 2^(5 - 距离) 所对应的 FP8 字节。通道的因子 2^(最大码 - 132)
  在 K 循环之后以 FP32 乘上，和激活 scale 一起。乘出来的就是存储的权重的乘积。
  比所在通道的最大值低 11 个 binade 以上的组会被读成零；这个 checkpoint 里最大的
  距离是 4。

这不是 MXFP8，后者是每 32 个值一个 2 的幂 scale。它是
[humming](https://github.com/vllm-project/humming)（vLLM 用来跑 MXFP4 专家的
kernel 库）在 NVIDIA Hopper 上的方案，Hopper 的 FP8 矩阵指令同样不接受
block scale：

| | gfx942 上的 pyhip `a8w4` | Hopper（SM90）上的 humming |
|:---|:---|:---|
| 激活元素 | E4M3 FNUZ，最大值 240 | E4M3，最大值 448 |
| 激活 scale | FP32：该组的最大绝对值 / 240 | FP32：该组的最大绝对值 / 448 |
| 激活分组 | `x` 是一个 token 行；down GEMM 的输入是一行里的 128 列 | humming 两种模式都有：一个 token 行，或一行里的一组列。对于带 MXFP8 激活的 checkpoint，用户没有指定激活方案时，vLLM 的默认是两个 GEMM 都用一行里的 128 列（“block FP8 (group 128)”） |
| Scale 在哪里乘 | 行 scale 每个输出乘一次，在 K 循环之后；128 列的 scale 乘在所在组的部分和上 | 相同 |
| MXFP4 权重 | 用一张字节表解码成 FP8，这张表把该组的 scale 表示成在所在输出通道最大值之下最多 11 个 binade 的距离；那个因子在 K 循环之后以 FP32 乘上 | 解码相同。距离是从该专家整个权重的最大 scale 往下算的，权重跨度超过 11 个 binade 时则从输出通道的最大 scale 往下算 |
| 往下超过 11 个 binade 的组 | 读成零 | 加载时舍入到范围内 |

出处是 humming `10eb58e` 的 `kernel/process_input/quantization.cuh`、
`datatype/dequant_fused.cuh` 和 `transform.py`，以及 vLLM `cf73bdab` 的
`fused_moe/oracle/mxfp4.py` 里的 `_humming_input_schema`。humming
只对 Blackwell 的 block-scaled 矩阵指令才有 2 的幂的激活 scale。vLLM
在那个默认值处的注释说，humming 的 Hopper W4A8 kernel 是针对 block FP8 激活
调优的。两个代码库都只是读过，没有运行：本文没有任何一项是在 Hopper 上测的。

所以与 Hopper 上的 vLLM 的差别在于专家输入的分组：
这里是每个 token 行一个 scale，那边是一行里每 128 列一个。3.5 节比较这两条规则。

MXFP8 的 scale 规则在这些 kernel 里测过，没有采用：分组不变，scale
取满足最大值 / scale <= 240 的最小的 2 的幂。这样 kernel 就在 MXFP8 的值上计算，
速度也一样（1 个 token 时 51.5 us 对 51.3，16384 个 token 时 3742 对 3738）。
它们的输出与 3.5 节的 MXFP8 参考相差在 1.4e-4 到 1.5e-4 以内，而上游的
规则与它相差 1.8e-3 到 2.1e-3。相对不做激活量化的结果，它并不更接近：
9.4e-4 到 1.1e-3，而上游的规则是 8.3e-4 到 1.0e-3；并且只有上游的
规则有第二个实现可以对照。模型的精度更偏向两者中的哪一个，要靠完整模型的
评测来回答（8.2 节）。

**AITER 如何调用它。** ROCm 的 kernel 在 SGLang 里都经由 AITER 调用，pyhip
也一样：它是 AITER 的一个 kernel 后端，和 FlyDSL 一样由 AITER 作为依赖安装，
SGLang 的代码和环境变量里都没有它。AITER 的 fork 分支为此改了这些：

| 改动 | 位置 | 说明 |
|:---|:---|:---|
| 安装依赖 | `setup.py`（`PYHIP_VERSION`，加进 `install_requires`）、`requirements.txt` | 安装 AITER 时从 pyhip 的 fork 分支装上这个包，声明的位置紧挨 FlyDSL 的依赖。pyhip 没有发布版本，所以写的是 git 分支。`README.md` 里有一小节说明。 |
| 后端模块 | `aiter/ops/pyhip/moe_a8w4.py` | 开关、专家形状的检查、权重重排、每次调用的检查、配置的查找，以及对 pyhip 的 `a8w4_moe` 的调用。pyhip 在第一次用到时才 import。 |
| 加载时的入口 | `aiter/ops/shuffle.py`：`shuffle_moe_a8w4_gfx942` | 框架把两个权重和两个 scale 交给它，并用 `is_ep` 说明这一层是不是 EP 的一个 rank，拿回将要运行的 kernel 所读的布局。输入是 AITER 的 MXFP4 预排 `shuffle_weight_a16w4` / `shuffle_scale_a16w4` 的结果：函数名里的 a16w4 指直接读这种布局的 a16w4 kernel，gfx942 的两种 W4A8 布局都是从它再排一次得到的。默认是 AITER 自己的布局；`AITER_USE_PYHIP_A8W4_MOE=1` 时是 pyhip 的。 |
| 前向的分发 | `aiter/fused_moe.py`：`_fused_moe_impl` 里的一个分支 | 权重是 pyhip 的布局时，这次调用交给后端；其他调用不变。 |
| 测试 | `op_tests/test_pyhip_moe_a8w4_gfx942.py` | 按 AITER 的 op 测试规范写：经由上面两个入口调用，与 torch 参考实现逐元素对比，最后输出汇总表（3.7 节）。 |

- 开关在加载时起作用。`AITER_USE_PYHIP_A8W4_MOE=1` 时
  `shuffle_moe_a8w4_gfx942` 把专家权重排成 pyhip 的布局；pyhip 没装、GPU 不是
  gfx942、它的 kernel 不支持这个专家形状，或者调用方以 `is_ep=True` 说明这一层
  是 EP 的一个 rank 时，给出警告并保持 AITER 的布局（3.1 节）。同一个原因每个
  进程只报一次。SGLang 传的是这一层的 `moe_ep_size > 1`。
- `fused_moe` 按权重认领调用，不看环境变量。pyhip 布局的 scale 是一维的 uint8
  张量，后端先看这一点，再由 pyhip 的 `is_prepared` 确认；其他调用到不了
  pyhip，也不会 import 它。
- 后端用 pyhip 的调优表为这个 token 数给出的配置执行调用，每个配置在日志里
  报一次：
  `[aiter] [fused_moe] using pyhip a8w4_moe 'tp2k bm32 g1bcm2 g2base' for ('gfx942', 3584, 384, 896, 16, 'situv2')`。
  结果写进 SGLang 以 `output` 传入的 buffer。
- 对 pyhip 布局的权重发起、而这些 kernel 又承担不了的调用会抛出
  `NotImplementedError`：带 `expert_mask` 的 EP 调用（加载时没有声明 `is_ep`
  才会走到这里）、`deterministic=True`、BF16 的激活
  dtype、bias、`doweight_stage1`、带 clamp 的 SiLU，以及 AITER 内部需要把两个
  stage 拆开的调用（FHMoE 的共享专家、stage-2 override）。AITER 自己的 kernel
  会把这些权重读错，所以不回退。
- decode 重放的是 CUDA graph，所以后端的 Python 代码只在捕获时运行。
  捕获期间 pyhip 会选对 graph 安全的配置。
- 入口上的 host 开销，eager 调用时才付：经由 `aiter.fused_moe` 调用 pyhip 的
  kernel，每次比直接调用 pyhip 的 `a8w4_moe` 多约 42 us（1 个 token 时 host
  时间 129.0 对 86.8 us，16384 个时 112.4 对 68.3），其中约 31 us 是 AITER
  自己的入口，约 10 us 是后端的检查和转换。AITER 自己的 kernel 在同一个入口上
  的 host 时间是 160 到 203 us。
- `AITER_MOEV2` 是 AITER 开发中的 MoE v2 分发的开关，不是另一套 kernel。它默认
  不设，不设时没有任何调用走 v2，所有调用都走原来的代码，这里的两套 W4A8
  kernel 都不受影响。打开它的情况这里没有适配，保持不设。

**调优表在这个形状下选什么**，来自
`python -m a8w4.tune show --act situv2 --case kimi-k3.1-pro-tp8`：

| 每次调用的 token 数 | 配置 | Kernel |
|:---|:---|:---|
| 1 到 12、17 到 768、1025 到 1280 | `tp2k bm32 g1bcm2 g2base`（2 个和 7 个 token 时是 `g1bcm1`） | 两个：gate/up GEMM，带 SiTU 和对其输出的 FP8 量化；down GEMM |
| 13 到 16、769 到 1024、1281 到 3072 | `tp1k bcm2 ks1` | 一个融合的 kernel |
| 3073 及以上 | `tp1k bcm1 ks1`（4097 到 6144 个 token 时是 `bcm2`） | 一个融合的 kernel |

一次调用用的是第一个不小于它自己 token 数的调优 token 数所在的行。
在 2、5、7、16 和 1024 个 token 处，最快的两个配置彼此相差在 0.5% 以内，
所以重新调优时在这些地方可能选到另一个。要重新调优，在一张空闲的 GPU 上，
从 pyhip 检出目录的 `src/contrib/flydsl` 下执行：

```bash
T="12 16 24 32 48 64 96 128 192 256 320 384 448 512 640 768 1024 1280 1536 2048 2560 3072 4096 6144 8192 12288 16384 24576 32768"
HIP_VISIBLE_DEVICES=0 python -m a8w4.tune tune --act situv2 --case kimi-k3.1-pro-tp8 --rounds 5 -t 1 2 3 4 5 6 7 8 $T --out /tmp/situv2_kimi-k3.1-pro-tp8.csv
python -m a8w4.tune merge /tmp/situv2_kimi-k3.1-pro-tp8.csv
```

FlyDSL 把 kernel 构建好之后，这大约需要 2 分钟。细节见该包的
`configs/README.md`。

### 3.4 Kernel 耗时

`bench_moe_modes.py` 按 SGLang 对一个 rank 的做法调用 `aiter.fused_moe`，
每种模式都用同样的随机 MXFP4 专家和同样的路由：

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
HIP_VISIBLE_DEVICES=0 python3 utils/bench_moe_modes.py --tp-size 8 --tokens 1 2 3 4 5 6 7 8 16 32 64 128 256 512 1024 2048 3200 4096 6016 6400 7680 8192 9216 12032 12800 13312 14848 15616 16384
```

每次调用的 GPU 微秒数，含排序和量化。小的调用会在足够多的路由之间轮换，
把每个专家都读到，所以权重在 GPU cache 里不是热的。W4A16 这一列在第 4 节讨论。
最后一列是 pyhip 的调优表为该 token 数选的配置，AITER 在日志里报告它（3.3 节）。

| Token 数 | AITER W4A16 | AITER W4A8 | pyhip W4A8 | pyhip / AITER W4A8 | pyhip 配置 |
|---:|---:|---:|---:|---:|:---|
| 1 | 39.7 | 35.1 | 51.6 | 1.47 | `tp2k bm32 g1bcm2 g2base` |
| 2 | 49.7 | 44.0 | 53.2 | 1.21 | `tp2k bm32 g1bcm1 g2base` |
| 3 | 56.8 | 50.7 | 60.7 | 1.20 | `tp2k bm32 g1bcm2 g2base` |
| 4 | 68.9 | 62.2 | 62.9 | 1.01 | `tp2k bm32 g1bcm2 g2base` |
| 5 | 80.6 | 69.6 | 70.9 | 1.02 | `tp2k bm32 g1bcm2 g2base` |
| 6 | 88.6 | 74.5 | 79.4 | 1.07 | `tp2k bm32 g1bcm2 g2base` |
| 7 | 107.7 | 89.0 | 93.4 | 1.05 | `tp2k bm32 g1bcm1 g2base` |
| 8 | 113.0 | 97.1 | 96.9 | 1.00 | `tp2k bm32 g1bcm2 g2base` |
| 16 | 187.8 | 162.4 | 166.7 | 1.03 | `tp1k bcm2 ks1` |
| 32 | 304.0 | 266.5 | 234.6 | 0.88 | `tp2k bm32 g1bcm2 g2base` |
| 64 | 442.6 | 408.3 | 330.7 | 0.81 | `tp2k bm32 g1bcm2 g2base` |
| 128 | 580.5 | 543.5 | 430.7 | 0.79 | `tp2k bm32 g1bcm2 g2base` |
| 256 | 650.3 | 600.3 | 483.2 | 0.80 | `tp2k bm32 g1bcm2 g2base` |
| 512 | 686.6 | 614.3 | 510.2 | 0.83 | `tp2k bm32 g1bcm2 g2base` |
| 1024 | 916.8 | 705.0 | 570.5 | 0.81 | `tp1k bcm2 ks1` |
| 2048 | 1486.8 | 1138.4 | 698.2 | 0.61 | `tp1k bcm2 ks1` |
| 3200 | 1813.1 | 1454.7 | 932.9 | 0.64 | `tp1k bcm1 ks1` |
| 4096 | 2292.6 | 1850.1 | 1250.2 | 0.68 | `tp1k bcm1 ks1` |
| 6016 | 3247.6 | 2526.7 | 1403.3 | 0.56 | `tp1k bcm2 ks1` |
| 6400 | 3420.7 | 2651.6 | 1554.4 | 0.59 | `tp1k bcm1 ks1` |
| 7680 | 4015.9 | 3113.2 | 1861.7 | 0.60 | `tp1k bcm1 ks1` |
| 8192 | 4227.7 | 3262.7 | 1939.0 | 0.59 | `tp1k bcm1 ks1` |
| 9216 | 4714.1 | 3624.8 | 2055.2 | 0.57 | `tp1k bcm1 ks1` |
| 12032 | 6043.3 | 4606.2 | 2658.6 | 0.58 | `tp1k bcm1 ks1` |
| 12800 | 6435.1 | 4888.0 | 2750.0 | 0.56 | `tp1k bcm1 ks1` |
| 13312 | 6693.8 | 5070.1 | 2871.8 | 0.57 | `tp1k bcm1 ks1` |
| 14848 | 7353.1 | 5598.2 | 3175.7 | 0.57 | `tp1k bcm1 ks1` |
| 15616 | 7720.6 | 5895.3 | 3335.5 | 0.57 | `tp1k bcm1 ks1` |
| 16384 | 8011.0 | 6125.9 | 3434.9 | 0.56 | `tp1k bcm1 ks1` |

- prefill 的大小：pyhip 在 1024 个 token 时快 19%，2048 到 4096 时快
  32% 到 39%，从 6016 个 token 起快 40% 到 44%，在这些大小上是它的融合的 kernel
  对 AITER 的汇编 kernel。
- 32 到 512 个 token：快 12% 到 21%。
- decode 的大小：4 到 16 个 token 两者在 7% 以内持平。1、2 和 3 个 token 时
  pyhip 更慢，每次调用分别慢 16.5、9.2 和 10.0 us。在那里 AITER 的 FlyDSL stage
  是更好的 kernel，而用了 pyhip 的权重布局就用不了它们。
- 第二套测试框架，也就是该包自己的那套（每次调用前先读 512 MB，使 256 MB 的
  cache 也是冷的），在 1 到 8 个 token 以及从 1024 个 token 起跑过。它的
  pyhip / AITER 比值与表里的相差在 0.05 以内，只有 1 个 token 时例外
  （1.56 对 1.47）。从 6016 个 token 起，它的绝对时间对 AITER 高 5% 到 13%，
  对 pyhip 最多高 10%。
- 每次调用的墙钟时间，含 Python 的分发，AITER W4A8 对 pyhip：1 个 token 时
  191 和 156 us，8 个时 185 和 160，1024 个时 777 和 637，16384 个时
  6091 和 3452。eager 的 prefill 付的是这个时间。decode 重放 CUDA graph，
  付的是表里的 GPU 时间。
- 表里的 GPU 时间是 2026-12-07 测的。pyhip 改为经由 AITER 的后端调用之后，
  2026-12-08 在其中 10 个 token 数上重测，三列都与表里的相差在 2% 以内；
  上一条的墙钟时间来自这次重测。

对有路由专家的 92 层求和，一个 rank 的一次前向：

| Token 数 | AITER W4A8，ms | pyhip W4A8，ms | 差值，ms |
|---:|---:|---:|---:|
| 1 | 3.23 | 4.75 | +1.52 |
| 2 | 4.05 | 4.89 | +0.85 |
| 3 | 4.66 | 5.58 | +0.92 |
| 4 | 5.72 | 5.79 | +0.06 |
| 6 | 6.85 | 7.30 | +0.45 |
| 8 | 8.93 | 8.91 | -0.02 |
| 1024 | 64.9 | 52.5 | -12.4 |
| 4096 | 170.2 | 115.0 | -55.2 |
| 8192 | 300.2 | 178.4 | -121.8 |
| 16384 | 563.6 | 316.0 | -247.6 |

对于目标 benchmark（输入为 32K、64K 或 128K 个 token，其中 0% 到 90% 是
prefix cache 命中，8 个并发请求，prefill chunk 为 16384 个 token），路由专家
prefill 一个请求所花的时间，由上表得出：

| 输入 token 数 | Cache 命中 | 要 prefill 的 token 数 | Chunk | AITER W4A8，ms | pyhip W4A8，ms | 节省，ms |
|---:|---:|---:|:---|---:|---:|---:|
| 32000 | 0% | 32000 | 1 x 16384 + 15616 | 1106 | 623 | 483 |
| 32000 | 30% | 22400 | 1 x 16384 + 6016 | 796 | 445 | 351 |
| 32000 | 60% | 12800 | 12800 | 450 | 253 | 197 |
| 32000 | 90% | 3200 | 3200 | 134 | 86 | 48 |
| 64000 | 0% | 64000 | 3 x 16384 + 14848 | 2206 | 1240 | 966 |
| 64000 | 30% | 44800 | 2 x 16384 + 12032 | 1551 | 877 | 674 |
| 64000 | 60% | 25600 | 1 x 16384 + 9216 | 897 | 505 | 392 |
| 64000 | 90% | 6400 | 6400 | 244 | 143 | 101 |
| 128000 | 0% | 128000 | 7 x 16384 + 13312 | 4412 | 2476 | 1935 |
| 128000 | 30% | 89600 | 5 x 16384 + 7680 | 3104 | 1751 | 1353 |
| 128000 | 60% | 51200 | 3 x 16384 + 2048 | 1795 | 1012 | 783 |
| 128000 | 90% | 12800 | 12800 | 450 | 253 | 197 |

这些是 kernel 耗时的求和，不是 serving 层面的测量。启动脚本打开 pyhip 的
原因就在这里：这个 benchmark 以长 prefill 为主，它的 8 个并发请求让大多数
decode 步处在两套 kernel 持平的 batch 大小上，而只有 1 到 3 个请求在跑的
decode 步要多付 0.8 到 1.5 ms。

### 3.5 数值

每条路径量化什么、怎么量化：

| 路径 | gate/up GEMM 的输入 | down GEMM 的输入 |
|:---|:---|:---|
| AITER，FlyDSL stage（512 个 token 以内） | MXFP8：每 32 个值一个 2 的幂 scale | BF16，不量化 |
| AITER，汇编 kernel（513 个 token 及以上） | 相同 | FP8 加 FP32 scale，最大值 / 240，每行每个列组一个；在 384 下各组是第 0 到 127、128 到 191、192 到 319 和 320 到 383 列 |
| pyhip | FP8 加 FP32 scale，最大值 / 240，每个 token 行一个 | FP8 加 FP32 scale，最大值 / 240，每行每 128 列一个 |
| 作为对比，另一种 GPU 上：Hopper 上的 humming，按 vLLM 运行带 MXFP8 激活的 checkpoint 的方式 | FP8 加 FP32 scale，最大值 / 448，每行每 128 列一个 | 相同 |

model card 写明激活是 MXFP8，来自量化感知训练。checkpoint 的
`quantization_config` 没有记录激活方案（`input_activations` 为 null），
所以训练时是否也量化了 down GEMM 的输入，这里并不清楚。AITER 的汇编 kernel
和 pyhip 量化它；AITER 的 FlyDSL stage 不量化。只有 AITER 的 kernel 把专家的输入
舍入到它的 MXFP8 值。pyhip 用自己的 scale 把它舍入成 FP8，和 humming
在 Hopper 上的做法一样（3.3 节）。

与两个 torch 参考实现的距离，以层输出的 1 - 余弦表示。用的是真实的专家：
checkpoint 的第 1、46 和 92 层，各取一个 TP8 rank，输入和路由是随机的。
最后两行本身就是 torch 参考实现，按各自标明的规则构造：

| 输出 | Token 数 | 到两个输入都按 32 个一块的 MXFP8 量化的参考 | 到不做激活量化的参考 |
|:---|:---|---:|---:|
| AITER，FlyDSL stage | 16、512 | 3.4e-4 到 3.7e-4 | 6.0e-4 到 7.4e-4 |
| AITER，汇编 kernel | 2048 | 5.6e-4 到 6.1e-4 | 8.3e-4 到 9.9e-4 |
| pyhip | 16、512、2048 | 1.8e-3 到 2.1e-3 | 8.3e-4 到 1.0e-3 |
| torch，pyhip 的规则 | 16、512、2048 | 1.7e-3 到 2.1e-3 | 8.1e-4 到 9.8e-4 |
| torch，Hopper 上 humming 的规则 | 16、512、2048 | 1.7e-3 到 2.0e-3 | 7.8e-4 到 9.4e-4 |

- 两个参考之间本身就相差 9.2e-4 到 1.1e-3：这就是在这些输入上把两个输入都量化成
  MXFP8 的代价。pyhip 的规则的代价是 8.1e-4 到 9.8e-4，Hopper 规则是
  7.8e-4 到 9.4e-4。相对不做激活量化的结果，三条规则之间相差不到 20%，
  用 FP32 scale 的两条更接近一些。
- pyhip 与 MXFP8 参考相差 1.8e-3 到 2.1e-3，是因为它舍入到了别的值，
  而不是因为它舍入得更多：两个这种大小、彼此独立的舍入，它们之间的距离
  等于各自到未量化结果的距离之和。Hopper 规则与 MXFP8 参考的距离也是这么大，
  与 pyhip 的规则相差 1.6e-3 到 2.0e-3。
- AITER 的 FlyDSL stage 离两个参考都最近。它们在专家输入的 MXFP8 值上计算，
  down GEMM 的输入保持 BF16。
- 每条路径都接近按它自己的规则构造的 torch 参考实现：AITER 的路径
  在 1.5e-5 到 2.5e-5 以内，pyhip 在 8.4e-5 到 1.1e-4 以内。
- 用 AITER 的 kernel 时，一个请求在每次调用 513 个 token 处换规则：decode
  和短 prefill 跑 FlyDSL stage，长 prefill 跑汇编 kernel。pyhip
  在所有大小上用同一条规则。
- pyhip 的规则和 Hopper 规则的差别，在于专家输入的分组，即一个 token 行
  对它的 128 列，也在于 FP8 编码，而两种编码的尾数相同。在这些输入上，
  这让到未量化结果的距离变化百分之几。FP8 是浮点格式：一个元素的舍入误差
  是相对于该元素本身的，由它的 3 个尾数 bit 决定，与它和哪个组共用 scale 无关。
  分组只对远小于组内最大值的元素有影响。比最大值小约 2^15 倍以上，它们会
  丢失尾数 bit；小约 2^19 倍以上，它们会舍入成零。随机正态输入
  在一行之内没有这样的跨度。
- 确实有这种跨度的行就能显出差别：整行只有一个 scale 时，少数几个大输入
  会挤占其余输入的精度。把每行 3584 个输入中的 4 个放大 100 倍（第 46 层，
  64 个 token，torch 参考实现），到不做激活量化的结果的距离，pyhip 的
  规则是 6.0e-4，MXFP8 是 1.0e-3，Hopper 规则是 3.6e-4；
  放大 1e6 倍时分别是 1.1e-2、1.7e-2 和 1.4e-3。在那里 pyhip 的规则
  并不比 MXFP8 差：MXFP8 会舍入每一个大输入，而最大值 / 240 的 scale
  让一个组里最大的那个保持精确。专家的输入也用每 128 列一个 scale 时
  最经得住考验。该包在给 EP rank 的入口里有这种做法，在给 TP rank 的
  kernel 里没有。

在 `bench_moe_modes.py` 的随机专家上，到不做激活量化的参考的距离，AITER 是
2.7e-3 到 3.5e-3，pyhip 是 3.0e-3 到 3.6e-3。

这一节确立了什么、没有确立什么：在一层上，用 checkpoint 的权重和随机正态输入，
pyhip 的规则和 vLLM 在 Hopper 上用的规则与不做激活量化的结果同样接近，
而带极端值的行更有利于每 128 列一个 scale。Hopper 规则是作为 torch 模型跑的，
不是用 humming 的 kernel 跑的。模型自身的激活没有抓取，所以不知道
它的行里有没有这样的值。随机输入不能预测模型上的精度；那需要在完整模型上做评测，
而这两种模式都还没有跑过。

### 3.6 显存和加载时间

SGLang 根据权重加载完之后空闲的显存来确定 KV cache 的大小，所以专家重排
遗留下来的占用，和它保留下来的一样要计入。用 SGLang 的路由专家层在单卡上、
按 TP8 rank 的形状测量，顺序与 server 的工作顺序一致：先把每一层的 checkpoint
张量放到 GPU 上，然后逐层重排。一层的专家加载进来是 1.83 GiB。

| 24 层重排之后 | pyhip W4A8 | AITER W4A8 | AITER W4A16 |
|:---|---:|---:|---:|
| 存活的张量，GiB | 44.56 | 44.25 | 44.25 |
| 重排期间的峰值，高出已加载权重的部分，GiB | 4.88 | 3.36 | 2.19 |
| `empty_cache` 之后 torch 分配器仍占着的，GiB | 0.11 | 0.00 | 0.00 |
| GPU 上空闲的，GiB | 210.54 | 211.03 | 211.03 |
| 每层的重排时间（第一层），s | 0.03 (0.55) | 0.01 (0.03) | 0.01 (0.02) |

- pyhip 的布局在两个权重旁边各为每个输出通道保存一个 int32 指数。这就是 24 层时
  它比 AITER 的 W4A8 布局多占的约 0.3 GiB：每层每个 rank 15 MB，
  92 层合计每张 GPU 1.4 GB。
- pyhip 的变换要占用大约十倍于输入的临时显存。对整个张量做时，一层的
  峰值比起始高 10.4 GiB，到 12 层时 torch 还占着 3.57 GiB 无法归还：
  后面各层重排后的权重落进了临时张量释放出来的 segment 里。两处改动
  消除了这个问题。该包按 64 MiB 一块来准备权重（`PREP_CHUNK_BYTES`），并且
  SGLang 在每层的 W4A8 重排之后调用 `torch.cuda.empty_cache()`，两套 kernel
  都一样。只做第一处改动时，24 层还有 1.43 GiB 被占着；两处都做就是表里的
  0.11 GiB。
- AITER 的 W4A8 重排原先会留下 0.6 到 1.2 GiB 被占着：4 层时 0.94，12 层时
  0.56，24 层时 1.21。每层重排之后的 `empty_cache()` 对它同样生效，现在 12 层
  和 24 层时留下的都是 0。
- 从 24 层外推到 92 层，pyhip 每张 GPU 留下的空闲显存比 W4A16 少约 1.9 GiB；
  AITER 的 W4A8 和 W4A16 相同。
- pyhip 的重排在 92 层上每个 rank 大约要 3 秒。第一层的 0.55 s 是它的 kernel 的
  一次性加载。
- 逐层的 `empty_cache()` 在 `amd-smi` 上看得见。读完 checkpoint 到 `Load weight end`
  之间的几秒里，它报的已用显存会在 200 GiB 和 250 GiB 之间来回两三次。那是驱动的
  计数：torch 还回去的块，驱动要过一两秒才回收，还得快就堆起来；堆到接近整张卡时，
  新的申请要等驱动回收，但不会失败。
  - 在裁剪过的 server 上（每张 GPU 的权重同样是 195 GiB），这几秒里按 50 ms 采样，
    HIP 运行时自己的计数（`torch.cuda.mem_get_info`）不超过 209 GiB，torch 持有的
    不超过 205 GiB；设不设 5.5 节的显存预留，`amd-smi` 上的峰值都在 245 到 253 GiB。
  - 单卡上能复现：占住 190 GiB，再反复申请、还回一块 6 GiB。HIP 的计数停在 191 到
    197 GiB，驱动的计数涨到 250 GiB，之后每次申请从约 1 ms 变成约 0.2 s；停下
    2 秒后驱动的计数回到 190 GiB。
  - 所以 5.5 节和 7.2 节里用 `amd-smi` 采样得到的空闲显存是下限：它把已经还回、
    尚未回收的块也算作已用。

### 3.7 检查

全部在单卡上进行，不需要 checkpoint。

SGLang 的路由专家层，按 server 的一个 rank 的方式构建和加载，与 torch
参考实现对比：

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
export HIP_VISIBLE_DEVICES=0
AITER_SITUV2_A8W4=1 AITER_USE_PYHIP_A8W4_MOE=1 python3 utils/check_moe_layer.py   # pyhip W4A8
AITER_SITUV2_A8W4=1 python3 utils/check_moe_layer.py                              # AITER W4A8
python3 utils/check_moe_layer.py                                                  # AITER W4A16
```

每一行都应该是 `PASS`。W4A8 模式对照的 torch 参考实现，按实际运行的 kernel 的
规则量化激活；跑的是哪一套，脚本从 AITER 加载时给权重打的布局标记读出，并写在
输出的第一行里：对 AITER 自己的 kernel，gate/up 的输入按 32 个一块的 MXFP8
量化，down GEMM 的输入是 BF16；对 pyhip，两个输入都是 3.3 节那样的 FP8。
在 1、8、512、1024、4096 和 16384 个 token 下测量：

| 模式 | 输出第一行 | AITER 日志里报的 kernel | 与参考的余弦 |
|:---|:---|:---|:---|
| pyhip W4A8 | `experts=a8w4, pyhip kernels` | `using pyhip a8w4_moe`：512 个 token 以内是 `'tp2k bm32 g1bcm2 g2base'`，1024 时是 `'tp1k bcm2 ks1'`，以上是 `'tp1k bcm1 ks1'` | 0.99991 到 0.99998 |
| AITER W4A8 | `experts=a8w4, aiter kernels` | 512 个 token 以内 `using 2stage`，以上 `using 1stage`（3.2 节） | 512 个 token 以内 0.999986，以上 0.99970 |
| AITER W4A16 | `experts=a16w4` | `using 2stage`（第 4 节） | 0.999986 |

AITER 的余弦在 512 个 token 以上下降，是因为它的汇编 kernel 量化了
down GEMM 的输入，而它的参考没有（3.5 节）。表的最后一列是与 BF16 输入上的
参考的余弦：pyhip 是 0.9990，AITER W4A8 在 512 个 token 以内是 0.9993，
以上是 0.9990。

pyhip 包自己的测试：

```bash
cd /workspace/pyhip/src/contrib/flydsl
HIP_VISIBLE_DEVICES=0 python -m pytest a8w4/tests -q -p no:cacheprovider
```

单卡上 115 个通过，3 个跳过：一个 case 的 token 数是它的配置不支持的，
另外是两个多卡测试（`test_a8w4_mori_ep8.py`、`test_a8w4_mori_tp8.py`），它们需要
8 张 GPU 和 MoRI。

AITER 的 op 测试，第一个测 pyhip 后端，后两个测 AITER 自己的 kernel：

```bash
cd /workspace/aiter
HIP_VISIBLE_DEVICES=0 python3 op_tests/test_pyhip_moe_a8w4_gfx942.py
HIP_VISIBLE_DEVICES=0 python3 op_tests/test_flydsl_moe_a8w4_gfx942.py
HIP_VISIBLE_DEVICES=0 python3 op_tests/test_moe_mxfp4fp8_gfx942_asm.py
```

三者最后都输出一张汇总表。`err` 是超出容差的元素所占的比例，各列都是 0；
汇编 kernel 的测试有时会有一行不是 0（最近一次是 2.7e-7），在它允许的 1e-6
以内。

`test_pyhip_moe_a8w4_gfx942.py` 按 AITER 的 op 测试规范写。它不 import pyhip，
只走框架用的两个入口，即加载时的 `shuffle_moe_a8w4_gfx942` 和每次调用的
`fused_moe`：

- 参考是 AITER 的 torch 参考实现（`torch_moe_stage1`、`torch_moe_stage2`），
  两个 GEMM 的输入按 kernel 的算术舍入成 FP8（3.3 节）。对比是逐元素的
  `checkAllclose`，rtol 1e-2，atol 取参考最大绝对值的 2%，和 AITER 另外两个
  gfx942 a8w4 测试一样；超出容差的元素比例不得超过 1e-6，因为 down GEMM 把
  一个 token 各路由的 BF16 部分和相加时顺序不固定。
- 结果写进调用方预先填满 NaN 的 buffer，没写到的元素过不了对比。另有一次不带
  buffer、输入是按行跨步的 view 的调用。自检：把输出的一行清零，对比必须报错。
- 汇总表覆盖分片宽度 384 和 512，后者是 AITER 自带的 a8w4 测试用的另一个宽度。
  384 的各行，`us` 是每次调用的 GPU 时间，`cos` 是 1 - 余弦：

  | token | model_dim | inter_dim | us | TFLOPS | TB/s | err | cos |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 1 | 3584 | 384 | 53.0 | 2.49 | 0.66 | 0 | 1.6e-05 |
  | 8 | 3584 | 384 | 99.8 | 10.6 | 2.81 | 0 | 1.5e-05 |
  | 300 | 3584 | 384 | 506.4 | 78.3 | 3.89 | 0 | 1.5e-05 |
  | 1024 | 3584 | 384 | 574.6 | 235.5 | 3.45 | 0 | 1.5e-05 |
  | 16384 | 3584 | 384 | 3380.3 | 640.4 | 0.65 | 0 | 1.5e-05 |

- 其余检查：布局的选择（开关关闭时是 AITER 的布局和标记；打开时是 pyhip 的；
  pyhip 的 kernel 不支持的形状、以及以 `is_ep=True` 声明的 EP rank 保持 AITER
  的布局；按 gate/up 交错排列的 W1 以
  `ValueError` 拒绝）、CUDA graph 的捕获和重放、激活函数的参数（另一组 beta、
  SiLU）、不支持的调用抛出 `NotImplementedError`，以及权重是 AITER 的布局时，
  调用时的开关不影响 AITER 自己的 kernel。

## 4. 路由专家：W4A16，未使用

不设 `AITER_SITUV2_A8W4`，或者在 AITER 没有 W4A8 kernel 的 gfx942 GPU 上，SGLang
按 W4A16 运行专家：同样的 MXFP4 权重，配 BF16 激活。它传入
`quant_dtype_a=torch.bfloat16`，AITER 在每种调用大小下都选两个 FlyDSL stage，
取自 `aiter/configs/model_configs/kimik3_a16w4_tuned_fmoe.csv`：

| 每次调用的 token 数 | Stage 1 | Stage 2 |
|:---|:---|:---|
| 1 | `flydsl_moe1_abf16_wfp4_bf16_t16x32x128_bnt0_xcd4_kw2` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic` |
| 8 | `flydsl_moe1_abf16_wfp4_bf16_t16x64x256_w4_bnt0` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_xcd4_persist` |
| 512 | `flydsl_moe1_abf16_wfp4_bf16_t16x64x128_w2_xcd4` | `flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2` |
| 1024 | `flydsl_moe1_abf16_wfp4_bf16_t32x64x128_w4_xcd4` | `flydsl_moe2_abf16_wfp4_bf16_t32x128x128_atomic_bnt2_xcd4` |
| 16384 | `flydsl_moe1_abf16_wfp4_bf16_t32x128x128_w4_xcd4` | `flydsl_moe2_abf16_wfp4_bf16_t32x128x128_atomic_bnt2_xcd4` |

这种模式在 gfx942 上没有汇编 kernel。与 AITER 的 W4A8 相比，数据来自
3.4 节的表：

| Token 数 | AITER W4A16，us | AITER W4A8，us | W4A8 / W4A16 |
|---:|---:|---:|---:|
| 1 | 39.7 | 35.1 | 0.88 |
| 4 | 68.9 | 62.2 | 0.90 |
| 8 | 113.0 | 97.1 | 0.86 |
| 64 | 442.6 | 408.3 | 0.92 |
| 512 | 686.6 | 614.3 | 0.89 |
| 1024 | 916.8 | 705.0 | 0.77 |
| 4096 | 2292.6 | 1850.1 | 0.81 |
| 16384 | 8011.0 | 6125.9 | 0.76 |

不用 W4A16，原因有两个：

- 模型是用 MXFP4 权重和 MXFP8 激活训练的。W4A8 是它训练时面向的格式；
  W4A16 计算时用的激活，其量化方式是模型从未见过的。在随机输入上两者相差
  2.7e-3 到 3.5e-3（1 - 余弦）。
- 它并不更快。AITER 的 W4A8 在 512 个 token 以内少用 6% 到 17% 的时间，
  从 1024 个 token 起少用 19% 到 24%，而 pyhip 的 W4A8 从 6016 个 token 起
  用时不到 W4A16 的一半。

对它有利的只有显存，而且只是相对 pyhip：每张 GPU 上它比 pyhip 的 W4A8 多留
约 1.9 GiB 空闲，和 AITER 的 W4A8 相同（3.6 节）。这种模式留在 SGLang 里，作为没有
W4A8 kernel 的 GPU 的回退。启动脚本只跑 W4A8；单卡上 `bench_moe_modes.py` 和
`check_moe_layer.py` 仍然覆盖 W4A16。

## 5. DSA 注意力

DSA 层里有两个部分随上下文增长：indexer，它为每个新 token 给每个缓存位置打分，
并留下得分最高的 2048 个；以及在这 2048 个位置上的稀疏注意力。一个请求的缓存
token 超过 2048 个之后，两者都走这条路径，而目标 benchmark 的每个请求都是这样。

### 5.1 Prefill 的 indexer 打分：AITER 的 FlyDSL kernel

对一个新 token，indexer 为每个更早的位置算一个得分：它的
32 个 query head x 128 与该位置的 key 的 FP8 点积，一个 ReLU，再用该 token 的
head 权重对各个 head 求和。一个 `N` 个 token 的 prefill，其中比例为 `h` 的
部分命中 cache，在每个 DSA 层要算 `N^2 x (1 - h^2) / 2` 个得分：没有 cache
命中的 128K 输入是 8.2e9 个。

AITER 为此有两个 kernel，一个 Triton 的（`fp8_mqa_logits`）和一个 FlyDSL 的
（`flydsl_fp8_mqa_logits`）。SGLang 原先只在 gfx950 上跑 FlyDSL kernel，
在 gfx942 上跑 Triton kernel。FlyDSL kernel 在 gfx942 上同样能构建和运行，
所以分支在两者上都用它。单卡，随机 FP8 输入，带 prefill 的因果范围，每次调用的
GPU 微秒数（`HIP_VISIBLE_DEVICES=0 python3 utils/bench_mqa_logits.py`）：

| 新 token 数 x 上下文 | Triton | FlyDSL | Triton / FlyDSL | 单个得分的最大差异 |
|---:|---:|---:|---:|---:|
| 256 x 4096 | 40.5 | 27.4 | 1.5 | 1.5e-7 |
| 2048 x 16384 | 2569 | 335 | 7.7 | 9.9e-8 |
| 4096 x 32768 | 10577 | 1170 | 9.0 | 1.4e-7 |
| 2048 x 65536 | 11429 | 1186 | 9.6 | 1.7e-7 |
| 2048 x 131072 | 22957 | 2349 | 9.8 | 2.1e-7 |
| 8192 x 131072 | 87242 | 9471 | 9.2 | 1.5e-7 |

- 按每个得分算，从 16384 个缓存 token 起，Triton kernel 要 0.08 到 0.09 ns，
  FlyDSL kernel 要 0.009 到 0.011 ns。下面的表用的是 0.084 和 0.009。
- 两者读的是同样的 FP8 输入，用 FP32 累加。它们相加的顺序不同，最后一列的
  差异就来自这里，是相对最大得分的值。
- FlyDSL kernel 按变体构建（每个 block 的行数、每个 block 的 wave 数），
  并根据调用大小选变体。一个变体在进程里的第一次调用要 0.10 到 0.35 s。

目标 benchmark 的每个请求，按这两个速率对一个 rank 的 24 个 DSA 层求和：

| 输入 token 数 | Cache 命中 | 每层的得分数 | Triton，s | FlyDSL，s |
|---:|---:|---:|---:|---:|
| 32000 | 0% | 5.1e8 | 1.03 | 0.11 |
| 32000 | 30% | 4.7e8 | 0.94 | 0.10 |
| 32000 | 60% | 3.3e8 | 0.66 | 0.07 |
| 32000 | 90% | 9.7e7 | 0.20 | 0.02 |
| 64000 | 0% | 2.0e9 | 4.13 | 0.44 |
| 64000 | 30% | 1.9e9 | 3.76 | 0.40 |
| 64000 | 60% | 1.3e9 | 2.64 | 0.28 |
| 64000 | 90% | 3.9e8 | 0.78 | 0.08 |
| 128000 | 0% | 8.2e9 | 16.5 | 1.77 |
| 128000 | 30% | 7.5e9 | 15.0 | 1.61 |
| 128000 | 60% | 5.2e9 | 10.6 | 1.13 |
| 128000 | 90% | 1.6e9 | 3.1 | 0.34 |

用 Triton kernel 时，一个 128K 输入的打分花的时间是它的路由专家的六倍多
（2.48 s，3.4 节）。cache 命中在这里的帮助比在其他任何地方都小，因为新 token
正是上下文最长的那些：命中 90% 时 Triton kernel 仍然要 3.1 s。

在 SGLang 里，这次切换是一个函数，即 `dsa_indexer_hip.py` 里的
`_prefill_mqa_logits_fn`，`dsa_indexer.py` 的两个 prefill 调用点
现在在每种 ROCm GPU 上都会走到它。没有 FlyDSL 时，它记一次日志
`FlyDSL fp8_mqa_logits unavailable; DSA prefill indexer uses Triton`，
然后用 Triton kernel。这项改动不是本模型专用的：gfx942 上的每个 DSA
模型都会用上它。这个 kernel 也在 64 个 head 下检查过。

两点限制：

- 这次切换没有开关。gfx942 上只要能导入 FlyDSL 的 kernel 就用它，要回到 Triton
  kernel 只能改 `_prefill_mqa_logits_fn`。
- 回退只管导入失败。FlyDSL kernel 在构建或运行时出错会直接报错，不会改用 Triton
  kernel。

decode 的打分没有动，仍然是第 2 节表里的 Triton kernel。

### 5.2 Top-k 和 indexer 的其余部分

- 对得分做的 top-k（`sgl::dsa_topk::coop_topk_kernel`，SGLang 的 HIP kernel）
  从 16384 个缓存 token 起每个得分要 0.002 到 0.004 ns：没有 cache 命中的 128K
  输入每层 18 ms，24 层合计 0.43 s。它没有改动。
- 用了 FlyDSL kernel 之后，这样一个请求的打分和 top-k 每个 rank 大约要 2.2 s，
  分别是 1.77 s 和 0.43 s，而原先大约要 17 s。
- 这 2.2 s 是一个 rank 把一次调用的全部行都算一遍的耗时：indexer 的权重和 key
  在每个 rank 上都是完整的，8 个 rank 把同一个结果算了八遍。分支把 prefill 的打分
  和 top-k 按行拆分到各个 rank，一个 rank 只算八分之一的得分，见 5.5 节。

### 5.3 Prefill 的稀疏注意力：保留 SGLang 的 Triton kernel

12 个 head 时一次调用走哪个 kernel，来自 `triton_sparse_mla_fwd`：

| 调用里的 token 数 | Kernel |
|:---|:---|
| 超过 304 | `_sparse_mla_fwd_split_dim_kernel`，每个 token 一遍 |
| 153 到 304 | `_sparse_mla_fused_kernel` |
| 152 以内，以及 decode | `_sparse_mla_split_k_kernel`，然后 `_sparse_mla_reduce_kernel` |

AITER 有一个做同样计算的 Gluon kernel，
`aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd`，SGLang
在 gfx942 上不调用它。12 个 head，每个 token 2048 个位置，
147K 个 token 的上下文的 FP8 KV 行，每次调用的 GPU 微秒数：

| Token 数 | SGLang Triton | AITER Gluon，FP8 点积 | Gluon / SGLang |
|---:|---:|---:|---:|
| 64 | 65.5 | 55.9 | 0.85 |
| 256 | 354.4 | 165.8 | 0.47 |
| 1024 | 353.1 | 581.2 | 1.65 |
| 2048 | 665.1 | 1043.6 | 1.57 |
| 4096 | 1287.9 | 2051.3 | 1.59 |
| 8192 | 2414.8 | 4053.4 | 1.68 |
| 16384 | 4733.6 | 8189.4 | 1.73 |

- 从 1024 个 token 起，SGLang 的单遍 kernel 快 1.6 到 1.7 倍，而长 prefill 跑的
  正是这些大小。它保留下来：每个 16384 个 token 的 chunk 4.7 ms，128K 输入的
  24 层合计约 0.9 s。
- 在 256 个 token 时，SGLang 选的是慢的那个：256 个 token 要 354 us，
  而 1024 个是 353 us。153 到 304 个 token 的 prefill 调用在目标
  benchmark 里很少见，所以阈值没有动。

### 5.4 Decode 的稀疏注意力：AITER 有更快的 kernel，未切换

一个 decode 步，每个 token 每层要从 KV cache 的各处读 2048 个 576 字节的 KV 行，
所以这些行不在 GPU 的 cache 里。按这种情形测量（一个 8M 行的池，
每次调用换另一批行），每次调用拼接 query，并带上 decode batch 需要的无效
index 处理，GPU 微秒数，每个值是五次计时的中位数：

| Token 数 | SGLang Triton | AITER Gluon，FP8 点积 | AITER Gluon，BF16 点积 |
|---:|---:|---:|---:|
| 1 | 52.2 | 34.1 | 37.2 |
| 2 | 56.6 | 35.6 | 38.5 |
| 4 | 53.2 | 37.3 | 39.8 |
| 8 | 60.9 | 40.0 | 40.8 |

| 输出的 1 - 余弦 | SGLang Triton | Gluon，FP8 点积 | Gluon，BF16 点积 |
|:---|---:|---:|---:|
| 到 FP32 参考 | 7.3e-4 到 1.0e-3 | 6.5e-4 到 1.0e-3 | 2.6e-6 到 2.9e-6 |
| 到 SGLang 的 decode kernel | 0 | 1.1e-3 到 2.7e-3 | 7.4e-4 到 1.0e-3 |

- 在冷的行上 Gluon kernel 快 1.3 到 1.6 倍：每个 DSA 层 13 到 21 us，
  24 层合计每个 decode 步 0.3 到 0.5 ms。在已经在 cache 里的行上（一个小的池），
  SGLang 的 kernel 更快，20 us 对 22 到 31 us，所以这个对比必须在冷的状态下做。
- 用 BF16 点积时，它让 query 保持 BF16，并把 KV 行展宽，而 SGLang 的 kernel
  和 FP8 模式是把 query 量化成 FP8。这样的输出离 FP32 参考近约 300 倍。
- 它从 CUDA graph 重放的结果和 eager 相同（差异低于 4e-16），index 全部无效的
  token 得到的是零，和 SGLang 的 kernel 一样。

它没有启用。prefill 会继续用 SGLang 的 kernel（5.3 节），这样 decode 算注意力时
对 query 的舍入就和 prefill 不一样，而收益最多是一个 decode 步的 0.5 ms。
这个取舍应该在手头有完整模型的精度评测时再做。切换需要的东西不多：
`DSABackend._forward_triton_decode` 里的一个 gfx942 分支，它把 query 的
两部分拼接起来，把 index 表展平，并传入单位 `kv_scale`。

### 5.5 Prefill 的 indexer 按行拆分到各个 rank

indexer 的权重和它读的 key 在每个 rank 上都是完整的（第 1 节）。不拆分时，8 个
rank 各自把一次 prefill 调用的每一个得分和每一个 top-k 都算一遍，得到 8 份相同的
结果。SGLang 可以把这次调用的行分给各个 rank，一行是一个新 token：每个 rank 只为
自己那一段行打分、取 top-k，再把各段的 top-k 汇集成完整的表。分支让 gfx942 也这么
做。

**上游的做法。** 它是 `dsa_indexer.py` 里的 `_indexer_tp_split`：

- 来自 [sgl-project/sglang#48414](https://github.com/sgl-project/sglang/pull/48414)
  （提交 `6321f714dd`），在 CUDA 上启用，NVIDIA 走的就是它。gfx950 是
  [sgl-project/sglang#51000](https://github.com/sgl-project/sglang/pull/51000)
  （提交 `ea93e2fcd0`）加进平台条件的，同一个 PR 还带来了 gfx950 自己的汇集方式和
  下面的显存预留。gfx942 不在条件里。
- 只有设了 `tp_split_min_rows` 的模型才拆，现在只有本模型：`kimi_k3.py` 在 gfx950
  上设 64，其他平台设 1024。一次调用的新 token 数不少于它才拆，所以 decode 不拆。
- 行按工作量分，不按行数分。一行的代价和它的上下文长度成正比，
  `_indexer_tp_split_bounds` 把行切成连续的 8 段，使每段的上下文长度之和相同。
  靠前的行上下文短，所以 rank 0 分到的行最多。分界只在 CPU 上算，输入在各 rank 上
  相同，所以各 rank 算出的分界相同。
- 每个 rank 得到自己那段行的 top-k，`[行数, 2048]` 的 int32。一次 all-gather 把 8 段
  按 rank 的顺序接起来，也就是按行的顺序；之后每个 rank 都有全部行的 top-k，后面的
  稀疏注意力不变。

<details>
<summary>流程图：一次 prefill 调用里 indexer 的打分和 top-k，按行拆分到 8 个 rank</summary>

图里的名字：`T` 是这次调用的新 token 数，也就是行数；`C` 是上下文长度，也就是每行
要打分的位置数；`rows_r` 是 rank `r` 分到的行数，8 个 `rows_r` 加起来是 `T`。

```text
        prefill call: T new tokens (rows), C cached positions (columns)
                                   |
     row bounds 0 = b_0 < b_1 < ... < b_8 = T, equal sums of context length
        (_indexer_tp_split_bounds: host only, the same on every rank)
                                   |
        +---------------+----------+----------+---------------+
        |               |                     |               |
     rank 0          rank 1       ...      rank 6          rank 7
 rows b_0..b_1   rows b_1..b_2         rows b_6..b_7   rows b_7..b_8
        |               |                     |               |
    scores [rows_r, C] FP32        (flydsl_fp8_mqa_logits, section 5.1)
        |               |                     |               |
    top-k  [rows_r, 2048] int32         (coop_topk_kernel, section 5.2)
        |               |                     |               |
        +---------------+----------+----------+---------------+
                                   |
       all-gather, rank order = row order (RCCL all_gatherv on gfx942)
                                   |
           top-k [T, 2048] int32, complete and equal on every rank
                                   |
               sparse attention (section 5.3), unchanged
```

</details>

**在 gfx942 上打开它，改了三处。**

| 改动 | 文件 | 作用 |
|:---|:---|:---|
| `_indexer_tp_split` 的平台条件加上 gfx942 | `dsa_indexer.py` | 行拆分在 gfx942 上生效。汇集走 CUDA 那条分支：RCCL 的 `all_gatherv`，各 rank 送出的行数可以不同 |
| `reserve_runtime_memory` 的平台条件加上 gfx942 | `distributed/bootstrap_rocm.py` | `SGLANG_ROCM_RUNTIME_RESERVE_GB` 在 gfx942 上起作用。原先在 gfx942 上设了它也被忽略 |
| `export SGLANG_ROCM_RUNTIME_RESERVE_GB=10` | `launch_tp8_server.sh` | 每张 GPU 有 10 GiB 是 torch 不能占的。没有它，行拆分在并发的长 prompt 下会让 server 退出，原因见下 |

三处要一起用。只改第一处，server 能启动，单个请求也能跑，但并发的长 prompt 会让它
退出。启动之后，每个 rank 在第一次拆分时记一行日志：
`DSA indexer: prefill logits/top-k rows split across attn-TP (tp=8) for extends of at least 1024 rows`。

gfx950 的做法里没有照搬的三点：

- **汇集。** gfx950 走 AITER 的 all-gather（`dsa_indexer_hip.tp_split_gather_topk`，
  每个 rank 一个等宽的 slot）。gfx942 走的是 CUDA 那条分支，这样只需放开一个条件。
  两种汇集在裁剪过的 server 上都跑过，得到的 top-k 相同；8 个 rank 上哪一种快没有
  测过。
- **最少行数。** gfx950 是 64，gfx942 和 CUDA 一样是 1024，没有在 MI325X 上重新
  标定。目标 benchmark 的每个请求，没有命中 cache 的部分至少是 3200 个 token。
- **capture mode 的豁免。** gfx950 的 prefill 可以在 breakable graph 的重放里跑，
  那时 capture mode 还开着，所以它有一条豁免；gfx942 的 prefill 是 eager 的，用不到。

**为什么要显存预留。** 行拆分并没有多用显存。它改变的是 indexer 每次向 torch 要
的显存块的大小，而 torch 用过的块留在自己手里，不还给驱动。

一张 GPU 有 255.98 GiB。下面是裁剪过的 server 在 prefill 时的读数，用的是启动脚本
自己的参数：

| 谁占着 | 大小 | 说明 |
|:---|:---|:---|
| torch 正在用的 | 227.0 GiB，启动后基本不变 | 权重和各个 pool；总量由 `--mem-fraction-static 0.90` 决定，每 0.01 是 2.5 GiB |
| torch 的缓存 | 会变 | 临时张量释放之后，torch 把这块显存留着下次用。在驱动看来它仍然被占着 |
| torch 之外 | 约 6.5 GiB | RCCL 的 buffer 和 ROCm 运行时自己的分配 |
| 空闲 | 启动后约 18 GiB | |

torch 的缓存按三条规则工作：

- 要一块显存时，先在缓存里找一块不小于需求的，找到就用。
- 找不到就向驱动新申请。缓存里的小块不能拼成大块。
- 缓存只在三种情况下还给驱动：有人调 `empty_cache()`（`/flush_cache` 会调）；torch
  自己向驱动申请失败，这时它清空缓存再试一次；或者设了显存上限并超过了回收线，
  见下面的预留。

indexer 的一次调用先后要两块同样大的显存：得分矩阵 `[行数, 上下文长度]` 是一块，
每个得分 4 字节；top-k 那一步里面又要同样大的一块。

- **不拆分**：一个 rank 算全部 16384 行。上下文到 32K 之后，一块会超过 ROCm 上
  2 GiB 的上限（`mqa_logits_utils.py` 里的 `MQA_LOGITS_MAX_BYTES_ROCM`），SGLang 就
  按 2 GiB 一段地算。每一段都是 2.00 GiB，第一次申请之后都能从缓存里拿到。不带
  预留时 torch 持有的显存停在 236.7 GiB，空闲 12.8 GiB。
- **拆分**：一个 rank 只算自己那段行，一块不到 2 GiB，不分段。上下文一个 chunk 比
  一个 chunk 长，所以每个 chunk 要的块都比上一个大一点，缓存里的旧块都嫌小：每个
  chunk 新申请两块，旧的不还。

用数字走一遍：8 个没有 cache 命中的 128K prompt 同时发给裁剪过的 server，不带预留，
rank 0 的读数，单位 GiB。rank 0 的行最多，块最大，最先出事。这个 server 的一个 rank
分到的行比 TP8 的一个 rank 多，所以它的块比 TP8 的大。

| 时刻 | 上下文 | indexer 要的一块 | torch 持有 | 设备空闲 |
|:---|---:|---:|---:|---:|
| 第 1 个请求，第 1 个 chunk | 16384 | 0.50 | 232.15 | 17.32 |
| 第 2 个 chunk | 32768 | 0.65 | 233.45 | 16.02 |
| 第 3 个 chunk | 49152 | 0.87 | 235.20 | 14.28 |
| 第 4 个 chunk | 65536 | 1.11 | 237.43 | 12.04 |
| 第 5 个 chunk | 81920 | 1.36 | 240.15 | 9.32 |
| 第 6 个 chunk | 98304 | 1.61 | 243.37 | 6.11 |
| 第 7 个 chunk | 114688 | 1.85 | 247.08 | 2.40 |
| 第 2 个请求，前 6 个 chunk | 19456 到 101376 | 0.51 到 1.65 | 247.08 | 2.40 |
| 第 2 个请求，第 7 个 chunk，得分矩阵 | 117760 | 1.90 | 248.98 | 0.49 |
| 同一次调用，top-k | 117760 | 1.90 | 250.88 | 0.00 |

- 第 1 个请求让 torch 多拿了 15 GiB，全是用过一次、后来嫌小、没有还的块。
- 第 2 个请求的前 6 个 chunk 不用新申请：128000 不是 16384 的整数倍，它的 chunk
  边界比前一个请求错开 3072 个 token，每一块只比上一个请求的同一块大一点，缓存里
  总有一块更大的。到第 7 个 chunk，它要的 1.90 GiB 比缓存里最大的 1.85 GiB 还大，
  只能新申请两块。
- 最后一行时，torch 真正在用的只有 227.1 GiB，手里却有 250.9 GiB，设备没有空闲。
- 下一步是汇集。ROCm 运行时（HSA）在启动 RCCL 的 kernel 之前，要给它的队列分配
  一块 scratch，这块显存由运行时直接向驱动要，不经过 torch。它拿不到，日志里是
  `HSA_STATUS_ERROR_OUT_OF_RESOURCES`，带着 `Available Free mem : 0 MB`，随后是
  `CUDA error: too many resources requested for launch`，server 退出。
- torch 没有自己清缓存，因为它只在自己申请失败时才清，而它的两次申请都成功了。
- `--mem-fraction-static` 是 0.85 时 torch 在用的少 12.5 GiB，同样的过程走得更远：
  三次复现都停在第 5 个请求的同一次调用上，那时 torch 同样持有 250.9 GiB。

**预留做了什么。** `SGLANG_ROCM_RUNTIME_RESERVE_GB=N` 让每个 TP worker 在启动时
调一次 `torch.cuda.set_per_process_memory_fraction(1 - N GiB / 整卡)`：torch 在这张
GPU 上持有的显存，在用的加缓存的，不能超过整卡减去 N GiB。它自己不占显存。默认值
是 0，即不设上限。N 取 10 时上限是 245.98 GiB，它带来两件事：

- 最后 10 GiB torch 碰不到，留给 torch 之外的分配。torch 要新块而总量会超过上限
  时，先清自己的缓存再申请。
- 启动脚本里原有的 `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.95` 开始
  起作用。0.95 是乘在这个上限上的，回收线是 233.7 GiB：torch 要新块、而它持有的
  已经超过回收线时，先把缓存里最久没用的块还给驱动。没有上限就没有回收线
  （PyTorch 2.11 只在设了小于 1 的比例时才做这种回收），所以原先这一行在 gfx942
  上什么也不做。

同样的 8 个 128K prompt，带着预留：torch 持有的显存最多 235.5 GiB，设备空闲最少
14.1 GiB，server 没有退出。拆分和不拆分交替各跑两轮都是这样；再加三轮中间不清
缓存的混合长度（8 个 32K 到 128K 的 prompt，共 694K 个 token），空闲最少
13.5 GiB。这些数和上表一样，是在每次 indexer 调用前后读的 HIP 运行时的计数。同一
过程里每 0.5 秒读一次驱动的计数（`amd-smi` 报的那个数，见 3.6 节），空闲最低到过
10.6 GiB：驱动把 torch 已经还回、它尚未回收的块也算作已用，给出的是下限。

- **N 为什么是 10。** torch 之外已经占了约 6.5 GiB，N 比它大，上限才落在 torch
  够得着的地方。上游的 cookbook 在 gfx950 上用过 6 和 10；MI325X 上只测过 10。
  TP8 上 torch 之外占得更多：评测指南里加载权重之前可用的是 248.5 GB，裁剪过的
  server 上是 250.5 GB，差 2 GiB。按这个差，TP8 上 torch 之外约 8.5 GiB，仍然
  小于 10，但只小 1.5 GiB：torch 持有到上限时，设备就只剩这么多。平时它停在回收线
  附近，离上限约 10 GiB。这是推算，带预留的 TP8 没有跑过。
- **Pool 的大小不变。** KV cache 和 state pool 按启动时设备的空闲显存和
  `--mem-fraction-static` 来算，不看 torch 的上限。带不带预留，启动日志里 pool 的
  大小相同。
- **上限是硬的。** torch 真正在用的显存超过 245.98 GiB 时，它报 OOM，不会去用最后
  10 GiB。裁剪过的 server 上，在用的峰值是 231.2 GiB，离上限 14.8 GiB。
  `--mem-fraction-static` 每调高 0.01，在用的多 2.5 GiB，这个余量少 2.5 GiB。
- **不拆分的调用也过了回收线，耗时不变。** 不带预留时它们持有的显存停在
  236.7 GiB；带着预留，超过 233.7 GiB 之后缓存里的旧块被还回去，最多到
  235.3 GiB。8 个 128K 的 prompt 到最后一个出第一个 token，带预留是 130.5 和
  131.2 s，不带是 131.9 s。
- **不经过启动脚本启动的 gfx942 server 没有预留**，默认值是 0，上面的故障仍然会
  发生。
- **行拆分和预留没有在 TP8 下跑过。** 评测指南里 TP8 的显存读数来自没有这两项的
  代码：8 个 128K 输入、2K 输出的请求同时在跑，峰值时 `rocm-smi` 空闲 10.2 GB。
  按同样的分界规则算，TP8 下一个没有 cache 命中的 128K 请求里，rank 0 的块是 0.35
  到 0.94 GiB，最大可以到 1.06 GiB，大约是上表的一半，从第 3 个 chunk 起同样是
  一个比一个大：第 1 个请求留下约 7.6 GiB 用过的块，之后的 5 个请求各再加约
  2 GiB，合计约 18 GiB，而不拆分时留下的是约 5 GiB。多出来的 13 GiB 比那
  10.2 GB 的空闲多，所以不带预留时 TP8 上同样会把设备占满。这是推算，没有跑过。

**收益。** 按 5.1 和 5.2 的速率，打分每个得分 0.009 ns，top-k 每个得分 0.0022 ns，
目标 benchmark 的每个请求在一个 rank 上的 24 个 DSA 层的打分和 top-k：

| 输入 token 数 | Cache 命中 | 不拆分，s | 拆分到 8 个 rank，s | 省，s |
|---:|---:|---:|---:|---:|
| 32000 | 0% | 0.14 | 0.02 | 0.12 |
| 32000 | 30% | 0.13 | 0.02 | 0.11 |
| 32000 | 60% | 0.09 | 0.01 | 0.08 |
| 32000 | 90% | 0.03 | 0.00 | 0.02 |
| 64000 | 0% | 0.55 | 0.07 | 0.48 |
| 64000 | 30% | 0.50 | 0.06 | 0.44 |
| 64000 | 60% | 0.35 | 0.04 | 0.31 |
| 64000 | 90% | 0.10 | 0.01 | 0.09 |
| 128000 | 0% | 2.20 | 0.28 | 1.93 |
| 128000 | 30% | 2.00 | 0.25 | 1.75 |
| 128000 | 60% | 1.41 | 0.18 | 1.23 |
| 128000 | 90% | 0.42 | 0.05 | 0.37 |

- 这是按得分数折算的，不是在 8 个 rank 上测的。依据有两条：两个 kernel 的耗时都和
  得分数成正比，5.1 的表里 2048 x 131072 是 2349 us，8192 x 131072 是 9471 us；而
  分界让每个 rank 的得分数相同，都是八分之一。
- 多出来的是汇集。每个 DSA 层每次调用一次，每个 token 8 KB，一个 16384 个 token 的
  chunk 是 134 MB，一个没有 cache 命中的 128K 请求的 24 层合计 25 GB。它在 8 个
  rank 上要多久没有测过，上表的“省”里没有扣掉它。
- indexer 的其余部分没有拆：query 投影（8.1 的表里的 `[4096, 1536]`）和 key 的
  写入，每个 rank 仍然在全部行上算。

**检查。** 在开头那张表里的裁剪 server 上，保留模型的前 48 层，其中 12 层是 DSA，
用的是分支的代码和启动脚本设的环境变量。行拆分靠一个只在测试进程里生效的 hook
来回开关，hook 不在仓库里。下面几项是 `--mem-fraction-static` 还是 0.85 时跑的；
它只决定 pool 的大小，不改变算什么。上面的显存读数是 0.90 下重测的：

- `smoke_test.py` 通过。
- `check_prefill_decode.py` 通过：拆分时平均 KL 为 3.9e-3 到 4.5e-3，不拆分时为
  3.8e-3 到 4.6e-3。它的 prefill 调用有 5587 到 16305 行，拆分时每一次都拆了。
- `check_logprobs.py`，6K 和 40K 个 token 的 prompt，拆分和不拆分各跑两遍：拆分与
  不拆分之间的差别（`|dlogprob|` 平均 0.06 到 0.10）和同一种设置两遍之间的差别
  （0.06 到 0.11）一样大。
- 同一次调用里把两条路径都跑一遍，逐行比较 top-k：0.004% 到 0.01% 的行有差别，
  每行 2048 个位置里差 1 个。不拆分的路径对同样的输入连跑两次，差别也是这么大：
  它来自 top-k kernel 在第 2048 名附近的取舍，不是拆分带来的。
- 拆分之后各 rank 拿到的是同一张 top-k。不拆分时各 rank 各算各的，一次调用里会有
  几行不同。

## 6. BF16 GEMM：decode batch 大小下的 kernel 行，和 prefill 大小下的调优

一个 decode 步把一个 rank 的每个 BF16 权重读一遍，而在几十个 token 以内，
一个 GEMM 就是这次读取：它的耗时取决于 kernel 从显存里把权重流式读出的速度，
而不是算术运算。AITER 的 `tuned_gemm` 按形状从调优行里选 kernel，
而对于本模型在 304 个 compute unit 的 gfx942 上的形状，它原先没有任何行，
所以这些 GEMM 跑的是 torch 的默认实现 hipBLASLt。AITER 还有别的
BF16 GEMM kernel（opus、汇编和 Triton 的），它的 tuner 按形状给它们计时：

```bash
cd /workspace/aiter
cat > /tmp/kimi_tp8_untuned_gemm.csv <<'EOF'
M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle
1,7168,3584,False,torch.bfloat16,torch.bfloat16,False,False
EOF
HIP_VISIBLE_DEVICES=0 python3 csrc/gemm_a16w16/gemm_a16w16_tune.py -i /tmp/kimi_tp8_untuned_gemm.csv -o /tmp/kimi_tp8_tuned_gemm.csv --batch 1 -v
```

tuner 跑了两轮。一个点是一个形状在一个 token 数下；tuner 在同一个权重上反复调用
每个候选 kernel 给它计时，取通过它的正确性检查的候选里最快的。

| | 第一轮 | 第二轮 |
|:---|:---|:---|
| 形状 | 14 个：经过 `tuned_gemm` 的 9 个，加上 SGLang 不经过它调用的 5 个 | 经过 `tuned_gemm` 的全部 11 个，多了第 0 层的两个；SGLang 不经过它调用的 4 个只在 2048 个 token 及以上 |
| Token 数 | 1、2、4、8 | 16、32、48、64（更大的 decode batch），以及 128 到 16384 之间的 8 个 2 的幂（prefill） |
| 点 | 56 | 145 |
| 候选 | opus 3332，汇编 1864，Triton 56，skinny 9，hipBLASLt 56 | opus 5909，汇编 2788，Triton 145，hipBLASLt 145 |
| 每个点的候选数 | 20 到 192 | 9 到 191 |

下面各表里的比值都是最快的 AITER kernel 的用时除以 hipBLASLt 的用时，小于 1 是
AITER 的 kernel 更快，后面跟着是哪一种 kernel。

### 6.1 Decode batch：五个形状有行

第一轮的结果，第三列是 hipBLASLt 在 1 个 token 时每次调用的 GPU 微秒数：

| 权重 `[N, K]` | 位置 | hipBLASLt，us | 1 个 token | 2 | 4 | 8 |
|:---|:---|---:|:---|:---|:---|:---|
| `[7168, 3584]` | latent 上投影 | 17.3 | 0.80 opus | 0.81 opus | 0.81 opus | 0.82 opus |
| `[7168, 1536]` | 注意力输出投影 | 10.5 | 0.74 opus | 0.74 opus | 0.75 opus | 0.75 opus |
| `[2112, 7168]` | DSA q、kv 和 rope 投影 | 13.8 | 0.83 opus | 0.84 opus | 0.86 opus | 0.89 opus |
| `[2304, 1536]` | DSA q 上投影 | 6.6 | 0.83 opus | 0.81 opus | 0.81 opus | 0.81 opus |
| `[4096, 1536]` | indexer query | 8.3 | 0.69 opus | 0.67 opus | 0.68 opus | 0.69 opus |
| `[6144, 7168]` | KDA q、k、v 和 g 投影 | 24.1 | 0.98 opus | 0.99 汇编 | 0.97 opus | 1.01 opus |
| `[1536, 7168]` | DSA 输出门 | 10.4 | 1.00 opus | 0.95 opus | 0.97 opus | 1.10 opus |
| `[128, 7168]` | indexer key | 7.2 | 0.67 skinny | 0.78 skinny | 0.79 opus | 0.85 汇编 |
| `[32, 7168]` | indexer head 权重 | 6.8 | 0.70 skinny | 0.82 skinny | 0.99 opus | 0.98 opus |
| `[6016, 7168]` | MoE 前置 GEMM | 23.9 | 0.98 opus | 0.95 opus | 0.97 opus | 0.97 opus |
| `[7168, 768]` | 共享专家的下投影 | 7.2 | 0.77 opus | 0.82 opus | 0.80 opus | 0.80 opus |
| `[144, 7168]` | KDA `f_a` 和 `b` | 7.3 | 0.65 skinny | 0.76 skinny | 0.94 opus | 0.91 opus |
| `[1536, 128]` | KDA `f_b` | 5.4 | 0.70 汇编 | 0.69 汇编 | 0.69 汇编 | 0.70 汇编 |
| `[163840, 7168]` | `lm_head` | 535 | 0.95 opus | 0.93 opus | 0.95 opus | 0.95 opus |

56 个点里有 54 个是 AITER 的某个 kernel 更快。最后五行是 SGLang 不经过
`tuned_gemm` 调用的形状，AITER 的行对它们不起作用（本节最后一张表）。

tuner 在同一个权重上反复调用一个 kernel，所以权重待在 GPU 的 256 MB cache 里，
而在 decode 步里它从来不会这样。因此 64 个 token 以内它选出的优胜者又在冷权重上
重新计时（`utils/bench_gemm_cold.py`）：每次调用读另一份拷贝，一个形状的各份拷贝
合计至少 1 GiB。这样测下来有五个形状仍有收益，全部是 AITER 的 `opus` kernel。
每次调用的 GPU 微秒数，先 torch 后 opus，每个值是轮流取的五次计时的中位数：

| 权重 `[N, K]` | 位置 | 层数 | 1 个 token | 2 | 4 | 8 |
|:---|:---|---:|:---|:---|:---|:---|
| `[7168, 3584]` | latent 上投影 | 92 | 17.3, 14.1 | 17.5, 14.2 | 17.6, 14.2 | 17.7, 14.2 |
| `[7168, 1536]` | 注意力输出投影 | 93 | 10.4, 7.9 | 10.2, 7.9 | 10.6, 8.0 | 10.3, 8.0 |
| `[2112, 7168]` | DSA q、kv 和 rope 投影 | 24 | 13.8, 11.8 | 14.1, 11.9 | 13.9, 11.9 | 13.6, 11.9 |
| `[2304, 1536]` | DSA q 上投影 | 24 | 6.6, 5.2 | 6.5, 5.2 | 6.5, 5.2 | 6.5, 5.2 |
| `[4096, 1536]` | indexer query | 24 | 8.5, 5.6 | 8.5, 5.7 | 8.5, 5.7 | 8.5, 5.8 |

在本机上，大约每十次计时就有一次偏高 20% 到 35%，两种 kernel 都是如此，
所以这里单次计时是不够的。3、5、6 和 7 个 token 的测量结果与相邻的
token 数相近。

第二轮在 16 到 64 个 token 下的结果。tuner 里 AITER 的 kernel 更快的 23 个点
在冷权重上重新计了时，括号里是冷权重上的比值：

| 权重 `[N, K]` | 16 个 token | 32 | 48 | 64 | 其中加了行的 |
|:---|:---|:---|:---|:---|:---|
| `[7168, 3584]` | 0.80 opus（0.81） | 1.11 | 1.25 | 1.11 | 16 |
| `[7168, 1536]` | 0.71 opus（0.76） | 0.94 opus（1.05） | 1.18 | 1.13 | 16 |
| `[2112, 7168]` | 1.18 | 1.16 | 1.10 | 0.95 汇编（1.05） | 无 |
| `[2304, 1536]` | 0.91 opus（0.92） | 0.87 opus（0.86） | 0.82 opus（0.82） | 0.85 opus（0.84） | 16、32、48、64 |
| `[4096, 1536]` | 0.78 opus（0.76） | 0.88 opus（0.81） | 0.98 opus（0.97） | 1.01 | 16、32 |
| `[6144, 7168]` | 0.99 opus（1.04） | 0.99 汇编（1.03） | 1.03 | 1.07 | 无 |
| `[1536, 7168]` | 1.27 | 1.24 | 1.05 | 1.12 | 无 |
| `[128, 7168]` | 0.88 汇编（0.85） | 0.87 opus（0.85） | 0.91 汇编（0.86） | 0.93 opus（0.88） | 无 |
| `[32, 7168]` | 0.99 opus（0.94） | 0.96 opus（0.87） | 0.95 opus（0.91） | 1.02 | 无 |
| `[8448, 7168]` | 0.83 opus（0.97） | 1.15 | 1.22 | 1.14 | 无 |
| `[7168, 4224]` | 0.93 汇编（0.89） | 1.03 | 0.97 汇编（1.01） | 1.02 | 无 |

一行只有在两种测量里都更快时才保留。这 23 个点里：

- 8 个加了行（最后一列）。
- 7 个在冷权重上不快，或者只快 3%：`[7168, 1536]` 的 32，`[2112, 7168]` 的 64，
  `[4096, 1536]` 的 48，`[6144, 7168]` 的 16 和 32，`[8448, 7168]` 的 16，
  `[7168, 4224]` 的 48。
- 8 个在两种测量里都更快，但没有加行：`[128, 7168]` 的四个和 `[32, 7168]` 的三个，
  每次调用少 0.4 到 1.0 us，24 层合计每个 decode 步 0.02 到 0.05 ms；
  `[7168, 4224]` 的 16，只有第 0 层有，每步少 2 us。

加了行的大小，按 decode graph 捕获的 batch 大小在冷权重上的计时（启动脚本允许
50 个运行中的请求，见 8.2 节），写法同 1 到 8 个 token 的表。`-` 表示没有行，
那里跑的是 hipBLASLt：

| 权重 `[N, K]` | 12 个 token | 16 | 24 | 32 | 40 | 48 | 50 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| `[7168, 3584]` | 17.5, 13.9 | 17.4, 13.8 | - | - | - | - | - |
| `[7168, 1536]` | 10.6, 7.6 | 10.6, 7.6 | - | - | - | - | - |
| `[2112, 7168]` | - | - | - | - | - | - | - |
| `[2304, 1536]` | 6.0, 5.2 | 6.0, 5.4 | 6.3, 4.7 | 6.2, 5.4 | 6.8, 5.3 | 6.8, 5.5 | 6.8, 5.5 |
| `[4096, 1536]` | 8.3, 5.6 | 8.3, 5.8 | 7.2, 5.9 | 7.7, 6.1 | - | - | - |

冷权重的计时做了三次，换过 GPU，保留下来的行里 opus 的用时是 hipBLASLt 的 0.66 到
0.92 倍。

- 这些行在 SGLang 里：
  `python/sglang/srt/models/kimi_k3_amd/kimi_k31_bf16_tuned_gemm.csv`，和上游给
  本模型在 gfx950 上的 173 行在同一个文件里，共 28 行，`gfx942`、
  304 个 compute unit。`tuned_gemm` 先找 batch 本身的行，没有就向上取整再找：
  16 以内取 2 的幂，以上到 256 取 16 的倍数；还没有就再试下一个 2 的幂。所以 3 个
  token 用 4 的行，12 用 16 的，24 用 32 的，40 用 48 的，50 用 64 的；都没有时这次
  GEMM 用默认的 kernel，对这五个形状就是 hipBLASLt。
- 把这个文件交给 AITER 的是上游的 `kimi_k3_amd/env_defaults.py`。SGLang 解析启动
  参数时，`arg_groups/model_hook.py` 对本模型调用其中的
  `apply_kimi_k31_rocm_env_defaults`：它读出 AITER 解析出的 BF16 GEMM 表，把文件里
  AITER 没有的形状加进去，写到 `/tmp/sglang_aiter_intree_<uid>/` 下，再把
  `AITER_CONFIG_GEMM_BF16` 指向写出的文件，worker 进程继承这个环境变量。AITER 已经
  有行的形状保留 AITER 的行，这 28 行的形状 AITER 都没有。用户自己设了
  `AITER_CONFIG_GEMM_BF16` 时它不动这张表。
- 上游只在 gfx950 上调用它。分支让它在 gfx942 上也被调用，但在 gfx942 上只装这张
  表：它在 gfx950 上另外设的两个默认值（`AITER_OPUS_STAGE2_FP8=0`、
  `SGLANG_K3_RADIX4_TOPK=1`）仍然只在 gfx950 上设，后者在 MI325X 上更慢（6.3 节）。
- 这张表只在 serve 本模型时安装，AITER 这边不需要改动。模型加载时 SGLang 还会在它
  上面叠加 `aiter_tuned_configs/` 下的行（`SGLANG_AITER_INTREE_GEMM_TUNE`，默认
  打开；其中没有本模型的行），已经装上的行原样保留。
- opus kernel 有四个：`opus_gemm_gfx942_wkc_512x16x32x32_1x1_16x16x16_0x0x0`、
  `..._512x16x32x64_...`、`..._512x16x16x64_...` 和 `..._512x32x16x64_...`，
  哪一行用哪一个写在 CSV 里。它们来自 AITER 的 `module_deepgemm_opus`，
  全新安装会在第一次使用时编译它。
- 与 torch 相比，结果最多相差最大输出值的 4.9e-3，小于那里的一个 BF16 步长
  （7.8e-3）。
- 对一个 rank 的一个 decode 步求和：batch 为 1 到 16 时少约 0.7 ms，其中约 0.3 ms
  来自 latent 上投影，0.2 到 0.3 ms 来自注意力输出投影，0.08 到 0.15 ms 来自 DSA
  的形状。17 到 32 时少约 0.06 ms，33 到 50 时约 0.03 ms：那里只有两个、一个 DSA
  形状有行。

decode 重放的是 CUDA graph，而在被捕获的 stream 之外启动的 kernel
只会在捕获时跑一次，之后再也不跑。因此每一行都做了捕获，并在新的输入上重放：

```bash
cd /workspace/sglang/evaluation/kimi-k3.1-pro
SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=0 python3 utils/check_gemm_graph.py
```

脚本和 server 一样，先调用 `apply_kimi_k31_rocm_env_defaults` 装表。
全部 56 个 case（五个形状，1 到 8 个 token，再加上各自的行覆盖到的 12、16、24、
32、40、48、50 和 64）都选了 opus kernel，并与 torch 相差在 4.9e-3 以内，eager
和重放都是如此。

经过 `tuned_gemm` 而没有行的形状：

| 权重 `[N, K]` | 位置 | 为什么没有 |
|:---|:---|:---|
| `[6144, 7168]` | KDA q、k、v 和 g 投影 | 在冷权重上没有哪个 AITER kernel 更快（1 到 32 个 token 时是 torch 的 1.00 到 1.04 倍）；88 MB 用 24 us，这次读取已经是显存的速度 |
| `[1536, 7168]` | DSA 输出门 | 8 个 token 以内 opus kernel 不稳定：有的计时是 9.4 us，有的是 11.0，而 torch 是 10.5；16 个 token 起 tuner 选的就是 hipBLASLt |
| `[128, 7168]`、`[32, 7168]` | indexer key 和 head 权重 | 4 个 token 以内 AITER 的小 N kernel（`skinny`）已经是默认；以上到 64 个 token，收益在每次调用 1 us 以内 |
| `[7168, 4224]`、`[8448, 7168]` | 第 0 层的 dense MLP | 只有一层有，每步各调用一次；16 个 token 时 AITER 的 kernel 在冷权重上每次调用快 1 到 2 us，8 个 token 以内没有测 |

不经过 `tuned_gemm` 的形状，AITER 里即使有行也不会被读到：

| 权重 `[N, K]` | 位置 | 在 gfx942 上跑什么 |
|:---|:---|:---|
| `[6016, 7168]`、`[7168, 768]`、`[896, 3584]` | MoE 前置 GEMM、共享专家的下投影、按列拆分后的上投影 | SGLang 直接调用 torch（`_k3_bf16_gemm`）。1 到 8 个 token 时，AITER 的 kernel 在热权重上对 `[7168, 768]` 每次调用快约 1.5 us；`[6016, 7168]` 的大小与上面的 `[6144, 7168]` 相当 |
| `[144, 7168]`、`[1536, 128]` | KDA 的 `f_a` 和 `b` 投影、`f_b` | SGLang 自己的 tiny GEMM（`kimi_k3_tiny_gemm`），分别到 16 和 12 个 token；以上是 torch |
| `[163840, 7168]` | `lm_head` | SGLang 直接调用 torch。1 到 8 个 token 时 opus 在 tuner 里快 5% 到 7%，轮流计时的中位数相差在 4% 以内 |

### 6.2 Prefill 大小：hipBLASLt 最快，没有加行

prefill 的一个 chunk 是 16384 个 token，最后一个 chunk 可以是任何大小。tuner 的
第二轮覆盖 128 到 16384 个 token（`[7168, 3584]` 只到 2048：2048 个 token 及以上的
调用不在全部行上算它，按列拆分时换成 `[896, 3584]`，按行分片时只在八分之一的行上
算它，最多 2048 行，见第 7 节）。候选是 AITER 的 opus、汇编和 Triton kernel，
以及 hipBLASLt；AITER 在 gfx942 上没有 FlyDSL 的 BF16 GEMM。

hipBLASLt 每次调用的 GPU 微秒数，按 token 数。最后一列是 16384 个 token 时的
TFLOPS，`[7168, 3584]` 是 2048 个 token 时的：

| 权重 `[N, K]` | 位置 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | TFLOPS |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `[7168, 3584]` | latent 上投影 | 27.7 | 38.5 | 57.5 | 97.8 | 168 | - | - | - | 625 |
| `[7168, 1536]` | 注意力输出投影 | 15.2 | 19.7 | 30.1 | 50.2 | 87.6 | 162 | 297 | 574 | 629 |
| `[2112, 7168]` | DSA q、kv 和 rope 投影 | 21.9 | 29.5 | 45.8 | 80.6 | 145 | 233 | 425 | 775 | 640 |
| `[2304, 1536]` | DSA q 上投影 | 10.7 | 11.6 | 14.9 | 22.1 | 36.5 | 60.9 | 113 | 209 | 555 |
| `[4096, 1536]` | indexer query | 11.9 | 15.0 | 20.8 | 36.7 | 59.3 | 95.9 | 177 | 355 | 581 |
| `[6144, 7168]` | KDA q、k、v 和 g 投影 | 40.3 | 59.7 | 98.8 | 180 | 309 | 582 | 1109 | 2039 | 708 |
| `[1536, 7168]` | DSA 输出门 | 17.9 | 24.1 | 35.5 | 54.2 | 93.2 | 184 | 293 | 580 | 622 |
| `[128, 7168]` | indexer key | 8.0 | 9.0 | 10.9 | 15.0 | 19.8 | 31.0 | 55.3 | 104 | 289 |
| `[32, 7168]` | indexer head 权重 | 7.5 | 8.0 | 8.6 | 9.6 | 13.8 | 20.3 | 33.0 | 65.9 | 114 |
| `[8448, 7168]` | 第 0 层的 MLP | 54.0 | 75.4 | 145 | 233 | 473 | 817 | 1453 | 2773 | 716 |
| `[7168, 4224]` | 第 0 层的 MLP | 28.1 | 41.0 | 65.5 | 112 | 191 | 350 | 661 | 1301 | 763 |

最快的 AITER kernel 的用时除以 hipBLASLt 的用时：

| 权重 `[N, K]` | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| `[7168, 3584]` | 1.23 opus | 1.20 opus | 1.16 Triton | 1.44 opus | 1.19 opus | - | - | - |
| `[7168, 1536]` | 1.17 汇编 | 1.15 opus | 1.04 Triton | 1.32 opus | 1.04 opus | 1.15 opus | 1.03 Triton | 1.04 Triton |
| `[2112, 7168]` | 1.08 汇编 | 1.11 opus | 1.13 opus | 1.06 opus | 0.98 opus | 1.21 opus | 1.12 opus | 1.18 Triton |
| `[2304, 1536]` | 0.89 opus | 1.14 汇编 | 1.17 opus | 1.11 opus | 1.00 opus | 1.16 opus | 0.98 Triton | 1.04 Triton |
| `[4096, 1536]` | 1.10 汇编 | 1.15 汇编 | 1.12 opus | 0.96 opus | 1.13 opus | 1.07 opus | 1.11 Triton | 1.05 Triton |
| `[6144, 7168]` | 1.12 opus | 1.15 opus | 1.24 Triton | 1.47 opus | 1.20 opus | 1.20 Triton | 1.10 Triton | 1.17 Triton |
| `[1536, 7168]` | 1.01 汇编 | 1.14 opus | 1.14 opus | 1.23 opus | 1.31 opus | 1.49 opus | 1.23 opus | 1.28 Triton |
| `[128, 7168]` | 1.19 汇编 | 1.27 汇编 | 1.26 汇编 | 1.09 汇编 | 1.15 汇编 | 1.09 opus | 1.05 opus | 1.09 opus |
| `[32, 7168]` | 0.98 opus | 0.81 opus | 1.14 opus | 1.27 opus | 1.24 opus | 1.08 opus | 1.22 opus | 1.15 opus |
| `[8448, 7168]` | 1.08 opus | 1.22 opus | 0.93 Triton | 1.26 opus | 0.91 Triton | 1.03 Triton | 1.08 Triton | 1.03 Triton |
| `[7168, 4224]` | 1.09 汇编 | 1.13 opus | 1.05 opus | 1.16 opus | 1.09 Triton | 1.08 Triton | 0.96 Triton | 0.98 Triton |

4096 个 token 及以上，hipBLASLt 在每个形状上都是最快的，或者与最快的相差在 4%
以内。128 到 2048 个 token，55 个点里有 47 个是 hipBLASLt 更快，AITER 的 kernel
最多慢 47%。tuner 在这 11 个形状上选了别的 kernel 的有 11 个点：上表里小于 1 的
10 个，和 `[2304, 1536]` 在 2048 个 token 时的 1.00（opus 快 0.1 us）。它们也在
冷权重上计了时：

| 权重 `[N, K]` | Token 数 | Kernel | tuner 里它 / hipBLASLt | 冷权重上 |
|:---|:---|:---|:---|:---|
| `[32, 7168]` | 128、256 | opus | 0.98、0.81 | 0.86、1.01 |
| `[2304, 1536]` | 128、2048、8192 | opus、opus、Triton | 0.89、1.00、0.98 | 0.94、1.01、0.87 |
| `[2112, 7168]` | 2048 | opus | 0.98 | 1.11 |
| `[4096, 1536]` | 1024 | opus | 0.96 | 1.00 |
| `[7168, 4224]` | 8192、16384 | Triton | 0.96、0.98 | 0.97、0.98 |
| `[8448, 7168]` | 512、2048 | Triton | 0.93、0.91 | 0.99、0.99 |

- 两种测量里都快 5% 以上的只有 `[2304, 1536]` 在 128 个 token 时，每次调用
  0.5 到 1.2 us；128 的行只服务 65 到 128 个 token 的调用。
- `[2304, 1536]` 在 8192 个 token 时两种测量不一致（2% 对 13%）。按 13% 算，
  一个 4097 到 8192 个 token 的 chunk 在 24 层上合计少 0.4 ms。
- `[7168, 4224]` 上的 2% 到 4% 只在第 0 层：一个 16384 个 token 的 chunk 少
  0.03 ms。

所以 prefill 大小没有加任何行，这些 GEMM 留在 hipBLASLt 上；一个 chunk 里它们
合计多少在 8.1 节。

SGLang 不经过 `tuned_gemm` 的四个形状在 2048 到 16384 个 token 下也交给 tuner
测了（热权重，没有在冷权重上重测）。每格是 hipBLASLt 每次调用的 GPU 微秒数，
和最快的 AITER kernel 与它的比值：

| 权重 `[N, K]` | 位置 | 2048 | 4096 | 8192 | 16384 |
|:---|:---|:---|:---|:---|:---|
| `[6016, 7168]` | MoE 前置 GEMM | 297，1.28 opus | 532，1.40 opus | 1045，1.13 Triton | 2015，1.23 opus |
| `[7168, 768]` | 共享专家的下投影 | 56.0，0.94 opus | 98.7，1.02 opus | 174，0.97 opus | 335，1.00 opus |
| `[896, 3584]` | 按列拆分后的上投影 | 38.8，1.27 opus | 54.5，1.43 opus | 101，1.50 opus | 195，1.07 opus |
| `[1536, 128]` | KDA `f_b` | 8.0，0.82 opus | 9.4，1.24 opus | 15.9，1.09 opus | 25.1，1.16 opus |

`[6016, 7168]` 和 `[896, 3584]` 上 hipBLASLt 都最快。`[7168, 768]` 上 opus 在 2048 和
8192 个 token 时快 6% 和 3%；`[1536, 128]` 上 opus 只在 2048 个 token 时快，6.6 us 对
8.0 us。SGLang 对这些形状的调用没有改。

### 6.3 Router 的 top-k：保留 AITER 的 kernel

SGLang 为本模型的路由还有第二个 kernel，
即 radix-4 router（`SGLANG_K3_RADIX4_TOPK=1`，为 gfx942 和 gfx950 构建），
它在 gfx950 上为本模型打开这个 kernel。在 MI325X 上，它返回的专家与 AITER 的
`biased_grouped_topk` 相同，但更慢：1 到 8 个 token 时每次调用 6.0 到 8.2 us，
对 4.4 到 5.8 us。它保持关闭。

## 7. Prefill：latent 上投影的拆分，按列和按行

TP8 的一个 rank 持有八分之一的专家和注意力 head，但有些权重在每个 rank 上
都是完整的（第 1 节），所以八张 GPU 把同一个乘积算了八遍。
对一个 16384 个 token 的 prefill chunk，不做任何拆分时，在一个 rank 上：

| 每个 rank 上完整计算的部分 | 权重 | 每个 chunk 的 ms，所有层 |
|:---|:---|---:|
| Latent 上投影 | `[7168, 3584]`，92 层 | 109 |
| Router logits 和 latent 下投影：前置 GEMM 的 6016 行中的 4480 行 | 92 层 | 前置 GEMM 的 185 中约 138 |
| DSA q、kv 和 rope 投影 | `[2112, 7168]`，24 层 | 19 |
| Indexer：query 投影、打分、top-k | 24 层 | 第 5 节；打分和 top-k 已经拆分（5.5 节） |

对其中第一项，SGLang 有两种尾段，都让一个 rank 只算上投影的八分之一。两种都来自上游
在 gfx950 上使能本模型的 PR
[sgl-project/sglang#51000](https://github.com/sgl-project/sglang/pull/51000)
（提交 `ea93e2fcd0`），写在只给 ROCm 用的 `KimiK3MoEHipMixin`（`kimi_k3_amd/moe.py`）
里；NVIDIA 走 `kimi_k3.py` 的 `_forward_fused`，不经过它们。两种原先都只在 gfx950 上
能走到，分支让 gfx942 也能走到。一次调用走哪一种，看它的 token 数：

| 一次调用的 token 数 | 尾段 | 一个 rank 算上投影的哪八分之一 |
|:---|:---|:---|
| 少于 2048：decode 和短的 prefill 调用 | 和之前一样 | 不拆，每个 rank 算完整的上投影 |
| 2048 到 4095 | 按列拆分，7.1 节 | 全部行，八分之一的输出列 |
| 4096 及以上 | 按行分片，7.2 节 | 八分之一的行，全部输出列；MoE 前后的逐元素步骤也只在这些行上算 |

- 两个阈值是 SGLang 上游的常量，`kimi_k3_amd/moe.py` 里的
  `_UP_PROJ_COLUMN_SPLIT_MIN_TOKENS` 和 `_ROW_SHARDED_TAIL_MIN_TOKENS`，不是环境变量，
  也不是启动参数。分支没有改它们，也没有在 MI325X 上重新标定。
- 目标 benchmark 的 chunk 是 16384 个 token，走的是按行分片。按列拆分管的是 2048 到
  4095 个新 token 的调用，例如 32000 个 token、cache 命中 90% 的请求，它要 prefill
  的是 3200 个 token。

### 7.1 按列拆分：2048 到 4095 个 token 的调用

`_column_split_tail`：一个 rank 在全部行上只算它自己那八分之一的输出列。其中没有
任何东西依赖 gfx950，分支让 gfx942 也能走到它，靠的是 `kimi_k3.py` 里的两个条件。

| 步骤 | 之前 | 按列拆分 |
|:---|:---|:---|
| All-reduce | 一次：latent 和共享两个部分和，`T x 10752` 个值 | 两次：先是 latent 的和 `[T, 3584]`，然后是共享的和 `[T, 7168]` |
| 上投影 | `[T, 3584]` 乘 `[7168, 3584]`，每个 rank 都算 | `[T, 3584]` 乘本 rank 的 `[896, 3584]`，在两次 all-reduce 之间 |
| 合并 | 上投影 + 共享 + 残差，在一个 kernel 里 | 乘积加进本 rank 的共享部分和里属于它的 896 列，由第二次 all-reduce 补全；然后 + 残差 |
| 共享专家 | 在前置 GEMM 之后 | 在第二个 stream 上，与路由专家并行 |

两种流程的图在下面，默认折叠，都是一个 rank 上的。

<details>
<summary>流程图：一个 rank 上的 MoE 层，每次调用少于 2048 个 token 和 2048 到 4095 个 token</summary>

图里的名字：`gate_up` 是共享专家的 gate 和 up 两半。左边这一支算的是全部 2 个
共享专家：checkpoint 把它们存成一个 6144 个通道的 MLP（第 2 节），本 rank 持有
其中 768 个通道。`logits` 是 router logits；`latent_in` 是 latent 下投影的输出，
也就是路由专家的输入；`shared_part` 和 `latent_part` 是本 rank 的部分和，all-reduce
之后才是完整的值；`W_up` 是 latent 上投影的权重；`residual` 是残差流。

每次调用少于 2048 个 token，也就是 decode 和短的 prefill chunk：

```text
                         x [T,7168]
                              |
            front GEMM, one call: W_front [6016,7168]
                              |
        +---------------------+----------------------+
        |                     |                      |
 gate_up [T,1536]       logits [T,896]      latent_in [T,3584]
 (2 shared experts =    (full weight)         (full weight)
  one 6144-wide MLP;          |                      |
  rank's 768 channels)        |                      |
        |                     |                      |
 SiTU(gate) * up           top-16                    |
     [T,768]           ids, w [T,16]                 |
        |                     |                      |
 GEMM [7168,768]              +-----------+----------+
        |                                 |
        |                       routed experts, W4A8
        |                    (rank's 384 of 3072 channels)
        |                                 |
 shared_part [T,7168]            latent_part [T,3584]
        |                                 |
        +----------------+----------------+
                         |
    all-reduce, one call: latent_part and shared_part, T x 10752 values
                         |
        +----------------+----------------+
        |                                 |
 shared [T,7168]                   latent [T,3584]
        |                                 |
        |                              RMSNorm
        |                                 |
        |                       GEMM W_up [7168,3584]
        |                 (full weight: all 8 ranks compute the same)
        |                                 |
        |                        routed_out [T,7168]
        |                                 |
        +----------------+----------------+
                         |
            out = routed_out + shared + residual
```

每次调用 2048 到 4095 个 token，按列拆分；`r` 是 rank 号，0 到 7：

```text
                         x [T,7168]
                              |
            front GEMM, one call: W_front [6016,7168]      (same as above)
                              |
        +---------------------+----------------------+
        |                     |                      |
 gate_up [T,1536]       logits [T,896]      latent_in [T,3584]
 (2 shared experts)           |                      |
        |                     |                      |
   side stream                |     main stream      |
        |                     |                      |
 SiTU(gate) * up           top-16                    |
        |                     |                      |
 GEMM [7168,768]              +-----------+----------+
        |                                 |
        |                       routed experts, W4A8
        |                                 |
 shared_part [T,7168]            latent_part [T,3584]
        |                                 |
        |  (streams joined)    all-reduce #1: latent_part, T x 3584 values
        |                                 |
        |                          latent [T,3584]
        |                                 |
        |                              RMSNorm
        |                                 |
        |                     GEMM W_up[cols] [896,3584]
        |                 (cols = r*896 .. r*896+895: this rank's
        |                  1/8 of the output columns)
        |                                 |
        |                        routed_cols [T,896]
        |                                 |
        +<--------------------------------+
        |        shared_part[:, cols] += routed_cols
        |
 all-reduce #2: shared_part, T x 7168 values
        |
 out = all-reduce result + residual
```

</details>

- 被拆分的只有 latent 上投影这一个 GEMM，而且只拆一次：按它的输出列，也就是按权重
  `[7168, 3584]` 的行，rank `r` 取第 `r x 896` 到 `r x 896 + 895` 行。
- latent 下投影在前置 GEMM 里，两种流程下每个 rank 都完整地算它（本节第一张表的
  第二行）。
- 第一次 all-reduce 省不掉：RMSNorm 要的是 8 个 rank 的 latent 之和，对各个部分和
  分别做 norm 再相加得不到它。
- 第二次 all-reduce 同时做两件事：把 8 个 rank 的共享专家部分和加起来，并把上投影的
  8 个列块拼起来，每个列块只有一个 rank 加过值。

`HIP_VISIBLE_DEVICES=0 python3 utils/bench_colsplit_tail.py` 在单卡上给两种尾段的
kernel 计时，不含 all-reduce。GPU 微秒数：

| Token 数 | GEMM `[7168, 3584]` | 3 路相加 | 之前 | GEMM `[896, 3584]` | 加进 896 列 | 加残差 | 按列拆分 | 节省 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 170 | 27 | 197 | 37 | 8 | 19 | 65 | 132 |
| 4096 | 323 | 57 | 381 | 54 | 9 | 38 | 101 | 280 |
| 8192 | 623 | 114 | 736 | 104 | 15 | 74 | 193 | 544 |
| 16384 | 1188 | 231 | 1419 | 200 | 30 | 159 | 389 | 1029 |

- 按列拆分管的 2048 到 4095 个 token：每层省 132 到 280 us，92 层合计一次调用省
  12 到 26 ms。表里 4096 个 token 及以上的三行现在走 7.2 的尾段，留在这里是因为
  7.2 拿按列拆分作对照。
- 两次 all-reduce 传送的值的数量和之前的一次相同。all-reduce 在 8 个 rank 上的
  代价没有测过（第 8 节），所以一次调用和两次调用之间的差别也没有测过。
- 结果与旧尾段的不是逐 bit 相同。各项是一样的；上投影后的值在 all-reduce 之前
  就舍入进一个 rank 的部分和，而原先它是在 all-reduce 之后加到完整的和上的。
- 2048 个 token 以下，包括 decode，`_forward_fused_hip` 启动的 kernel 及其顺序
  与 gfx942 之前走的路径相同。
- 检查是在按列拆分还管着 2048 个 token 以上全部调用的时候做的，此后它的代码没有
  变。在开头那张表里的 12 层 server 上，`check_logprobs.py` 用 6K 和 40K 个 token 的
  prompt 测出的结果与旧尾段的差别，和同一个 server 两次运行之间的差别差不多大；
  `check_prefill_decode.py` 通过，平均 KL 为 3.5e-3 到 3.9e-3，之前是
  3.7e-3 到 3.9e-3。
- 7.2 的按行分片接走 4096 个 token 及以上的调用之后，在前 48 层的 server 上又查了
  一次落在按列拆分范围里的调用：`check_logprobs.py` 用 3015 到 3029 个 token 的
  prompt 跑两遍，两遍之间 `|dlogprob|` 平均 0.07，和十几个 token 的 prompt（0.07）、
  41K 个 token 的 prompt（0.07）一样。

### 7.2 按行分片的尾段：4096 个 token 及以上的调用

按列拆分只拆了上投影这一个 GEMM。按行分片换了一个方向：一个 rank 只负责一次调用
里八分之一的行，凡是权重在每个 rank 上都完整的步骤，都只在这八分之一的行上算。
下面 `T` 是一次调用的 token 数，`T/8` 是一个 rank 负责的行数。

**上游的做法。** MoE 一侧是 `kimi_k3_amd/moe.py` 的 `_row_sharded_tail`，注意力
输出一侧是 `layer_boundary/residual/attn_bank_hip.py`。和按列拆分一样来自
[sgl-project/sglang#51000](https://github.com/sgl-project/sglang/pull/51000)，只在
ROCm 的路径里，NVIDIA 不经过它：

- 注意力输出在每个 rank 上是部分和。原先用 all-reduce 把它补全，每个 rank 拿到全部
  `T` 行；按行分片改做 reduce-scatter，rank `r` 只拿到第 `r` 段 `T/8` 行上的完整的和。
- MoE 之前的读取在这 `T/8` 行上做：残差相加、attention-residual 聚合和 RMSNorm，
  它们是一个 kernel（第 2 节的 `_agg_kernel`）。
- 专家的权重是按通道拆分的，一个 rank 要在全部 `T` 行上算它的通道。所以专家之前把
  norm 过的输入 all-gather 回全部行，前置 GEMM、共享专家和路由专家照旧在 `T` 行上
  算；专家之后把 latent 和共享两个部分和各做一次 reduce-scatter，回到本 rank 的行。
- 尾段在 `T/8` 行上做：latent 的 RMSNorm、完整的上投影 `[7168, 3584]`，以及上投影、
  共享和残差的三路相加。最后一次 all-gather 把 8 段 `T/8` 行的输出接成完整的残差流，
  下一层照常读它。
- `T` 不是 8 的倍数时补齐到 8 的倍数，补的行是零，没有人读。
- 在 gfx950 上它不需要开关：4096 个 token 及以上的调用默认走它。它上面还有两个默认
  关闭的开关，把更多的步骤放到 `T/8` 行上，见 8.3 节；分支没有把它们带到 gfx942。

**和 SP-MoE 的关系。** 思路和 SGLang 在 EP 下的 SP-MoE 相同（`kimi_k3.py` 的
`_shards_moe_rows`，collective 在 `k3_sp_collective.py`）：注意力输出
reduce-scatter 成 token 分片，MoE 层在本 rank 的分片上跑，之后 all-gather。不同的是
专家权重怎么放，这决定了专家那一段要不要 collective：

| | SP-MoE（EP，注意力 TP） | 按行分片（TP8，本节） |
|:---|:---|:---|
| 一个 rank 持有的专家权重 | 一部分专家，每个都是完整的 | 每个专家的八分之一通道 |
| 专家的输入 | a2a 把每一行直接送到它的专家所在的 rank | all-gather 回全部 `T` 行，每个 rank 在全部行上算自己的通道 |
| 专家之后 | 没有 TP 的 reduce | 部分和 reduce-scatter 回本 rank 的 `T/8` 行 |

流程图在下面，默认折叠。

<details>
<summary>流程图：一个 rank 上按行分片的 MoE 层，每次调用 4096 个 token 及以上</summary>

图里的名字：`T` 是这次调用的 token 数，补齐到 8 的倍数。带 `_r` 的是本 rank 那
`T/8` 行上的完整值，`_part` 是全部 `T` 行上本 rank 的部分和，其余名字和 7.1 的图
相同。

```text
               attention output: o_proj partial sum [T,7168]
                                     |
           reduce-scatter (in place of the attention all-reduce)
                                     |
         attn_out [T/8,7168]: complete sum, this rank's rows only
                                     |
    residual add, attention-residual aggregation, RMSNorm: on T/8 rows
                                     |
                +--------------------+-----------------------+
                |                                            |
         x_r [T/8,7168]                            residual_r [T/8,7168]
       (normed MoE input)                          (stays on this rank)
                |                                            |
           all-gather                                        |
                |                                            |
           x [T,7168]                                        |
                |                                            |
   front GEMM, shared experts, routed experts:               |
   all T rows, on one stream                                 |
                |                                            |
          +-----+--------------------+                       |
          |                          |                       |
shared_part [T,7168]       latent_part [T,3584]              |
          |                          |                       |
   reduce-scatter             reduce-scatter                 |
          |                          |                       |
 shared_r [T/8,7168]        latent_r [T/8,3584]              |
          |                          |                       |
          |                       RMSNorm                    |
          |                          |                       |
          |                GEMM W_up [7168,3584]             |
          |             (full weight, on T/8 rows)           |
          |                          |                       |
          |                 routed_r [T/8,7168]              |
          |                          |                       |
          +------------+-------------+-----------------------+
                       |
     out_r = routed_r + shared_r + residual_r   [T/8,7168]
                       |
                  all-gather
                       |
                 out [T,7168]
```

</details>

每个步骤在多少行上算：

| 步骤 | 按列拆分（7.1） | 按行分片 |
|:---|:---|:---|
| MoE 之前的残差相加、attention-residual 聚合、RMSNorm | `T` | `T/8` |
| 前置 GEMM，top-k，专家输入的量化，共享专家，路由专家 | `T` | `T` |
| Latent 的 RMSNorm | `T` | `T/8` |
| Latent 上投影 | `T` 行乘本 rank 的 `[896, 3584]` | `T/8` 行乘完整的 `[7168, 3584]`，乘法量相同 |
| 上投影、共享、残差相加 | `T`，分两步 | `T/8`，一个 kernel |

一层里的 collective，括号里是一个 16384 个 token 的 chunk 时的大小：

| | 按列拆分（7.1） | 按行分片 |
|:---|:---|:---|
| 注意力输出 `[T, 7168]`（235 MB） | all-reduce | reduce-scatter |
| MoE 的输入 | 没有 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） |
| Latent 部分和 `[T, 3584]`（117 MB） | all-reduce | reduce-scatter |
| 共享部分和 `[T, 7168]`（235 MB） | all-reduce | reduce-scatter |
| MoE 的输出 | 没有 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） |
| 合计 | 3 次 all-reduce | 3 次 reduce-scatter，2 次 all-gather |

共享专家在按列拆分时跑在第二个 stream 上，和路由专家并行；按行分片时两者在同一个
stream 上先后跑。裁剪 server 的 trace 里这个并行没有省下时间：第二个 stream 上的
kernel 全部和路由专家的 kernel 重叠，后者因此慢下来的量，和共享专家单独跑一遍的
耗时相当。

**在 gfx942 上打开它，改了三处。** 都是平台条件，没有新的 kernel、环境变量或启动
参数：

| 改动 | 文件 | 作用 |
|:---|:---|:---|
| `_row_sharded_tail_eligible` 和 `ffn_row_shards_hip` 的平台条件加上 gfx942 | `kimi_k3_amd/moe.py` | MoE 一侧：4096 个 token 及以上的调用走 `_row_sharded_tail` |
| 读取端的 import 和 `completing_fusions` 的条件加上 gfx942 | `layer_boundary/residual/attn_bank.py` | 注意力输出一侧：改做 reduce-scatter，MoE 之前的读取在本 rank 的行上做 |
| `row_shard_bank_hooks_hip` 的调用条件加上 gfx942 | `kimi_k3.py` | 建模型时把上面两侧接到每一层上 |

- 两侧问的是同一个判断（`takes_row_sharded_tail`），所以一次调用在一层里要么两侧都
  按行分片，要么都不。它的其余条件只看模型配置和并行方式，不看层号：裁剪 server 的
  47 个 MoE 层全部走了它，完整模型的 92 个 MoE 层也是同样的条件。
- 这条路径上跑的 kernel 在 gfx942 上原先都有：读取是同一个 `_agg_kernel`，只是只算
  本 rank 的行；GEMM 是 hipBLASLt；三路相加是 `sglang::add3_kernel`，2048 个 token
  以下的路径一直在用它。
- gfx950 的另外两个开关仍然只在 gfx950 上读（8.3 节）。

**Kernel 耗时。** `SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=0 python3 utils/bench_rowshard_tail.py`
在单卡上按 TP8 的形状给两段计时，不含 collective。GPU 微秒数，每个值是五次计时的
中位数。

MoE 之前的读取。一层读 1 到 8 个快照：`attn_res_block_size` 是 12，每 12 层存一个，
层越靠后读得越多，92 个 MoE 层平均 4.4 个：

| Token 数 | 快照数 | 全部行 | 本 rank 的 `T/8` 行 | 省 |
|---:|---:|---:|---:|---:|
| 4096 | 1 | 79 | 14 | 65 |
| 4096 | 4 | 127 | 22 | 105 |
| 4096 | 8 | 204 | 32 | 172 |
| 8192 | 1 | 156 | 24 | 132 |
| 8192 | 4 | 245 | 37 | 208 |
| 8192 | 8 | 390 | 62 | 328 |
| 16384 | 1 | 303 | 42 | 261 |
| 16384 | 4 | 479 | 67 | 413 |
| 16384 | 8 | 750 | 110 | 640 |

尾段。按列拆分的四步是 latent 的 RMSNorm、`[896, 3584]` 的 GEMM、加进 896 列、
加残差；按行分片的三步是 `T/8` 行上的 RMSNorm、完整的 GEMM、三路相加：

| Token 数 | RMSNorm | GEMM `[896, 3584]` | 加进 896 列 | 加残差 | 按列拆分 | RMSNorm | GEMM `[7168, 3584]` | 3 路相加 | 按行分片 | 省 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 14 | 55 | 9 | 37 | 115 | 4 | 58 | 9 | 72 | 43 |
| 8192 | 26 | 105 | 16 | 73 | 219 | 6 | 101 | 14 | 121 | 98 |
| 16384 | 49 | 199 | 30 | 159 | 436 | 9 | 170 | 27 | 207 | 230 |

- 两个 GEMM 的乘法量相同，耗时也接近。省下的主要是逐元素的 kernel：它们的耗时和
  行数成正比，行数少了八分之七。
- 一个 16384 个 token 的 chunk，按每层的快照数把读取省下的加起来是 41 ms，尾段是
  92 x 230 us = 21 ms，合计约 62 ms。一个没有 cache 命中的 128000 个 token 的输入
  约 0.48 s。
- 这是 kernel 耗时的求和，而且省下的大部分是逐元素的 kernel，它们不在 8.1 那张表的
  合计里。同样的求和在下面那个裁剪 server 的形状下是每个 chunk 22 ms，那里
  all-gather 走 RCCL 时实测的 TTFT 少 27 ms，所以这种求和对 kernel 这一部分是
  靠得住的；没有把握的是下面的 collective。

**Collective。** 上面的求和没有算它，而按行分片把每层的 3 次 all-reduce 换成了 3 次
reduce-scatter 加 2 次 all-gather：

- SGLang 在 ROCm 上对这两种 collective 都先试 AITER 的实现，超过大小上限才用 RCCL。
  reduce-scatter 按整个输入算，上限是 AITER 的 all-reduce 上限 64 MiB
  （`AITER_CUSTOM_AR_MAX_SIZE`）；all-gather 按一个 rank 送出的大小算，8 个 rank 时
  上限是 64 MiB（`AITER_CUSTOM_AG_MAX_SIZE`）。
- 这两个上限是 AITER 的默认值，不是在 MI325X 上测出来的分界。all-gather 的那个是
  AITER 登记的 1 GiB pool 装得下的大小：pool 除以 rank 数的两倍。
- 所以一个 16384 个 token 的 chunk 的 3 次 reduce-scatter 走 RCCL，和它们取代的
  all-reduce 一样；2 次 all-gather 走 AITER。`SGLANG_USE_AITER_AG=0` 让 all-gather
  也走 RCCL，启动脚本没有设它。
- 8 个 rank 上这些 collective 各要多久没有测过，所以按行分片在 TP8 下净省多少也
  没有测过。

在裁剪过的 server 上（前 48 层），两种尾段在同一次启动里交替跑。它的 rank 数比 8
少，一个 rank 负责的行更多，上面两张表里省下的比例更小，all-gather 送出的大小是
TP8 的两倍，所以下面的数字说明的是方向，不是 TP8 的收益。一次调用的 TTFT，相对
按列拆分：

| 一次调用的 token 数 | 一个 rank 送进 all-gather 的大小 | 按行分片，all-gather 走 AITER（默认） | 按行分片，all-gather 走 RCCL |
|---:|---:|:---|:---|
| 4096 | 14.7 MB | 快 2.7% | 快 3.6% |
| 8192 | 29.4 MB | 快 0.3% | 快 2.1% |
| 16384 | 58.7 MB | 持平到慢 0.6% | 快 1.4% |

- 目标 benchmark 的 12 种请求（32K 到 128K，cache 命中 0% 到 90%）在默认设置下，
  按行分片和按列拆分的 TTFT 相差在 -0.7% 到 +0.6% 之间；all-gather 走 RCCL 时，
  测过的 4 种（64K 和 128K，命中 0% 和 60%）快 1.2% 到 1.4%。
- 原因在 rank 0 的 trace 里。一个 16384 个 token 的 chunk、48 层的 collective
  kernel 时间：每层的 3 次 all-reduce 合计 369 ms，换成 reduce-scatter 是 214 ms，
  省 156 ms；新增的 94 次 all-gather 走 AITER 时要 162 ms，每次 1.5 到 2.0 ms，
  走 RCCL 时要 138 ms，每次 1.3 到 1.7 ms。前一种合计比按列拆分多 6 ms，后一种少
  23 ms。
- 按 TTFT 的差折算，AITER 的 all-gather 在一个 rank 送出 14.7 MB 时每次慢 0.02 到
  0.05 ms，94 次合计不到 TTFT 的 1%，在两次测量的波动以内；29.4 MB 时每次慢
  0.13 ms，58.7 MB 时慢 0.30 ms。

**两种 all-gather 单独计时。** 上面的差是从 TTFT 和 trace 里折算出来的。在裁剪
server 用的那几张 GPU 之间、server 之外再直接测一遍，两种测法：

- 经 SGLang 的 TP group 调 server 调的那个 `all_gather_into_tensor`，输入是一个
  rank 的 `[行数, 7168]` BF16，`SGLANG_USE_AITER_AG` 在每次调用前切换，两种实现
  交替。一个数是连续 20 次调用的墙钟时间除以 20，取三遍的中位数。这个计时脚本
  不在仓库里。
- AITER 自己的测试，不经过 SGLang，量的是 kernel 时间：
  `python3 op_tests/multigpu_tests/test_allgather.py -d bf16 -s <行数>,7168`。

| 一个 rank 送出 | 经 SGLang：AITER，ms | 经 SGLang：RCCL，ms | AITER 相对 RCCL | AITER 的测试：AITER / RCCL，us |
|---:|---:|---:|:---|:---|
| 1.8 MB | 0.058 | 0.067 | 快 13% | |
| 3.7 MB | 0.106 | 0.108 | 持平 | |
| 7.3 MB | 0.209 | 0.190 | 慢 10% | 211 / 180 |
| 14.7 MB | 0.396 | 0.356 | 慢 11% | 411 / 344 |
| 29.4 MB | 0.778 | 0.685 | 慢 14% | 767 / 673 |
| 58.7 MB | 1.539 | 1.329 | 慢 16% | 1617 / 1318 |

- 两种测法方向相同：一个 rank 送出 3 到 4 MB 以下时 AITER 快，以上时 RCCL 快。
  58.7 MB 时每次差 0.21 ms，94 次是 20 ms，和上面 trace 里的 24 ms、TTFT 里的
  29 ms 对得上。
- 两种实现的下限其实相同。这台机器的 GPU 两两之间各有一条 XGMI 链路，RCCL 的日志
  给它记的是 48 GB/s。all-gather 里每个 rank 要从每个对端各收一份数据，各走各的
  链路，所以最快是一份数据除以链路的速率，和 rank 数无关。RCCL 用的是 ring，但它
  把环铺满了全部链路，实测每条链路 45 GB/s；AITER 是每个 rank 一个 kernel 直接读
  各个对端，实测 39 GB/s。只在两张卡之间测时，两者都是 47 到 48 GB/s。
- AITER 每次调用的固定开销更小，0.02 ms 对 0.03 到 0.05 ms，所以小数据上它快。
  decode 的 collective 都在这一边：`[8, 7168]` 的 all-reduce，AITER 是 0.017 ms，
  RCCL 是 0.029 ms。
- AITER 的 kernel 在同时读几个对端时为什么慢下来，没有查到底。排除了一条：不是
  线程不够。它的另一个 kernel 线程的分法相同、每个线程每轮读的字节数只有八分之一，
  同样的大小上反而到了 41 到 42 GB/s。
- 这些是比 8 少的 rank 数上的结果。TP8 的一个 rank 在 16384 个 token 的 chunk 上
  送出 29.4 MB，在 4096 个 token 的调用上送出 7.3 MB，都落在上表 RCCL 更快的
  范围里；但 8 个 rank 之间每个 rank 要同时读 7 个对端，没有测过。在 8 张卡上测它，
  在 AITER 的仓库里跑：

  ```bash
  for rows in 512 1024 2048; do
    python3 op_tests/multigpu_tests/test_allgather.py -t 8 -d bf16 -s ${rows},7168
  done
  ```

  512、1024 和 2048 行对应 4096、8192 和 16384 个 token 的调用。看汇总表里
  `withGraph` 为 False、`dim` 为 0 的两行：`use_custom` 为 False 的是 RCCL，为
  True 的是 AITER。

**检查。** 在同一个裁剪 server 上（前 48 层，47 个 MoE 层），用的是分支的代码和
启动脚本设的环境变量，indexer 的行拆分开着。两种尾段靠一个只在测试进程里生效的
hook 来回开关，hook 不在仓库里：

- `smoke_test.py` 通过。
- `check_prefill_decode.py` 通过：按行分片时平均 KL 为 3.9e-3 到 4.5e-3，按列拆分时
  也是 3.9e-3 到 4.5e-3。它的 prefill 调用有 5587 到 16305 个 token，每一次都走了
  按行分片。
- `check_logprobs.py`，6K 和 40K 个 token 的 prompt，两种尾段各跑两遍：两种尾段之间
  的差别（`|dlogprob|` 平均 0.06 到 0.09）和同一种尾段两遍之间的差别（0.06 到
  0.09）一样大。
- 4096 到 4681 个 token 的调用另查了一遍：只有这一段的 3 次 reduce-scatter 输入都
  不超过 64 MiB，走的是 AITER 而不是 RCCL。`check_logprobs.py` 用 4215 到 4229 个
  token 的 prompt，每个 prompt 是一次调用：两种尾段之间 `|dlogprob|` 平均 0.06 到
  0.08，同一种两遍之间 0.06 到 0.07。
- all-gather 改走 RCCL 时，同样的三项也通过：平均 KL 为 3.9e-3 到 4.3e-3；两种
  all-gather 之间 `|dlogprob|` 平均 0.07 到 0.08，同一种两遍之间 0.05 到 0.09。
- 以上各项是 `--mem-fraction-static` 还是 0.85 时跑的。下面两项是 0.90 下重测的。
- 显存和 5.5 节只开行拆分时一样：8 个 128K 的 prompt 同时发出，再加三轮不清缓存的
  混合长度，torch 持有的显存最多 235.5 GiB，设备空闲最少 13.5 GiB，server 没有
  退出。8 个 128K 的 prompt 到最后一个出第一个 token 是 123.1 s，0.85 时是 122.6 到
  123.2 s。
- 最后不带 hook 再跑一遍，用的就是分支的代码和启动脚本的参数、环境变量：
  `smoke_test.py` 通过；`check_prefill_decode.py` 的平均 KL 为 3.9e-3 到 4.3e-3；
  `check_logprobs.py` 用 6K 个 token 的 prompt 跑两遍，`|dlogprob|` 平均 0.07；
  8 个 128K 的 prompt 同时发出、每个再生成 2048 个 token，没有退出，server 日志里
  没有 `HSA_STATUS_ERROR_OUT_OF_RESOURCES`。这一遍每 0.5 秒读一次驱动的计数，
  空闲最少 10.2 GiB，比上一条低 3 GiB。两个读数的来源不同：上一条是 HIP 运行时的
  计数，在每次 indexer 调用前后读；这一条是驱动的计数，它把 torch 已经还回、驱动
  尚未回收的块也算作已用（3.6 节），给出的是空闲的下限。

`kimi_k3_amd/moe.py` 的其他路径仍然只在 gfx950 上：按行分片上面的两个开关
（`SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT`、
`SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM`，8.3 节）、融合的 latent 尾段，以及经由
AITER 调优表的合并 GEMM。

## 8. 长 prefill 加起来是多少，以及还有哪些未决事项

### 8.1 128K prefill 的 kernel 耗时

一个没有 cache 命中的 128000 个 token 的输入是 7 个 16384 个 token 的 chunk
和一个 13312 个的。本文测过的 kernel 在一个 rank 上加起来如下；按 chunk 测量的
部分按其 token 数折算。

| 部分 | 分支之前：AITER W4A8、Triton 打分、每个 rank 算全部 indexer 行和完整的上投影，s | 分支：pyhip W4A8、FlyDSL 打分、indexer 按行拆分、上投影按行分片，s | 来源 |
|:---|---:|---:|:---|
| BF16 GEMM | 4.6 | 3.8 | 每个 chunk 585 和 491 ms，见下表 |
| 路由专家 | 4.4 | 2.5 | 3.4 节 |
| Indexer 打分和 top-k | 16.9 | 0.3 | 5.1、5.2 和 5.5 节 |
| 稀疏注意力 | 0.9 | 0.9 | 5.3 节 |
| KDA delta rule | 0.8 | 0.8 | 12 个 head 下的 Triton `chunk_kda`：每层每个 chunk 1.54 ms |
| 合计 | 27.6 | 8.3 | 各部分舍入之前的和 |

这不是对 prefill 时间的预测。没有计入合计的有：collective（all-reduce、
reduce-scatter、all-gather，以及 indexer 的汇集），KDA 的短卷积和 norm，
逐元素的 kernel（聚合、RMSNorm、SiTU、量化、各个加法），cache 的写入，
以及 kernel 之间的 Python，eager 的 prefill 在每个 chunk 的每一层
都要付这部分开销。按行分片省下的约 0.48 s（7.2 节）大部分在逐元素的 kernel 里，
所以也不在这张表里。右边一列里，indexer 的 0.3 s 是按得分数折算的（5.5 节），
没有在 8 个 rank 上测过。

一个 16384 个 token 的 chunk 的 BF16 GEMM，来自单卡上的
`HIP_VISIBLE_DEVICES=0 python3 utils/bench_prefill_chunk.py`（hipBLASLt，每次调用的
GPU 微秒数）：

| GEMM | 权重 `[N, K]` | 层数 | 每次调用的 us | 每个 chunk 的 ms，所有层 |
|:---|:---|---:|---:|---:|
| MoE 前置 GEMM | `[6016, 7168]` | 92 | 2012 | 185.1 |
| KDA q、k、v 和 g 投影 | `[6144, 7168]` | 69 | 2050 | 141.5 |
| Latent 上投影，不拆 | `[7168, 3584]` | 92 | 1189 | 109.4 |
| Latent 上投影，按列拆分：本 rank 的列 | `[896, 3584]` | 92 | 200 | 18.4 |
| Latent 上投影，按行分片：本 rank 的 2048 行 | `[7168, 3584]` | 92 | 170 | 15.6 |
| 注意力输出投影 | `[7168, 1536]` | 93 | 573 | 53.3 |
| 共享专家的下投影 | `[7168, 768]` | 92 | 336 | 30.9 |
| DSA q、kv 和 rope 投影 | `[2112, 7168]` | 24 | 778 | 18.7 |
| DSA 输出门 | `[1536, 7168]` | 24 | 584 | 14.0 |
| Indexer query | `[4096, 1536]` | 24 | 356 | 8.5 |
| KDA `f_a` 和 `b` | `[144, 7168]` | 69 | 106 | 7.3 |
| DSA q 上投影 | `[2304, 1536]` | 24 | 213 | 5.1 |
| DSA q absorb 和 v absorb（`bmm`） | `[12, 128, 512]`、`[12, 512, 128]` | 24 | 108, 101 | 5.0 |
| Indexer key、head 权重 | `[128, 7168]`、`[32, 7168]` | 24 | 103, 71 | 4.2 |
| KDA `f_b` | `[1536, 128]` | 69 | 26 | 1.8 |

- 上投影的三行里一个 chunk 只走一行。585 ms 是其余各行加上“不拆”那一行，491 ms
  是其余各行加上“按行分片”那一行，一个 16384 个 token 的 chunk 走的就是它；它的
  170 us 来自 7.2 节的 `bench_rowshard_tail.py`。
- 最大的两个跑在约 700 TFLOPS。AITER 的 tuner 在 128 到 16384 个 token 下测了这些
  形状：4096 个 token 及以上，它没有找到比 hipBLASLt 快 4% 以上的 kernel（6.2 节）。

### 8.2 未决事项

完整模型在 TP8 下跑过，结果在评测指南里：加载和显存的那些行、多模态检查、
GPQA-Diamond，以及性能测试的全部 36 组（8 个并发）。5.5 节的行拆分和预留、
7.2 节的按行分片不在这些运行的代码里，还没有在 8 卡上跑过。本文的一切仍然是
kernel 测量，或者是在裁剪过的 server 上做的检查。性能测试给出了 8 个请求在跑时
的 decode 步耗时，27 到 28 ms；8 卡上还缺的是一次长 prefill 里各 kernel 的耗时
（评测指南的 `run_profile.sh` 能录下这样的 trace，本文还没有用到它），以及
1 到 7 个请求在跑时的 decode 步耗时。
已知的未决事项如下，能给出大小的按从大到小排列：

- **长 prefill 的 collective。** 一个 16384 个 token 的 chunk 在每个 MoE 层做 3 次
  reduce-scatter（输入 235 MB、117 MB 和 235 MB）和 2 次 all-gather（每个 rank 送出
  29 MB），见 7.2 节。reduce-scatter 的输入超过 AITER 的 64 MiB 上限
  （`AITER_CUSTOM_AR_MAX_SIZE`），SGLang 回退到 RCCL；all-gather 走 AITER。这一项
  可能和 8.1 那张表里的任何一行一样大，而它在 8 个 rank 上没有计过时。三种
  collective 各有一个同样没有在 8 个 rank 上测过的选择，下面的数字都来自 rank 数
  更少的测量（7.2 节）：
  - all-gather：启动脚本保持默认，走 AITER。一个 rank 送出 3 到 4 MB 以上时 RCCL
    快 10% 到 16%，裁剪过的 server 上 TTFT 因此少 1.1% 到 1.7%。7.2 节给了在 8 张
    卡上直接比较两者的命令。如果 8 个 rank 上也是 RCCL 快，有两种设法：
    `SGLANG_USE_AITER_AG=0` 让 all-gather 全走 RCCL；或者用
    `AITER_CUSTOM_AG_MAX_SIZE` 把 AITER 的上限降到测出来的分界，小的仍然走
    AITER。这个部署里走这条路径的只有按行分片的两次 all-gather，两种设法效果相同。
  - reduce-scatter：调高上限，让 AITER 接下这些大小。输入 29 到 59 MB 时两种实现
    相差不到 3%，看不出调高的好处。
  - all-reduce：2048 到 4095 个 token 的调用每层做 3 次（7.1 节），输入 15 到
    59 MB，都在 AITER 的 64 MiB 上限以内。输入 29 到 59 MB 时 RCCL 快 11% 到 15%，
    分界在 10 MB 上下；`AITER_CUSTOM_AR_MAX_SIZE` 可以把上限降到那里。同一个变量
    也是 reduce-scatter 的上限：降下来之后，4096 到 4681 个 token 的调用的
    reduce-scatter 也改走 RCCL。
- **Indexer 的汇集**（5.5 节）：按行拆分之后，每个 DSA 层每次调用多一次汇集，一个
  没有 cache 命中的 128K 请求合计 25 GB。它在 8 个 rank 上要多久没有测过；最少行数
  1024 也没有在 MI325X 上标定。
- **前置 GEMM 中重复的行**（第 7 节）：router 和 latent 的行
  在每个 rank 上占一个 chunk 的 138 ms，占一个 128K prefill 的 1.1 s，
  如果拆分到 8 个 rank 上只会剩下八分之一。在 gfx950 上，SGLang 让每个 rank
  只算这些行里自己的那一份（`SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT`）。
  它建在按行分片的尾段之上，在 gfx942 上还走不到，见 8.3 节。
- **KDA delta rule**：用 Triton kernel 时占一个 128K prefill 的 0.8 s。SGLang
  为它写的 HIP kernel（`kda_prefill_gfx950`）需要 16x16x32 的 BF16 矩阵指令
  和最多 157 KiB 的 LDS，而 gfx942 没有这些。
- **Decode，稀疏注意力**：AITER 的 Gluon kernel 每步可以省 0.3 到 0.5 ms
  （5.4 节）；这个决定需要一次精度评测。
- **Decode，KDA**：SGLang 和 AITER 的融合 KDA decode kernel 是为 gfx950 构建的，
  而且 AITER `v0.1.31.post1` 没有 `flydsl_kda_decode_with_f_b`。
  gfx942 跑的是第 2 节的 Triton kernel。
- **Decode，路由专家**：在 1 到 3 个请求在跑时，pyhip 每步比 AITER 的 kernel 慢
  0.8 到 1.5 ms（3.4 节）。
- **精度**：完整模型的评测只跑过启动脚本的默认设置，也就是 pyhip 的 kernel：
  GPQA-Diamond 94.4%，官方分数 94.2，见评测指南。AITER 自己的 kernel 那一种模式
  没有跑过，两种模式还没有比较过。两种模式的差别
  在于如何舍入专家的输入，AITER 是 MXFP8 值，pyhip 是每个 token 行
  一个 FP32 scale 的 FP8，也在于 down GEMM 的输入是否量化（3.5 节）。只有这样的
  评测才能衡量这一点。如果评测结果偏向 MXFP8 值，3.3 节的 2 的幂 scale
  规则能让 pyhip 的 kernel 以同样的速度得到这些值；如果一行里的大输入
  确实有影响，专家的输入每 128 列一个 scale 正是 vLLM 在 Hopper 上用的做法，
  而 pyhip 给 TP rank 的 kernel 需要把它加进去。
- **并发**：`launch_tp8_server.sh` 传入 `--max-running-requests 50
  --cuda-graph-max-bs-decode 50`，decode graph 捕获 1、2、4、8、12、16、24、32、
  40、48 和 50 的 batch。50 是它的 KDA state pool 允许的上限：150 个 slot，每个
  运行中的请求占 3 个，更大的值 SGLang 会压到 50 并给出警告。在裁剪过的 server 上，
  用启动脚本自己的参数：
  - 到 50 的 graph 每张 GPU 占 0.82 GB，到 4 是 0.29 GB；12 层和 24 层的 server
    上一样。
  - 显存，每 0.5 秒读一次驱动的计数（`amd-smi` 报的那个数，是空闲的下限，见
    3.6 节）：启动之后 GPU 空闲 21.5 GiB；64 个 1.5K 到 4.4K token 的 prompt 同时
    发出、50 个在跑时，空闲最少 12.4 GiB；8 个 128K 的 prompt 同时发出时最少
    13.2 GiB，每个再生成 2048 个 token 时最少 10.2 GiB；8 个长度不等、最长 128K 的
    prompt 同时发出三轮，最少 10.6 GiB（5.5 节和 7.2 节）。`check_prefill_decode.py`
    和 `check_logprobs.py` 通过。
  - 运行中的请求占着的 state slot 不能留给 cache 的前缀。50 个在跑时一个也不剩：
    64 个 prompt 里每种 cache 命中模式有 15 个没有命中，4 个在跑时是 1 到 3 个。
    8 个在跑时占 24 个 slot，剩 126 个。
  - 超过 50 个请求要同时加大 state pool，每个请求 3 个 slot。`--max-running-requests 64
    --cuda-graph-max-bs-decode 64 --max-mamba-cache-size 192` 能启动并通过同样的
    检查，graph 占 0.94 GB；多出的 42 个 slot 在完整模型上估计从 KV cache 拿走
    2.2 GB。

  同时在跑的请求先受 KV cache 限制，超出的在队列里等。它的大小由启动脚本的
  `--mem-fraction-static 0.90` 定：评测指南记的是 8 卡上 1,227,968 个 token，够
  8 个 128K 输入、2K 输出的请求同时在跑（1.04 M 个 token）。配方的 0.85 是
  440,960 个 token，只够 3 个 128K 的请求。

### 8.3 后续可以优化的点：按行分片上面的两个开关

7.2 节的按行分片把 MoE 前后的逐元素步骤和上投影放到了本 rank 的 `T/8` 行上。前置
GEMM 里 router 和 latent 下投影的 4480 行仍然在全部 `T` 行上算，每一层的输出也还
要 all-gather 回全部行。上游在 gfx950 上有两个建在按行分片之上的开关，把这两处也
放到 `T/8` 行上。它们和按行分片来自同一个 PR
（[sgl-project/sglang#51000](https://github.com/sgl-project/sglang/pull/51000)），
只在 ROCm 的路径里，NVIDIA 不经过它们。两个开关默认关闭，上游 cookbook 里 MI350X
和 MI355X 要做 prefill 的配方都打开了。这两条路径只在 gfx950 上走得到，分支没有
改这一点：在 gfx942 上设了开关，前置 GEMM 和残差流的做法都不变，唯一的变化是
注意力的输出投影直接写进补齐到 8 的倍数的行里，省掉 reduce-scatter 之前的一次
拷贝。本节是读代码得到的分析，数字是按行数从本文已有的测量折算出来的估计，没有在
MI325X 上测过。

| 开关 | 做什么 |
|:---|:---|
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT=1` | 前置 GEMM 里 router 和 latent 下投影的行、top-k 和专家输入的量化，都只在本 rank 的 `T/8` 行上算。all-gather 回全部行的是量化后的专家输入和 top-k，以及共享专家要读的 norm 过的输入 |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM=1` | MoE 的输出留在本 rank 的行上，不做最后那次 all-gather。下一层注意力之前的读取也在这些行上做，读出的输入再 all-gather 回全部行 |

第二个开关和 SP-MoE 让残差流留在分片上的做法（`SGLANG_K3_SP_ATTN_RES`）是同一个
思路。流程图在下面，默认折叠，是 TP8 的一个 rank 上、一次 4096 个 token 及以上的
调用，两个开关都打开；不带开关的图在 7.2 节。

<details>
<summary>流程图：gfx950 上按行分片的 MoE 层，两个开关都打开</summary>

图里的名字和 7.2 节的图相同：`T` 是这次调用的 token 数，补齐到 8 的倍数；带 `_r`
的是本 rank 那 `T/8` 行上的完整值，`_part` 是全部 `T` 行上本 rank 的部分和。

```text
               attention output: o_proj partial sum [T,7168]
                                     |
                              reduce-scatter
                                     |
    residual add, attention-residual aggregation, RMSNorm: on T/8 rows
                                     |
           +-------------------------+---------------------------+
           |                                                     |
    x_r [T/8,7168]                                     residual_r [T/8,7168]
           |                                                     |
           +---------------------------+                         |
           |                           |                         |
      all-gather        GEMM W_front[1536:] [4480,7168]          |
     (side stream)    (router + latent rows, on T/8 rows)        |
           |                           |                         |
      x [T,7168]    logits [T/8,896], latent_in [T/8,3584]       |
           |                           |                         |
           |              top-16, MXFP8 quantization             |
           |                           |                         |
           |               all-gather (side stream):             |
           |       FP8 input, scales, top-k ids and weights      |
           |                           |                         |
   GEMM [1536,7168]          routed experts, W4A8                |
    SiTU(gate) * up              (all T rows)                    |
    GEMM [7168,768]                    |                         |
     (all T rows)                      |                         |
           |                           |                         |
 shared_part [T,7168]        latent_part [T,3584]                |
           |                           |                         |
    reduce-scatter              reduce-scatter                   |
     (side stream)               (side stream)                   |
           |                           |                         |
  shared_r [T/8,7168]         latent_r [T/8,3584]                |
           |                           |                         |
           |                        RMSNorm                      |
           |                           |                         |
           |                 GEMM W_up [7168,3584]               |
           |              (full weight, on T/8 rows)             |
           |                           |                         |
           |                  routed_r [T/8,7168]                |
           |                           |                         |
           +-------------+-------------+-------------------------+
                         |
       out_r = routed_r + shared_r + residual_r   [T/8,7168]
                         |
      left on this rank's rows: no all-gather
   (the next layer's attention read runs there)
```

</details>

每个步骤在多少行上算：

| 步骤 | 现在（7.2 节的按行分片） | 两个开关都打开 |
|:---|:---|:---|
| 注意力之前的读取：attention-residual 聚合、RMSNorm | `T` | `T/8` |
| MoE 之前的读取：残差相加、attention-residual 聚合、RMSNorm | `T/8` | `T/8` |
| 前置 GEMM 里 router 和 latent 下投影的 4480 行 | `T` | `T/8` |
| Top-k，专家输入的量化 | `T` | `T/8` |
| 共享专家，路由专家 | `T` | `T` |
| Latent 的 RMSNorm 和上投影，上投影、共享、残差相加 | `T/8` | `T/8` |

一层里的 collective，括号里是一个 16384 个 token 的 chunk 时的大小：

| | 现在（7.2 节） | 两个开关都打开 |
|:---|:---|:---|
| 注意力的输入 | 没有 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） |
| 注意力输出 `[T, 7168]`（235 MB） | reduce-scatter | reduce-scatter |
| MoE 的输入 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） | 同左，另加一次 all-gather：专家的 FP8 输入、scale 和 top-k，每个 rank 7.8 MB |
| Latent 部分和 `[T, 3584]`（117 MB） | reduce-scatter | reduce-scatter |
| 共享部分和 `[T, 7168]`（235 MB） | reduce-scatter | reduce-scatter |
| MoE 的输出 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） | 没有：输出留在本 rank 的行上 |
| 合计 | 3 次 reduce-scatter，2 次 all-gather | 3 次 reduce-scatter，3 次 all-gather |

在 MI325X 上估计能省多少，一个 rank、一个 16384 个 token 的 chunk，92 层合计：

| 部分 | 现在 | 打开之后 | 每个 chunk 省 | 每个 128K prefill 省 | 需要的开关 |
|:---|---:|---:|---:|---:|:---|
| 前置 GEMM 里 router 和 latent 的行 | 138 ms | 约 17 ms | 约 121 ms | 约 0.9 s | `..._ROUTED_FRONT` |
| 注意力之前的读取 | 约 47 ms | 约 7 ms | 约 40 ms | 约 0.3 s | `..._STREAM` |

- 138 ms 是第 7 节开头那张表的数字；17 ms 是它的八分之一，`[4480, 7168]` 在
  2048 行上没有单独测过。
- 注意力之前的读取和 MoE 之前的读取是同一个 kernel（`_agg_kernel`），这一行用的是
  7.2 节给后者计的时：按每层的快照数相加，全部行约 47 ms，`T/8` 行约 7 ms。注意力
  的读取没有单独测过。
- 没有算进去的：top-k 和量化这些逐元素的 kernel，以及 collective 的变化。

在 gfx942 上打开它们要动的地方，都没有试过：

- **`..._ROUTED_FRONT` 依赖 SGLang 自己的 gfx950 W4A8 kernel。** `shard_front` 在
  `T/8` 行上把专家的输入量化成 MXFP8（`k3_a8w4_gfx950.quant_mxfp8`），all-gather 的
  是量化后的值，专家的 kernel 直接读它。gfx942 上的专家走 AITER 的 `fused_moe`，
  交给它的是 BF16 的输入，量化在 AITER 里面（第 3 节）。要走这条路，或者
  all-gather BF16 的输入，每个 rank `[T/8, 3584]`，一个 16384 个 token 的 chunk 时
  是 15 MB；或者让 AITER 的入口接受已经量化的输入。
- **`..._STREAM` 是 SGLang 里的条件，不涉及 kernel。** `attn_bank.py` 里读 stream 的
  三处只认 gfx950，把各层串起来的 `link_hip_paths` 也只在 gfx950 上调用。
- **Collective 要在 8 卡上测。** 两个开关把每层的 all-gather 从 2 次变成 3 次，
  多出的那次是 7.8 MB。all-gather 走 AITER 还是 RCCL 的问题（7.2 节、8.2 节）在
  这里同样存在。
- **检查。** 打开之后要重跑 7.2 节的检查。
