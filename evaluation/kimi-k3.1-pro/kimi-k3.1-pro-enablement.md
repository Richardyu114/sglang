# Kimi-K3.1-Pro 在 MI325X（gfx942）上的使能记录

为了在 8 张 AMD Instinct MI325X（gfx942）上以 TP8 部署
`moonshotai/Kimi-K3.1-Pro` 所做的工作：一层里每个部分跑哪些 kernel，在哪个仓库
改了什么、为什么改，以及测到了什么。
[评测指南](kimi-k3.1-pro-evaluation-guide.md)是部署的操作步骤；本文记录这些选择
背后的依据。

代码：

| 仓库 | 版本 | 改动 |
|:---|:---|:---|
| [sglang](https://github.com/Richardyu114/sglang) | 分支 `kimi-k31-pro-gfx942`，基于 `v1.0.0` | `mxfp4.py`：gfx942 kernel 读取的专家权重布局、MI325X 上的 W4A8 专家；W4A8 的权重布局由 AITER 的 `shuffle_moe_a8w4_gfx942` 给出，SGLang 里没有 pyhip。`dsa_indexer.py`、`dsa_indexer_hip.py`：prefill 的 DSA indexer 打分改用 AITER 的 FlyDSL kernel（5.1 节）；打分和 top-k 按行拆分到各个 rank，`distributed/bootstrap_rocm.py` 是它需要的显存预留（5.5 节）。`kimi_k3.py`、`kimi_k3_amd/moe.py`、`layer_boundary/residual/attn_bank.py`：长 prefill 的 latent 上投影拆分到各个 rank，2048 到 4095 个 token 的调用按列，4096 个及以上按行（第 7 节）。`kimi_k3_amd/kimi_k31_bf16_tuned_gemm.csv`：decode batch 大小下五个 BF16 GEMM 在 MI325X 上的 kernel 行；`kimi_k3_amd/env_defaults.py`、`arg_groups/model_hook.py`：在 gfx942 上也把这张表交给 AITER（第 6 节）。`kda_gfx942_prefill.py`、`kda_triton.py`、`kda_backend.py`：KDA 的 prefill 在 gfx942 上改用 AITER 的 FlashKDA（10.2 节）。`kda_decode_gfx950.py`、`kda_fused_decode_gfx950.py`、`kda_backend.py`：KDA 的 decode 在 gfx942 上用融合的 HIP C++ kernel（10.3 节）。`kimi_k3.py`：256 个 token 以内的调用合并 KDA 的输入投影（10.4 节）。`fla/kda.py`、`dsa_indexer.py`、`env_defaults.py`、`runtime_context.py`：10.5 节的几处。四项 prefill 优化的文件列在 13.1 节，DFLASH 投机解码的在 14.1 节。以及本目录 |
| [aiter](https://github.com/Richardyu114/aiter) | 分支 `kimi-k31-pro-gfx942`，基于 `v0.1.31.post1` | 把 pyhip 接成 gfx942 上 W4A8 专家的第二个 kernel 后端：安装依赖、加载时的权重布局入口、`fused_moe` 里的分发（3.3 节）。FlashKDA 在 gfx942 上的配置、分段门槛和 Triton 路径的 kernel 内快照（10.2 节）。DSA prefill 稀疏注意力的 FlyDSL kernel（13.2 节）；`fused_moe` 接收调用方量化好的输入（13.3 节） |
| [pyhip](https://github.com/Richardyu114/pyhip) | 分支 `kimi-k31-pro-gfx942`，基于 `tingqli/pyhip` `xiaomi-355-opt` 的 `05142fb` | 它的 `a8w4` MoE kernel 支持本模型的分片宽度（3.3 节）；调优表有投机解码 verify 的行数（14.4 节）。由 AITER 作为依赖安装，和 FlyDSL 一样 |

第 3 到 8 节的 kernel 数字都是 2026-12-07 到 2026-12-10 在一台空闲节点的一张 MI325X 上
测的，环境是 ROCm 10.0.0、torch 2.11.0+rocm10.0.0 和 FlyDSL 0.5.5。写明来自裁剪 server 的
数字是下表第三行那个 server 的读数。第 9 节和 5.3、5.4 节是 2026-12-11 测的，第 9 节在
8 张卡上、用的是完整模型。第 10 节是 2026-12-14 测的；其中 10.6 节里 indexer 的行拆分和
MoE 的按行分片这两项的对照是 2026-12-15 测的，5.5 和 7.2 节各引了自己那一项的数。第 11 节
把 KDA 的工作按一条线汇总：
`chunk_kda`、FlashKDA 的两版、预热的做法，以及和 GDN 的参考实现的对照。附录 A 是
2026-12-15 的一次诊断：同一个 kernel 在 server 里比单独跑慢，原因是功耗上限下的降频和负载的
轻重交替；第 3 到 8 节和第 11 节里单独跑 kernel 得到的绝对值都要带着它读。
第 12 节是相对 `22df28ea35` 的总结：做了哪些优化、每一项单独的收益，以及 36 组逐格的对比。
第 13 节是之后加的四项 prefill 优化：做法、和参考实现的差别、消融、GPQA 和检查，2026-12-21 和
12-22 测的。第 14 节是 DFLASH 投机解码，2026-12-19 到 12-23 测的。第 15 节总结第 12 节
之后新增的部分（第 13、14 节）：各自的收益，以及最新的 36 组对 12-15 那张表的增量。

这些数字是什么、不是什么：

| 层级 | 状态 |
|:---|:---|
| 单卡上、一个 TP8 rank 形状下的 kernel | 已测量；第 3 到 8 节 |
| 单卡上 SGLang 的路由专家层，每种专家模式 | 已检查；3.7 节 |
| SGLang 的改动在运行中的 server 里 | 每项改动都在一个裁剪过的 server 里跑过：只保留模型的前 12 层（5.5 节和 7.2 节是前 48 层），只用一部分 GPU。它能启动并生成（`smoke_test.py`），并通过 `check_logprobs.py` 和 `check_prefill_decode.py`。这个 server 不是实际部署：它的一个 rank 持有每个被拆分维度的八分之一以上，所以它覆盖的是 SGLang 的代码路径，而不是 TP8 rank 形状下的 kernel（第 6 节的五个 GEMM 形状它只有三个）。本文用到它的读数只有两处，都写明了：5.5 节的显存，和 7.2 节两种尾段的对照（TTFT 的相对差，以及一份 trace 里 collective 的耗时）。7.2 节另有一组在它用的那几张 GPU 之间、server 之外测的 all-gather 计时 |
| 8 卡上的完整模型 | 跑过，正式结果在评测指南里：加载和显存、多模态检查、GPQA-Diamond、DeepSWE，以及性能测试的全部 36 组。本文第 9 节是 8 卡上的 trace 和 4 组快测：分支各项改动的前后对比，跑在热的 kernel 缓存上，不是正式数据；9.9 节是干净环境下的 36 组和之前那张表的对比。第 3 到 8 节没有 serving 层面的测量 |

本文用到的脚本在本目录的 `utils/` 下，每个文件的开头写了用法。命令都从本目录
运行：

| 脚本 | 用在哪里 |
|:---|:---|
| `bench_moe_modes.py` | 3.4 节：三种专家模式的 kernel 耗时 |
| `check_moe_layer.py` | 3.7 节：SGLang 的路由专家层对照 torch 参考实现 |
| `test_aiter_moe_k31.py` | `check_moe_layer.py` 用它的参考实现；单独运行时，它把 SGLang 的权重准备抄在脚本里，直接调用 `aiter.fused_moe` |
| `bench_mqa_logits.py` | 5.1 节：indexer 打分的两个 kernel |
| `bench_sparse_mla.py` | 5.3、5.4、13.2 节：稀疏注意力，SGLang 的 Triton kernel 对照 AITER 的 Gluon kernel 和 FlyDSL kernel |
| `bench_gemm_cold.py` | 第 6 节：冷权重上的 BF16 GEMM 计时 |
| `check_gemm_graph.py` | 第 6 节：BF16 GEMM 的 kernel 行在 CUDA graph 重放下的检查 |
| `bench_colsplit_tail.py` | 7.1 节：latent 上投影不拆和按列拆分的尾段 |
| `bench_rowshard_tail.py` | 7.2 节：按行分片的读取和尾段，对照按列拆分 |
| `bench_prefill_chunk.py` | 8.1 节：一个 prefill chunk 的 BF16 GEMM 和 KDA |
| `bench_kda_prefill.py` | 10.2 节：KDA 的 prefill，SGLang 的 `chunk_kda` 对照 AITER 的 FlashKDA |
| `smoke_test.py`、`check_prefill_decode.py`、`check_logprobs.py` | 对运行中的 server 的检查，上表里的裁剪 server 用的就是它们 |

3.3 节的入口开销、3.5 和 3.6 节、5.2 节和 6.3 节的测量脚本不在仓库里；
5.5 节和 7.2 节在裁剪 server 上开关两条路径用的 hook 和发请求的脚本也不在，
7.2 节经 SGLang 给两种 all-gather 计时的脚本同样不在；第 9 节里不在仓库的脚本在用到的
地方写明。第 6 节的 tuner 是 AITER 自己的 `csrc/gemm_a16w16/gemm_a16w16_tune.py`；
9.4 节的 all-gather 和 9.7 节的 all-reduce 用的是 AITER 自己的测试；第 9 节的 trace 用评测
指南的 `run_profile.sh` 录，快测用 `run_perf.sh` 跑。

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
token 及以上的调用，“输入”那一行、前置 GEMM 里 router 和 latent 下投影的行、路由，以及最后
三行都只在本 rank 八分之一的行上算，all-reduce 换成 reduce-scatter 和 all-gather。两者都在第 7 节，
那里有各种流程的图。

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
| 输入投影，q、k、v 和 g 合并 | `[T, 7168]` 乘 `[6144, 7168]`：q、k、v 各 12 个 head x 128，g `[T, 1536]` | hipBLASLt；256 个 token 以内的调用同 decode | hipBLASLt，把 `f_a` 和 `b` 也并进来，一个 `[6288, 7168]` 的 GEMM（10.4 节） |
| 门控投影 | `f_a` 和 `b` 合并：`[T, 7168]` 到 `[T, 144]`；`f_b`：`[T, 128]` 到 `[T, 1536]` | hipBLASLt | `f_a` 和 `b` 并在输入投影里；`f_b` 在融合的 decode kernel 里 |
| 短卷积，kernel 大小 4 | q、k、v `[T, 4608]`；状态 `[slots, 3, 4608]` | Triton `_causal_conv1d_fwd_kernel` | 融合的 decode kernel；关掉它时是 Triton `_causal_conv1d_update_kernel` |
| Delta rule | 递归状态 `[slots, 12, 128, 128]`，FP32 | AITER 的 FlashKDA（10.2 节）；它不覆盖的调用是 `chunk_kda` 的 Triton kernel | 融合的 decode kernel（10.3 节）；关掉它时是 Triton `fused_sigmoid_gating_delta_rule_update_kernel` |
| 带门控的输出 norm | `[T, 12, 128]` | Triton `layer_norm_gated_fwd_kernel` | 融合的 decode kernel；关掉它时和 prefill 相同 |
| 输出投影 | `[T, 1536]` 乘 `[7168, 1536]`，然后 all-reduce | hipBLASLt | 8 个 token 以内用 AITER opus |

prefill 时 `chunk_kda` 依次是：`l2norm_fwd_kernel` 两次、
`kda_gate_chunk_cumsum_vector_kernel`、`chunk_kda_fwd_kernel_intra_sub_chunk`、
`chunk_kda_fwd_kernel_inter_solve_fused`、`_recompute_w_u_fwd_kernel`、
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`、`chunk_gla_fwd_kernel_o`。
FlashKDA 是 `_flash_kda_prepare_kernel`、`_flash_kda_segment_kernel` 和
`_flash_kda_seg_scan_kernel`。

### DSA 层（93 层中的 24 层）

| 步骤 | 形状 | Prefill | Decode |
|:---|:---|:---|:---|
| q、kv 和 rope 投影（合并）及 norm | `[T, 7168]` 到 `[T, 2112]`：q 1536、kv 512、rope 64 | hipBLASLt；`aiter::fused_qk_rmsnorm_kernel` | 8 个 token 以内用 AITER opus；`aiter::fused_qk_rmsnorm_kernel` |
| q 上投影 | `[T, 1536]` 到 `[T, 2304]`，12 个 head x 192 | hipBLASLt | 8 个 token 以内用 AITER opus |
| Indexer key | `[T, 7168]` 到 `[T, 128]`，FP32 的 LayerNorm，以 FP8 存入 index cache | hipBLASLt；torch LayerNorm；`aiter::indexer_k_quant_and_cache` | GEMM 用 `aiter::wv_splitk_small_fp16_bf16_kernel`，其余相同 |
| Indexer 打分，仅当缓存 token 超过 2048 个 | query `[T, 1536]` 到 `[T, 4096]`，32 个 head x 128，量化成 FP8；head 权重 `[T, 7168]` 到 `[T, 32]`；logits `[T, cached tokens]` | hipBLASLt 两次；TileLang `act_quant_kernel`；`aiter::cp_gather_indexer_k_quant_cache_kernel`；FlyDSL `fp8_mqa_logits_H32_D128_bkv128_mfma_r<R>_w<W>_nocl_flydsl`（5.1 节） | 8 个 token 以内用 AITER opus，以及 `aiter::wv_splitk_small_fp16_bf16_kernel`；TileLang `act_quant_kernel`；Triton `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` |
| Top-k | 得分最高的 2048 个位置，以 cache 下标表示，`[T, 2048]` | `sgl::dsa_topk::coop_topk_kernel` | decode graph 下的 `coop_mb_hist0`、`coop_mb_hist1`、`coop_mb_scatter`、`coop_mb_refine` |
| q absorb、KV 存储 | `[12, T, 128]` 与 `[12, 128, 512]` 的 `bmm`；新的 KV 行以 FP8 写入 | hipBLASLt；Triton `set_mla_kv_buffer_fp8_quant_kernel` | 相同 |
| 稀疏 MLA 注意力 | 每个 token 最多关注 2048 个缓存位置 | AITER FlyDSL `sparse_mla_fp8raw_gfx942_h12_flydsl`（13.2 节）；关掉它的开关时，每次调用超过 304 个 token 用 Triton `_sparse_mla_fwd_split_dim_kernel`（5.3 节） | Triton `_sparse_mla_split_k_kernel`，然后 `_sparse_mla_reduce_kernel` |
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

（2026-12-22：prefill 现在走 AITER 里新加的 FlyDSL kernel，见 13.2 节。本节是换之前的状态；
关掉它的开关，或者它不接的调用，仍然走这里的 Triton kernel。）

12 个 head 时一次调用走哪个 kernel，来自 `triton_sparse_mla_fwd`：

| 调用里的 token 数 | Kernel |
|:---|:---|
| 超过 304 | `_sparse_mla_fwd_split_dim_kernel`，每个 token 一遍 |
| 153 到 304 | `_sparse_mla_fused_kernel` |
| 152 以内，以及 decode | `_sparse_mla_split_k_kernel`，然后 `_sparse_mla_reduce_kernel` |

AITER 有一个做同样计算的 Gluon kernel，
`aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd`，SGLang
在 gfx942 上不调用它。12 个 head，每个 token 2048 个位置，KV 池是 server 的大小
（1,227,968 行 FP8，707 MB），一次调用读的是一个 128K 上下文里的行，每次调用的
GPU 微秒数（`HIP_VISIBLE_DEVICES=0 python3 utils/bench_sparse_mla.py`，2026-12-11）：

| Token 数 | SGLang Triton | AITER Gluon，FP8 点积 | AITER Gluon，BF16 点积 | Gluon FP8 / SGLang |
|---:|---:|---:|---:|---:|
| 8 | 25.0 | 24.8 | 30.9 | 0.99 |
| 64 | 61.2 | 68.1 | 62.3 | 1.11 |
| 152 | 114.4 | 114.2 | 109.1 | 1.00 |
| 256 | 356.2 | 190.6 | 205.2 | 0.54 |
| 304 | 358.2 | 202.8 | 210.2 | 0.57 |
| 1024 | 356.1 | 666.0 | 773.8 | 1.87 |
| 4096 | 1291.7 | 2335.9 | 2544.7 | 1.81 |
| 16384 | 4641.8 | 9075.8 | 9833.1 | 1.96 |

- 从 1024 个 token 起，SGLang 的单遍 kernel 快 1.8 到 2.0 倍，而长 prefill 跑的
  正是这些大小。它保留下来：每个 16384 个 token 的 chunk 4.6 ms，128K 输入的
  24 层合计约 0.9 s。8 卡 server 的 trace 里这个 kernel 在 16384 个 token 的 chunk 上
  每次 4.8 ms（9.3 节）。
- 152 个 token 以内两者持平。
- 153 到 304 个 token 时，SGLang 选的是慢的那个：256 个 token 要 356 us，
  和 1024 个 token 一样，Gluon kernel 是 191 us。这个大小的 prefill 调用在目标
  benchmark 里很少见，所以阈值没有动。

2026-12-15 补充：`_sparse_mla_fwd_split_dim_kernel` 在 server 里用的配置和上表的 bench 不是
同一个（过程和数据在实验日志 41.4.1 和 41.4.2）。

- 这个 kernel 带 Triton 的 autotune，key 里没有 batch 大小：一个进程里第一次调用时在 12 个
  候选里选一次，之后所有大小都用选中的那个。上表的 bench 第一次走到它是 1024 个 token，选到
  1 个 warp 的配置；server 里第一次是启动预热那个 356-token 的请求，选到 2 个 warp 的配置
  （8 个 rank 的 trace 里这个 kernel 都是 block `[128, 1, 1]`）。
- 356 个 token 时 2 个 warp 快，1024 个 token 以上 1 个 warp 快。所以上表 1024 个 token 以上
  的数不是 server 实际所用配置的数；它和 trace 里的 4.8 ms 接近，是几个差别凑出来的（bench
  不带负载、含入口的拷贝、索引是均匀随机的）。
- 用一个临时补丁在 server 里量过（诊断启动，暖缓存，各一次；量完已撤掉，没有进代码）：
  1024 个 token 以上换成 1 个 warp 的配置，16384 个 token 的 chunk 上 kernel 的中位从
  4.85 ms 降到 3.57 ms（-26%，8 个 rank 一致），一个 16384-token 的 batch 少约 25 ms
  （1.7%）；两个配置的输出逐位相同。要不要改、怎么改还没有定（10.8 节）。

### 5.4 Decode 的稀疏注意力：保留 SGLang 的 Triton kernel

一个 decode 步，每个 token 每层要从 KV cache 的各处读 2048 个 576 字节的 KV 行，
所以这些行不在 GPU 的 cache 里。按这种情形测量：KV 池是 server 的大小
（1,227,968 行，707 MB），每次调用换另一批行，拼接 query，并带上 decode batch 需要的
无效 index 处理。每次调用的 GPU 微秒数，和 5.3 节是同一个脚本：

| Token 数 | SGLang Triton | AITER Gluon，FP8 点积 | AITER Gluon，BF16 点积 |
|---:|---:|---:|---:|
| 1 | 17.9 | 25.5 | 30.6 |
| 2 | 18.3 | 26.0 | 31.2 |
| 4 | 19.1 | 26.4 | 31.9 |
| 8 | 24.7 | 27.2 | 32.5 |
| 16 | 32.6 | 27.8 | 34.7 |
| 32 | 41.5 | 29.3 | 36.9 |
| 50 | 61.4 | 68.6 | 63.5 |

| | SGLang Triton | Gluon，FP8 点积 | Gluon，BF16 点积 |
|:---|---:|---:|---:|
| 输出到 FP32 参考的 1 - 余弦 | 4.7e-4 到 7.4e-4 | 5.3e-4 到 7.5e-4 | 2.6e-6 到 3.2e-6 |

- 1 到 8 个 token 时 SGLang 的 kernel 快：每层 17.9 到 24.7 us，Gluon 是 25.5 到
  27.2 us。目标 benchmark 是 8 个并发，decode 的 batch 都在这一段。8 卡 server 的
  trace 里这个 kernel 每次 16 us（9.3 节），和这里对得上。
- 16 和 32 个 token 时 Gluon 的 FP8 模式快 4.8 到 12.2 us，24 层合计每个 decode 步
  0.12 到 0.29 ms；50 个 token 时又是 SGLang 的快。
- 用 BF16 点积时，它让 query 保持 BF16，并把 KV 行展宽，而 SGLang 的 kernel
  和 FP8 模式是把 query 量化成 FP8。这样的输出离 FP32 参考近两个数量级，
  1 到 32 个 token 时每次调用比 FP8 模式慢 5 到 8 us。
- 它从 CUDA graph 重放的结果和 eager 相同（差异低于 4e-16），index 全部无效的
  token 得到的是零，和 SGLang 的 kernel 一样（12-10 测的）。

**本节 12-10 的结论是反的，12-11 更正。** 当时为了让行是冷的，用了一个 8M 行的池
（4.6 GB），得到的是 Gluon 快 1.3 到 1.6 倍。KV 行的张量超过 2 GiB 时，Triton 给
SGLang 的 kernel 编的是另一个变体（单独测过：同样的调用从 17.8 us 变成 52.6 us），
那张表比的是这个慢的变体。server 里每个 DSA 层的 KV 池是 707 MB，跑的是快的那个。
要让行是冷的不需要那么大的池：707 MB 已经远大于 GPU 的 L2，每次调用换一批行就够了。

所以它没有启用，也不再是待定的取舍：在这个部署跑的 batch 大小上它更慢。只有两种
情况会改变这个结论：decode 的 batch 长期在 16 到 32 之间；或者一个 DSA 层的 KV 池
超过 2 GiB（约 373 万行，是现在的 3 倍），那时 SGLang 的 kernel 会掉到慢的变体。
切换需要的东西不多：`DSABackend._forward_triton_decode` 里的一个 gfx942 分支，它把
query 的两部分拼接起来，把 index 表展平，并传入单位 `kv_scale`。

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
  上设 64，其他平台设 1024。比的是这次 prefill 调用的行数，也就是批里所有请求的新
  token 数之和；不少于它才拆。
- **只有 prefill 拆，decode 不拆，和门槛的大小无关。** `_indexer_tp_split` 只在 prefill 的
  `_get_topk_ragged` 里调用；decode 和 verify 走 `_get_topk_paged`，那里没有拆分。所以
  gfx950 上的 64 指的是“新 token 不少于 64 个的 prefill 调用”，decode 的 batch 到了 64 也
  不拆。
- 行按工作量分，不按行数分。一行的代价是它要打分的 key 数：请求 `j` 已缓存 `P_j` 个
  token，它的第 `i` 个新 token 要看 `P_j + i + 1` 个 key。`_indexer_tp_split_bounds` 把
  批里的全部行按顺序排成一列，切成连续的 8 段，使每段的 key 数之和相同。没有 cache 的
  prompt 靠前的行 key 少，所以 rank 0 分到的行最多；缓存的前缀很长时各段接近等长。分界
  只在 CPU 上算，输入在各 rank 上相同，所以各 rank 算出的分界相同。
- 每个 rank 得到自己那段行的 top-k，`[行数, 2048]` 的 int32，记的是 cache 的 slot 号。一次
  all-gather 把 8 段按 rank 的顺序接起来，也就是按行的顺序；之后每个 rank 都有全部行的
  top-k，后面的稀疏注意力不变。
- 没有拆的部分，每个 rank 都在全部行上做：key 的计算和写入，query 的投影和量化，把这批
  请求的 key 从 cache 里收拢成连续的一块。

**各 rank 的 cache 是不是同一份。** 不是同一块显存，是内容相同的 8 份。8 个 rank 是 8 个
进程、8 张卡，各有各的 pool。DSA 层有两个 cache，每个 rank 上都是完整的：

| cache | 一个 token 占 | 什么时候写 | 谁读 |
|:---|:---|:---|:---|
| indexer 的 key | 132 字节：128 字节 FP8 的 key 加 4 字节的 scale | indexer 里，打分之前 | indexer 的打分 |
| latent KV | 576 字节：512 字节 FP8 的 kv 加 64 字节的 rope | 取完 top-k 之后，稀疏注意力之前 | 稀疏注意力 |

- 每个 rank 自己跑一个 scheduler，收到的是同一串请求，所以同一个 token 在 8 个 rank 上
  分到的 slot 号相同。写进去的内容按构造也相同（同样的输入、权重和 kernel），没有逐位
  比过。
- 这是能拆的前提：任何一个 rank 都有全部的 key，可以给任何一行打分；top-k 记的是 slot 号，
  汇集之后在每个 rank 上指向同一个 token。
- 一次 prefill 调用里，cache 分“旧”和“新”两部分。旧的是这个请求已经缓存的 token，由更早的
  调用写入：同一个 prompt 前面的 chunk，前缀相同的更早的请求，或者 decode。新的是这次
  调用的 token，在这次调用里写入。新 token 也是它后面的行要看的位置，所以 key 要先写再
  打分。

<details>
<summary>流程图：一个 DSA 层的一次 prefill 调用，indexer 按行拆分到 8 个 rank</summary>

图里的名字：

- 请求 `j` 有 `P_j` 个已缓存的 token（旧的）和 `E_j` 个这次调用的新 token。
- `T` 是这次调用的行数，等于各请求的 `E_j` 之和；一行是一个新 token。
- `K` 是这次调用的 key 数，等于各请求的 `P_j + E_j` 之和；一个 key 是一个 token 的位置。
- `rows_r` 是 rank `r` 分到的行数，8 个 `rows_r` 加起来是 `T`。

**图 1：每个 rank 手里的两个 cache，哪部分旧，哪部分新。**

```text
One prefill call, one DSA layer. The scheduler of every rank built the same batch:

  request j               = P_j cached tokens (old) + E_j new tokens
  page table of request j = [ P_j old slots | E_j new slots ]

Every rank holds both caches of this layer in full, with the same slot numbers on all 8:

      index-K cache, 132 B per token            latent KV cache, 576 B per token
      FP8 key [128] + scale                     FP8 kv [512] + rope [64]
     +--------------------------------+        +--------------------------------+
     | OLD: the P_j slots             |        | OLD: the P_j slots             |
     |   written by earlier calls:    |        |   written by earlier calls     |
     |   an earlier chunk of this     |        |                                |
     |   prompt, a prompt with the    |        |                                |
     |   same prefix, decode steps    |        |                                |
     +--------------------------------+        +--------------------------------+
     | NEW: the E_j slots             |        | NEW: the E_j slots             |
     |   written in step 2,           |        |   written in step 10,          |
     |   before the scoring           |        |   after the top-k              |
     +--------------------------------+        +--------------------------------+
```

**图 2：流程。** 第 7、8 步按行拆分，其余每个 rank 都在全部行上做。

```text
x [T, 7168]: hidden states of the T new tokens, the same on the 8 ranks
 |
 |  1. projections                                               all T rows, every rank
 |       q_lora [T, 1536]     kv [T, 512]     rope [T, 64]
 |
 |  ================================ indexer ================================
 |  2. key      x -> k [T, 128], FP32 LayerNorm -> FP8 + scale   all T rows, every rank
 |              -> index-K cache, the E_j new slots              = the NEW keys
 |  3. query    q_lora -> q [T, 32, 128] FP8                     all T rows, every rank
 |              x -> head weights w [T, 32]
 |  4. gather   through each request's page table, read its      all K keys, every rank
 |              P_j OLD + E_j NEW keys into one buffer:
 |              keys [K, 128] FP8, scales [K]
 |  5. range    row i of request j scores the keys of request j  host, same on every rank
 |              up to itself: P_j + i + 1 columns
 |  6. bounds   cut rows 0..T into 8 consecutive pieces with     host, same on every rank
 |              equal sums of (P_j + i + 1):
 |              0 = b_0 < b_1 < ... < b_8 = T
 |
 |        rank 0             rank 1                     rank 7
 |   rows [b_0, b_1)    rows [b_1, b_2)      ...   rows [b_7, b_8)
 |          |                  |                          |
 |  7. logits [rows_r, K] FP32: each own row against the gathered keys
 |          |                  |                          |     flydsl_fp8_mqa_logits,
 |          |                  |                          |     at most 2 GiB at a time
 |  8. top-k  [rows_r, 2048] int32: cache slots of the 2048 best keys of each row
 |          |                  |                          |     coop_topk_kernel
 |          +---------+--------+------------+-------------+
 |                    |
 |  9. all-gather     8 slots of max(rows_r) rows each; then the padding is dropped and
 |                    the 8 pieces are joined in rank order, which is row order
 |                    |
 |             top-k [T, 2048] int32, one table, the same on every rank
 |  ============================= end of indexer =============================
 |
 | 10. KV write  kv [T, 512] + rope [T, 64] -> FP8               all T rows, every rank
 |               -> latent KV cache, the E_j new slots           = the NEW KV rows
 | 11. sparse attention, the 12 heads of this rank               all T rows, every rank
 |               row i reads the slots in top-k[i] from the latent KV cache:
 |               OLD rows (cached) and NEW rows (written in step 10) alike
 | 12. output projection -> all-reduce over the 8 ranks
 v
next layer
```

**图 3：行怎么切。**

```text
The logits of one request with P cached and E new tokens (K = P + E columns):

            <------ P old keys ------><------ E new keys ------>
  row 0     **************************#
  row 1     **************************##               * old key      # new key
  row 2     **************************###              row i scores P + i + 1 keys
   ...
  row E-1   **************************##########################

  P = 0, E = 16384 (first chunk of a prompt without cache): a triangle. The early rows
  are cheap, so rank 0 takes the most rows.
      rank:    0     1     2     3     4     5     6     7
      rows: 5792  2399  1841  1553  1367  1236  1137  1059

  P = 115200, E = 12800 (128000 tokens, 90% cached): nearly a rectangle, nearly equal.
      rows: 1676  1653  1630  1609  1587  1568  1547  1530

Two requests in one call: rows and keys are laid out in request order, and a row only
scores the keys of its own request.

  request A: 7 cached + 3 new      request B: 2 cached + 2 new      T = 5, K = 10 + 4

              keys of A    keys of B
  A, row 0    ********--   ----
  A, row 1    *********-   ----          * scored      - not scored
  A, row 2    **********   ----
  B, row 0    ----------   ***-
  B, row 1    ----------   ****

  The cut runs over all T rows in this order, so one rank's piece can hold rows of two
  requests.
```

</details>

分界的例子，用 `_indexer_tp_split_bounds` 算的。slot 是汇集时每个 rank 送出的行数，等于行数
最多的那个 rank 的行数：

| 一次调用 | 行数 | key 数 | rank 0 到 7 的行数 | slot，行 |
|:---|---:|---:|:---|---:|
| 一个请求，没有 cache，第 1 个 chunk | 16384 | 16384 | 5792 / 2399 / 1841 / 1553 / 1367 / 1236 / 1137 / 1059 | 5792 |
| 同一个请求，第 2 个 chunk | 16384 | 32768 | 2827 / 2462 / 2210 / 2022 / 1875 / 1756 / 1658 / 1574 | 2827 |
| 同一个请求，第 8 个 chunk（128000 个 token 的最后一段） | 13312 | 128000 | 1747 / 1721 / 1697 / 1673 / 1650 / 1629 / 1607 / 1588 | 1747 |
| 一个请求，128000 个 token，90% 命中 | 12800 | 128000 | 1676 / 1653 / 1630 / 1609 / 1587 / 1568 / 1547 / 1530 | 1676 |
| 两个请求在同一次调用里：A 没有 cache、8192 个新 token；B 缓存 100000 个、8192 个新 token | 16384 | 116384 | 8961 / 1093 / 1082 / 1071 / 1060 / 1049 / 1039 / 1029 | 8961 |
| 一个请求，缓存 64000 个、512 个新 token（1024 的门槛下不拆） | 512 | 64512 | 各 64 | 64 |

- 第五行里 rank 0 拿到 A 的全部 8192 行和 B 的 769 行：A 的行便宜，要凑够八分之一的工作量
  得多拿。
- 得分矩阵是 `[rows_r, K]`，列数是整批的 key 数。第五行里 rank 0 的矩阵是 8961 x 116384 个
  FP32，3.9 GiB，超过 2 GiB 的上限，所以分几段算。

**在 gfx942 上打开它，改了三处。**

| 改动 | 文件 | 作用 |
|:---|:---|:---|
| `_indexer_tp_split` 的平台条件加上 gfx942 | `dsa_indexer.py` | 行拆分在 gfx942 上生效。汇集和 gfx950 走同一条代码路径（`dsa_indexer_hip.tp_split_gather_topk`，每个 rank 一个等宽的 slot）；gfx942 上实际执行的是 RCCL，见下 |
| `reserve_runtime_memory` 的平台条件加上 gfx942 | `distributed/bootstrap_rocm.py` | `SGLANG_ROCM_RUNTIME_RESERVE_GB` 在 gfx942 上起作用。原先在 gfx942 上设了它也被忽略 |
| `export SGLANG_ROCM_RUNTIME_RESERVE_GB=10` | `launch_tp8_server.sh` | 每张 GPU 有 10 GiB 是 torch 不能占的。没有它，行拆分在并发的长 prompt 下会让 server 退出，原因见下 |

三处要一起用。只改第一处，server 能启动，单个请求也能跑，但并发的长 prompt 会让它
退出。启动之后，每个 rank 在第一次拆分时记一行日志：
`DSA indexer: prefill logits/top-k rows split across attn-TP (tp=8) for extends of at least 1024 rows`。

**汇集和 gfx950 相同（12-14 起）。** gfx950 的汇集是 `dsa_indexer_hip.tp_split_topk_rows` 加
`tp_split_gather_topk`：每个 rank 一个等宽的 slot，经 `group.all_gather_into_tensor` 汇集，
再用 `torch.cat` 去掉补齐的行。分支最初让 gfx942 走 CUDA 那条分支（RCCL 的
`all_gatherv`，各 rank 送出的行数可以不同）；12-14 改成和 gfx950 同一条路径
（`dsa_indexer.py` 里的 `_use_aiter_tp_split`，三处判断）。gfx942 上
`AITER_CUSTOM_AG_MAX_SIZE` 的默认值是 2 MiB（9.4 节），一个 16384 行的 batch 每个 rank 的
slot 在 16 MiB 以上，所以执行的是 RCCL 的 all-gather；slot 不到 2 MiB 的小 batch 走 AITER。
这条路径比 `all_gatherv` 慢，代价是每个 batch 的 kernel 时间多 0.6%，数字见下面的
“汇集走哪一种”；选它是为了和 gfx950 保持同一份代码。上游 main 在 gfx942 上不做行拆分
（平台条件里只有 CUDA 和 gfx950，2026-12-16 查的），所以上游没有 gfx942 的汇集可以对照；
`all_gatherv` 是上游在 CUDA 上的做法。2026-12-16 定下来保持这条路径，两者在 TP8 部署下的
差别汇在下面的“TP8 部署下和 `all_gatherv` 的差别”里。

**汇集换回 `all_gatherv`（2026-12-22）。** 这一轮把 gfx942 的汇集改回了分支最初的
做法：`dsa_indexer.py` 里三处判断从 `_use_aiter_tp_split`（gfx950 或 gfx942）改回
`_use_aiter_gfx95`，gfx942 落到 `group.all_gatherv(dst, sizes=rows_per_rank, output=...)`。
gfx950 的路径没有动。下面这一节里写“现在的”等宽 slot 的地方，说的是 12-14 到这次改动之间
的状态。两种做法的对照：

<details>
<summary>流程图：indexer 行拆分之后，各 rank 的 top-k 怎么汇集成完整的表</summary>

`rows_r` 是 rank `r` 负责的行数，各 rank 不相等（一个没有 cache 命中的 prompt，第一个
16384 行的 chunk 是 5792 / 2399 / 1841 / 1553 / 1367 / 1236 / 1137 / 1059 行）；一行是
2048 个 int32，8 KB。

等宽 slot（gfx950 的路径；gfx942 从 12-14 到这次改动之前）：

```text
 rank r:  topk_r [rows_r, 2048]
               |
   pad to slot = the largest rows_r of the 8 ranks
               |
        slot_r [slot, 2048]
               |
   all-gather, equal slots: 8 x slot rows on the wire
   (RCCL above 2 MiB a rank, AITER below; first chunk: 8 x 47.5 MB)
               |
        buffer [8 x slot, 2048]
               |
   torch.cat of the 8 valid pieces: drops the padding
               |
        topk [T, 2048]
```

`all_gatherv`（这次改动；分支最初的做法，也是上游在 CUDA 上的做法）：

```text
 rank r:  topk_r [rows_r, 2048]
               |
   all_gatherv(sizes = rows of each rank, output = topk):
   8 broadcasts, each rank's rows go straight to their place
   (first chunk: 16384 rows, 134 MB on the wire)
               |
        topk [T, 2048]
```

</details>

| | 等宽 slot | `all_gatherv` |
|:---|:---|:---|
| 传多少（第一个 16384 行的 chunk） | 8 x 47.5 MB，每个 rank 按行数最多的补齐 | 134 MB，各 rank 实际的行 |
| 汇集之后 | `torch.cat` 去掉补齐的行 | 直接写进结果，没有拷贝 |
| 每次汇集（12-14 的 trace，192 次的平均） | 876 us，加 `torch.cat` 61 us | 572 us |
| 需要 | AITER 或 RCCL 的 all-gather | PyNCCL（TP8 部署里 attention-TP 组就是 TP 组，一直可用） |

一个 16384 行的 batch 有 24 个 DSA 层，合计少约 8.8 ms，是 batch 时间的 0.6%；端到端的读数
在 13.4 节。下面“gfx950 为什么用等宽的 slot”里列的几种部署（没有 PyNCCL 的子组）不在我们
的 TP8 配置里；prefill CP 在选哪种汇集之前就返回，这个改动不碰它。

**gfx950 为什么用等宽的 slot，而不用 `all_gatherv`。** 上游的 PR 说明里没有写，下面是从代码
读出来的：

- `all_gatherv` 只能走 PyNCCL（`GroupCoordinator.all_gatherv` 一上来就 `require_pynccl_comm`）。
  attention-TP 组是 TP 组的子组时（开了 attention 的 DP 或 CP），这个分支的代码默认不给它建
  PyNCCL 的 communicator（`parallel_state.py` 里是 `use_pynccl=SYNC_TOKEN_IDS_ACROSS_TP or
  enable_symm_mem`）。那种部署下走 `all_gatherv` 的分支只能不拆，`_indexer_tp_split` 里有
  这个判断。gfx950 的路径是在这样的代码上写的（sglang#51000，11-18）。
- 等宽的 slot 走的是 `all_gather_into_tensor`：先试 AITER 的 all-gather，不行再依次退到
  PyNCCL 和 torch。它不依赖 PyNCCL，在 CUDA graph 的捕获里也能用。`dsa_indexer.py` 的注释
  写的就是这一点：“the top-k gather is all_gatherv, which runs on PyNCCL only; aiter's does
  not need it”。
- gfx950 上它实际执行的是 AITER 的 all-gather（上限是默认的 64 MiB）。它在 MI355X 上和
  `all_gatherv` 谁快，这里没有数据。gfx950 的门槛是 64 行，被拆分的调用大多很小；在 MI325X
  上一个 rank 送出 1 MB 时 AITER 的 all-gather 比 RCCL 快 16%（下面的表）。
- 所以在这个分支的代码里，等宽的 slot 解决的是兼容性：attention DP 下 attention-TP 是子组，
  行拆分照样能做。它不是为了快。
- 上游 main 后来补上了这个缺口：sglang#51707（11-20 合入）去掉了上面那个覆盖，attention-TP
  子组也有 PyNCCL，`all_gatherv` 在 attention DP 下也能拆。这个分支基于 11-18 从 main 分出的
  `release/v1.0.0`，没有这个提交。上游的 gfx950 现在仍然走等宽的 slot，原因上游没有写。
- CP 不在这个差别里，分支和上游 main 在下面三点上相同（2026-12-16 读的代码）：
  - **Prefill CP 生效时行拆分本身不做。** `_indexer_tp_split` 的第一个判断是
    `dsa_enable_prefill_cp or is_cp_active(forward_batch)`，在选哪种汇集之前就返回，等宽 slot
    和 `all_gatherv` 都走不到。prefill CP 已经把一个序列的行分给了 CP 组的各个 rank。
  - **DCP 在 HIP 上走自己的行拆分。** `dcp_split_rows` 按 DCP 组等分，`dcp_all_gather_rows_`
    用等宽的 `all_gather_into_tensor` 原地汇集，不经过 `_indexer_tp_split`，也不用
    `all_gatherv`。CUDA 上 DCP 开着时才是 `_indexer_tp_split` 加 `all_gatherv`。
  - communicator 这一层，sglang#51707 改的是“attention-TP 是子组”那一处，DP 和 CP 两种切法
    是同一段代码，所以上游 main 上 CP 的子组也有 PyNCCL。

**TP8 部署下和 `all_gatherv` 的差别（2026-12-16 记录；决定：保持 gfx950 的汇集）。** 我们的
TP8 部署用不到上面的兼容性：attention-TP 组就是 TP 组，PyNCCL 可用，`all_gatherv` 在这里
能用，分支在 12-14 之前用的就是它。两种做法在这套部署下的差别：

| | 等宽 slot（现在的，gfx950 的路径） | `all_gatherv`（没有用） |
|:---|:---|:---|
| 在这套部署里能不能用 | 能 | 能 |
| attention DP 的部署（attention-TP 是子组） | 照样拆（读代码得出的，没有在 gfx942 上跑过） | 分支的代码里默认没有 PyNCCL，行拆分不做；rebase 到含 sglang#51707 的上游之后能拆 |
| prefill CP 生效的 batch | 不拆 | 不拆 |
| 16384 行的 batch 实际执行的 | RCCL 的 `ncclAllGather`，再用 `torch.cat` 去掉补齐的行 | RCCL 的一组 8 个 `ncclBroadcast`，直接写进结果 |
| 新 prompt 的第一个 chunk 传多少 | 380 MB：每个 rank 都按最多的 5792 行补齐 | 134 MB：各 rank 实际的行 |
| 每个 rank 上临时的 buffer | 同上，380 MB | 只有自己的行，最多 47 MB |
| 每次汇集，192 次的平均 | 876 us，加 `torch.cat` 61 us | 572 us |
| 其中以新 prompt 开头的 batch | 914 到 1256 us | 436 到 773 us |
| 其中第二个 chunk 的 batch | 676 到 699 us | 557 到 612 us |
| 一个 16384 个 token 的 batch，24 个 DSA 层合计 | 22.5 ms | 13.7 ms |

- 差别是每个 batch 8.8 ms，是一个 batch 约 1.6 s kernel 时间的 0.6%。
- 差在新 prompt 的第一个 chunk 上：那里 rank 0 有 5792 行，别的 rank 都要补齐到这么多。往后
  的 chunk 各 rank 的行数越来越接近，差别也越来越小。
- 两种做法里各 rank 送出的行是同一批，只是传法不同，结果按构造相同；没有逐位对照过。
- 数字来自 12-11 和 12-14 的 trace，rank 0，只有 32K 的输入，明细在下面的“汇集走哪一种”。
  没有在干净环境里用性能组对照过，所以 TTFT 和吞吐上差多少没有量。
- 代码里这条路径叫 `_use_aiter_tp_split`，但 16384 行的 batch 上搬数据的是 RCCL：slot 超过了
  AITER 的 2 MiB 上限（9.4 节）。slot 不到 2 MiB 的小调用才走 AITER 的 all-gather。
- 换回 `all_gatherv` 要改的是 `dsa_indexer.py` 里 `_use_aiter_tp_split` 的条件，去掉 gfx942
  （一行，管着三处判断），gfx942 就回到 CUDA 的分支。代价是和 gfx950 不再是同一份代码；在
  这个分支的代码上，attention DP 的部署下行拆分不做。
- **决定（2026-12-16）：保持等宽 slot。** 原因是兼容性，0.6% 的差别留作记录。
- **这个原因只对分支现在的代码成立。** rebase 到含 sglang#51707 的上游之后，两种做法在
  attention DP 下都能拆，在 CP 下本来就一样，保持等宽 slot 的理由只剩“和 gfx950 是同一份
  代码”。到那时要重新定，换之前在干净环境里对照。
- 上游 main 还有一条不需要汇集的路径（ShardQ，sglang#53167，12-04 合入）：稀疏注意力也按
  行分给各 rank，top-k 留在本 rank。按 PR 的说明，它在 `prims_ts` 这个 prefill 后端上；gfx942
  的 prefill 稀疏注意力是 Triton 后端（5.3 节），用不上。分支里没有这个提交。

gfx950 的做法里没有照搬的两点：

- **最少行数。** gfx950 是 64，gfx942 和 CUDA 一样是 1024，没有在 MI325X 上重新
  标定，见下面的“门槛”。
- **capture mode 的豁免。** gfx950 的 prefill 可以在 breakable graph 的重放里跑，
  那时 capture mode 还开着，所以它有一条豁免；gfx942 的 prefill 是 eager 的，用不到。

**门槛：gfx950 的 64 和 gfx942 的 1024。**

- 门槛只管 prefill。两个平台上 decode 都不拆（见“上游的做法”），所以 64 不是“decode 的
  batch 到 64 就拆”。
- 上游取 64 的依据是 `kimi_k3.py` 里的一句注释：MI355X 上、14 万个 key 时，不拆分的一层在
  512 行时约 0.6 ms，在 64 行时约 0.16 ms。也就是上下文很长时，几十行的调用不拆也不便宜。
- 1024 是别的平台的默认值。gfx942 落在这个分支里，不是在 MI325X 上选出来的。
- 受门槛影响的是行数在 64 到 1023 之间的 prefill 调用。目标 benchmark 的 36 组里没有这样
  的调用：每个请求没有命中 cache 的部分至少是 3200 个 token。有这种调用的是上下文很长、
  每轮只新增几十到几百个 token 的请求，比如多轮对话和 agent。
- 把 gfx942 也降到 64 值不值，没有在 8 张卡上量过。下表是估的：打分每个得分 0.009 ns
  （5.1 节），top-k 每个得分 0.003 ns（5.2 节的 0.002 到 0.004 取中间），打分和 top-k 的
  固定开销合计按 40 us，汇集加 `torch.cat` 按 55 us。后两个数是从别的测量外推的，没有在
  这么小的调用上量过，所以只能看量级：

  | 一次调用 | 不拆分，每层 | 拆分，每层 | 24 层合计 |
  |:---|---:|---:|:---|
  | 512 行，14 万个 key | 0.90 ms | 0.20 ms | 省约 17 ms |
  | 512 行，6.4 万个 key | 0.43 ms | 0.14 ms | 省约 7 ms |
  | 64 行，14 万个 key | 0.15 ms | 0.11 ms | 省约 1 ms |
  | 512 行，8 千个 key | 0.09 ms | 0.10 ms | 持平或略亏 |

- 第三行的 0.15 ms 和上游注释里 MI355X 的 0.16 ms 接近。一个 16384 个 token 的 batch 是
  1950 ms，线性折算 512 个 token 的调用约 61 ms，所以前两行省的不算小；这也是折算，没有
  量过。
- 结论：对 36 组不需要动。对长上下文的短增量请求，降低门槛估计每次调用省几到十几毫秒，
  上下文短的调用持平或略亏。合适的值要在 8 张卡上对照之后才能定，现在没有改。

**为什么要显存预留。** 行拆分并没有多用显存。它改变的是 indexer 每次向 torch 要
的显存块的大小，而 torch 用过的块留在自己手里，不还给驱动。

先把容易想错的两点说清楚：

- 预留不是给汇集的 buffer 准备的。汇集的 buffer 是 `[8 x slot, 2048]` 的 int32，单个
  请求的 16384 行的 chunk 最大 380 MB，多数时候一两百 MB，而且它是 torch 分配的，用完回到
  torch 的缓存里。
- 拆分之后每个 rank 要的得分矩阵确实更小。出问题的不是大小，是每次的大小都不一样。

TP8 下一个没有 cache 的 128000 个 token 的 prompt，各个 chunk 里一个 rank 的得分矩阵要多大
的一块（每个得分 4 字节，行数用 `_indexer_tp_split_bounds` 算）：

| chunk | key 数 | 不拆分 | 拆分，rank 0 | 拆分，rank 7 |
|---:|---:|:---|---:|---:|
| 1 | 16384 | 1.00 GiB | 0.35 GiB | 0.06 GiB |
| 2 | 32768 | 2.00 GiB | 0.35 GiB | 0.19 GiB |
| 3 | 49152 | 分 2 段，每段不超过 2.00 GiB | 0.45 GiB | 0.32 GiB |
| 4 | 65536 | 分 2 段 | 0.57 GiB | 0.44 GiB |
| 5 | 81920 | 分 3 段 | 0.69 GiB | 0.57 GiB |
| 6 | 98304 | 分 3 段 | 0.81 GiB | 0.69 GiB |
| 7 | 114688 | 分 4 段 | 0.94 GiB | 0.82 GiB |
| 8 | 128000 | 分 4 段 | 0.83 GiB | 0.76 GiB |

- 不拆分：块大，但从第 2 个 chunk 起都是同样的 2.00 GiB，申请一次之后一直复用，torch 占的
  显存不再长。
- 拆分：块小，但一个比一个大。缓存里的旧块装不下新的，每个 chunk 都向驱动新申请，旧块
  留在 torch 手里不还。torch 真正在用的没有变，它占着的却越来越多。
- 整张卡被占满之后，torch 之外的一次小分配失败，server 退出。预留就是不让 torch 把卡
  占满。

细节和实测如下。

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
- **TP8 下只跑过带预留的。** 行拆分加预留在 TP8 的完整模型上跑过全部 36 组，server 没有
  退出：最满的那张卡在 128K 的各组里多数时候空闲 10 GiB 左右，最低的一次读数是 6.79 GiB
  （9.8、9.9 节）。不带预留的行拆分没有在 TP8 下跑过，下面是推算：没有这两项的代码上，
  8 个 128K 输入、2K 输出的请求同时在跑，峰值时 `rocm-smi` 空闲 10.2 GB。TP8 下一个没有
  cache 命中的 128K 请求里，rank 0 的块是 0.35 到 0.94 GiB（本节开头的表），大约是裁剪
  server 那张表的一半，从第 3 个 chunk 起同样是一个比一个大：第 1 个请求留下约 7.6 GiB
  用过的块，之后的 5 个请求各再加约 2 GiB，合计约 18 GiB，而不拆分时留下的是约 5 GiB。
  多出来的 13 GiB 比那 10.2 GB 的空闲多，所以不带预留时 TP8 上同样会把设备占满。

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
  chunk 是 134 MB，一个没有 cache 命中的 128K 请求的 24 层合计 25 GB。8 张卡上 32K
  输入的 trace 里它每次 0.86 ms，之后的 `torch.cat` 0.06 ms，一个 chunk 的 24 层合计
  22.2 ms（见下）。按这个数，128K 的请求是 8 个 chunk、约 0.18 s，上表省的是 1.93 s；128K 的 trace 没有录，这是
  推算。上表的“省”里没有扣掉它。
- indexer 的其余部分没有拆：query 投影（8.1 的表里的 `[4096, 1536]`）和 key 的
  写入，每个 rank 仍然在全部行上算。

**8 张卡上单独关掉它的对照（2026-12-15）。** 最终代码、干净环境、官方 `run_perf.sh`。
行拆分没有开关，对照用一行不交付的改动把 `tp_split_min_rows` 设成 `None`，其余和全开
相同；做法和全部读数在 10.6 节。箭头左边是关掉行拆分：

| 组 | 一个 16384 个 token 的 prefill batch，ms | TTFT 中位，s | TPOT 中位，ms | 总吞吐，扣掉现编的停顿 |
|:---|:---|:---|:---|---:|
| 32K / 1K / 0% | 1996 → 1945（-2.6%） | 5.73 → 5.53（-3.6%） | 46.7 → 45.5（-2.6%） | +2.7% |
| 128K / 1K / 0% | 2330 → 1985（-14.8%） | 20.48 → 17.72（-13.5%） | 128.1 → 111.1（-13.3%） | +15.0% |

- 每个 batch 少 51 ms 和 345 ms。上表按得分数折算的“省”摊到每个 chunk 是 60 ms（32K 的
  请求是 2 个 chunk）和 241 ms（128K 是 8 个），没有扣每个 chunk 22 ms 的汇集。32K 上
  实测和折算在同一个量级；128K 上实测比折算的多 100 ms 左右，多出来的没有拆，这次没有录
  trace。
- decode 的一步不变：ITL 中位的变化在 0.1% 以内。TPOT 变小是因为别的请求的 prefill 插
  进来的时间短了。
- 上表是对第一次全开；对第二次全开，总吞吐是 +2.3% 和 +15.2%。对照只跑了一次，只有 0%
  缓存的两组。

**汇集走哪一种（2026-12-14，8 张卡）。** 各 rank 的行数不相等，rank 0 最多：一个没有
cache 命中的 prompt，第一个 16384 行的 chunk 分成 5792 / 2399 / 1841 / 1553 / 1367 /
1236 / 1137 / 1059 行，第二个 chunk 最多的是 2827 行，再往后各 rank 接近 2048 行（上面
“分界的例子”）。下面单独测 kernel 时用的 5793 和 2828 行是按公式近似出来的，比实际的最大
行数多 1 行。比了三种做法：

| 做法 | 怎么传 | 传多少 |
|:---|:---|:---|
| RCCL `all_gatherv`（分支最初的做法，上游在 CUDA 上的做法） | 一组 8 个 `ncclBroadcast`，直接写进结果 | 各 rank 实际的行，一个 chunk 合计 134 MB |
| 等宽 slot，RCCL（现在的） | `ncclAllGather`，再用 `torch.cat` 去掉补齐的行 | 每个 rank 都按行数最多的 rank 补齐：第一个 chunk 是 8 x 47.5 MB |
| 等宽 slot，AITER（gfx950 上实际执行的） | `aiter::allgather_vec`，再 `torch.cat` | 同上 |

后两种是同一份代码，也就是 gfx950 的路径。走 RCCL 还是 AITER 由 AITER 的上限决定：gfx942
默认的 2 MiB（9.4 节）下 16384 行的 batch 的 slot 都超过上限，走 RCCL；把
`AITER_CUSTOM_AG_MAX_SIZE` 设回 64 MiB 就走 AITER。

单独的 kernel 时间，AITER 自己的测试（官方脚本），server 停着，8 张卡。一行是 8192 字节；
测试只有 bf16，所以用 `[行数, 4096]` 的 bf16 代替 `[行数, 2048]` 的 int32：

```bash
cd /workspace/aiter
for rows in 128 256 362 512 1024 2048 2828 4096 5793; do
  python3 op_tests/multigpu_tests/test_allgather.py -t 8 -d bf16 -s ${rows},4096
done
```

汇总表里 `withGraph` 为 False、`dim` 为 0 的两行的 `min_us`，两种实现的结果都和参考逐位相同：

| 一个 rank 送出的行数 | 一个 rank 送出，MB | RCCL，us | AITER，us | AITER / RCCL |
|---:|---:|---:|---:|---:|
| 128 | 1.05 | 52.1 | 43.8 | 0.84 |
| 256 | 2.10 | 79.1 | 78.4 | 0.99 |
| 362 | 2.97 | 103.3 | 106.2 | 1.03 |
| 512 | 4.19 | 126.0 | 148.7 | 1.18 |
| 1024 | 8.39 | 224.9 | 292.5 | 1.30 |
| 2048 | 16.78 | 414.5 | 576.5 | 1.39 |
| 2828 | 23.17 | 560.8 | 792.0 | 1.41 |
| 4096 | 33.55 | 802.6 | 1144.2 | 1.43 |
| 5793 | 47.46 | 1125.1 | 1628.9 | 1.45 |

在 server 里，`run_profile.sh` 默认参数，rank 0，8 个 16384 个 token 的 batch 乘 24 个 DSA
层，共 192 次汇集。8 个 batch 里一半以新 prompt 开头（slot 最大），一半是 prompt 的
第二个 chunk：

| 做法 | 汇集的 kernel，每次 us | 其中以新 prompt 开头的 batch | 其中第二个 chunk 的 batch | `torch.cat`，每次 us | 192 次合计，ms |
|:---|---:|:---|:---|---:|---:|
| RCCL `all_gatherv` | 571.9 | 436 到 773 | 557 到 612 | 没有 | 109.8 |
| 等宽 slot，RCCL | 876.4 | 914 到 1256 | 676 到 699 | 61.2 | 180.0 |
| 等宽 slot，AITER | 1374.6 | 1659 到 2142 | 881 到 926 | 63.3 | 276.1 |

- **RCCL 快。** 单独测时，一个 rank 送出 2 MB 上下两者持平，1 MB 时 AITER 少用 16% 的
  时间，4 MB 以上 AITER 多用 18% 到 45%，和 9.4 节 MoE 的 all-gather 是同一个结论。目标
  benchmark 里被拆分的调用都是 16384 行的 chunk，最大的 slot 在 17 MB 以上。行拆分的下限是
  一次调用 1024 行（`tp_split_min_rows`），那样小的调用 slot 只有 1 到 3 MB，两种实现相差
  十几微秒以内。
- **在 server 里差得更多。** AITER 每次 1375 us，是 `all_gatherv` 的 2.4 倍。同样的等宽 slot
  交给 RCCL 是 876 us，也比 `all_gatherv` 多 53%：补齐的行也要传，新 prompt 的第一个 chunk
  传的是 380 MB 而不是 134 MB，之后还多一次 `torch.cat`。
- **折到整个 prefill 很小。** 相对 `all_gatherv`，等宽 slot 走 RCCL 每个 batch 多 8.8 ms，
  走 AITER 多 20.8 ms，是一个 batch 约 1.6 s kernel 时间的 0.6% 和 1.3%。
- 只看速度，`all_gatherv` 最快。分支现在用的是第二行（等宽 slot，RCCL）：和 gfx950 同一条
  代码路径，每个 batch 多 8.8 ms。最终代码的 trace 里（12-14，rank 0，192 次）汇集每次
  863.5 us、`torch.cat` 61.3 us，和上表第二行一致。等宽 slot 加 AITER 的那条路径在 8 卡的
  完整模型上结果是对的（`check_logprobs.py`，40K 个 token 的 prompt，对照 9.8 节的 dump：
  首个 token 的 top-1 8 个 prompt 都相同，`|dlogprob|` 平均 0.196，同一种设置两遍之间是
  0.13 到 0.19），只是更慢。
- 这组数字的限制：`all_gatherv` 那一行来自 12-11 的 trace（9.6 节），后两行是 12-14 录的，
  代码的其余部分相同。12-14 在最终配置上重录的 trace 里，`all_gatherv` 是每次 579.5 us
  （各 batch 的平均在 429 到 801 us 之间），192 次合计 111.3 ms，和 12-11 的那一行一致。
  kernel 时间里包含等其他 rank 的时间；只录了 32K 的输入，更深的 chunk 各 rank 的行数
  接近，补齐带来的差别会比这里小。三行都是用一个不在仓库里的脚本从 trace 里读的：取每个
  DSA 层 top-k 之后、稀疏注意力之前的 kernel；两种等宽 slot 的做法只录了 trace，没有跑
  性能组。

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

### 5.6 AITER 的 `aiter` DSA backend（汇编的 `mla_decode_fwd`）：查过，没有启用

5.3、5.4 节比的是 AITER 的 Gluon kernel。AITER 里做稀疏注意力的还有一条路径：SGLang 的
`--dsa-prefill-backend aiter` 和 `--dsa-decode-backend aiter`，调的是汇编的
`aiter.mla.mla_decode_fwd`。2026-12-14 查了它在 gfx942 上跑哪些 kernel、TP8 的 12 个 head
能不能跑、以及速度。结论：它现在在 TP8 上跑不起来，要用上得改五处，而且按 SGLang 现在的接法
不比 Triton 快，所以没有启用。

**它调的是什么。** `layers/attention/dsa_backend.py` 的 `_forward_aiter_extend`（prefill）和
`_forward_aiter`（decode）：page size 1，每个 token 当成一条长度为 1 的 query，带
`get_mla_metadata_v1` 生成的 work plan。query 保持 BF16，KV 就是池里 576 字节的 FP8 行。
每层每次调用除了 kernel 本身，还有一次 planner（一个 GPU kernel）和一次 index 整理（3 个 torch
算子和 Triton 的 `get_valid_kv_indices`）。

**gfx942 上的 kernel。** 是预编好的汇编 code object（AITER 仓库的 `hsa/gfx942/mla/`），不是
JIT，没有按形状特化的变体：

| query / KV | head 数 | Kernel |
|:---|---:|:---|
| BF16 / FP8，SGLang 现在喂的 | 16 | `mla_a16w8_qh16_m16x4_n16x1_coex0_mask1_ps` |
| FP8 / FP8 | 16 | `mla_a8w8_qh16_qseqlen1_gqaratio16_ps` |

分片的结果由 `mla_reduce_v1` 合并。同一个入口里的 FlyDSL kernel 只有 gfx1250，opus 的只有
gfx950，gfx942 上只有汇编这一种。

**TP8 的 12 个 head 跑不了。** AITER 自己的查询接口
`aiter.ops.attention.get_mla_decode_shape_support`（gfx942，FP8 KV，page size 1，query 长度 1）：

| 每个 rank 的 head 数 | 对应的 TP | 结果 |
|---:|:---|:---|
| 96 | TP1 | 折成 6 组 16 个 head |
| 48 | TP2 | 折成 3 组 16 个 head |
| 24 | TP4 | `planner v1_2 rejects 24 heads on gfx942` |
| 16 | | 原生 |
| 12 | TP8 | `planner v1_2 rejects 12 heads on gfx942`，`asm no_kernel` |

- 原生的 12 个 head 只有 gfx950 有（`csrc/include/mla_decode_shape.h`）。
- SGLang 的补 head 是 `repeat_interleave(16 // head 数)`，只对 16 的约数有效，12 时等于没补。
- K3.1 在 ROCm 上被 `arg_groups/overrides.py` 钉在 `triton`，指定别的值直接报错。

**速度。** AITER 自己的测试（官方脚本），单卡，机器空闲时：

```bash
cd /workspace/aiter
python3 op_tests/test_mla_sparse.py \
  -n 16,1 \
  -d bf16 fp8 \
  -kvd fp8 \
  -c 8192 \
  -b 1 2 4 8 16 32 50 64 152 256 304 1024 4096 16384 \
  -ms 32 64
python3 op_tests/test_metadata.py \
  --nhead 16 \
  -b 1 2 4 8 16 32 50 64 152 256 304 1024 4096 16384 \
  -c 2048
```

16 个 head，每个 token 2048 个位置，576 字节的 FP8 行，KV 池 2,097,152 行，每次调用的 GPU 微秒数
（`-ms 64` 那一遍，SGLang 传的就是 64）。第 2 列是 5.3、5.4 节的数：自写脚本
`utils/bench_sparse_mla.py`，12 个 head。最后一列是 planner 的并行版，SGLang 的调用方式下用的
就是它：

| Token 数 | SGLang Triton，12 个 head | 汇编，BF16 query | 汇编，FP8 query | Planner |
|---:|---:|---:|---:|---:|
| 1（decode） | 17.9 | 22.0 | 17.1 | 3.8 |
| 2（decode） | 18.3 | 22.9 | 16.1 | 4.0 |
| 4（decode） | 19.1 | 24.7 | 19.9 | 4.4 |
| 8（decode） | 24.7 | 28.4 | 18.1 | 5.4 |
| 16（decode） | 32.6 | 27.2 | 20.4 | 8.0 |
| 32（decode） | 41.5 | 34.0 | 23.7 | 13.0 |
| 50（decode） | 61.4 | 43.4 | 33.4 | 19.1 |
| 8 | 25.0 | 28.4 | 18.1 | 5.4 |
| 64 | 61.2 | 54.0 | 37.6 | 23.6 |
| 152 | 114.4 | 96.6 | 63.3 | 51.7 |
| 256 | 356.2 | 177.0 | 91.0 | 87.6 |
| 304 | 358.2 | 178.0 | 91.3 | 96.5 |
| 1024 | 356.1 | 592.9 | 303.8 | 257.2 |
| 4096 | 1291.7 | 2281.9 | 1107.0 | 914.7 |
| 16384 | 4641.8 | 9105.1 | 4311.3 | 3085.4 |

- **SGLang 现在接的 BF16 query 那个不比 Triton 快。** decode 的 batch 1 到 8 慢 2 到 6 us，16 到 50
  快 5 到 18 us；1024 个 token 以上的 prefill 慢 1.7 到 2.0 倍。同一个官方脚本里它比 FP8 query 的
  那个慢 2.1 倍，所以这不是两边取数方式不同造成的。它和 5.3 节的 Gluon kernel 在 16384 个 token
  上是同一个水平（9.1 ms）。
- **按现在的接法还要加上每层一次的 planner。** decode 的 batch 1 到 8 合计 26 到 34 us，Triton 是
  18 到 25 us，24 层每步多 0.2 ms 左右；16384 个 token 合计 12.2 ms，Triton 是 4.6 ms，24 层每个
  chunk 多 0.18 s，约是一个 chunk 1.7 s kernel 时间的 11%。这是按官方 kernel 数字推的，没有端到端
  跑过。
- **FP8 query 那个 kernel 本身更快。** decode 的 batch 1 到 4 持平，8 时少用 15% 到 27% 的时间，
  16 到 50 少 37% 到 46%；152 到 304 个 token 快 1.8 到 3.9 倍，1024 到 16384 个 token 少用 7% 到
  15% 的时间，而且算的是 16 个 head。但 SGLang 的 `aiter` backend 不喂 FP8 的 query；planner 也要
  改成一次前向只算一遍，否则 16384 个 token 是 7.4 ms 对 4.6 ms。
- **折到整个模型很小。** 稀疏注意力占 decode 一步的 1.7%，占长 prefill kernel 时间的 6.9%
  （9.3 节）。即使用上 FP8 query 的 kernel，整步或整个 chunk 大约只快 0.2% 到 1%。
- **它的好处是不会现编。** SGLang 的 Triton kernel 首次用到某个变体时要现编（9.9 节），汇编
  kernel 没有这个问题。但这条路径还留着一个 Triton 小 kernel，并且要 AITER 的三个 C++ 模块
  （`module_mla_metadata`、`module_mla_asm`、`module_mla_reduce`，在这台机器上第一次编了 112 s、
  7 s 和 15 s），现在的安装步骤和 server 启动都不编它们。

**要让 TP8 用上，至少要做五件事：**

1. 解除 K3.1 在 ROCm 上的 backend 限制。
2. 12 个 head 补零到 16（多算三分之一），或者 AITER 给 gfx942 加 12 个 head 的原生 kernel。
3. query 量化成 FP8。这是数值上的改动，要重新验精度；上游在 CUDA 上有同样做法的先例
   （`_forward_flashmla_sparse_q8kv8`）。
4. planner 一次前向只算一遍。各层的结构相同这一点是按代码推的，没有验证。
5. 安装时预编那三个模块。

**这组数字的限制：**

- 两边不是同一个脚本测的。计时方法相同（都是 `aiter.test_common.run_perftest`，量的是 GPU
  kernel 的时间，并且轮换输入），但 head 数是 16 对 12，prefill 的取数方式也不同：官方测试每个
  token 的行散在 1.2 GB 的池里，自写脚本是一个 128K 上下文的 75 MB。官方的数对汇编 kernel 偏
  保守，差多少没测，所以 prefill 那几行的比值只能当粗略的参考。
- 汇编两列不含 planner 和 index 整理。planner 的测试用的是 FP8 query 和
  `max_split_per_batch=16`（脚本里的常量），SGLang 传的是 BF16 和 64。
- 同一个脚本下的对比（12 个 head 补到 16，server 的池大小和取数方式，把 planner 和 index 整理
  算进去）没有做。
- 官方测试第一次运行时现编了上面三个模块，并在 Triton 和 comgr 的缓存里留了文件；测完都删掉了，
  安装目录回到指南第 2 节装出来的状态。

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
  all-reduce 一样；2 次 all-gather 按 AITER 的默认上限走 AITER。
- 12-11 在 8 张卡上直接比了两种 all-gather（9.4 节）：4096 到 16384 个 token 的调用上
  AITER 多用 29% 到 44% 的时间。从那以后这个模型在 gfx942 上把
  `AITER_CUSTOM_AG_MAX_SIZE` 的默认值设成 2 MiB（9.4 节），这 2 次 all-gather 改走 RCCL。
  本节下面的测量都早于这个设置，是 rank 数比 8 少时的结果。
- 按行分片在 8 卡上的收益和 indexer 的行拆分合在一起测过，见 9.2 节；最终代码上单独关掉它
  的对照在本节“8 张卡上单独关掉它的对照”那一段。reduce-scatter 的两种实现在 8 个 rank 上
  没有比过。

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
  True 的是 AITER。12-11 跑了这组命令，结果在 9.4 节。

**8 张卡上单独关掉它的对照（2026-12-15）。** 最终代码、干净环境、官方 `run_perf.sh`。
按行分片没有开关，对照用一行不交付的改动把 `_ROW_SHARDED_TAIL_MIN_TOKENS` 设成一个到
不了的值：4096 个 token 以上的调用回到 7.1 节的按列拆分，其余和全开相同，all-gather 的
上限是 2 MiB，也就是按行分片的 2 次 all-gather 走 RCCL。做法和全部读数在 10.6 节。箭头
左边是按列拆分：

| 组 | 一个 16384 个 token 的 prefill batch，ms | TTFT 中位，s | TPOT 中位，ms | 总吞吐，扣掉现编的停顿 |
|:---|:---|:---|:---|---:|
| 32K / 1K / 0% | 2070 → 1945（-6.0%） | 5.89 → 5.53（-6.1%） | 47.3 → 45.5（-3.9%） | +4.1% |
| 128K / 1K / 0% | 2110 → 1985（-5.9%） | 18.82 → 17.72（-5.9%） | 117.6 → 111.1（-5.5%） | +5.8% |

- 两组都是每个 batch 少 125 ms：这一项和上下文长度无关。上面 kernel 耗时的求和是每个
  chunk 62 ms；实测多出的约 60 ms 没有拆，这次没有录 trace。多出的部分里有 collective 换
  了之后在 8 个 rank 上的净效果，就是上面说没有把握的那一部分。12-16 用两份 trace 把它拆开
  了，见下面“逐层的 trace 对比”。
- 这是 all-gather 走 RCCL 时的数。上限用 AITER 的默认值时，全开的总吞吐低 3.0% 和 4.2%
  （10.6 节 all-gather 上限那一行）；那一次里 indexer 的汇集也回到了 AITER，所以不能直接
  从这里的 +4.1% 和 +5.8% 里减掉它。
- decode 的一步不变。上表是对第一次全开；对第二次全开，总吞吐是 +3.7% 和 +6.0%。对照
  只跑了一次，只有 0% 缓存的两组。

**逐层的 trace 对比：省的时间在 MoE 前面的边界上，不在 MoE 本体（2026-12-16）。** 两份 rank 0
的 trace，都是 `run_profile.sh` 的默认参数：12-10 的（`logs/profile/20261210_100416`，按列
拆分，共享专家在第二个 stream 上）和现在的（`logs/profile/clean_start_20261216_0209`，按行
分片）。按路由专家的 kernel 把每一层切开，在 4 个 16384 个 token 的 batch（都是 prompt 的
第二个 chunk）的 364 个层上取平均，us。两份 trace 之间还有别的改动（KDA 换成 FlashKDA、
indexer 的行拆分），所以只比 MoE 和它前后的边界，注意力那一段不算在内。

| 一层里的一段 | 12-10，按列拆分 | 现在，按行分片 | 差 |
|:---|---:|---:|---:|
| 注意力输出的 collective | 1869，all-reduce | 829，reduce-scatter | -1040 |
| MoE 之前的读取（`_agg_kernel`） | 491，全部行 | 73，八分之一的行 | -418 |
| MoE 本体：从读取结束到下一层注意力的读取开始 | 9406 | 9313 | -93 |
| 下一层注意力的读取（`_agg_kernel`，全部行） | 406 | 407 | +1 |
| 合计 | 12184 | 10633 | -1551（-12.7%） |

MoE 本体里面：

| | 12-10，按列拆分 | 现在，按行分片 | 差 |
|:---|---:|---:|---:|
| 路由专家 | 3802 | 3510 | -291 |
| collective | 2624，2 次 all-reduce | 2839，2 次 reduce-scatter 加 2 次 all-gather | +215 |
| 主 stream 上的 GEMM | 2330，前置和上投影的八分之一列 | 2631，前置、共享专家的 down、上投影 | +302 |
| 其余 kernel：逐元素、norm、排序 | 607 | 287 | -320 |
| 第二个 stream 上的 kernel，和路由专家重叠 | 1338 | 没有 | |

- **只看 MoE 本体，两者几乎一样**（-1%）。按行分片多了 2 次 all-gather，共享专家从第二个
  stream 回到主 stream 上串行跑；这两项多出来的，和逐元素 kernel、路由专家省下的大致相抵。
- **一层省的 1.55 ms 里，1.46 ms 在 MoE 前面**：注意力输出从 all-reduce 变成 reduce-scatter
  （-1.04 ms），MoE 之前的读取只在八分之一的行上做（-0.42 ms）。这两步在 trace 里排在注意力
  的后面、前置 GEMM 的前面，只盯着 MoE 那一段看不到。
- **第二个 stream 没有带来好处。** 抽看的一层里，共享专家的 down GEMM 在第二个 stream 上和
  路由专家重叠时是 1341 us，现在单独跑是 316 us；路由专家平均被拖慢 291 us。裁剪 server 上
  看到的也是这样。
- 92 个 MoE 层合计每个 batch 少约 143 ms，和上面同一份代码的对照（125 ms）在同一个量级；
  trace 是开着 profiler 录的。按来源分：collective 少 76 ms（每层 3 次 all-reduce 共 4493 us，
  变成 3 次 reduce-scatter 加 2 次 all-gather 共 3668 us），读取和逐元素 kernel 少 68 ms
  （和上面单卡求和的 62 ms 相符），路由专家和 GEMM 两项相抵。上面说“实测多出的约 60 ms
  没有拆”的那一部分就是 collective。
- 换成 prompt 的第一个 chunk 的 4 个 batch，数字相同（合计 12195 → 10635）。这组数是用不在
  仓库里的脚本从 trace 里读的，脚本和输出在 `logs/checks/moe_rowshard_trace_cmp_20261216/`。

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
AITER 调优表的合并 GEMM。（2026-12-22：两个开关已经带到 gfx942，见 7.3 节。）

### 7.3 按行分片进阶：MoE 的前段也按行算，输出留在本行（4096 个 token 及以上；2026-12-22）

7.2 节的按行分片里还有两处在全部 `T` 行上：前置 GEMM 里 router 和 latent 下投影的
4480 行，以及每层输出的 all-gather。8.3 节分析过上游在 gfx950 上建在按行分片之上的
两个开关。现在 gfx942 也走得到它们，启动脚本默认打开（设成 0 就回到 7.2 节的流程）：

| 开关 | 在 gfx942 上做什么 |
|:---|:---|
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT=1` | Router、latent 下投影、top-k 和专家输入的量化只在本 rank 的 `T/8` 行上算。量化后的专家输入、每行的 scale 和 top-k 拼成一个张量，一次 all-gather 回全部行；共享专家读 all-gather 回来的 norm 过的输入 |
| `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM=1` | MoE 的输出留在本 rank 的行上，不做最后那次 all-gather。下一层注意力之前的读取也在这些行上做，读出的输入再 all-gather 回全部行 |

和 gfx950 上的做法（8.3 节的图）相比，流程相同，实现上有两处不同，都因为 gfx942 的
路由专家走的是 AITER 的 `fused_moe`，不是 SGLang 自己的 gfx950 kernel：

- **量化。** gfx950 用 SGLang 的 `quant_mxfp8`。gfx942 用 AITER 新加的入口
  `aiter.fused_moe.moe_input_quantizer`：它返回 pyhip 专家用的行量化，一行量化成 3584 个
  FP8 值加一个 FP32 的 scale，和这一行旁边有哪些行无关，所以先量化再汇集和先汇集再量化
  逐位相同。AITER 的专家入口接受这样量化好的输入（13.3 节）。拿不到这个入口时（AITER 里
  没有它，或者专家不走 pyhip），汇集的是 BF16 的输入，流程其余部分不变。
- **专家。** 汇集回来的行经 MoE runner 交给专家（`_forward_routed_gathered` 里的
  `self.experts(...)`，量化好的输入用 `GatheredFp8RowScale` 标出），不直接调 kernel。

流程图在下面，默认折叠，是 TP8 的一个 rank 上、一次 4096 个 token 及以上的调用，两个
开关都打开；不带开关的图在 7.2 节。

<details>
<summary>流程图：gfx942 上按行分片进阶的 MoE 层，每次调用 4096 个 token 及以上</summary>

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
           |          top-16; AITER's row quantizer:             |
           |     fp8 rows [T/8,3584] + one fp32 scale a row      |
           |                           |                         |
           |    pack [fp8 rows | scale | top-k ids, weights]     |
           |         3716 bytes a row, one all-gather            |
           |            (side stream, behind x)                  |
           |                           |                         |
   GEMM [1536,7168]          routed experts, W4A8                |
    SiTU(gate) * up       (AITER: pyhip kernels read the         |
    GEMM [7168,768]        fp8 rows and scales; all T rows)      |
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
                         |
   next layer, before attention: aggregation and RMSNorm on T/8 rows,
   then an all-gather of what was read: attention input [T,7168]
```

</details>

三种流程里每个步骤在多少行上算（少于 4096 个 token 的调用见 7.1 节）：

| 步骤 | 不拆（少于 2048） | 按行分片（7.2） | 按行分片进阶（本节） |
|:---|:---|:---|:---|
| 注意力之前的读取：attention-residual 聚合、RMSNorm | `T` | `T` | `T/8` |
| MoE 之前的读取：残差相加、attention-residual 聚合、RMSNorm | `T` | `T/8` | `T/8` |
| 前置 GEMM 里共享专家的 1536 行 | `T` | `T` | `T` |
| 前置 GEMM 里 router 和 latent 下投影的 4480 行 | `T` | `T` | `T/8` |
| Top-k，专家输入的量化 | `T` | `T` | `T/8` |
| 共享专家，路由专家 | `T` | `T` | `T` |
| Latent 的 RMSNorm 和上投影，上投影、共享、残差相加 | `T` | `T/8` | `T/8` |

一层里的 collective，括号里是一个 16384 个 token 的 chunk 时的大小：

| | 按行分片（7.2） | 按行分片进阶（本节） |
|:---|:---|:---|
| 注意力的输入 | 没有 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） |
| 注意力输出 `[T, 7168]`（235 MB） | reduce-scatter | reduce-scatter |
| MoE 的输入 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） | 同左，在侧流上；另加一次打包的 all-gather：FP8 的专家输入、scale 和 top-k，每个 rank 7.6 MB（不预量化时是 BF16 的输入，14.9 MB） |
| Latent 部分和 `[T, 3584]`（117 MB） | reduce-scatter | reduce-scatter，在侧流上 |
| 共享部分和 `[T, 7168]`（235 MB） | reduce-scatter | reduce-scatter，在侧流上，路由专家同时在算 |
| MoE 的输出 | all-gather，每个 rank 送出 `[T/8, 7168]`（29 MB） | 没有：输出留在本 rank 的行上 |
| 合计 | 3 次 reduce-scatter，2 次 all-gather | 3 次 reduce-scatter，3 次 all-gather |

- 打包的一行是 3584 个 FP8、4 字节的 scale、16 个 int32 的专家号和 16 个 FP32 的权重，
  共 3716 字节；汇集按字节对传（当成 BF16）。
- **侧流（side stream）。** 图里标了侧流的四次 collective 发在同一个设备的第二条 stream 上，
  主流不等它发完就接着算。这是上游 gfx950 的写法，gfx942 照用；只在 eager 的 batch 里，图捕获
  时就地执行。7.2 节的流程没有侧流。
  - 按代码，和计算同时进行的是两处：`x` 的 all-gather 和 `T/8` 行上的前置 GEMM、top-k、量化
    同时；共享部分和的 reduce-scatter 和路由专家同时。打包的 all-gather 和 latent 的
    reduce-scatter 发出之后，主流下一步就要用它们的结果，是在等。
  - 实测这种重叠在 gfx942 上省得很少。RCCL 的 collective 本身是 GPU 上的 kernel，和大的 GEMM
    同时跑基本是分时的：2026-12-16 的 trace 里 collective 的时间只有 28% 和别的 kernel 重叠；
    12-18 试过把打包的 all-gather 也叠到共享专家的 GEMM 上，两者各自慢了一倍，一个 16384 个
    token 的 batch 是 1310 ms 对 1312 ms，没有变。
  - 所以本节的收益来自前段只算 `T/8` 行、少一次输出的 all-gather 和汇集的字节减半，不是来自
    通信和计算的重叠。
- `T` 不是 8 的倍数时和 7.2 节一样补齐，补的行是零。
- 端到端的收益和检查在 13.4 节。只在 MI325X 上测过；MI300X 和 MI308X 走同一条代码路径，
  没有测。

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
| KDA delta rule | 0.8 | 0.4 | 12 个 head 下每层每个 chunk：Triton `chunk_kda` 1.54 ms，分支用的 AITER FlashKDA 0.77 ms（9.5 节，12-11 的第一版）。12-14 调过配置之后 FlashKDA 是 0.63 ms，这一行是 0.3 s（10.2 节） |
| 合计 | 27.6 | 7.9 | 各部分舍入之前的和 |

这不是对 prefill 时间的预测。没有计入合计的有：collective（all-reduce、
reduce-scatter、all-gather，以及 indexer 的汇集），KDA 的短卷积和 norm，
逐元素的 kernel（聚合、RMSNorm、SiTU、量化、各个加法），cache 的写入，
以及 kernel 之间的 Python，eager 的 prefill 在每个 chunk 的每一层
都要付这部分开销。按行分片省下的约 0.48 s（7.2 节）大部分在逐元素的 kernel 里，
所以也不在这张表里。右边一列里，indexer 的 0.3 s 是按得分数折算的（5.5 节），
没有在 8 个 rank 上测过。

12-11 在 8 张卡上录了 32K 输入的 trace（9.3 节）：BF16 GEMM、路由专家和稀疏注意力
每个 chunk 的耗时和这张表对得上，而没有计入合计的 collective 占了 prefill kernel 时间的
26%。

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

完整模型在 TP8 下跑过，正式结果在评测指南里：加载和显存的那些行、多模态检查、
GPQA-Diamond，以及性能测试的全部 36 组（8 个并发）。5.5 节的行拆分和预留、7.2 节的
按行分片 12-11 在 8 卡上跑过，收益在 9.2 节；一次长 prefill 和一个 decode 步里各 kernel
的耗时在 9.3 节，来自评测指南的 `run_profile.sh` 录的 trace。8 卡上还缺的是 128K 输入的
trace，和 3 到 7 个请求在跑时的 decode 步耗时（trace 里是 1 到 2 个请求，每步 22.7 ms；
性能测试里 8 个请求在跑时是 27 到 28 ms）。
已知的未决事项如下，能给出大小的按从大到小排列：

- **长 prefill 的 collective。** 一个 16384 个 token 的 chunk 在每个 MoE 层做 3 次
  reduce-scatter（输入 235 MB、117 MB 和 235 MB）和 2 次 all-gather（每个 rank 送出
  29 MB），见 7.2 节。8 卡的 trace 里 collective 占 prefill kernel 时间的 26%，是 BF16
  GEMM 之后最大的一项（9.3 节）。三种 collective 的现状：
  - all-gather：12-11 在 8 张卡上比过，一个 rank 送出 3.7 MB 以上时 AITER 比 RCCL 多用
    19% 到 44% 的时间。这个模型在 gfx942 上用 `AITER_CUSTOM_AG_MAX_SIZE` 把 AITER 的
    上限降到 2 MiB，按行分片的 2 次 all-gather 改走 RCCL，trace 里它们的时间少了 30%
    （9.4、9.6 节）。
  - reduce-scatter：输入超过 AITER 的 64 MiB 上限（`AITER_CUSTOM_AR_MAX_SIZE`），走的是
    RCCL。两种实现在 8 个 rank 上没有比过；rank 数少时输入 29 到 59 MB 两者相差不到
    3%（7.2 节）。
  - all-reduce：2048 到 4095 个 token 的调用每层做 3 次（7.1 节），输入 15 到
    59 MB，都在 AITER 的 64 MiB 上限以内。rank 数少时输入 29 到 59 MB RCCL 快 11% 到
    15%，分界在 10 MB 上下；`AITER_CUSTOM_AR_MAX_SIZE` 可以把上限降到那里，同一个变量
    也是 reduce-scatter 的上限。8 个 rank 上没有比过，这个大小的调用在目标 benchmark 里
    也少。
- **Indexer 的汇集**（5.5 节）：按行拆分之后，每个 DSA 层每次调用多一次汇集，一个
  没有 cache 命中的 128K 请求合计 25 GB。8 张卡上 32K 输入的 trace 里它每次 0.86 ms
  （等宽 slot 走 RCCL，和 gfx950 同一条代码路径；RCCL 的 `all_gatherv` 是 0.57 ms，为了
  和 gfx950 一致没有用它）。128K 输入下没有量过；最少行数 1024 也没有在 MI325X 上标定。
- **前置 GEMM 中重复的行**（第 7 节）：router 和 latent 的行
  在每个 rank 上占一个 chunk 的 138 ms，占一个 128K prefill 的 1.1 s，
  如果拆分到 8 个 rank 上只会剩下八分之一。在 gfx950 上，SGLang 让每个 rank
  只算这些行里自己的那一份（`SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT`）。
  它建在按行分片的尾段之上，在 gfx942 上还走不到，见 8.3 节。
- **KDA delta rule**：每个 prefill batch 都走 AITER 的 FlashKDA，一个 128K prefill 从
  0.8 s 到 0.3 s（10.2 节）。12-11 的第一版只接一个请求占了 batch 一半以上 token 的
  batch；12-14 给 AITER 的 Triton 路径加了 kernel 内的快照、发布了 gfx942 的配置之后，
  几个请求拼成的 batch 也走它。SGLang 为 gfx950 写的 HIP kernel（`kda_prefill_gfx950`）
  需要 16x16x32 的 BF16 矩阵指令和最多 157 KiB 的 LDS，而 gfx942 没有这些。
- **Decode，KDA**：12-14 起 gfx942 也跑 SGLang 为 gfx950 写的融合 KDA decode kernel
  （HIP C++，不用矩阵指令，按本机架构编译，10.3 节）。AITER `v0.1.31.post1` 没有
  `flydsl_kda_decode_with_f_b`。
- **Decode，路由专家**：在 1 到 3 个请求在跑时，pyhip 每步比 AITER 的 kernel 慢
  0.8 到 1.5 ms（3.4 节）。
- **精度**：完整模型的评测只跑过启动脚本的默认设置，也就是 pyhip 的 kernel。
  GPQA-Diamond 跑过两遍，官方分数 94.2，198 道题在 temperature 1.0 下单次的标准差约
  1.7 分：12-09（第 9 节的改动之前，16 个并发）94.4%，187 道对；12-11（行拆分加
  9.4、9.5 节的两处替换，32 个并发）93.4%，185 道对。两遍都错的有 7 道，只在前一遍
  错的 4 道，只在后一遍错的 6 道；两遍的 198 个回答都正常结束，没有被 `max_tokens`
  截断的。数字和日志在评测指南里。AITER 自己的 kernel 那一种模式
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

（2026-12-22：这两个开关已经带到 gfx942，做法在 7.3 节，实测在 13.4 节。本节是
当时读代码做的分析和估计，留作记录。）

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

## 9. 8 卡上的完整模型：快测、trace 和两处 kernel 替换（2026-12-11）

前面各节是单卡上的 kernel 测量和裁剪 server 上的检查。本节是 8 张 MI325X 上、完整模型、
`launch_tp8_server.sh` 默认参数下的测量：

- 分支的两条 prefill 路径（5.5 节的行拆分、7.2 节的按行分片）在 8 卡上的收益（9.2 节）；
- 一次长 prefill 和一个 decode 步的 trace（9.3 节）；
- 对照 trace 逐项查 AITER 和 FlyDSL 里有没有更快的 kernel，换了两处（9.4、9.5 节），
  换完的前后对比（9.6 节），以及查过没有换的（9.7 节）；
- 换完之后干净环境下的 36 组（9.9 节）。

### 9.1 怎么测的

**快测。** 评测指南 `run_perf.sh` 的 36 组里的 4 组，定义不变（每组 64 个请求、8 个并发、
4 个 warmup 请求）：

```bash
ISL_LIST="32768 131072" OSL_LIST=1024 CACHE_LIST="0 90" ./run_perf.sh
```

三份代码，同一天、同一台机器、同样的启动参数，`/proc/sys/kernel/numa_balancing` 都是 0：

| 名字 | 代码 |
|:---|:---|
| 基线 | `22df28ea35`：每个 rank 算 indexer 的全部行；2048 个 token 以上的调用都按列拆分（7.1 节）；没有预留 |
| 行拆分 | `365809c7af`：加上 indexer 的行拆分（5.5 节）、按行分片的 MoE 尾段（7.2 节）和 10 GiB 的预留 |
| 行拆分 + 两处替换 | `365809c7af` 再加本节的两处替换 |

- **缓存是热的。** 这些快测跑在保留着的 kernel 缓存上（SGLang 的 Triton 磁盘缓存
  `~/.cache/sglang/triton`，AITER、pyhip 和 FlyDSL 编好的 kernel），第三份的 server 在快测
  之前还跑过检查脚本和一次 `run_profile.sh`。它们是三份代码之间的相对比较，不是正式数据；
  干净环境下的 36 组在评测指南里。每次跑完都查了 server 日志里的
  `to compile after serving started` 和 `device-loaded after serving started`：三份的
  计时阶段里都没有 kernel 的编译和首次加载（第三份在快测开始之前有 8 行编译，见 9.8 节）。
- 基线在 `numa_balancing` 为 1 时也测过（12-10 的 36 组）：同样 4 组的总 tok/s 相差在
  0.5% 以内，TPOT 平均相差 0.3 ms 以内。
- **前缀缓存的 radix tree 实现没有对齐。** 它有 Python 和 Rust 两种实现，SGLang 启动时
  自己选：Rust 扩展能用就用 Rust，否则用 Python。基线的 server 8 个 rank 里 7 个是 Python、
  1 个是 Rust，另外两份 8 个 rank 都是 Rust。它只做前缀缓存在 CPU 上的记账（匹配、插入、
  淘汰），不改输出。12-09 在 64 个 32K 请求、8 个并发、60% 共享前缀的负载上按 Rust、Python、
  Rust 的顺序各测过一次：总吞吐 13793 / 13802 / 13801 tok/s，TPOT 平均 63.54 / 63.54 /
  63.55 ms，TTFT 平均 2771 / 2772 / 2773 ms，没有测出差别。所以下面仍然把三份之间的差别
  归到代码上。

**Trace。** 评测指南的 `run_profile.sh`，默认参数：4 个 32K 输入、16 个输出的请求，
2 个并发，cache 命中 0%。prompt 实际是 32852 到 32853 个 token，所以一次运行是 8 个
16384 个 token 的 prefill batch、1 个 338 个 token 的 batch，和 60 个 decode 步（batch 1 到
2）。用 SGLang 仓库的 `analyze_llm_torch_profile.py` 读 rank 0 的 trace，逐个 kernel 的
前后对比直接按 kernel 名对 trace 里的事件求和。

- trace 里的时间是一个 rank 上 GPU kernel 时间的和。collective 的 kernel 要等其他 rank，
  它的时间里包含这种等待。
- profiler 让 kernel 之间的 Python 变慢。trace 用来看各 kernel 的占比和前后变化，端到端的
  数字以快测为准。

**单卡的 kernel 对比**（9.5 节、9.7 节）在 server 停着时用 GPU 0 测，和前面各节一样。

### 9.2 分支的两条 prefill 路径在 8 卡上的收益

基线到行拆分，箭头左边是基线：

| 组 | TTFT 平均，s | TTFT P90，s | TPOT 平均，ms | TPOT P90，ms | 总 tok/s |
|:---|:---|:---|:---|:---|:---|
| 32K/1K/0% | 8.12 → 7.59（-6.5%） | 9.53 → 8.31 | 49.2 → 47.5 | 52.1 → 49.7 | 4609.0 → 4799.8（+4.1%） |
| 32K/1K/90% | 1.47 → 1.38（-6.0%） | 2.84 → 2.91 | 29.1 → 28.9 | 30.1 → 29.7 | 8634.3 → 8710.2（+0.9%） |
| 128K/1K/0% | 30.59 → 26.21（-14.3%） | 34.86 → 29.47 | 134.1 → 115.1 | 142.9 → 122.5 | 6251.5 → 7277.2（+16.4%） |
| 128K/1K/90% | 3.45 → 2.73（-20.9%） | 5.40 → 4.57 | 39.8 → 36.7 | 41.0 → 37.6 | 23823.8 → 26116.8（+9.6%） |

- 收益随上下文变长而变大：行拆分省的是 indexer 的打分和 top-k，它们的量和上下文长度
  成正比。128K 的两组 TTFT 少 14% 和 21%，总吞吐多 16% 和 10%；32K 的两组 TTFT 少 6%。
- TPOT 也跟着降，128K/0% 从 134.1 到 115.1 ms。这里的 TPOT 不只是 decode 步的耗时：
  8 个并发下，一个请求在生成时要等其他请求的 prefill chunk，prefill 短了，等的时间也短了。
- 这是两条路径合在一起的收益，没有分开测。8.1 节按单卡 kernel 计时的估计是一个没有 cache
  命中的 128K prefill 少 1.9 s（indexer）加 0.48 s（按行分片），没有算两条路径各自多出的
  collective。
- **分开的数（2026-12-15）。** 在最终代码、干净环境上把两条路径各单独关掉测了一次，做法
  在 10.6 节。0% 缓存的两组（32K / 1K 和 128K / 1K）上，全开相对于只关这一项：indexer 的
  行拆分是总吞吐 +2.7% 和 +15.0%，TTFT 中位 -3.6% 和 -13.5%；按行分片是总吞吐 +4.1% 和
  +5.8%，TTFT 中位 -6.1% 和 -5.9%。90% 缓存的两组没有分开测。
- 显存：计时期间每秒读一次驱动的计数（空闲的下限，见 3.6 节），空闲最少是 32K 两组时的
  13.47 GiB 和 128K 两组时的 8.76 GiB；server 没有退出，日志里没有报错。
- 检查，都在行拆分的 server 上：`smoke_test.py` 通过；`check_prefill_decode.py` 三种模式的
  平均 KL 是 1.5e-3 到 3.1e-3；`check_logprobs.py` 用 6K 和 40K 个 token 的 prompt，首个
  token 的 top-1 在 8 个 prompt 上都和基线相同，`|dlogprob|` 平均 0.18 到 0.21，而基线自己
  两遍之间是 0.24 到 0.26，行拆分自己两遍之间是 0.14 到 0.16。完整模型上同一个 server 的
  两遍就差这么多，所以这一项和两遍之差比，不和脚本的 0.25 上限比。

### 9.3 Trace：一次长 prefill 和一个 decode 步花在哪

行拆分的代码，两处替换之前。

**Prefill**，rank 0 上 13.5 s 的 kernel 时间，平均每个 16384 个 token 的 batch 约 1.7 s。
占 1% 以上的 kernel：

| Kernel | 时间，ms | 占比 | 次数 | 是什么 |
|:---|---:|---:|---:|:---|
| hipBLASLt `Cijk_*`（4 行） | 3807.5 | 28.1% | 3904 | BF16 GEMM（8.1 节的表） |
| pyhip `a8w4_fmoe_*` | 2628.3 | 19.4% | 736 | 路由专家（第 3 节） |
| `aiter::allgather_vec` | 1856.5 | 13.7% | 1481 | 按行分片的 2 次 all-gather（7.2 节） |
| RCCL `ncclDevKernel_Generic_2` | 1643.3 | 12.2% | 2424 | reduce-scatter，和其他超过 AITER 上限的 collective |
| `_sparse_mla_fwd_split_dim_kernel` | 929.7 | 6.9% | 216 | 稀疏注意力（5.3 节） |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 690.1 | 5.1% | 621 | KDA delta rule 里最大的一个 kernel |
| `_agg_kernel` | 369.4 | 2.7% | 1674 | attention-residual 聚合 |
| torch 的逐元素 kernel | 152.0 | 1.1% | 3351 | 稀疏注意力前后的补零和拷贝 |

- **Collective 合计 3.5 s，占 26%**，是 BF16 GEMM 之后最大的一项，比路由专家多。8.2 节
  原先把它列为没有在 8 个 rank 上计过时的第一项。all-gather 每次 1.25 ms。
- KDA delta rule 的 `chunk_kda` 是 7 个 kernel，合计 1051 ms，占 7.8%；表里只有最大的
  那个过了 1%。
- 单卡的测量和这份 trace 对得上：BF16 GEMM 每个 batch 476 ms，8.1 节是 491 ms；路由专家
  329 ms，3.4 节折算是 320 ms；稀疏注意力每次 4.8 ms，5.3 节是 4.6 ms。
- 32K 的输入上下文短，indexer 的打分和 top-k 在这份 trace 里都不到 1%。128K 的输入没有
  录 trace。

**Decode**，batch 1 到 2，60 步合计 1.36 s，每步 22.7 ms（benchmark 报的 ITL 平均是
22.4 ms）。占 2% 以上的 kernel：

| Kernel | 时间，ms | 占比 | 每步次数 | 每次，us |
|:---|---:|---:|---:|---:|
| hipBLASLt `Cijk_*`（2 行） | 272.7 | 20.0% | 253 | 18.0 |
| AITER opus `gemm_a16w16_wave_k_coop_kernel`（3 行） | 149.1 | 11.0% | 257 | 9.7 |
| pyhip `a8w4_gemm1_*` | 130.1 | 9.6% | 92 | 23.6 |
| `_agg_kernel` | 93.9 | 6.9% | 186 | 8.4 |
| `aiter::lamportAllReduceWaveSplit` | 90.5 | 6.6% | 187 | 8.1 |
| pyhip `a8w4_gemm2_*` | 75.4 | 5.5% | 92 | 13.7 |
| `aiter::opus_moe_sorting_entry`（2 行） | 56.1 | 4.1% | 184 | 5.1 |
| torch 的逐元素 kernel | 37.9 | 2.8% | 140 | 4.5 |
| `fused_sigmoid_gating_delta_rule_update_kernel` | 33.7 | 2.5% | 69 | 8.1 |
| `aiter::topk_reg_kernel` | 31.4 | 2.3% | 92 | 5.7 |

- decode 没有占大头的 kernel：一步是几千次 launch，每次几个到二十几微秒。能动的是
  launch 的次数（融合）和 collective，不是某一个 kernel 的速度。
- 稀疏注意力 `_sparse_mla_split_k_kernel` 每次 16.0 us，24 层合计每步 0.38 ms，占 1.7%。
  5.4 节原先认为这里换 AITER 的 kernel 每步能省 0.3 到 0.5 ms，那个结论已更正。

### 9.4 All-gather：一个 rank 送出超过 2 MiB 的交给 RCCL

7.2 节在 rank 数比 8 少时测到 AITER 的 all-gather 在大数据上比 RCCL 慢 10% 到 16%，
并给了在 8 张卡上比较的命令。12-11 跑了它，并补了更小的大小（AITER 自己的测试，在 AITER
的仓库里，量的是 kernel 时间）：

```bash
for rows in 8 32 64 128 256 512 1024 2048; do
  python3 op_tests/multigpu_tests/test_allgather.py -t 8 -d bf16 -s ${rows},7168
done
```

汇总表里 `withGraph` 为 False、`dim` 为 0 的两行的 `min_us`：

| 一次调用的 token 数 | 一个 rank 送出 | RCCL，us | AITER，us | AITER / RCCL |
|---:|:---|---:|---:|---:|
| 64 | `[8, 7168]`，0.11 MB | 13.1 | 20.1 | 1.53 |
| 256 | `[32, 7168]`，0.46 MB | 31.7 | 25.8 | 0.81 |
| 512 | `[64, 7168]`，0.92 MB | 45.2 | 39.9 | 0.88 |
| 1024 | `[128, 7168]`，1.83 MB | 69.0 | 69.9 | 1.01 |
| 2048 | `[256, 7168]`，3.67 MB | 110.7 | 131.4 | 1.19 |
| 4096 | `[512, 7168]`，7.34 MB | 196 | 253 | 1.29 |
| 8192 | `[1024, 7168]`，14.7 MB | 364 | 504 | 1.38 |
| 16384 | `[2048, 7168]`，29.4 MB | 702 | 1010 | 1.44 |

- 8 个 rank 上差距比 rank 数少时更大：一个 16384 个 token 的 chunk 送出 29.4 MB，AITER
  多用 44% 的时间，每次多 0.31 ms。两种实现的结果都和参考逐位相同。
- 分界在一个 rank 送出 1.83 MB 上下。64 个 token 那一行各 rank 的读数相差很大（AITER 的
  `max_us` 是 30.6），不据此下结论。
- **改动**：这个模型在 gfx942 上把 `AITER_CUSTOM_AG_MAX_SIZE` 的默认值设成 2097152。这是
  AITER 自己的上限（默认 64 MiB，7.2 节）：一个 rank 的输入超过它时 AITER 不接，SGLang 的
  `_all_gather_into_tensor` 接着走 RCCL。这个部署里超过 2 MiB 的 all-gather 当时只有按行
  分片的那 2 次，4096 个 token 的调用送出 7.3 MB；12-14 起 indexer 行拆分的汇集也经过这个
  上限，16384 行的 batch 同样走 RCCL（5.5 节）。server 日志里能看到生效的值：
  `Custom allreduce rank 0: ... cutoffs AR 67108864 ..., AG 2097152, RS 67108864`。
- **设在哪。** `models/kimi_k3_amd/env_defaults.py` 的 gfx942 分支，和 gfx950 的几项默认值
  在同一个函数里：模型是 K3.1、平台是 gfx942 时，在各 rank 的进程起来之前
  `os.environ.setdefault`，所以不经过启动脚本启动的 server 也带着它，启动前已经导出的值
  优先。12-11 的测量是启动脚本导出这个值时做的，12-14 移到这里，值不变。
- 没有用 `SGLANG_USE_AITER_AG=0` 把 all-gather 全部关掉：decode 的 CUDA graph 捕获的是
  AITER 的 all-gather（decode 的 trace 里有从 graph 重放出来的 `aiter::allgather_vec`），
  全局关掉会让这些调用在捕获时改走另一条路径，那条路径没有验证过。按大小设上限不碰
  decode。
- 这张表是 kernel 时间。经 SGLang 调用时每次的墙钟时间没有在 8 张卡上量；7.2 节在 rank 数
  少时量过，RCCL 每次调用多 0.01 到 0.03 ms 的固定开销，相对上表 2048 个 token 以上的
  差距很小。

### 9.5 KDA prefill：AITER 的 FlashKDA（12-11 的第一版）

**本节是 12-11 的做法，9.6、9.8、9.9 节的数字是用它测的。** 12-14 的最终做法在 10.2 节：
AITER 的 Triton 路径有了 kernel 内的快照和 gfx942 的配置，适配层不再切 batch、不再把状态拷进
小 buffer、不再按 batch 的形状挑 kernel，下面"要处理的四处"和"哪些 batch 走 FlashKDA"的规则
都不再适用。

AITER 的 `aiter.ops.triton.kimi_delta_attn.chunk_kimi_delta_attn` 做的是 `chunk_kda` 的
计算。它在 gfx942 上有两条路径，快的那条叫 FlashKDA：3 个 Triton kernel
（`_flash_kda_prepare_kernel`、`_flash_kda_segment_kernel`、`_flash_kda_seg_scan_kernel`），
32 个 token 一个 chunk，把门控、q 和 k 的 L2 norm、beta 的 sigmoid 都放在 kernel 里，
长序列还会分段并行。SGLang 的 `chunk_kda` 是第 2 节列的 7 个 Triton kernel，64 个 token
一个 chunk。

**接入。** 新文件 `python/sglang/kernels/ops/attention/linear/kda_gfx942_prefill.py`。
`TritonKDAKernel.extend` 在 ROCm 上依次试 gfx950 的 kernel 和它；它不接的 batch 返回
`None`，照旧走 `chunk_kda`。SGLang 只调 AITER 的这一个公开入口，AITER 没有改动，
也没有新的 SGLang 环境变量。要处理的有四处：

- **状态池超过 2 GiB。** 一个 rank 的 KDA 状态池是一个 `[69, 151, 12, 128, 128]` 的 FP32
  张量，7.63 GB。Triton 对存储超过 2 GiB 的张量另编一个变体（5.4 节是同一个问题），所以
  适配层先把这个 batch 用到的状态取进一个连续的小 buffer，kernel 在上面更新，跑完写回。
- **前缀缓存的快照。** 一个长度不是 64 的倍数的请求，prefill 要留下它最后一个 64 token
  边界上的状态给前缀缓存。`chunk_kda` 在 kernel 里写这个快照。FlashKDA 在 gfx942 上没有
  kernel 内的快照（它的 checkpoint 只在 gfx950 的 Gluon 路径上），所以适配层在快照的位置
  把 batch 切开：一刀多一次 launch，两次 launch 之间把状态拷出来。快照的位置在 CPU 上就
  知道（`build_prefill_track_plan`），不用从 GPU 读回，`ForwardMetadata` 为此多了一个
  `track_chunk_idx_cpu`。
- **Triton 的变体。** FlashKDA 的 kernel 按 batch 的布局特化：tile 数是 1、16 的倍数还是
  其他，segment 数除以 4 的余数，分不分段，scan 的 block 大小。gfx942 上一共 34 个变体，
  每个编 0.5 到 1.5 s，空的 Triton 缓存下合计 27 s。AITER 自带的
  `warmup_chunk_kimi_delta_attn` 只编其中 14 个，其余的会落在 serving 里。适配层在
  `KDAAttnBackend` 初始化时用 16 种布局把 34 个都编出来；之后 2100 多个随机布局的 batch
  没有再触发编译。预热失败（例如 `AITER_FDA_ENABLE=0`，那时 AITER 走另一条不接受这些参数
  的路径）时记一条 warning，所有 batch 留在 `chunk_kda`。
- **留给 `chunk_kda` 的 batch 也要预编。** 一个 batch 的 chunk 数乘 head 数超过 256 时，
  `chunk_kda` 走另一组 kernel（`chunk_kda_fwd_kernel_intra_sub_chunk`、
  `chunk_kda_fwd_kernel_inter_solve_fused` 的另一个变体、`_recompute_w_u_fwd_kernel`），它们在
  AMD 上带 autotune，第一次用到时把候选配置逐个现编（NVIDIA 上 `_recompute_w_u` 是静态配置，
  模型初始化时预编）。没有 FlashKDA 时，第一个长 prompt 的第一个 chunk 就用到它们，
  benchmark 的 warmup 请求把这次编译吸收了。接了 FlashKDA 之后，长的单序列 chunk 不再经过
  `chunk_kda`，第一次用到它们的变成第一个由几个请求拼成的大 batch，落在计时阶段里：干净
  环境下第一次跑 36 组时，32K/512、cache 命中 90% 那一组为此停了 41 s（TTFT 平均 7.14 s、
  P90 39.43 s；预编之后重跑是 1.35 s 和 2.54 s）。热缓存的快测看不到它。所以适配层在初始化时
  再用 3 个长度（10240、4096、1664 个 token，对应状态 kernel
  `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` 按 chunk 数分的三档），各跑一遍带快照和
  不带快照的 `chunk_kda`。预热的初始状态用的是状态池本身（第 0 层的 0 号 slot）：按上面第一条，
  用一个小的临时状态编出来的状态 kernel 和真实调用的不是同一个变体，第一版预热就漏在这里。
  输入全零，池里的零状态保持不变（单卡上预热之后整个池没有非零元素）；预热临时占 559 MiB，
  结束后不留。

**哪些 batch 走 FlashKDA。** 12 个 head，单卡，每次调用的 GPU 微秒数
（`HIP_VISIBLE_DEVICES=0 python3 utils/bench_kda_prefill.py`；“快照”是要切的刀数；
脚本对每个 batch 都给 FlashKDA 计时，最后一列是适配层在 server 里的选择）：

| 序列 | 快照 | `chunk_kda`，us | FlashKDA，us | `chunk_kda` / FlashKDA | server 里走 | 两者输出的 1 - 余弦 |
|:---|---:|---:|---:|---:|:---|---:|
| 1 x 64 | 0 | 80 | 47 | 1.68 | FlashKDA | 1.3e-5 |
| 1 x 1024 | 0 | 153 | 126 | 1.21 | FlashKDA | 1.2e-5 |
| 1 x 4096 | 0 | 404 | 253 | 1.60 | FlashKDA | 1.2e-5 |
| 1 x 16384 | 0 | 1552 | 773 | 2.01 | FlashKDA | 1.2e-5 |
| 1 x 1000 | 1 | 154 | 158 | 0.98 | `chunk_kda` | 1.2e-5 |
| 1 x 2100 | 1 | 240 | 212 | 1.13 | FlashKDA | 1.2e-5 |
| 1 x 4100 | 1 | 417 | 292 | 1.43 | FlashKDA | 1.2e-5 |
| 1 x 16383 | 1 | 1550 | 817 | 1.90 | FlashKDA | 1.2e-5 |
| 16320 + 63 | 0 | 1543 | 781 | 1.98 | FlashKDA | 1.2e-5 |
| 9170 + 7214 | 2 | 1132 | 884 | 1.28 | FlashKDA | 1.2e-5 |
| 13107 + 3277 | 2 | 1357 | 936 | 1.45 | FlashKDA | 1.2e-5 |
| 4 x 4096 | 0 | 856 | 768 | 1.11 | `chunk_kda` | 1.2e-5 |
| 5 x 3277 | 0 | 834 | 894 | 0.93 | `chunk_kda` | 1.2e-5 |
| 5 x 3277 | 5 | 830 | 1183 | 0.70 | `chunk_kda` | 1.2e-5 |
| 8 x 2047 | 0 | 852 | 540 | 1.58 | `chunk_kda` | 1.2e-5 |
| 8 x 2047 | 8 | 849 | 1558 | 0.55 | `chunk_kda` | 1.2e-5 |

- 单条序列、不带快照时 FlashKDA 在每个大小上都快，16384 个 token 时快一倍：一个层每个
  16384 个 token 的 chunk 省 0.78 ms，69 个 KDA 层合计 54 ms。
- 一刀要多一次 launch，约 50 us，2048 个 token 才赚得回来：1000 个 token 带一个快照时
  两者持平，2100 个时 FlashKDA 快 13%。
- `chunk_kda` 让一个 batch 里的各条序列并行，所以序列多了它不吃亏：5 条 3277 个 token 的
  序列，FlashKDA 不切也要 1.07 倍的时间。带快照时每条序列切一刀，launch 是串行的：
  5 条序列切 5 刀是 1.43 倍，8 条切 8 刀是 1.84 倍。
- serving 里几个请求拼成的 batch 几乎都带快照（长度不是 64 的倍数的请求每个一个）。
  所以适配层只接这样的 batch：一条序列占了 batch 一半以上的 token，而且刀数不超过 2、
  平均每刀 2048 个 token 以上。目标 benchmark 的长 prefill 是一个请求的 16384 个 token 的
  chunk，都在这里面；cache 命中 90% 的 32K 请求每个只有 3.2K 个新 token，5 个请求拼成一个
  batch，留在 `chunk_kda`。表里 4 x 4096 和 8 x 2047 不带快照的两行 FlashKDA 更快而没有接，
  是这条规则放掉的。
- 内存：一次 16384 个 token 的调用，FlashKDA 临时多占 298 MiB，`chunk_kda` 是 577 MiB。

**数值。** 同样的输入（随机的初始状态、slot 和快照位置，1 到 16 条序列，共 2100 多个
batch）对照 `chunk_kda`：输出的 1 - 余弦最大 1.4e-5，最终状态 5.0e-6，快照 5.5e-6；
batch 没用到的 slot 逐位不变。两者的 chunk 大小不同（32 和 64），求和的顺序不一样，结果
不会逐位相同。上表最后一列是整个 batch 的输出放在一起算的余弦；单看一个 token 的一个
head，输出的模长不到中位数 5% 的那些向量上两者的夹角可以很大（1 - 余弦到 0.3 以上），
它们的差的绝对值和其他 token 一样大。

### 9.6 两处替换之后

**Trace**，同样的 `run_profile.sh`，rank 0。prefill 的 kernel 时间从 13.52 s 到 12.65 s，少 6.4%：

| 部分 | 替换之前，ms | 替换之后，ms | 变化 |
|:---|---:|---:|:---|
| 按行分片的 all-gather（1472 次） | 1854.7（AITER） | 1303.6（RCCL） | 少 551 ms，每次从 1.26 到 0.89 ms |
| KDA delta rule | 1051.3（`chunk_kda` 的 7 个 kernel） | 599.4（FlashKDA 的 3 个 kernel 591.3，加上 338 个 token 那个 batch 的 `chunk_kda` 8.1） | 少 452 ms，-43% |
| BF16 GEMM、路由专家、稀疏注意力、`_agg_kernel` | 7735 | 7648 | 各自相差 2% 以内 |

- FlashKDA 的 launch 数和预期一致：8 个大 batch 里 4 个带一个快照，每层 12 次调用；338 个
  token 的那个 batch 带快照而不到 2048 个 token，留在 `chunk_kda`。
- 替换之后的 trace 里有一项变大：338 个 token 的那个 batch 里，AITER 的 all-reduce
  （`cross_device_reduce_2stage`，187 次）从 11 ms 变成 226 ms。这个 batch 的墙钟时间在
  两份 trace 里一样（0.62 s），其他 kernel 的时间也一样，多出来的是 rank 0 在 all-reduce
  里等其他 rank 的时间；为什么这一次是 rank 0 在等，没有查。快测里 cache 命中 90% 的两组
  （prefill 都是小 batch）的 TTFT 没有变差。

**快测**，行拆分到行拆分加两处替换，箭头左边是行拆分：

| 组 | TTFT 平均，s | TTFT P90，s | TPOT 平均，ms | TPOT P90，ms | 总 tok/s |
|:---|:---|:---|:---|:---|:---|
| 32K/1K/0% | 7.59 → 7.08（-6.8%） | 8.31 → 7.74 | 47.5 → 45.7 | 49.7 → 47.8 | 4799.8 → 5000.5（+4.2%） |
| 32K/1K/90% | 1.38 → 1.30（-6.1%） | 2.91 → 2.53 | 28.9 → 28.9 | 29.7 → 29.7 | 8710.2 → 8746.3（+0.4%） |
| 128K/1K/0% | 26.21 → 24.51（-6.5%） | 29.47 → 27.33 | 115.1 → 107.7 | 122.5 → 114.6 | 7277.2 → 7775.6（+6.8%） |
| 128K/1K/90% | 2.73 → 2.53（-7.3%） | 4.57 → 4.12 | 36.7 → 36.0 | 37.6 → 36.7 | 26116.8 → 26781.2（+2.5%） |

- 三组的 TTFT 少 6% 到 7%：32K/1K/0%、128K/1K/0% 和 128K/1K/90%。总吞吐多 0.4% 到 6.8%，
  cache 命中越低、上下文越长越多。
- **32K/1K/90% 的 TTFT 不算收益。** 表里的 1.38 → 1.30 在同一份代码的浮动之内：替换之后的
  代码在 12-11 和 12-14 一共测了四次，平均是 1.30、1.35、1.39、1.34 s，P90 是 2.53、2.53、
  2.92、2.58 s。这一组的 prefill batch 是几个请求拼的，每次拼法不同，排在后面的请求差一个
  decode 间隔（16 步，约 0.4 s）。每个 batch 的用时四次相同，总吞吐相差 0.4% 以内（见下面
  12-14 的复测）。
- 按上面 trace 里的 kernel 时间，all-gather 少的和 KDA 少的差不多大（551 和 452 ms）。两处
  替换分开的端到端对照是 12-14 做的，见下面。
- 从基线算起，两步合计（32K/1K/90% 的 TTFT 一行同样在浮动范围内，替换之后四次是 1.30 到
  1.39 s）：

| 组 | TTFT 平均，s | 总 tok/s |
|:---|:---|:---|
| 32K/1K/0% | 8.12 → 7.08（-12.9%） | 4609.0 → 5000.5（+8.5%） |
| 32K/1K/90% | 1.47 → 1.30（-11.8%） | 8634.3 → 8746.3（+1.3%） |
| 128K/1K/0% | 30.59 → 24.51（-19.9%） | 6251.5 → 7775.6（+24.4%） |
| 128K/1K/90% | 3.45 → 2.53（-26.6%） | 23823.8 → 26781.2（+12.4%） |

**12-14 的复测**（热缓存，非正式）。最终配置和上面“替换之后”只差一处：all-gather 的上限改由
`env_defaults.py` 设（9.4 节）。同样的快测，32K 的两组在同一个 server 上跑了两次：

| 组 | 哪一次 | TTFT 平均 / P90，s | TPOT 平均 / P90，ms | 总 tok/s |
|:---|:---|:---|:---|---:|
| 32K/1K/0% | 12-11 快测 | 7.08 / 7.74 | 45.7 / 47.8 | 5000.5 |
| | 12-11 的 36 组（9.9 节） | 7.06 / 7.73 | 45.7 / 47.7 | 5004.4 |
| | 12-14 第一次 | 7.11 / 8.34 | 46.1 / 48.4 | 4965.1 |
| | 12-14 第二次 | 7.17 / 8.37 | 45.9 / 48.4 | 4977.3 |
| 32K/1K/90% | 12-11 快测 | 1.30 / 2.53 | 28.9 / 29.7 | 8746.3 |
| | 12-11 的 36 组 | 1.35 / 2.53 | 28.8 / 29.6 | 8749.8 |
| | 12-14 第一次 | 1.39 / 2.92 | 28.9 / 29.8 | 8712.1 |
| | 12-14 第二次 | 1.34 / 2.58 | 28.9 / 29.8 | 8731.2 |
| 128K/1K/0% | 12-11 快测 | 24.51 / 27.33 | 107.7 / 114.6 | 7775.6 |
| | 12-14 | 24.40 / 27.38 | 107.8 / 114.3 | 7771.2 |
| 128K/1K/90% | 12-11 快测 | 2.53 / 4.12 | 36.0 / 36.7 | 26781.2 |
| | 12-14 | 2.55 / 4.29 | 36.0 / 36.7 | 26751.9 |

- 两天是同一个速度：总吞吐相差 0.1% 到 0.7%，128K 两组的 TTFT 平均相差不到 1%。
- 每个 prefill batch 的用时也相同。它是从 server 日志的 `input throughput` 算的：上一个 batch
  的 token 数除以这个值，是那个 batch 加它后面一段 decode 的用时（脚本不在仓库里）。32K/1K/0%
  里单个请求的 16384 个 token，只做行拆分时中位 2122 ms，替换之后 12-11 是 1984 ms，12-14 两次
  是 1983 和 1986 ms。这个读数不受请求怎么拼 batch 的影响，比较两种 kernel 配置时比 TTFT 可靠。
- 32K/1K/0% 的 TTFT P90 两天差 0.6 s，而平均、中位、P95、P99 都相同。64 个请求里开头一波的
  8 个要排队，P90 正好落在这 8 个和其余 56 个的交界上，由一两个请求决定；这一两个请求在 12-14
  为什么晚了 0.6 s，没有查到。

### 9.7 查过、没有换的

| 部分 | 现在跑的 | 对照的 | 测到的 | 结论 |
|:---|:---|:---|:---|:---|
| Decode 的稀疏注意力 | SGLang Triton `_sparse_mla_split_k_kernel` | AITER Gluon `sparse_mla_fwd` | batch 1 到 8：SGLang 17.9 到 24.7 us，Gluon 25.5 到 27.2 us（5.4 节） | 不换 |
| Prefill 的稀疏注意力 | SGLang Triton `_sparse_mla_fwd_split_dim_kernel` | 同上 | 1024 个 token 以上 SGLang 快 1.8 到 2.0 倍（5.3 节） | 不换 |
| Decode 和 prefill 的稀疏注意力 | 上面两个 SGLang Triton kernel | AITER 汇编的 `mla_decode_fwd`（SGLang 的 `aiter` DSA backend），12-14 查的 | TP8 的 12 个 head 在 gfx942 上被拒绝。16 个 head 的官方测试：SGLang 现在接的 BF16 query 那个，decode 的 batch 1 到 8 是 22.0 到 28.4 us（SGLang 17.9 到 24.7），1024 个 token 以上慢 1.7 到 2.0 倍，另加每层一次的 planner（5.6 节） | 不换 |
| Attention-residual 聚合 | SGLang Triton `_agg_kernel`（`attn_res_hip`） | AITER Triton `attn_res_gate` | 1 个 token、1 行 bank 时持平（4.6 对 4.3 us）；其余 SGLang 快 1.2 到 2.2 倍：8 到 50 个 token 时 5.6 到 9.8 us 对 9.0 到 21.9 us，16384 个 token 时 0.30 到 0.74 ms 对 0.43 到 1.64 ms（脚本不在仓库里） | 不换 |
| Decode 的 all-reduce | AITER 的 Lamport 和 2-stage kernel | AITER 的 FlyDSL one-shot all-reduce（`AITER_FLY_AR=1`） | 8 张卡，14 到 224 KiB：one-shot 5.0 到 11.2 us，现在的 4.3 到 6.4 us，one-shot 慢 7% 到 74%（AITER 的 `test_flydsl_one_shot_allreduce.py`） | 不换 |
| KDA prefill 的另一条 AITER 路径 | | AITER 不走 FlashKDA 时的流水线（`AITER_FDA_ENABLE=0`） | 16384 个 token：1.72 ms，FlashKDA 0.75 ms（AITER 自己的 benchmark） | 用 FlashKDA |
| KDA decode | SGLang 的 Triton，每层 5 次 launch：beta 和 forget gate 的两个小 GEMM、conv、递推、门控 RMSNorm | AITER 的 Triton `fused_kda_decode`（conv、递推、归一化合成一次 launch，不限架构），12-14 测的 | AITER 自己的 benchmark（`bench_fused_kda_decode --Hloc 12`，一张空闲的卡）：batch 1 到 50，三个 kernel 分开是 10.8 到 30.1 us，合成一个是 11.4 到 38.0 us，合成的慢 4% 到 24% | 不换 |
| KDA decode | 同上 | AITER 的 `flydsl_kda_decode_with_f_b` | 这份 AITER 里没有这个入口；上游 SGLang 的融合 KDA decode 只在 gfx950 上启用 | 不适用。12-14 给 gfx942 放行了上游 SGLang 自带的那个 HIP C++ 融合 kernel，KDA decode 换成了它，见 10.3 节 |
| All-reduce 和 reduce-scatter 的上限 | AITER 的默认 64 MiB | `AITER_CUSTOM_AR_MAX_SIZE` | 没有在 8 张卡上比。按行分片之后长 prefill 不再走大的 all-reduce；reduce-scatter 的输入超过上限，已经走 RCCL | 未动 |

**GDN 的 kernel（12-14 查的）这个模型用不上。** K3.1 没有 GDN 层。apinge/sglang 的 PR 62、111、
130 换的是 GDN 的 prefill、decode 和输出门控的 kernel；KDA 的门控是每个通道一个值，用的是
另外的 kernel。唯一能借给 KDA 的是 prefill 的 FlyDSL 状态扫描，换上它也比不过 FlashKDA，
见 11.6 节。PR 130 的门控 RMSNorm 快路径改的是 `fla/layernorm_gated.py`，KDA 的输出 norm
走 `fla/fused_norm_gate.py`，在 prefill 里不到 1%。对 gfx942 上的 GDN 模型，这些 kernel 在
一张 MI325X 上单测是快的（AITER 自己的 `test_flydsl_linear_attention_prefill.py` 和
`test_gdn_prepare.py`）：prefill 的状态扫描，FlyDSL 是 Triton 的 1.18 到 3.07 倍，prepare 是
1.6 到 2.9 倍。这里没有 GDN 模型，端到端没有测。

### 9.8 检查

行拆分加两处替换的 server（工作区的代码，启动脚本的默认参数）：

- 启动日志里有 `KDA prefill runs AITER's FlashKDA (gfx942).` 和上面那行 AITER 的上限。
- `smoke_test.py` 通过。
- `check_logprobs.py`，6K 和 40K 个 token 的 prompt，对照行拆分那份的两遍 dump：首个 token
  的 top-1 在 8 个 prompt 上都相同，`|dlogprob|` 平均 0.13 到 0.19，行拆分自己两遍之间是
  0.14 到 0.16。
- `check_prefill_decode.py`：三种模式的平均 KL 是 1.7e-3、2.4e-3、2.9e-3，替换之前是
  2.2e-3、1.5e-3、3.1e-3。它的请求是 8 个一批发的，prefill 的 batch 里有多条序列，大多留在
  `chunk_kda`。
- 所以另跑了一遍每个 batch 只有一个请求的：10 个 2276 到 40003 个 token 的 prompt，逐个
  prefill 写入缓存、带着缓存命中生成 64 个 token、清缓存后把 prompt 和生成的 token 从头
  prefill，比较两边的 logprob。长度不是 64 的倍数的 9 个 prompt 都从快照处恢复
  （`cached_tokens` 是长度向下取整到 64），KL 是 2.8e-5 到 5.6e-3，和上一项同一个水平。
  这些快照是 FlashKDA 切开之后拷出来的。这个脚本不在仓库里。
- trace 里 FlashKDA 的 kernel 名和 launch 数、RCCL 的 launch 数见 9.6 节。
- 对齐的前缀另查了一遍：先缓存一个长度是 64 的倍数的前缀（2048、4096、16384 个
  token，这时留下的是最终状态而不是快照），再发更长的 prompt，同样的比法：`cached_tokens`
  等于前缀长度，KL 是 1.9e-4 到 2.7e-3。
- server 日志：`device-loaded after serving started` 0 行。`to compile after serving
  started` 8 行，每个 rank 一行，都在 13:00:27：上面那遍单请求检查触发了
  `_sparse_mla_split_k_kernel` 的一个变体，编了 3.9 s。这是 SGLang 的 DSA decode kernel
  首次用到某个变体时现编的已知问题，和这两处替换无关。快测 13:09:49 开始，它的计时阶段里
  是 0 行。
- 显存，快测期间每秒读一次驱动的计数：128K 两组时空闲稳定在 10.2 GiB，行拆分那份是
  9.9 GiB。最低的一次读数是 128K/0% 开始后一分钟的 7.60 GiB；行拆分那份的最低读数是
  8.76 GiB，也在 128K/0% 开始时。这种一闪而过的低点，每秒一次的采样只是碰巧读到，两份
  之间差的 1.2 GiB 不能归到哪一处改动上。server 没有退出，日志里没有报错。
- GPQA-Diamond，另一次启动的 server，评测指南的 `run_gpqa.sh`（32 个并发）：185 / 198，
  93.4%，官方分数 94.2，和 12-09 那一遍的比较见 8.2 节。这次 server 的日志里
  `to compile after serving started` 和 `device-loaded after serving started` 都是 0 行，
  没有报错；32 个请求同时在跑时 KV cache 最多用到 27%，空闲显存最少 16.6 GiB。它的
  prefill 是几百个 token 的短 prompt，测到的主要是 decode 这一侧。

### 9.9 干净环境下的 36 组

评测指南第 4 节的表是这份代码（`365809c7af` 加本节的两处替换）的一次完整扫描：清掉 kernel
缓存和编译产物，按指南第 2 节重装，首次启动，`./run_perf.sh` 默认参数，`numa_balancing`
是 0。12-11 18:37 到 12-12 00:19 UTC，5 小时 42 分。和它之前的表逐组相比：

| 输入 | TTFT 平均 | TPOT 平均 | 总 tok/s |
|:---|:---|:---|:---|
| 32K，12 组 | -7.4% 到 -13.2%；1K 输出、cache 90% 那组 +2.3% | -0.7% 到 -7.5% | +0.9% 到 +8.8% |
| 64K，12 组 | -13.7% 到 -17.8% | -1.7% 到 -14.7% | +2.0% 到 +17.5% |
| 128K，12 组 | -19.5% 到 -29.4% | -5.9% 到 -22.9% | +7.5% 到 +30.4% |
| 36 组的平均 | -17.0% | -9.9% | +12.3% |

- 输入越长，收益越大，和 9.2、9.6 节的快测一致：128K/512 的四组总吞吐多 19% 到 30%
  （cache 0% 那组从 6621.8 到 8293.3 tok/s，TTFT 平均从 81.8 s 到 65.2 s）。TPOT 和吞吐的
  收益在每种输入长度上都随 cache 命中升高而变小：cache 90% 的组 prefill 少，时间主要在
  decode 上，这些改动没有动 decode。TTFT 的降幅在 128K 上随 cache 命中升高而变大（-20%
  到 -29%），32K 和 64K 上各组相近。
- **两张表之间不只差代码。** 之前的表是基线（`22df28ea35`），`numa_balancing` 是 1；它的
  32K 和 64K 是 12-10 在热缓存上测的，radix tree 是 Rust 实现，128K 是 12-11 重装之后测的，
  和这次一样是 Python 实现。按 9.1 节的两项对照，`numa_balancing` 1 和 0 在 4 组上相差
  0.5% 以内，两种 radix tree 没有测出差别；这几项没有在 36 组上分别对照过，所以 32K、
  cache 90% 那几组 1% 到 2% 的差别不能只归到代码上。
- **计时阶段里的现编。** 这次的 server 日志里，就绪之后 `to compile after serving started`
  有 24 行，也就是 3 次、每次 8 个 rank，都是 DSA 稀疏注意力的 kernel：32K/512、cache 0%
  （第一组）里 `_sparse_mla_split_k_kernel` 两次，各 3.9 s；128K/1K、cache 0% 里
  `_sparse_mla_fused_kernel` 一次，4.5 s，是一个 280 个 token 的收尾 prefill chunk 触发的。
  这两组的数字包含它们。KDA 的 kernel 没有在就绪之后编译（9.5 节的预编）。
  `device-loaded after serving started` 是 0 行，日志里没有报错。日志只记 1 s 以上的编译；
  12-11 用一个记录每个 Triton 变体首次使用的诊断钩子在另一次启动上看过，就绪之后还有
  几个 0.1 s 级的小 kernel（`_combine_kernel`、`_normalize_kernel`、
  `_partial_max_sumexp_kernel`、`_small_copy_kernel`、`_sparse_mla_reduce_kernel`）首次
  编译，合计不到 1 s。
- **启动。** 首次启动到就绪 20 分 25 秒，其中 decode graph 的捕获 768 s；就绪之前 server
  自带的 warmup 请求里现编 112 行（`chunk_kda_fwd_kernel_inter_solve_fused` 48 行，
  `_sparse_mla_fwd_split_dim_kernel` 64 行）。就绪之后到 benchmark 的第一个请求之间
  server 没有收到请求。
- **decode 步和显存。** 8 个请求同时 decode 时 ITL 的中位数是 26.8 到 28.0 ms（128K/512、
  cache 0% 那组是 24.2 ms，同时 decode 的只有 4 个）。每秒读一次驱动的计数：最满的那张卡
  在 128K 的各组里多数时候空闲 10 GiB 左右，最低的一次读数是 6.79 GiB（128K/1K、cache 0%）。

### 9.10 限制和未决事项

- **9.2 到 9.8 节的数字来自热缓存下的快测**，见 9.1 节。干净环境下的 36 组见 9.9 节和评测指南。
- **FlashKDA 在 gfx942 上没有调优过**（12-11）。AITER 的日志里它的每个 kernel 都是
  `No tuned Triton config ... using fallback`。12-14 已发布 gfx942 的配置，见 10.2 节。
- **FlashKDA 在 gfx942 上没有 kernel 内的快照**（12-11），所以多个请求拼成的 batch 留在
  `chunk_kda`。12-14 已在 AITER 的 Triton 路径上实现，每一种 batch 都走 FlashKDA，见 10.2 节。
- **预热的布局表在 SGLang 里**（12-11，`_WARMUP_SEQ_LENS`），是按 AITER 当时的 kernel 怎么
  特化推出来的。12-14 这张表已经删掉：AITER 自己的 `warmup_chunk_kimi_delta_attn` 覆盖
  serving 用到的全部变体，SGLang 只调它。`chunk_kda` 的三个预热长度
  （`_CHUNK_KDA_WARMUP_CHUNKS`）还在，跟着它的状态 kernel 按 chunk 数分的档走，只在 FlashKDA
  不可用时才用到。检查方法不变：server 日志里的 `to compile after serving started`
  （只记 1 s 以上的编译），`run_perf.sh` 现在自己数这一行（10.7 节）。
- **启动时的预编要 100 s 左右。** 空的 Triton 缓存下单进程 103 s：FlashKDA 的 34 个变体
  27 s，`chunk_kda` 的 kernel 65 s（`_recompute_w_u` 的 36 个候选配置 35 s，
  `chunk_gla_fwd_kernel_o` 的 36 个 12 s，其余 17 s）。干净环境的 8 卡启动里，状态池分配完
  到 decode graph 开始捕获之间是 102 s（只预编 FlashKDA 的那次启动是 29 s），启动到就绪
  20 分 25 秒（那次是 19 分 23 秒）。Triton 缓存是热的时候单进程 8 s。`_recompute_w_u` 在
  gfx942 上给一个静态配置（看过的几次 autotune 选的都是 BK=128、BV=128、4 warps），这 35 s 可以
  省掉。**12-14 起**：静态配置做了（10.5 节）；FlashKDA 可用时只预编它的 12 个变体，
  不再预编 `chunk_kda`。干净环境的 8 卡启动里，状态池分配完到 decode graph 开始捕获之间是
  10 s，启动到就绪 18 分 13 秒（10.7 节）。
- **All-gather 的分界是 kernel 时间**，没有经 SGLang 在 8 张卡上量墙钟；reduce-scatter 的
  两种实现在 8 个 rank 上没有比过。
- **128K 的输入没有录 trace。** 它的 indexer 打分和 top-k 比 32K 的多得多，行拆分之后各占
  多少没有看过。

## 10. 最终配置：KDA 的两个 kernel、对齐 gfx950 的几处、逐项对照和精度（2026-12-14）

第 9 节之后又做了下面这些。10.2 到 10.5 节是每一项的做法和单卡上 kernel 级的数字，
10.6 节是每一项在 8 张卡上的端到端对照，10.7 节是检查和精度。10.6 节也放了分支里更早的
两条 prefill 路径（indexer 的行拆分、MoE 的按行分片）各自的对照，2026-12-15 补测。

### 10.1 改了什么

| 改动 | 在哪 | 对照用的开关 | 单项测到的 |
|:---|:---|:---|:---|
| KDA prefill 每个 batch 都走 FlashKDA：gfx942 的配置、分段门槛、kernel 内的快照 | AITER 的 5 个文件；SGLang 的 `kda_gfx942_prefill.py`、`kda_triton.py`、`kda_backend.py` | `AITER_FDA_ENABLE=0`，回到 `chunk_kda` | 每层一个 16384 个 token 的 chunk 从 1511 到 633 us；22 种 batch 上快 1.27 到 2.71 倍（10.2 节） |
| KDA decode 用融合的 HIP C++ kernel | `kda_decode_gfx950.py`、`kda_fused_decode_gfx950.py`、`kda_backend.py`、`ops/attention/__init__.py` | `SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND=0` | 每层：batch 1 从 13.0 到 7.1 us，batch 8 从 21.9 到 12.1 us（10.3 节） |
| 256 个 token 以内的调用合并 KDA 的输入投影 | `kimi_k3.py` | `SGLANG_ROCM_K3_FUSE_KDA_INPROJ=0` | 合并后的 GEMM 没有单独量过；上游的单测在 gfx942 上通过；端到端 decode 的一步快 1.1%（10.4 节） |
| Indexer 行拆分的汇集走 gfx950 的代码路径 | `dsa_indexer.py` | 没有开关 | 每个 batch 的 kernel 时间多 0.6%（5.5 节） |
| All-gather 的 2 MiB 上限是模型的 env 默认值 | `kimi_k3_amd/env_defaults.py` | `AITER_CUSTOM_AG_MAX_SIZE=67108864`，AITER 的默认值 | 9.4 节 |
| `chunk_kda` 的 `_recompute_w_u` 在 gfx942 上用固定配置 | `fla/kda.py` | 没有开关 | 速度不变，少编 35 个候选配置（10.5 节） |
| 平台探针 `get_platform().is_gfx942` | `runtime_context.py`、`env_defaults.py` | | 只是写法（10.5 节） |
| `run_perf.sh` 报告计时阶段里的现编 | `run_perf.sh` | | 10.7 节 |

### 10.2 KDA prefill：调过配置、带 kernel 内快照的 FlashKDA

FlashKDA 是什么、`chunk_kda` 是什么见 9.5 节的第一段。12-11 的第一版有三个限制（9.10 节）：
FlashKDA 在 gfx942 上跑的是没调过的后备配置；它的 Triton 路径不能写前缀缓存的快照，适配层
只能在快照处把 batch 切开、每刀多一次 launch；所以适配层只接一个请求占了一半以上 token 的
batch。12-14 这三处都改在 AITER 里。从 `chunk_kda` 到这里的整条线、预热的做法和对照 GDN 的
参考实现，汇总在第 11 节。

**AITER 这一侧**（分支 `kimi-k31-pro-gfx942`，5 个文件）：

- **gfx942 的配置**（`configs/gfx942/triton/attention/chunk_delta_attn/DEFAULT.json`）。原来
  没有 FlashKDA 的条目。现在发布了 prepare kernel 的配置（2 warps、2 级流水）、segment kernel
  的两套调度和分段门槛。
- **segment kernel 的 `num_stages` 按网格的占用率选。** 测到的规律：每个 CU 不到 1 个 block
  时，单级流水比两级慢 1.43 到 1.75 倍；每个 CU 3.8 个 block 以上时，单级快 11% 到 21%。
  所以每个 CU 2.5 个 block 以上的 launch 用单级的那一套（`flash_kda_segment_kernel_dense`），
  其余用两级。为什么是这个规律没有查。
- **分段门槛**（`flash_kda_segments` 的 `MIN_CHUNKS: 80` 和 `MAX_BLOCKS_PER_CU: 0.36`）。
  FlashKDA 把长序列切成段并行算。分段的 forward 有 5 次 launch，主机侧的下限约 0.2 ms，
  不分段约 0.09 ms，所以最长的序列不到 80 个 chunk（2560 个 token）时不分段。一个 batch 里
  序列多了，不分段也能占满 GPU：每条序列按它相对最长序列的长度折算，折算后的 block 数
  达到 CU 数的 0.36 倍就不分段（12 个 head 时相当于总 chunk 数达到最长序列的 2.28 倍）。
  18 个校准形状（1 到 8 条序列，2048 到 16384 个 token）里 17 个的自动选择和钉死的最优
  相差 1% 以内；1 x 12288 慢 8%。
- **Triton 路径的 kernel 内快照。** `checkpoint_state`、`checkpoint_offsets`、
  `checkpoint_state_indices` 原来只有 gfx950 的 Gluon 路径实现，Triton 路径直接报
  `NotImplementedError`。现在 Triton 的 pass C 也写，条件和 Gluon 的逐条相同。
- **变体。** 三个 kernel 不再按大小、stride、状态张量和索引表的对齐特化。AITER 自带的
  `warmup_chunk_kimi_delta_attn` 跑完之后，serving 的一步不再编新的变体：AITER 的单元测试
  对 8 种 batch、带和不带快照各验一遍，状态池大于 2 GiB。gfx942 上一共 12 个变体
  （prepare 2 个、segment 8 个、scan 2 个），空的 Triton 缓存下单进程 10.6 s；第一版是
  34 个变体、27 s，其中 20 个要靠 SGLang 里的一张布局表去编。
- **AITER 自己的 benchmark 和测试**（`bench_flash_kda.py`，未改，一张 MI325X）：K3 TP8 的
  26 个 forward 平均从 0.7400 到 0.6555 ms，-11.4%；1 x 16384、12 个 head 从 0.7545 到
  0.6604 ms。`test_flash_kda.py` 106 个通过、10 个跳过（跳过的只适用于 gfx950 和
  gfx1250）；原来因为“快照只有 Gluon 有”而在 gfx942 上跳过的四组快照用例现在在 gfx942
  上跑。**没有在 gfx950 上验证**：没有 gfx950 的机器；没发布新键的架构走的是原来的代码路径。

**SGLang 这一侧**（`kda_gfx942_prefill.py`）。`TritonKDAKernel.extend` 在 ROCm 上依次试
gfx950 的 kernel 和它；它返回 `None` 的调用照旧走 `chunk_kda`。SGLang 只调 AITER 的两个公开
入口，`chunk_kimi_delta_attn` 和 `warmup_chunk_kimi_delta_attn`，没有新的 SGLang 环境变量。

- **状态池直接给 AITER。** 状态池（一个 rank 一层是 `[151, 12, 128, 128]` 的 FP32，整个池
  7.63 GB）作为 AITER 的 paged `state_cache` 传进去，`state_indices` 是这个 batch 的 slot，
  kernel 在池上原地更新。第一版先把状态取进一个小 buffer，是因为 Triton 对存储超过 2 GiB 的
  张量另编一个变体；现在 AITER 的 kernel 不按状态张量特化。
- **快照直接对应。** `chunk_kda` 的 `track_state` 和 `track_chunk_idx` 对应 AITER 的
  `checkpoint_state` 和 `checkpoint_offsets`（偏移是 chunk 序号乘 64 个 token）。AITER 不在
  偏移 0 处写快照，`chunk_kda` 在那里存的是起始状态，所以适配层先把起始状态填进
  `track_state`，kernel 再覆盖其余的行。`ForwardMetadata` 不再需要第一版加的
  `track_chunk_idx_cpu`。
- **预热。** `KDAAttnBackend` 初始化时调一次 AITER 的 warmup，日志里是
  `KDA prefill runs AITER's FlashKDA (gfx942).`。它失败时（AITER 没有这两个入口，AITER 是
  没有 Triton 路径快照的旧版本，或者 `AITER_FDA_ENABLE=0`）记一条 warning，每个 batch 留在
  `chunk_kda`，这时才预热
  `chunk_kda`：三个长度（10240、4096、1664 个 token），各跑一遍带快照和不带快照的，
  空缓存下 36 s。FlashKDA 可用时不编 `chunk_kda`。
- **不接的调用**：spec decode 的 extend；带静态 chunk 表的 prefill graph；要返回每个 chunk
  的状态 `h` 的调用；dtype、形状或门控参数不是这个模型的。目标 benchmark 里没有这些。

**对照 `chunk_kda`。** 12 个 head，单卡，每次调用的 GPU 微秒数
（`HIP_VISIBLE_DEVICES=0 python3 utils/bench_kda_prefill.py`，本目录的脚本，不是 AITER 的
官方工具；FlashKDA 经适配层调，含它在主机侧的开销；“快照”是这个 batch 留给前缀缓存的
快照数，两个 kernel 都在 kernel 里写）：

| 序列 | 快照 | `chunk_kda`，us | FlashKDA，us | `chunk_kda` / FlashKDA | 输出的 1 - 余弦 | 状态的相对差 |
|:---|---:|---:|---:|---:|---:|---:|
| 1 x 64 | 0 | 83 | 31 | 2.71 | 1.2e-5 | 2.7e-3 |
| 1 x 1024 | 0 | 147 | 104 | 1.41 | 1.2e-5 | 2.5e-3 |
| 1 x 4096 | 0 | 384 | 201 | 1.91 | 1.2e-5 | 2.9e-3 |
| 1 x 16384 | 0 | 1511 | 633 | 2.39 | 1.2e-5 | 2.6e-3 |
| 1 x 1000 | 1 | 149 | 112 | 1.33 | 1.2e-5 | 2.8e-3 |
| 1 x 2100 | 1 | 238 | 188 | 1.27 | 1.2e-5 | 2.9e-3 |
| 1 x 4100 | 1 | 396 | 206 | 1.92 | 1.2e-5 | 2.7e-3 |
| 1 x 16383 | 1 | 1507 | 626 | 2.41 | 1.2e-5 | 2.9e-3 |
| 16320 + 63 | 0 | 1500 | 647 | 2.32 | 1.2e-5 | 2.8e-3 |
| 9170 + 7214 | 2 | 1088 | 639 | 1.70 | 1.2e-5 | 2.9e-3 |
| 13107 + 3277 | 2 | 1319 | 638 | 2.07 | 1.2e-5 | 2.9e-3 |
| 4 x 4096 | 0 | 814 | 519 | 1.57 | 1.2e-5 | 2.7e-3 |
| 5 x 3277 | 0 | 780 | 469 | 1.66 | 1.2e-5 | 2.8e-3 |
| 5 x 3277 | 5 | 784 | 468 | 1.67 | 1.2e-5 | 2.7e-3 |
| 8 x 2047 | 0 | 813 | 467 | 1.74 | 1.2e-5 | 2.7e-3 |
| 8 x 2047 | 8 | 808 | 440 | 1.84 | 1.2e-5 | 2.8e-3 |
| 8192 + 2 x 4096 | 0 | 1036 | 627 | 1.65 | 1.2e-5 | 2.9e-3 |
| 8192 + 4096 + 2 x 2048 | 0 | 1033 | 642 | 1.61 | 1.2e-5 | 2.8e-3 |
| 6272 + 15 x 128 | 0 | 646 | 486 | 1.33 | 1.2e-5 | 2.7e-3 |
| 16 x 1024 | 0 | 774 | 390 | 1.98 | 1.2e-5 | 2.7e-3 |
| 32 x 512 | 0 | 780 | 387 | 2.01 | 1.2e-5 | 2.8e-3 |
| 64 x 128 | 0 | 418 | 179 | 2.34 | 1.2e-5 | 2.7e-3 |

- FlashKDA 在 22 种 batch 上都快，1.27 到 2.71 倍，所以适配层不再按 batch 的形状挑 kernel。
  第一版输的三类现在都赢：5 x 3277 带 5 个快照从 0.70 到 1.67，8 x 2047 带 8 个快照从 0.55
  到 1.84，1 x 1000 带一个快照从 0.98 到 1.33。
- 一个层每个 16384 个 token 的 chunk 省 0.88 ms，69 个 KDA 层合计 61 ms；FlashKDA 自己从
  第一版的 773 us 到 633 us。
- **数值**没有变差。输出的 1 - 余弦每行 1.2e-5，和第一版相同。最后一列是两个 kernel 留下的
  状态（最终状态接着快照，一起算范数）的相对差，2.5e-3 到 2.9e-3，带不带快照、长短都一样；
  折成余弦是 3e-6 到 4e-6，第一版用余弦量的是最终状态 5.0e-6、快照 5.5e-6。两个 kernel 的
  chunk 大小不同（32 和 64），求和的顺序不一样，`chunk_kda` 的中间量存成 BF16，结果不会逐位
  相同；谁更接近精确值没有量。
- `chunk_kda` 那一列和进程里第一次调用它的 batch 有关：它有几个 kernel 还带 autotune。脚本
  先用 10240 个 token 调一次，和 server 在 FlashKDA 不可用时的预热一样；第一次调用是 64 个
  token 的 batch 时，长 batch 的 `chunk_kda` 慢 2% 到 10%，比值相应是 1.29 到 2.60。

### 10.3 KDA decode：融合的 HIP C++ kernel

**原来的一层**是 6 次 launch（8 张卡上的 trace，batch 1 到 2）：宽的输入投影 GEMM
`[6144, 7168]`（hipBLASLt，24.4 us）、`f_a` 和 `b` 的小 GEMM `[144, 7168]`（4.4 us）、`f_b` 的
小 GEMM `[1536, 128]`（4.6 us）、`_causal_conv1d_update_kernel`（4.8 us）、
`fused_sigmoid_gating_delta_rule_update_kernel`（8.1 us）、`layer_norm_gated_fwd_kernel`
（4.2 us）。后四个合计 21.7 us 一层，占 decode kernel 时间的 8.0%。

**kernel。** 上游 SGLang 自带一个把后四个合成一次 launch 的 HIP C++ kernel
（`kernels/kda_kernels/csrc/attention/kda_decode_gfx950.cu`）：每个 (token, head) 一个 256
线程的 workgroup，做 `f_b` 投影、短卷积加 SiLU、q 和 k 的 L2 norm、门控衰减、delta rule 的
状态更新和门控 RMSNorm。上游只给 gfx950 放行，是 gfx950 上的默认后端
（`SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND=gfx950`）。这是 SGLang 仓库里自带的 kernel，不是 AITER
的，也不是第三方的 kernel 包。

**它不是 gfx950 才能跑的 kernel。** 名字里的 `gfx950` 是上游写它、调它、验证它的平台：

- 源码里没有按架构分支的代码；不用矩阵指令，LDS 约 2.6 KB；用到的两个 AMDGCN builtin
  （`__builtin_amdgcn_update_dpp`、`__builtin_amdgcn_sched_barrier`）gfx942 也有。同一份 `.cu`
  不改一行就能给 gfx942 编，编出来的在 gfx942 上过了单测和数值对照（见下）。
- 原来把它限在 gfx950 的是外面的三处：编译写死 gfx950、适配层的架构检查、`kda_backend.py` 的
  条件。编出来的二进制是分架构的，所以编译那一处也得改，不只是放开检查。
- “能跑”不等于“在这里调过”：workgroup 的大小和调度是上游在 gfx950 上定的，gfx942 上没有重调。
  本机量到的是每层比没融合的快 1.56 到 1.84 倍（下表），上游在 MI355X 上报的是 1.88 到 3.46 倍
  （batch 1 到 32，见“上游报的数”）。

**放行的改动。**

- `kda_decode_gfx950.py`：编译时的 `PYTORCH_ROCM_ARCH` 原来写死 `gfx950`，改成本机的架构；
  扩展名带架构（`kda_decode_gfx942`），因为一份产物只含一个架构的代码。首次启动时
  JIT 编一次，27.5 s，缓存在 `TORCH_EXTENSIONS_DIR`。只放开门槛不够：按原来的写法只编
  gfx950，在 gfx942 上一 launch 就报 `hipErrorInvalidDeviceFunction`（12-16 用单测的临时
  拷贝试过，3 个要 launch 的用例都报这个错）。上游 main 已经把这个文件改成走 `load_jit`，
  文件里不再写死架构；仓库里的 `load_jit` 是按本机的架构编的（`--offload-arch`）。所以 rebase
  到 main 之后这一处的改动不再需要，只剩下面两处检查。
- `kda_fused_decode_gfx950.py`：放行的架构从 gfx950 变成 gfx950 和 gfx942。
- `kda_backend.py`：decode 进融合路径的条件加上 gfx942。

**名字：暂时照上游的做法，不改名**（2026-12-16 定的）。gfx942 上看到的名字仍然带 `gfx950`：

| 在哪 | 名字 | gfx942 上 |
|:---|:---|:---|
| 源码和两个 Python 文件 | `kda_decode_gfx950.cu`、`kda_decode_gfx950.py`、`kda_fused_decode_gfx950.py` | 两个架构共用这一份 |
| trace 里的 kernel | `kda_decode_gfx950_kernel` | 也是这个名字 |
| op | `attention.kda_decode_gfx950` | 同一个 op |
| env 的取值 | `SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND=gfx950`，也是默认值 | 选的也是这个 kernel；别的取值（比如 `0`）是没融合的 decode |
| 编出来的扩展 | `kda_decode_gfx942.so` | 只有这里带本机的架构 |

- 上游的做法指的是 sgl-project/sglang#50504：把 Qwen3.5 的 small-M router 从 gfx950 放行到
  gfx942 时，目录、测试文件和测试类的名字都没改，只加 `_ARCHS = ("gfx950", "gfx942")`、按本机
  的架构编译、docstring 写两个架构。这里的写法和它一样。上游 main 上这个 kernel 也还是这些
  名字（12-16 取的）。
- #50504 同时放宽了单测的门槛，并把单测多注册到 gfx942 的 CI 里；这里的单测也照着改了（见
  下面的“单测”）。README 里这个 kernel 的一行加上了 gfx942，两个 docstring 写明只在 MI325X 上
  测过。
- 要改成不带架构的名字，得动三个文件名、`.cu` 里的两个名字、op 的注册、三个测试文件、README
  和三处文档；env 的取值是用户可见的，还得留 `gfx950` 作别名。留到 upstream 时由上游定。

**单卡上的对照**（自写的脚本，不在仓库里）。同一份输入跑三条路径：没融合的四个 kernel、
HIP C++ kernel、仓库里 vendored 的 FlyDSL 融合 kernel（上游的 `aiter` 后端）。计时用 CUDA
graph 重放，一个 graph 里放 69 层各自独立的权重、输入和状态池，所以是冷 L2。每层，us：

| batch | 没融合的四个 kernel | HIP C++ | FlyDSL | HIP C++ 省 |
|---:|---:|---:|---:|---:|
| 1 | 13.0 | 7.1 | 9.2 | 5.9（-45%） |
| 2 | 14.2 | 7.7 | 10.0 | 6.5 |
| 4 | 17.2 | 9.7 | 12.8 | 7.5 |
| 8 | 21.9 | 12.1 | 15.5 | 9.8（-45%） |
| 12 | 26.0 | 14.3 | 18.0 | 11.7 |
| 16 | 29.3 | 16.4 | 20.2 | 12.9 |
| 24 | 34.8 | 20.7 | 24.6 | 14.1 |
| 32 | 41.1 | 26.4 | 29.6 | 14.7（-36%） |

- HIP C++ 在每个 batch 上都比 FlyDSL 的快，所以和 gfx950 的默认一样用它。batch 8 时一个
  decode 步省 9.8 us x 69 层 = 0.68 ms。FlyDSL kernel 的选项没有扫。AITER 的 Triton
  `fused_kda_decode` 比没融合的还慢（9.7 节）。
- 数值：三条路径的卷积状态和 fp64 的参考实现逐位相同；输出对 fp64 的相对误差都是 1.6e-3
  到 1.7e-3（BF16 输出的舍入），状态 6e-8 到 4e-5。HIP C++ 对没融合的四个 kernel：输出的
  相对差不超过 1.8e-4，BF16 逐位相同的占 99.93% 到 100%。
- 融合路径生效时 server 的日志里没有正面的一行，要看 trace 里的 kernel 名。源码没有改名，
  所以 gfx942 的 trace 里它也叫 `kda_decode_gfx950_kernel`。
- 单测：上游的 `test/registered/kernels/ops/attention/test_kda_fused_decode_gfx950.py`（4 个
  用例：多步对照没融合的 Triton 链、BF16 的状态池不启用、非正的 slot 跳过、graph 重放对照
  eager）原来带 `is_gfx95_supported()` 的门槛，在 gfx942 上整个跳过。现在门槛放宽到 gfx950 或
  gfx942，并多注册到 `base-b-test-1-gpu-small-amd` 这个 suite。12-16 在一张 MI325X 上原样跑，
  4 个都过（30 s）。

**上游的另一个融合 kernel：`aiter` 后端。** `SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND=aiter` 选的是
FlyDSL 写的融合 KDA decode kernel（`kimi_k3_kda_decode_fb_bf16_gfx950`）。它融的是同一段：`f_b`
投影、短卷积、状态更新、门控 RMSNorm。只管 decode，不管 prefill。

- 有两份。SGLang 仓库里 vendored 的一份（`kernels/ops/attention/kda_flydsl/`，
  sgl-project/sglang#34198，只收 FP32 的状态）和 AITER 的一份（ROCm/aiter#6026，也收 BF16 的
  状态）。`SGLANG_USE_HIP_K3_FLYDSL_SOURCE` 选用哪一份，默认的 `auto` 先用 vendored 的。
- AITER 的那份没有合入：#6026 在 2026-11-28 由作者关掉，AITER main 上没有这个入口（12-16
  查的），我们的 AITER 分支里也没有。现在实际能用的只有 vendored 的那份。
- 架构：SGLang 里只认 gfx950（`is_flydsl_kimi_k3_kda_decode_supported`；cookbook 的开关只在
  MI350X / MI355X 上出现）。batch 为 2 时它打开的 `projection_fdot2` 用的是 gfx942 没有的指令。
  #6026 写的是 gfx942 和 gfx950 都支持、在 MI300X 上测过，但没有合入。
- 这一轮没有动它。按代码，gfx942 上设成 `aiter` 得到的是没融合的 decode；没有在 server 里试过。

**上游报的数**（都在 MI355X 上，摘自各个 PR 的说明）。每层的用时，us；69 层的 CUDA graph、每层
各自的 cache、11 次的中位数（sgl-project/sglang#45713）。右边三列是上面本机的数：做法相同，但
脚本是自写的，两台机器也不是同一次对照。

| batch | MI355X：Triton 链 | MI355X：FlyDSL | MI355X：HIP | MI325X：没融合 | MI325X：FlyDSL | MI325X：HIP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.51 | 8.54 | 5.96 | 13.0 | 9.2 | 7.1 |
| 2 | 11.60 | 8.45 | 6.09 | 14.2 | 10.0 | 7.7 |
| 4 | 13.45 | 10.44 | 7.15 | 17.2 | 12.8 | 9.7 |
| 8 | 27.42 | 11.82 | 7.93 | 21.9 | 15.5 | 12.1 |
| 16 | 29.87 | 13.92 | 9.91 | 29.3 | 20.2 | 16.4 |
| 32 | 33.60 | 19.65 | 16.21 | 41.1 | 29.6 | 26.4 |
| 64 | 38.26 | 31.50 | 26.28 | | | |
| 128 | 61.11 | 56.29 | 46.68 | | | |
| 256 | 108.86 | 100.83 | 86.48 | | | |

- MI355X 上 FlyDSL 比没融合的 Triton 链快 1.08 到 2.32 倍，HIP 比 FlyDSL 快 1.17 到 1.49 倍。
  本机上 HIP 比 FlyDSL 快 1.12 到 1.32 倍。两台机器上次序相同。本机的 FlyDSL 是绕过架构检查、
  用默认选项测的。
- 数值（#45713，对逐 token 的 fp32 参考）：输出的相对 RMSE，HIP 不超过 7.1e-6，Triton 链
  1.2e-5，FlyDSL 2.7e-5。
- `aiter` 后端的端到端（sgl-project/sglang#41794：8 张 MI355X，TP8，8192 输入 / 1024 输出，
  BF16 的状态，用的是 AITER 的那份，对没融合的）：并发 2 到 16 时 TPOT 少 2.2% 到 2.9%；32 和
  64 时在噪声里；TTFT 不变。GSM8K 97.27% 对 97.12%。
- HIP kernel 的端到端（#45713，和 HIP 的 KDA prefill 一起开，对两个都关）：TPOT 中位少 3.2% 到
  3.8%，输出吞吐多 3.0% 到 4.1%。
- AITER 的 PR（#6026，`run_perftest` 的 GPU 时间，FP32 的状态，带 `f_b` 的融合入口）：batch 1 是
  9.29 us，256 是 103.94 us；对照的 AITER Triton `fused_kda_decode` 是 16.14 和 193.29 us。它在
  MI300X 上报的是 batch 1 时 9.7 us 对 71.4 us。

### 10.4 256 个 token 以内的调用：合并的 KDA 输入投影

**一句话。** 一次调用不超过 256 个 token 时，KDA 层的三组输入投影合成一个 GEMM，decode 的
每层少一次小 GEMM 的 launch。这是上游在 gfx950 上默认开的做法，这一轮给 gfx942 放行：
`kimi_k3.py::_may_fuse_kda_inproj` 的平台条件加了 `or _is_gfx942`（4 行），别的代码没有动。

**三组投影。** KDA 层对同一份输入 `[T, 7168]` 做三组投影。TP8 时每个 rank 上：

| 投影 | 模块 | 行数 | 用在哪 |
|:---|:---|---:|:---|
| `[q, k, v, g]` | `fused_qkvg_proj` | 6144（四段各 1536，即 12 个 head x 128） | q、k、v 进短卷积和 delta rule，g 进输出的门控 norm |
| `f_a` | `f_a_proj`，每个 rank 一份完整的 | 128 | 再过 `f_b`（`[128]` 到 `[1536]`）得到衰减门控 |
| `b` | `b_proj` | 12（每个 head 一个） | delta rule 的 beta |
| 补零 | | 4 | 把行数凑成 8 的倍数 |

不合并时是两个 GEMM：宽的 `[6144, 7168]`（BF16，88.1 MB）和 `f_a`、`b` 的 `[144, 7168]`
（2.1 MB）。合并后是一个 `[6288, 7168]` 的 GEMM（90.1 MB），尾巴占行数的 2.3%。

**代码怎么做的。**

- 权重加载完之后，`_merge_kda_inproj_weights_hip()` 把三份权重按
  `[q, k, v, g | f_a | b | 补零]` 拼成一块 `[6288, 7168]` 的 buffer，再把三个模块的 `weight`
  改成这块 buffer 的视图，原来的存储释放。权重只有一份：前 6144 行是宽投影的，后 144 行是
  `[f_a | b]` 的。
- `forward_qkvbfg_fused()` 每次调用按 token 数选。`0 < T <= 256`：对整块 buffer 做一次
  GEMM，输出 `[T, 6288]` 按 4608 / 1536 / 128 / 12 / 4 切开。超过 256：还是原来的两个
  GEMM，各读一个视图。合并的 GEMM 和宽投影走同一个 `quant_method.apply`。
- 门槛是 `SGLANG_ROCM_K3_FUSE_KDA_INPROJ_MAX_TOKENS`（默认 256），按一次调用的 token 数算。
  所以走合并路径的是 decode 的每一步，和 256 个 token 以内的 prefill 调用。
- 生效的条件（`_may_fuse_kda_inproj()`）：ROCm；开关 `SGLANG_ROCM_K3_FUSE_KDA_INPROJ` 开着
  （默认开）；平台是 gfx950 或 gfx942；三份权重都是没量化的 BF16 或 FP16，宽度相同。输入
  投影量化过的 checkpoint 不合并，因为按行拼接会丢掉 scale。这个 checkpoint 的注意力是 BF16。

**为什么 decode 会快。** decode 时 `T` 只有几行，GEMM 的用时基本就是把权重读一遍。8 张卡的
trace（batch 1 到 2）：

| | 读的权重 | 每层用时 |
|:---|---:|---:|
| 宽的 GEMM `[6144, 7168]` | 88.1 MB | 24.4 us |
| `f_a`、`b` 的小 GEMM `[144, 7168]` | 2.1 MB | 4.4 us |

- 宽的 GEMM 折下来是每微秒读 3.6 MB。按这个速率读 2.1 MB 只要 0.6 us，所以小 GEMM 的
  4.4 us 大部分是一次 launch 的固定开销。
- 合并之后少一次 launch，多读 2.3% 的行。估算每层省 4.4 - 0.6 = 3.8 us，69 层是每步
  0.26 ms。
- 端到端量到的是 decode 的一步少约 0.3 ms（下表的 1.1% 到 1.2%），折到每层约 4.3 us，和估算
  是同一个量级。
- 加上融合的 decode kernel（10.3 节），一层从输入投影到门控 norm 由 6 次 launch 变成 2 次。

**为什么只到 256 个 token。** 上游在代码里写的理由：把 `f_a` 和 `b` 并进来之后输出宽度从
6144 变成 6288，token 多的时候 GEMM 的 kernel 选择会变差。256 是上游的默认值，在 gfx942 上
没有扫过，两条路径在多少个 token 处持平没有量。AITER 的 BF16 GEMM 调优表里，这两个形状都
只有 gfx950 的行；gfx942 上两条路径在 trace 里都是 hipBLASLt 的 kernel。

**端到端的对照**（10.6 节，全开相对于只关这一项，都是干净环境上的首次启动）：

| | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|---:|
| decode 的一步（ITL 中位） | -1.1% | -1.1% | -1.2% | -1.1% |
| TPOT 中位 | -0.6% | -1.1% | 0.0% | -0.8% |
| 总吞吐，扣掉现编的停顿 | +0.6% | +1.1% | +0.1% | +0.9% |

128K / 1K / 0% 的总吞吐在两次启动的浮动之内（10.6 节）。

**单测。** 上游有这条路径的单测 `test/registered/amd/test_kimi_k3_kda_inproj_fusion.py`，
没有架构的门槛。12-16 在一张 MI325X 上原样跑，4 个用例都过（11 s）。它查四件事：拼接后的
布局；三个视图指向同一块 buffer、数值不变；1 到 256 个 token 时两条路径的结果在 BF16 的
舍入之内一致；`f_b` 延后时交出去的是原始的 `f_a`。它不计时。

**代价和限制。**

- 每张卡的权重从 195.89 到 195.99 GB（+0.10 GB），KV cache 从 1227968 到 1221568 个 token
  （少 6400，0.52%）。权重只有一份，多出来的不是第二份拷贝；猜是每层释放 88.1 MB、新分配
  90.1 MB 留下的碎片，没有验证。
- `[6288, 7168]` 这个 GEMM 的用时没有单独量过，上面的 0.6 us 是估算。
- 关掉：`SGLANG_ROCM_K3_FUSE_KDA_INPROJ=0`。

### 10.5 其余几处

- **Indexer 行拆分的汇集**和 gfx950 走同一条代码路径，见 5.5 节。
- **All-gather 的上限**。9.4 节的 2 MiB 是 `env_defaults.py` 在 gfx942 上设的默认值，不靠
  启动脚本。`SGLANG_ROCM_RUNTIME_RESERVE_GB=10` 仍在 `launch_tp8_server.sh` 里：上游的
  gfx950 也是在启动命令里给它。
- **`_recompute_w_u` 的固定配置**（`fla/kda.py`）。NVIDIA 那边按 GPU 型号有一张固定配置的表，
  AMD 一直走 36 个候选的 autotune。gfx942 加了一行（BK=128、BV=128、4 warps、2 级流水），
  是本机 autotune 自己选出来的；同一个进程里对照，`chunk_kda` 整条的时间相同（1 x 16384
  是 1486 us 对 1486 us），省的是另外 35 个候选的编译，空缓存时约 35 s。gfx950 不在表里，
  行为不变。`chunk_kda` 现在只在 FlashKDA 不可用时才跑，所以默认配置下走不到这张表。
  表按架构取，不看设备和 head 数：别的 gfx942 设备（MI300X、MI308X）和别的 TP 大小也会
  拿到这组配置，而它只在 MI325X、每个 rank 12 个 head 下选出来和量过。代码里的注释写了
  这几点。
- **平台探针。** `runtime_context.py` 的 `_PLATFORM_PROBES` 加了 `is_gfx942`，和上游的
  `is_gfx95` 并排；`env_defaults.py` 的 gfx942 分支用 `get_platform().is_gfx942`。上游对
  gfx942 只有设备探针 `is_gfx942_supported()` 和各文件自己的别名，这些没有改名。

### 10.6 每一项在 8 张卡上的端到端收益

**一览。** 分支在 gfx942 上的六项优化，全开相对于只关这一项，都是干净环境上的首次启动。
前四项是这一轮的；后两项是分支里更早的两条 prefill 路径（5.5 和 7.2 节），2026-12-15 补测，
只有 0% 缓存的两组，所以这张表只列这两组。每格的两个数是 32K / 1K / 0% 和 128K / 1K / 0%：

| 优化 | 总吞吐，扣掉现编的停顿 | TTFT 中位 | TPOT 中位 | 一个 16384 个 token 的 prefill batch 少，ms | decode 的一步（ITL 中位） |
|:---|:---|:---|:---|:---|:---|
| FlashKDA | +4.0%，+4.2% | -4.6%，-4.5% | -3.9%，-4.1% | 88，93 | 不变 |
| All-gather 上限 2 MiB | +3.0%，+4.2% | -5.3%，-4.6% | -2.6%，-4.1% | 116，88 | 不变 |
| 融合的 KDA decode | +1.6%，+0.5% | -0.6%，-0.8% | -1.7%，-0.5% | 11，14 | -3.0%，-3.2% |
| 合并的 in-proj | +0.6%，+0.1% | -0.2%，-0.3% | -0.6%，0.0% | 4，7 | -1.1%，-1.2% |
| Indexer 的行拆分 | +2.7%，+15.0% | -3.6%，-13.5% | -2.6%，-13.3% | 51，345 | 不变 |
| MoE 的按行分片 | +4.1%，+5.8% | -6.1%，-5.9% | -3.9%，-5.5% | 125，125 | 不变 |

“不变”是变化在 0.2% 以内，也就是两次启动之间的浮动。All-gather 的上限管的是最后两项的
汇集走哪一种实现，所以它那一行不能和最后两项相加。下面先是前四项的做法和全部读数，最后
是后两项的。

**怎么测的。** 6 次干净环境的启动：全开，四项全关（`base`），和每次只关一项。每一次都是：
清掉安装产物和所有 kernel/JIT 缓存（Triton、comgr、`TORCH_EXTENSIONS_DIR`、AITER 的 JIT 目录、
FlyDSL、pyhip）→ 按评测指南第 2 节重装 → 冷启动 → 官方 `run_perf.sh` 的四组是 server 收到的
第一批请求 → 冒烟 → 停。kernel 只在 server 自己的启动和 warmup 里、以及 `run_perf.sh` 写明的
预热请求里编（每个输入长度 4 个；90% 的组另有两个铺缓存的请求），没有别的预热。各次之间只差
启动时的环境变量，就是 10.1 节的四个开关；indexer 的汇集路径和 `_recompute_w_u` 的固定配置
没有开关，不在这个对照里。四组是 32K 和 128K 的输入、1K 的输出、0% 和 90% 的缓存命中，每组
64 个请求、并发 8。一次约 62 分钟。

**`run_perf.sh` 报的数。** 每格是 TTFT 平均 / P90（s），TPOT 平均 / P90（ms），总 tok/s：

| | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|:---|:---|:---|:---|
| 全开 | 6.95 / 7.66，44.3 / 46.4，5150.0 | 1.41 / 2.85，27.6 / 28.3，9104.9 | 24.12 / 27.81，106.7 / 115.1，7855.0 | 2.48 / 4.09，34.6 / 35.4，27772.0 |
| 关 FlashKDA | 7.68 / 11.08，47.2 / 51.4，4815.6 | 1.34 / 2.90，27.6 / 28.5，9109.0 | 25.18 / 27.98，110.2 / 117.3，7596.2 | 2.61 / 4.31，35.1 / 35.9，27331.7 |
| All-gather 上限用 AITER 的默认值 | 7.33 / 8.11，45.5 / 47.7，5000.7 | 1.38 / 2.88，27.6 / 28.4，9093.1 | 25.44 / 29.12，110.9 / 118.9，7539.4 | 2.62 / 4.43，35.0 / 35.7，27412.0 |
| 关融合的 decode | 6.98 / 7.63，45.2 / 47.2，5066.8 | 1.32 / 2.82，28.5 / 29.4，8850.1 | 24.35 / 27.87，106.6 / 113.1，7847.7 | 2.50 / 4.22，35.5 / 36.2，27137.3 |
| 关合并的 in-proj | 6.95 / 7.61，44.6 / 46.7，5121.3 | 1.38 / 2.82，27.9 / 28.7，9005.6 | 24.07 / 27.01，105.8 / 112.4，7913.5 | 2.54 / 4.40，34.9 / 35.6，27517.7 |
| 四项全关 | 7.94 / 10.51，48.8 / 53.5，4653.0 | 1.43 / 3.04，28.9 / 29.8，8694.5 | 26.44 / 29.60，115.5 / 122.8，7243.2 | 2.72 / 4.53，36.7 / 37.6，26138.2 |

**这些数不能直接两两相除。** DSA 稀疏注意力的 Triton kernel 还有在计时阶段里现编的（9.10 节
的已知问题，这一轮没有动），每次整个 engine 停 4 到 4.7 s，而且在各次启动里落在不同的组：
全开的 128K / 1K / 0% 里两次共 8.7 s，四项全关的 32K / 1K / 0% 里两次共 8.1 s，关 FlashKDA 的
32K / 1K / 0% 里三次共 12.6 s，关融合 decode 的 128K / 1K / 0% 里一次 4.0 s，all-gather 默认值的
128K / 1K / 0% 里两次共 8.6 s，关 in-proj 的没有。KDA 的 kernel 在 6 次的计时阶段里都没有现编。
一次停顿打在当时在跑的最多 8 个请求上，抬高那一组的 TTFT 平均和 P90，压低总吞吐，中位数不动。
所以下面用不随停顿变的读数：官方 benchmark 结果文件里的中位数，server 日志里每个 prefill
batch 的用时，以及把停顿的秒数从那一组的时长里扣掉之后的总吞吐。后两个是我算的，不是
`run_perf.sh` 报的。

**每一项的收益**（全开相对于只关这一项）。总吞吐，扣掉停顿；和脚本报的不同时，括号里是脚本
报的：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|:---|:---|:---|:---|
| FlashKDA | +4.0%（+6.9%） | 0.0% | +4.2%（+3.4%） | +1.6% |
| All-gather 上限 2 MiB | +3.0% | +0.1% | +4.2% | +1.3% |
| 融合的 KDA decode | +1.6% | +2.9% | +0.5%（+0.1%） | +2.3% |
| 合并的 in-proj | +0.6% | +1.1% | +0.1%（-0.7%） | +0.9% |
| 四项合计 | +8.8%（+10.7%） | +4.7% | +9.3%（+8.4%） | +6.3% |

TTFT 中位。32K / 1K / 90% 不列：它在 6 次里是 0.60 到 0.99 s，由请求怎么拼进同一个 batch 决定，
不反映代码的速度：

| 优化 | 32K / 1K / 0% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|
| FlashKDA | -4.6% | -4.5% | -5.2% |
| All-gather 上限 2 MiB | -5.3% | -4.6% | -3.9% |
| 融合的 KDA decode | -0.6% | -0.8% | -0.3% |
| 合并的 in-proj | -0.2% | -0.3% | -0.1% |
| 四项合计 | -9.8% | -9.0% | -9.3% |
| 全开，s | 5.53 | 17.72 | 1.53 |
| 四项全关，s | 6.13 | 19.48 | 1.68 |

TPOT 中位。TPOT 里有别的请求的 prefill 插进来的时间，所以 prefill 的两项也让它变小：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|---:|
| FlashKDA | -3.9% | -0.1% | -4.1% | -1.5% |
| All-gather 上限 2 MiB | -2.6% | -1.0% | -4.1% | -1.1% |
| 融合的 KDA decode | -1.7% | -3.1% | -0.5% | -2.3% |
| 合并的 in-proj | -0.6% | -1.1% | 0.0% | -0.8% |
| 四项合计 | -7.8% | -5.1% | -8.5% | -5.7% |
| 全开，ms | 45.5 | 27.7 | 111.1 | 35.3 |
| 四项全关，ms | 49.4 | 29.2 | 121.4 | 37.4 |

Decode 的一步（ITL 中位，相邻两个 token 之间的间隔，不含 prefill 的插入）：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|---:|
| 融合的 KDA decode | -3.0% | -3.0% | -3.2% | -3.1% |
| 合并的 in-proj | -1.1% | -1.1% | -1.2% | -1.1% |
| FlashKDA | +0.1% | +0.1% | +0.1% | +0.1% |
| All-gather 上限 2 MiB | +0.2% | +0.1% | +0.1% | +0.1% |
| 四项合计 | -4.2% | -4.3% | -4.3% | -4.2% |
| 全开，ms | 25.88 | 25.74 | 26.67 | 26.42 |
| 四项全关，ms | 27.03 | 26.91 | 27.86 | 27.58 |

一个请求的 16384 个 token 的 prefill batch 从开始到下一个 batch 开始的用时（server 日志，
中位，ms）：

| | 32K / 1K / 0% | 128K / 1K / 0% | 全开相对它 |
|:---|---:|---:|:---|
| 全开 | 1945 | 1985 | |
| 关 FlashKDA | 2033 | 2078 | -4.3%，-4.5% |
| All-gather 上限用 AITER 的默认值 | 2061 | 2073 | -5.6%，-4.2% |
| 关融合的 decode | 1956 | 1999 | -0.6%，-0.7% |
| 关合并的 in-proj | 1949 | 1992 | -0.2%，-0.4% |
| 四项全关 | 2152 | 2183 | -9.6%，-9.1% |

**两次全开之间的浮动。** 全开又从干净环境跑了一次（第 7 次启动，之后接着跑 DeepSWE）。第二次
相对第一次：

| 读数 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|---:|
| 总吞吐，`run_perf.sh` 报的 | -1.3% | -0.2% | +1.0% | -0.1% |
| 总吞吐，扣掉停顿 | -0.4% | -0.2% | +0.2% | -0.1% |
| TTFT 中位 | +0.2% | -2.5% | +0.1% | +0.2% |
| TPOT 中位 | +0.1% | +0.3% | -0.3% | -0.1% |
| ITL 中位 | -0.1% | -0.1% | 0.0% | -0.1% |
| 16384 个 token 的 prefill batch，ms | 1943 对 1945 | | 1985 对 1985 | |

第二次的停顿落在 32K / 1K / 0% 里（一次 3.9 s），第一次的在 128K / 1K / 0% 里，所以脚本报的
总吞吐两次差到 1.3%，扣掉停顿之后在 0.4% 以内，中位数在 0.3% 以内（32K / 1K / 90% 的 TTFT
中位除外）。上面几张表里比这个小的格子不算数：FlashKDA 和 all-gather 上限在 32K / 1K / 90% 的
总吞吐，合并 in-proj 在 128K / 1K / 0% 的总吞吐和它的 TTFT。融合 decode 的 TTFT（-0.3% 到
-0.8%）只比浮动大一点；它和一个 prefill batch 的用时少 0.6% 到 0.7% 对得上，因为 batch 之间
插着别的请求的 decode 步。

怎么读：

- **两项 prefill 的优化**（FlashKDA 和 all-gather 的上限）各让一个 16384 个 token 的 batch 快
  4% 到 6%，体现在 0% 缓存的 TTFT 和总吞吐上；它们不动 decode 的一步（ITL 的 +0.1% 到 +0.2%
  在两次启动的浮动里）。FlashKDA 的 88 到 93 ms 一个 batch 比 10.2 节 kernel 级的 61 ms 多，
  多出来的没有拆。
- **两项 decode 的优化**（融合的 kernel 和合并的 in-proj）让 decode 的一步快 3.1% 和 1.1%，
  0.8 ms 和 0.3 ms；融合 kernel 的 0.8 ms 和 10.3 节 batch 8 时算出来的 0.68 ms 相符。它们
  体现在 90% 缓存的组上，那里 decode 占大头。
- **四项相加和四项全关的对照对得上**：总吞吐的四个单项相加是 9.2%、4.1%、9.0%、6.1%，合计
  测到的是 8.8%、4.7%、9.3%、6.3%。所以单项的数没有被别的项遮住。
- **合并的 in-proj 有代价**：每张卡的权重多占 0.10 GB（195.89 到 195.99 GB），KV cache 从
  1227968 到 1221568 个 token，少 0.52%。换来 decode 的一步快 1.1%。gfx950 上它是默认开的，
  这里跟它一致。
- 启动到就绪：FlashKDA 开着的四次是 18 分 10 秒到 18 分 29 秒，关掉的两次是 19 分 27 秒和
  19 分 28 秒，多出来的是 `chunk_kda` 的预热和 server 自带 warmup 请求里它的一个 kernel 的现编。

**行拆分的两项各自的收益（12-15 补测）。** indexer 的行拆分（5.5 节）和 MoE 按行分片的尾段
（7.2 节）是分支里更早的提交，这一轮没有改；9.2 节只有它们合在一起的收益。这里在最终代码上
各补一次对照：

- 这两项没有开关，上游的 gfx950 也没有，所以各用一处不交付的一行改动关掉，其余和全开相同。
  - 关 indexer 的行拆分：`kimi_k3.py` 里 `tp_split_min_rows` 在 gfx942 上的 1024 改成 `None`。
    server 日志里 `rows split across attn-TP` 这一行在这次是 0 条，两次全开各 8 条（每个 rank
    一条）。
  - 关 MoE 的按行分片：`kimi_k3_amd/moe.py` 的 `_ROW_SHARDED_TAIL_MIN_TOKENS` 从 4096 改成一个
    到不了的值，2048 个 token 以上的调用回到按列拆分（7.1 节）。所以这一项的对照是按列拆分，
    不是完全不拆。
- 流程和上面 6 次相同（清 → 装 → 打上那一行改动 → 冷启动 → `run_perf.sh` 是第一批请求 →
  停），只跑 0% 缓存的两组。这两组的请求和全开的逐条相同，开跑前都清空缓存；差别是
  128K / 1K / 0% 前面少了 32K / 1K / 90% 那一组，两次全开在那一组里都没有 1 秒以上的现编。
- 参照是两次全开（上面的第 1 次和第 7 次）。下面每格的两个数分别是对第一次和对第二次。

`run_perf.sh` 报的数，每格是 TTFT 平均 / P90（s），TPOT 平均 / P90（ms），总 tok/s：

| | 32K / 1K / 0% | 128K / 1K / 0% |
|:---|:---|:---|
| 全开，第一次 | 6.95 / 7.66，44.3 / 46.4，5150.0 | 24.12 / 27.81，106.7 / 115.1，7855.0 |
| 全开，第二次 | 7.22 / 10.25，44.7 / 47.1，5083.3 | 24.00 / 26.85，105.5 / 112.1，7936.5 |
| 关 indexer 的行拆分 | 7.46 / 11.02，46.3 / 51.0，4916.1 | 27.96 / 31.81，122.0 / 129.9，6865.4 |
| 关 MoE 的按行分片 | 7.53 / 11.05，46.9 / 51.4，4852.9 | 25.75 / 29.09，112.1 / 119.1，7459.1 |

两次对照的计时阶段里各有 3 次 DSA kernel 的现编：32K / 1K / 0% 里两次（共 8.6 s 和 8.5 s），
128K / 1K / 0% 里一次（4.1 s 和 4.0 s）。所以和上面一样用不随停顿变的读数。

每一项的收益（全开相对于只关这一项）：

| 读数 | indexer 行拆分，32K / 1K / 0% | indexer 行拆分，128K / 1K / 0% | MoE 按行分片，32K / 1K / 0% | MoE 按行分片，128K / 1K / 0% |
|:---|---:|---:|---:|---:|
| 总吞吐，扣掉停顿 | +2.7%，+2.3% | +15.0%，+15.2% | +4.1%，+3.7% | +5.8%，+6.0% |
| 总吞吐，`run_perf.sh` 报的 | +4.8%，+3.4% | +14.4%，+15.6% | +6.1%，+4.7% | +5.3%，+6.4% |
| TTFT 中位 | -3.6%，-3.4% | -13.5%，-13.4% | -6.1%，-5.9% | -5.9%，-5.8% |
| TPOT 中位 | -2.6%，-2.5% | -13.3%，-13.5% | -3.9%，-3.8% | -5.5%，-5.7% |
| ITL 中位 | +0.1%，0.0% | +0.1%，+0.1% | +0.2%，0.0% | 0.0%，0.0% |
| 关掉这一项时的 TTFT 中位，s | 5.73 | 20.48 | 5.89 | 18.82 |
| 关掉这一项时的 TPOT 中位，ms | 46.7 | 128.1 | 47.3 | 117.6 |

一个请求的 16384 个 token 的 prefill batch 的用时（server 日志，中位，ms）：

| | 32K / 1K / 0% | 128K / 1K / 0% | 全开相对它 |
|:---|---:|---:|:---|
| 全开（第一次，第二次） | 1945，1943 | 1985，1985 | |
| 关 indexer 的行拆分 | 1996 | 2330 | -2.6%，-14.8% |
| 关 MoE 的按行分片 | 2070 | 2110 | -6.0%，-5.9% |

- **indexer 的行拆分随上下文变长而变大。** 每个 batch 在 32K 上少 51 ms，在 128K 上少 345 ms。
  indexer 的打分和 top-k 的量和上下文长度成正比（5.5 节），不拆时 8 个 rank 各把全部的行算
  一遍。128K / 1K / 0% 的 TTFT 中位从 20.48 s 到 17.72 s，总吞吐多 15%。
- **MoE 的按行分片和上下文长度无关。** 两组都是每个 batch 少 125 ms，TTFT 中位少 6%，总吞吐多
  4% 和 6%。它省的是每个 token 在 93 层里的工作量。
- 两项都不动 decode 的一步：ITL 的变化在 0.2% 以内，就是两次启动之间的浮动。TPOT 变小是因为
  别的请求的 prefill 插进来的时间短了。
- **和上面 all-gather 上限那一行不能相加。** 这两项的汇集现在都交给 RCCL（MoE 的 2 次
  all-gather，indexer 的等宽 slot；9.4 和 5.5 节），这里的数已经含了它。上限用 AITER 默认值的
  那次对照量的是这两处汇集换一种实现的差别。
- **和 9.2 节合在一起测的数量级对得上。** 两项相加是 +6.8% 和 +20.8%，9.2 节是 +4.1% 和
  +16.4%，多出 2.7 和 4.4 个点；9.2 节那次还没有 all-gather 的上限，这一项后来单独量是 +3.0%
  和 +4.2%。两次的代码、缓存状态和读数都不同，只能比量级。
- 限制：每个对照只跑了一次；90% 缓存的两组没有分开测；对照用的那一行改动不在交付的代码里，
  跑完已撤回。

### 10.7 检查和精度

下面是 10.6 节全开的那一次干净启动上做的，快测的四组之后没有重启。

- **启动。** 从启动到 `fired up` 18 分 13 秒：权重 187 s，decode graph 的捕获 746 s（AITER 和
  FlyDSL 在这期间编 kernel），FlashKDA 的预热 7 s。日志里有
  `KDA prefill runs AITER's FlashKDA (gfx942).`；`cutoffs ... AG 2097152` 每个 rank 一行，启动
  脚本没有设这个变量；`max_total_num_tokens=1221568`；没有 Traceback。AITER 的
  `No tuned Triton config` 只剩两个名字，`chunk_delta_attn_fwd_kernel_intra_token_parallel` 和
  `flash_kda_gluon_plan`，都不是 gfx942 上 FlashKDA 会跑的 kernel。
- **计时阶段里的现编。** server 把启动之后编了 1 s 以上的 Triton kernel 记成
  `Triton kernel '<name>' took <n> s to compile after serving started`。`run_perf.sh` 现在在每组
  计时的前后数这种行，有新增的组列在 `late_compiles.txt` 里并在结尾打印，读表的人知道哪一行
  带了停顿。这一次 server 从启动到停一共 103 行，全是 DSA 稀疏注意力的三个 kernel
  （`_sparse_mla_fwd_split_dim_kernel` 63 行、`_sparse_mla_split_k_kernel` 32 行、
  `_sparse_mla_fused_kernel` 8 行；一次编译 8 个 rank 各记一行）：63 行在 server 自带的 warmup
  请求里，就绪之前；8 行在 32K 的 90% 那一组铺缓存的请求里，不计时；16 行在计时的
  128K / 1K / 0% 里（4.0 s 和 4.7 s）；8 行在冒烟里；8 行在 GPQA 里。KDA 的 kernel 一行也没有：
  FlashKDA 的 12 个变体都在启动时编完。
- **冒烟**（`utils/smoke_test.py`）：4 项都过。
- **logprob**（`utils/check_logprobs.py`，8 个约 40K token 的 prompt 的首 token）。同一个 server
  上的两遍 dump 互相比：首 token 的 top-1 8 个都相同，`|dlogprob|` 平均 0.169，过（线是
  0.25）。和 10.6 节其余 5 次启动的 dump 比：对四项全关 0.206，对关 FlashKDA 0.196，对
  all-gather 默认值 0.223，对关融合 decode 0.234（top-1 7 / 8），都过；对关 in-proj 0.254，
  超线 0.004。差最大的两个恰好是开关碰不到首 token 路径的（融合的 decode 只在 decode 里；
  合并的 in-proj 只接 256 个 token 以内的调用，这些 prompt 的 prefill batch 是 16384、16384 和
  约 8800 个 token），所以 0.23 到 0.25 是两次启动之间的噪声水平，同一个 server 的两遍之间是
  0.15 到 0.21。这一轮的 dump 是按 `--top 20` 存的，线是按默认的 `--top 5` 定的，上面的数是
  把 dump 截到每个位置的前 5 名之后用同一个脚本的 `diff` 算的。
- **GPQA-Diamond**（`run_gpqa.sh`，EvalScope，198 题，`--eval-batch-size 32`，模型卡的采样
  设置）：答对 188 题，EvalScope 报告的分数是 0.9495（它的表格打印 95%）。官方的数是 94.2%；
  这台机器上之前两次是 187（12-09，16 并发）和 185（12-11，32 并发）。和 12-11 的那次逐题
  比：两次都错的 8 题，只有 12-11 错的 5 题，只有这次错的 2 题，所以三次的差在采样的随机性
  之内，没有看到 kernel 的改动带来的变化。198 个回答都是正常结束的（`finish_reason` 是
  `stop`），一共生成 120 万个 token，最长的一个 64175 个 token；43 分 16 秒。
- **prefill 和 decode 的一致性**（`utils/check_prefill_decode.py`）。这一项是在第二次全开的
  干净启动上做的，在它的快测和冒烟之后。8 个 1500 到 4500 个 token 的 prompt，各贪心生成
  128 个 token，再把生成的 token 当 prefill 的输入重算一遍，比两边的 logprob：

  | 模式 | prompt 数 | 平均 KL | 单个 prompt 最大的 KL | logprob 之差的最大绝对值 |
  |:---|---:|---:|---:|---:|
  | `match` | 8 | 1.5e-3 | 2.8e-3 | 0.39 |
  | `prefill_cache_hit` | 8 | 1.5e-3 | 3.1e-3 | 0.60 |
  | `decode_cache_hit` | 6 | 3.6e-3 | 1.0e-2 | 2.10 |

  三个平均都在评测指南给的 1e-3 到 4e-3 之内；12-11 的代码是 1.7e-3、2.4e-3、2.9e-3，
  `365809c7af` 是 2.2e-3、1.5e-3、3.1e-3（9.8 节）。**有一处没有查清**：`decode_cache_hit`
  的 768 个 token 里有一个，prefill 给它的 logprob 比 decode 时低 2.10。按脚本的估计量算，
  这一个 token 给它所在的 prompt 贡献 9.6e-3 的 KL，也就是那个 1.0e-2 几乎全是它；去掉它，
  这个模式的平均是 2.0e-3。这个模式的第二轮是从 decode 时留下的 KDA 状态快照接着算的，
  所以还不能排除是这一轮的改动带来的。同一个读数在 12-11 的代码上是 1.31，在 `365809c7af`
  上是 0.70。只跑了一遍，脚本只输出汇总，是哪个 prompt 的哪个位置没有看。
- **DeepSWE**（`run_deepswe.sh`：EvalScope 的 `deep_swe`，v1.1 的 113 题，8 题同时跑，agent 是
  mini-swe-agent，模型卡的采样设置）。在第二次全开的干净启动上，接在上面一项之后，同一个
  server，一次跑完，没有补跑。EvalScope 的报告：有结果的 110 题里通过 86 题，分数 0.7818
  （表格打印 78.2%），结尾提示 `score computed from 110/113 successful samples; 3 errored`。
  出错的三题是 `yaegi-go-embed-directives`、`bandit-incremental-cache-control` 和
  `httpx-multipart-response-parsing`，都是公共 ECR 拒绝拉取任务镜像（`toomanyrequests: Rate
  exceeded`），agent 没有开始；把它们算作失败是 86 / 113 = 76.1%。7 小时 28 分，server 收到
  5742 个请求。这期间 server 的日志里没有 Traceback；`to compile after serving started` 从
  启动到停一共 111 行，全是 DSA 稀疏注意力的三个 kernel。跑之前临时把主机的
  `fs.inotify.max_user_instances` 从 128 调到 8192、给 Pier 的 compose 文件加了 nofile 的上限
  （评测指南第 1 节），跑完都恢复了。模型卡的 75.5 是用 Claude Code 做 agent 测的，不是同一种
  测量。

### 10.8 没做的和已知的限制

- **DSA 稀疏注意力的 Triton kernel 仍然在第一次用到时编。** 新装的环境里，server 就绪之后的
  头几个小时会有几次 4 到 4.7 s 的停顿（10.6 和 10.7 节），由某个 decode batch 大小或某种收尾
  chunk 第一次出现触发；编过之后进 Triton 的磁盘缓存，下次启动不再编。这一轮没有动它。
- **36 组在 12-15 用最终的代码测了，但是分三次干净启动拼起来的**，没有不中断地跑过一遍
  （10.9 节）。
- **Indexer 的汇集路径没有在干净环境里单独对照。** 它没有开关。12-14 在单独的测量里，它让
  每个 batch 的 kernel 时间多 0.6%（5.5 节）；保留它是为了和 gfx950 走同一条路径。12-16 定
  下来保持不变，原因是兼容性；TP8 部署下 `all_gatherv` 能用而且更快，差别记在 5.5 节的
  “TP8 部署下和 `all_gatherv` 的差别”。
- **AITER 的改动没有在 gfx950 上验证**（10.2 节）。1 x 12288 这个形状上分段门槛的自动选择比
  钉死的最优慢 8%。
- **适配层没有 SGLang 的单元测试。** `kda_gfx942_prefill.py` 靠 `bench_kda_prefill.py` 的数值
  对照、AITER 那边的单元测试和 10.7 节的端到端检查。
- **`chunk_kda` 的几个 autotune kernel 留着进程里第一次调用选出的配置**，这是从三次对照里推
  出来的（10.2 节末尾），没有读 Triton 的代码确认。它现在只是后备路径。
- **稀疏注意力的 single-pass kernel 也是这样，而且它在主路径上**（12-15，读过 Triton 3.8.0 的
  autotune 代码并量过，5.3 节的补充）：配置按启动预热那次 356-token 的调用选，在 16384 个
  token 的 chunk 上比最快的配置慢约 26%，一个 batch 约 25 ms（1.7%）。没有改。
- **FlashKDA 端到端一个 batch 省 88 到 93 ms，kernel 级算出来是 61 ms**，差的 30 ms 左右没有拆。
- **logprob 检查在两次启动之间的余量很小。** 同一份代码、两次启动之间首 token 的
  `|dlogprob|` 平均到 0.23 到 0.25，判定线是 0.25。它能看出 top-1 变了这一类的错，分不出
  更小的数值差。
- **GPQA 只跑了一遍。** 这台机器上三次的结果是 185 到 188 题，一遍和一遍之间差 3 题以内说明
  不了什么。
- **`decode_cache_hit` 里一个 token 的差异没有查清**（10.7 节）。要把这个检查重复几遍、逐个
  token 导出来，再分别关掉融合的 decode、合并的输入投影和 FlashKDA 对照，才能说它是噪声
  还是这一轮带来的。
- **DeepSWE 只跑了一遍，113 题里 3 题没有结果**（镜像仓库限流）。分数按这一次跑完的结果报，
  没有结果的题不补跑：拼起来的分数不容易复现。这台机器上没有同一套设置下别的代码的分数
  可比（12-12 的那次是在调高两个限制之前跑的，不作数），所以这个分数只是全开配置的一个
  读数，不能用来说某一项优化对精度有没有影响。
- 融合的 decode 生效时日志里没有正面的一行（10.3 节）。
- **KDA 的两项优化都要求递归状态是 FP32，BF16 的状态没有在 gfx942 上跑过。** 状态的精度由
  `--mamba-ssm-dtype`（`float32`、`bfloat16`、`float16`）定：不给时读 checkpoint 的配置，再
  没有就是 `float32`。启动脚本给的是 `float32`，这个 checkpoint 的配置里没有这一项，不给时
  也是 `float32`，所以一直是 FP32：server
  日志里每个 rank 的状态池是 7.63 GB（151 个 slot x 69 层 x 12 个 head x 128 x 128 x 4 字节），
  短卷积的状态是 BF16，0.27 GB。上游的 cookbook 把 `bfloat16` 当作省显存的手段（状态池减半），
  并提醒要重新验证精度。在这个分支上指定 `bfloat16` 会这样：
  - FlashKDA 不接（适配层要求 FP32 的状态），prefill 回到 `chunk_kda`。
  - 融合的 decode kernel 不启用（它只收 FP32 的状态），decode 回到没融合的四个 kernel，日志里
    有一行 `Kimi-K3 fused KDA decode not armed`。
  - 启动时的预热跟着状态的精度走（12-16 改的）：`kda_gfx942_prefill.preload` 在状态不是 FP32
    时不预热 FlashKDA，改成预热 `chunk_kda`，也不再打出 `KDA prefill runs AITER's FlashKDA
    (gfx942).`。单卡上用一个小的状态池各试了一次：BF16 时返回 False，`chunk_kda` 的预热跑完
    用了 36 s；FP32 时返回 True。BF16 的状态仍然没有在 server 里跑过。
  - 启动脚本现在显式写了 `--mamba-ssm-dtype float32`，和不写时的取值相同，为的是说明这两个
    kernel 要 FP32 的状态。带着这个参数的 server 没有重新起过，只检查了参数能被解析。

### 10.9 干净环境下的 36 组（12-15，分三次启动）

评测指南第 4 节的表现在是这一轮最终代码的 36 组：sglang `365809c7af` 加工作区的改动（源码
diff `2b40bb6dc110100b`），AITER `3e84e1616d` 加工作区的改动。官方的 `./run_perf.sh`，默认
参数，`numa_balancing` 是 0。

**它是三次干净启动拼起来的。** 扫描两次被叫停去查 KDA prefill kernel 在 server 里的速度
（11.4 节、附录 A）。每一段都重新清掉 kernel 缓存和编译产物、按指南第 2 节重装、首次启动，
再用 `OUT=<同一个目录> ./run_perf.sh` 续跑（已有结果的组跳过），benchmark 的请求是 server
就绪后收到的第一批请求。

| 段 | 时间（UTC） | 组 | 启动到就绪 | radix tree | 最满的卡最低空闲显存 |
|:---|:---|:---|---:|:---|---:|
| 1 | 06:29 到 07:38 | 11 组：32K 的 512、1K 全部，2K 的 cache 0/30/60% | 18 分 26 秒 | 8 个 rank 都是 Python | 11.10 GiB |
| 2 | 08:40 到 08:57 | 2 组：32K/2K 的 cache 90%，64K/512 的 cache 0% | 18 分 33 秒 | 8 个 rank 都是 Python | 10.40 GiB |
| 3 | 12:35 到 16:41 | 23 组：64K 余下的 11 组，128K 的 12 组 | 20 分 4 秒 | rank 7 是 Rust，其余 7 个是 Python | 6.50 GiB（128K 的第一组） |

- 三段之间 SGLang 的源码相同；AITER 只有两处 docstring 的措辞不同（“只在 gfx942、304 CU
  上测过”那一句），kernel 和行号没有变。
- 启动命令：第 1 段是在 `launch_tp8_server.sh` 加上两个占位参数
  （`--linear-attn-prefill-backend triton`、`--linear-attn-decode-backend triton`，07:59）
  之前跑的。这两个参数写的就是不给时 SGLang 自己解析出来的值：日志的 `server_args` 里
  第 1 段两项是 `None`，第 2、3 段是 `'triton'`，三份日志里都有
  `KDA prefill runs AITER's FlashKDA (gfx942).`，跑的 kernel 相同。
- 第 3 段里 rank 7 抢到了 Rust 工具链，现编了 Rust 的 radix tree（96 秒，所以这次启动多
  1.5 分钟），其余 7 个 rank 回落到 Python 实现。这是框架自己的选择，我们没有加任何步骤。
  9.1 节在 4 组上没有测出两种实现的差别；一个 rank 用 Rust、七个用 Python 这种组合没有
  单独对照过。第 3 段的 cache 命中率、冒烟和一致性检查都正常。
- 用时：36 组加每种输入长度一次 warmup，合计 5 小时 33 分（12-11 那次 5 小时 42 分）；
  36 组 benchmark 自己计的时长合计 314.7 分钟（12-11 是 323.8 分钟，少 2.8%）。
- 数据和逐段的说明在 `logs/perf/tp8_20261215_0628/`（`RUN_NOTES.txt`）。

和 12-11 的表（9.9 节）逐组相比（平均，括号里是范围）：

| 范围 | TTFT 平均 | TPOT 平均 | TPOT P90 | 总 tok/s |
|:---|:---|:---|:---|:---|
| 36 组 | -2.3%（-5.3% 到 -0.2%） | -3.1%（-5.7% 到 -1.1%） | -3.0%（-11.5% 到 +3.1%） | +3.1%（+1.2% 到 +6.0%） |
| 两次都没有现编停顿的 29 组 | -2.3%（-5.3% 到 -0.2%） | -3.2%（-4.6% 到 -1.8%） | -3.2%（-4.6% 到 -1.8%） | +3.3%（+1.9% 到 +4.3%） |
| 其中 32K 的 9 组 | -2.3% | -3.8% | | +3.8% |
| 其中 64K 的 9 组 | -2.8% | -3.3% | | +3.4% |
| 其中 128K 的 11 组 | -1.9% | -2.8% | | +2.8% |
| 其中 cache 30% 的 9 组 | -1.9% | -2.9% | | +2.9% |
| 其中 cache 60% 的 9 组 | -3.1% | -3.1% | | +3.3% |
| 其中 cache 90% 的 9 组 | -2.0% | -3.9% | | +4.0% |

- 36 组的总吞吐都高了。**逐组的差里混着现编停顿落在哪一组**：12-11 那次 32K/512、cache 0%
  里有两次 3.9 s 的现编，这次没有，所以它的 +6.0% 和 TPOT P90 的 -11.5% 偏大；这次
  32K/1K、32K/2K、64K/512、64K/1K、64K/2K 的 cache 0% 五组里各有一次（见下），其中两组的
  TPOT P90 反而高了（+3.1%、+1.5%）。去掉任何一次带停顿的 7 组，剩下 29 组的总吞吐多 1.9%
  到 4.3%，平均 3.3%。
- cache 命中越高、输入越短，收益越大：这一轮让 decode 的一步变快了，而 prefill 里 KDA 只占
  一个 batch 的 kernel 时间的 4% 左右（附录 A、11.8 节）。8 个请求同时 decode 时 ITL 的
  中位数是 25.6 到 26.8 ms（12-11 是 26.8 到 28.0 ms）；128K/512、cache 0% 那组同时 decode
  的只有 4 个，是 23.2 ms（12-11 是 24.2 ms）。
- 参考线（TPOT 平均 50 ms、P90 70 ms，只是参考）：两次都是 21 组在线内，是同样的 21 组。
- **计时阶段里的现编。** 每次启动在跑组的过程中都会现编 DSA 稀疏注意力的 decode kernel
  （`_sparse_mla_split_k_kernel` 的两种特化、`_sparse_mla_fused_kernel`），每次 3.9 到 4.6 s，
  8 个 rank 同时。三次启动合起来，落在计时阶段里的有 5 组（上面那五组，
  `late_compiles.txt`），另有 3 次落在每组之前不计时的两个请求里。64K 的三组是重启带来的
  重复：不中断的一遍只有一次启动，同一种特化只编一次。按第 1 段的情况推断，不中断地跑
  一遍会有两组带停顿（32K/1K 和 32K/2K 的 cache 0%）；**这一点没有测过**。KDA 的 kernel 在
  就绪之后没有现编，`device-loaded after serving started` 是 0 行。
- **检查。** 第 3 段扫完之后在同一个 server 上：冒烟 4 项都过；`check_prefill_decode.py`
  跑了三遍，平均 KL 在 `match` 模式是 1.5e-3 到 1.9e-3，`prefill_cache_hit` 是 1.7e-3 到
  1.8e-3，`decode_cache_hit` 是 2.5e-3 到 3.0e-3，都在指南给的 1e-3 到 4e-3 之内；三遍都
  没有 `|dlogprob|` 超过 1.0 的 token，最大的是 0.82（10.7 节记的那个 token 的差异这三遍
  没有出现）。
- 第 3 段的 4 小时全程采了 8 张卡的频率、功耗和温度，见附录 A.10。

## 11. KDA 这条线的汇总：`chunk_kda` → FlashKDA → 调优和预热 → 对照 GDN 的做法

KDA 的工作按时间散在第 2 节、9.5 到 9.10 节和 10.2 到 10.8 节里。本节把它们按一条线串起来：
起点是什么，每一步为什么做、做完是多少，最后为什么停在现在这两个 kernel 上。完整的表和做法
留在原来的小节里，这里只放结论和关键的数；那里没有的数在用到的地方写明来源。11.6 节（对照
GDN 的做法）是别处没有的。

### 11.1 结论

- **Prefill 用 AITER 的 FlashKDA。** gfx942 上每个 prefill batch 都走它，带 gfx942 的配置、
  分段门槛和 kernel 内的快照，这三项是 12-14 在 AITER 里做的。它不可用时退回 SGLang 的
  `chunk_kda`，记一条 warning，不报错。
- **Decode 用 SGLang 仓库里融合的 HIP C++ kernel**，就是上游给 gfx950 用的那个，放行给
  gfx942。
- **预热不需要用户做任何事。** server 启动时调一次 AITER 自己的 warmup，12 个变体，空缓存下
  单进程 10.6 s；7 次干净环境的启动里，KDA 的 kernel 没有一次落在计时阶段里编。
- **对照过、没有采用的**：照 GDN 的 PR 把 `chunk_kda` 的状态扫描换成 FlyDSL 的 kernel（整条的
  下界仍是 FlashKDA 的 1.5 到 1.8 倍，11.6 节）；仓库里 vendored 的 FlyDSL 融合 decode（比
  HIP C++ 慢 12% 到 32%）；AITER 的 Triton `fused_kda_decode`（比不融合的慢 4% 到 24%）。
- **端到端**（干净环境，11.8 节）：FlashKDA 让 0% 缓存的两组总吞吐多 4.0% 和 4.2%，TTFT 中位
  少 4.5% 到 5.2%；融合的 decode 和合并的输入投影让 decode 的一步快 3.1% 和 1.1%。

每一步之后 KDA prefill 的 delta rule 是多少。12 个 head，一张 MI325X，每层一次调用的 GPU
时间，us。前三行是 `utils/bench_kda_prefill.py` 量的（本目录的脚本，不是官方工具），最后一行
是估的下界：

| 阶段 | delta rule 跑什么 | 1 x 16384 | 9170 + 7214，2 个快照 | 5 x 3277 | 5 x 3277，5 个快照 |
|:---|:---|---:|---:|---:|---:|
| 起点 | SGLang 的 `chunk_kda`，7 个 Triton kernel | 1511 | 1088 | 780 | 784 |
| 第一版，12-11 | FlashKDA，后备配置，适配层在快照处切 batch | 773 | 884 | 894 | 1183 |
| 最终，12-14 | FlashKDA，gfx942 的配置，kernel 内写快照 | 633 | 639 | 469 | 468 |
| 没有采用 | `chunk_kda` 换上 FlyDSL 的状态扫描，下界 | 1159 | 945 | 782 | 没有量 |

- `chunk_kda` 一行是 12-14 那次运行的数；12-11 和第一版一起量的那次是 1552、1132、834、830。
- 第一版的后两列比 `chunk_kda` 慢，这类 batch 当时留在 `chunk_kda`。
- 最终版在 22 种 batch 上都比 `chunk_kda` 快，1.27 到 2.71 倍。一个层每个 16384 个 token 的
  chunk 省 0.88 ms，69 个 KDA 层合计 61 ms。

### 11.2 起点：SGLang 的 `chunk_kda`

- **算的是什么。** 93 层里 69 层是 KDA。每层在 prefill 里做一次 delta rule 的递推：每个请求
  每层每个 rank 有一个 `[12, 128, 128]` 的 FP32 状态，沿序列一路更新。
- **`chunk_kda` 怎么算。** 64 个 token 一个 chunk，7 个 Triton kernel 接成流水线（名字见
  第 2 节）。kernel 之间的中间量都写进显存再读回来，包括每个 chunk 开头的状态 `h`。状态扫描
  （`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`）沿 chunk 串行：一条 16384 个 token 的
  序列要走 256 步，一个 rank 只有 12 个 head 能并行。
- **花多少。** 每层一个 16384 个 token 的 chunk 1.5 ms，69 层 104 ms；其中状态扫描 0.93 ms，
  约六成（11.6 节的表）。8 张卡的 trace（两条 32K 的 prompt，rank 0）里，delta rule 这一段是
  1051 ms，占 prefill kernel 时间 13.52 s 的 7.8%（9.6 节）。
- **快照。** KV cache 按 token 存，任何前缀都能复用；KDA 的状态是累积的，要从长度 L 的前缀
  接着算，就得有恰好在 L 处的状态。缓存的前缀是 64 的倍数，所以长度不是 64 的倍数的请求，
  prefill 要顺手留下它最后一个 64 token 边界上的状态。`chunk_kda` 本来就算出每个 chunk 开头
  的 `h`，快照只是多存其中一个。后面两步的做法都绕不开这一点。
- **现编。** 它有几个 kernel 在 AMD 上带 autotune（`_recompute_w_u` 和
  `chunk_gla_fwd_kernel_o` 各 36 个候选配置），第一次用到时逐个现编，上游没有给 AMD 预编。

### 11.3 第一步（12-11）：接入 FlashKDA 的第一版

**FlashKDA 是什么。** AITER 的 `chunk_kimi_delta_attn` 在 gfx942 上的快路径，3 个 Triton
kernel，32 个 token 一个 chunk：

- `_flash_kda_prepare_kernel` 对 chunk 并行：q 和 k 的 L2 norm、门控和它的累积、beta 的
  sigmoid、每个 chunk 的三角求逆，结果放进每个 chunk 的工作区。
- `_flash_kda_segment_kernel` 在一段里沿 chunk 串行：递推和输出投影在同一个 kernel 里，状态
  整段留在寄存器里，不像 `chunk_kda` 那样每个 chunk 把 `h` 写进显存、再由输出 kernel 读回。
- 长序列切成定长的段并发算。一段的状态更新对它的起始状态是仿射的
  （`h' = A_seg h + b_seg`），同一个 kernel 先算出每段的 `A_seg` 和 `b_seg`，
  `_flash_kda_seg_scan_kernel` 用段数那么多步把各段真实的起始状态接出来，最后一趟重跑各段、
  写输出。

单条长序列上它快，主要靠第三条：12 个 head 不分段时 segment kernel 只有 96 个 block，
MI325X 有 304 个 CU，大半空着；16384 个 token 分成 16 段之后是 1536 个 block。AITER 自己的
benchmark 里（12-14 调完之后），1 x 16384 钉成不分段是 1.19 ms，分段是 0.66 ms，`chunk_kda`
是 1.5 ms。多条序列的 batch 本来就占得满 GPU，不分段，快在前两条。

**接入。** 新文件 `kernels/ops/attention/linear/kda_gfx942_prefill.py`，一个 fail-closed 的
适配层：`TritonKDAKernel.extend` 在 ROCm 上先试 gfx950 的 kernel，再试它，它返回 `None` 的
调用照旧走 `chunk_kda`。SGLang 只经 AITER 的公开入口调 kernel，没有新的 SGLang 环境变量。

**第一版要绕开四处**（9.5 节）：

- 状态池 7.63 GB；存储超过 2 GiB 的张量 Triton 另编一个变体，所以先把状态取进一个小 buffer。
- FlashKDA 在 gfx942 上不能写快照（只有 gfx950 的 Gluon 路径能），所以在快照处把 batch
  切开，一刀多一次 launch。
- 它的 kernel 按 batch 的布局特化出 34 个变体，AITER 自带的 warmup 只编其中 14 个，所以
  SGLang 里放了一张布局表去编。
- 留给 `chunk_kda` 的 batch 也要预编。

**第一版测到的。**

- 单条长序列快一倍：1 x 16384 从 1552 到 773 us。
- 带快照的多序列 batch 反而慢：5 x 3277 带 5 个快照要 `chunk_kda` 的 1.43 倍时间，8 x 2047
  带 8 个快照要 1.84 倍，因为每条序列切一刀、launch 是串行的。所以适配层只接“一条序列占了
  一半以上 token、刀数不超过 2”的 batch，其余留在 `chunk_kda`。
- 8 张卡的 trace 里 delta rule 这一段从 1051 到 599 ms，-43%（9.6 节）。
- 端到端单独开关 FlashKDA（12-14 测的，开和关各起一次 server，热缓存，非正式，别的小节
  没有）：TTFT 平均在 32K / 1K / 0%、128K / 1K / 0%、128K / 1K / 90% 上少 6.4%、3.6%、
  3.0%，总吞吐多 1.7%、3.3%、1.2%，32K / 1K / 90% 不变；一个约 16K token 的 prefill batch 省
  57 到 75 ms。

**留下三个问题**（9.10 节）：AITER 的日志里 FlashKDA 的每个 kernel 都是
`No tuned Triton config ... using fallback`，跑的是没调过的后备配置；快照靠切 batch，多序列的
batch 用不上它；预热的布局表放在 SGLang 里，却是按 AITER 内部怎么特化推出来的，空缓存下预编
要 103 s。

### 11.4 第二步（12-14）：在 AITER 里调 FlashKDA，补上 kernel 内的快照

三个问题都改在 AITER 里（分支 `kimi-k31-pro-gfx942`，5 个文件），做法和完整的表在 10.2 节。

- **先确认它没调过。** AITER 自己的 benchmark（`bench_flash_kda.py --k3-tp8`，官方脚本，
  未改；26 个 K3 TP8 的 prefill forward）：原样 0.7400 ms，打开官方的自动调优开关
  （`CHUNK_DELTA_ATTN_TRITON_AUTOTUNE=1`）是 0.6654 ms。gfx942 的配置文件里没有 FlashKDA 的
  条目，gfx950 的是调过的。
- **第一次尝试是错的。** 只给 segment kernel 发布一个单级流水的配置，这 26 个 forward 的平均
  到了 0.6512 ms，但不分段的 launch 变慢了（1 x 1664 从 0.143 到 0.232 ms；4 x 4096、16 个
  head 从 0.605 到 0.803 ms）。这 26 个 forward 全是分段的，自动调优碰不到不分段的 launch。
  这个配置撤掉了。
- **量出来的规律：流水级数看网格的占用率。** 每个 CU 不到 1 个 block 时，单级比两级慢 1.43
  到 1.75 倍；每个 CU 3.8 个 block 以上时，单级快 11% 到 21%；交点在 2.5 上下。所以发布两套
  调度，每个 CU 2.5 个 block 以上的 launch 用单级的。为什么是这个规律没有查。
- **分段门槛按实测重定。** 分段把一趟变成三趟，换来最长那条序列的串行深度变浅。实测：一条
  长序列分段快四成多；两条等长的打平；三条及以上等长的不分段快 16% 到 51%；最长的序列不到
  2560 个 token 时，分段的固定开销盖过收益。原来的启发式只看序列条数，6 条以内都分段。
  发布的两个数是 `MIN_CHUNKS: 80` 和 `MAX_BLOCKS_PER_CU: 0.36`。18 个校准形状里 17 个的自动
  选择和钉死的最优相差 1% 以内，1 x 12288 慢 8%。
- **kernel 内的快照。** Triton 路径的最后一趟在快照点把状态写出去，条件和 gfx950 Gluon 路径
  的逐条相同。适配层不再切 batch，`chunk_kda` 的 `track_state` 直接对应 AITER 的
  `checkpoint_state`。
- **不再按张量特化。** 三个 kernel 不按大小、stride、对齐和状态张量是否超过 2 GiB 各编一个
  变体，34 个变体变成 12 个；状态池直接传给 AITER，不用先取进小 buffer。稳态速度不变，
  12-15 单独对照过（本节末尾“特化对不特化”）。
- **调优值都在 JSON 里**（`configs/gfx942/triton/attention/chunk_delta_attn/DEFAULT.json`），
  Python 里没有架构常数。没发布新键的架构走原来的代码路径；**没有在 gfx950 上验证**。

**结果。**

- AITER 的官方 benchmark：26 个 forward 的平均从 0.7400 到 0.6555 ms，-11.4%；1 x 16384、
  12 个 head 从 0.7545 到 0.6604 ms；4 x 4096、16 个 head 从 0.9711 到 0.6121 ms。
- AITER 的单元测试 `test_flash_kda.py`：106 个通过，10 个跳过（只适用于 gfx950 和 gfx1250
  的）。原来在 gfx942 上跳过的四组快照用例现在在 gfx942 上跑。
- 经适配层（`bench_kda_prefill.py`）：22 种 batch 全部比 `chunk_kda` 快，1.27 到 2.71 倍，
  第一版输的三类都赢了（11.1 节的表）。所以适配层去掉了按 batch 形状的分流：gfx942 上每个
  prefill batch 都走 FlashKDA，留给 `chunk_kda` 的只有 FlashKDA 不覆盖的调用（spec decode、
  带静态 chunk 表的 prefill graph、要返回每个 chunk 的 `h`、dtype 或形状不是这个模型的）和
  FlashKDA 不可用的时候。

**特化对不特化（12-15 的对照）。** 不特化是为了少编变体；它会不会让 kernel 变慢，单独量了
一次。两个 arm 只差三个 kernel 的装饰器：`spec` 是 AITER HEAD 的写法（Triton 按整数是否为
1、是否 16 的倍数、指针是否对齐、存储是否不超过 2 GiB 各编一个变体），`nospec` 是现在的
写法。各跑 3 遍，交替着跑，GPU 0，空的 Triton 缓存。

| benchmark | 行数 | `nospec` / `spec`，几何平均 | 单行范围 |
|:---|---:|---:|---:|
| AITER 官方 `bench_flash_kda.py --k3-tp8` | 26 | -0.02% | -0.2% 到 +0.4% |
| AITER 官方 bench 的默认形状 | 13 | +0.07% | -0.4% 到 +0.4% |
| 自写脚本，小状态池（一层，113 MiB） | 22 | -0.14% | -4.2% 到 +1.8% |
| 自写脚本，server 的状态池（7.63 GiB），固定用一层 | 22 | +0.05% | -2.2% 到 +1.7% |
| 自写脚本，server 的状态池，逐层轮换 | 22 | -0.03% | -1.2% 到 +2.0% |

- 官方 bench 26 个 forward 的平均：`spec` 0.6519 ms，`nospec` 0.6518 ms。
- 22 种 batch 的输出和状态的校验和在 6 遍里完全相同。
- 生成的代码不同：特化时状态和快照的读写是 buffer op，不特化时是普通的 store；状态每个
  program 只读写一次，所以量不出差别。
- 变体：`spec` 在 warmup 里编 24 个（16.7 s），跑完 22 种 batch 之后是 42 个，多出来的 18 个
  里 15 个是因为状态池超过 2 GiB；`nospec` 12 个（8.7 s），之后不再编。
- **server 的大状态池。** `nospec` 在三种池上跑的是同一份机器码。对小池，固定用大池的一层
  慢 0.63%（几何平均，最多 2.0%），逐层轮换慢 1.16%（最多的一行是 64 条 128-token 序列的
  batch，5.7%，每次调用读写各 50 MB 的冷状态）。1 x 16384 三种池是 649.6 / 651.4 / 648.0 us。
  5.4 节稀疏 MLA 那种“池超过 2 GiB 就慢 3 倍”的情况在这里没有。
- `chunk_kda` 对池的大小同样不敏感（1 x 16384：1502 / 1502 / 1502 us），FlashKDA 对它在
  三种池上是 1.24 到 2.75 倍。
- 自写脚本的绝对值有 2% 到 3% 取决于前一次测量是什么（FlashKDA 紧跟在 `chunk_kda` 后面量时
  1 x 16384 是 632 us，单独量是 648 到 651 us），原因没有查；两个 arm 的顺序相同。

**拿 server 里的 trace 核对 bench（12-15；差距来自功耗上限下的降频，加上负载轻重交替时时钟的起伏）。**
用最终代码起 server，官方
`run_profile.sh` 录两个 32K 请求，rank 0 有 9 个 prefill batch（8 个 16384 token 左右，1 个
407 token）。官方 triage 里 `_flash_kda_segment_kernel` 322.20 ms / 1725 次、
`_flash_kda_prepare_kernel` 149.15 ms / 621 次，launch 数和 batch 的布局对得上。再用自写的
小脚本把 trace 里这三个 kernel 的事件按层拆开，和单卡 bench（自写脚本，同一条调用路径、
server 的状态池逐层轮换）比，us / 层调用：

| batch | kernel | 单卡 bench | server 内 | 差 |
|:---|:---|---:|---:|---:|
| 16384 token | prepare | 188.4 | 267.0 | +42% |
| | segment（3 次 launch 合计） | 430.9 | 579.5 | +34% |
| | seg_scan | 29.0 | 37.6 | +30% |
| | 合计 | 648.3 | 884.1 | +36% |
| 407 token | prepare | 22.6 | 25.5 | +13% |
| | segment | 31.7 | 34.2 | +8% |

- **server 里 16384-token 的 batch 上 FlashKDA 每层是 884 us，比单卡 bench 的 648 us 慢
  36%**；8 个 batch 之间一样。刚启动的 server、跑了 20 多分钟的 server、只录 GPU 事件的
  profile 三份 trace 是 884 / 879 / 879 us，所以不是预热，也不是 profiler 的开销。小 batch
  只慢约一成。
- 对 12-14 调优之前的 trace（同样两个请求）：FlashKDA 的 prepare + segment 在 server 里从
  571.7 ms 降到 471.4 ms（-17.5%），prefill 的 forward 从 12 个变成 9 个（batch 不再在快照
  点切开）。

**原因（12-15 追查；完整的测量在附录 A）。** 差距来自平台的功耗管理，和 kernel 的代码无关
（server 和 bench 跑的是同一份编译产物）：

- **功耗上限下的降频，约 +25%。** MI325X 每卡的功耗上限是 1000 W。只跑 KDA 时 GFX 时钟约
  1920 MHz，层间插上 GEMM 之后被压到约 1530 MHz，同样的 KDA kernel 从 653.5 us 变成 803 到
  816 us / 层调用（稳态长跑；8 张卡同时跑结果一样）。
- **负载轻重交替时时钟的起伏，server 里约 +9%。** server 的一个 KDA 层约 14 ms，其中约 23%
  的时间是 NCCL 的 kernel 在等对端。固件调时钟的反应在毫秒级、有过冲，重 kernel 落在被压低
  的那一段：server 里是 885 到 894 us，单机复现是 926 到 950 us。
- sysfs 上报的 sclk 是时间平均：prefill 时读到 1587 到 1603 MHz（917 到 945 W），按耗时
  反推，KDA 实际拿到的大约是 1400 MHz；decode 时约 2010 MHz、约 800 W，不受功耗限制。
- 这个差距不是这一轮改动带来的：12-10 的 trace 里旧的 `chunk_kda` 是 1910 us / 层，单独跑
  是 1505 us（1.27 倍）。
- **怎么读 bench 的数。** 本节和 11.6 里 FlashKDA 的绝对值（0.65 ms 左右）是单卡单独跑的
  数，放到 server 的长 prefill 里要乘约 1.36；相对比较成立（附录 A.7）。端到端的 36 组是在
  这个功耗上限下测的，12-11 的基线也是。

脚本和输出在 `logs/checks/scripts_20261215/kda_spec_ab/`（trace 的事件在 `trace/`）；诊断用的
脚本和日志列在附录 A.9。

### 11.5 预热策略

**问题。** Triton 的 kernel 在第一次用到某个变体时现编，一次 0.5 s 到几十秒，这期间整个
engine 停住。落在计时阶段里就是一次停顿：第一版接入之后第一次从干净环境跑 36 组，
32K / 512、cache 命中 90% 那一组停了 41 s（TTFT 平均 7.14 s、P90 39.43 s；预编之后重跑是
1.35 s 和 2.54 s）。热缓存的快测看不到这类问题。

**做法：server 启动时自己编完，用户不用做任何事。** 预编在 `KDAAttnBackend` 的初始化里，
就绪那一行之前。不需要挑特定长度的 prompt 发给 server；benchmark 脚本自带的预热请求和它
无关。两版的差别在“编哪些”由谁决定：

| | 第一版，12-11 | 最终，12-14 |
|:---|:---|:---|
| 编哪些变体由谁决定 | SGLang 里的一张布局表，16 种布局，按 AITER 当时怎么特化推出来的 | AITER 自己的 `warmup_chunk_kimi_delta_attn`，SGLang 只调这一个函数 |
| FlashKDA 的变体 | 34 个，27 s | 12 个，10.6 s |
| `chunk_kda` | 总是预编，65 s，其中 `_recompute_w_u` 的 autotune 35 s | FlashKDA 可用时不编；不可用时才编，36 s |
| 空缓存下单进程合计 | 103 s | 10.6 s |
| 8 张卡干净启动：状态池分配完到 decode graph 开始捕获 | 102 s | 10 s |
| 8 张卡干净启动：启动到就绪 | 20 分 25 秒 | 18 分 13 秒 |

靠下面四处保证不漏：

- **变体数由 AITER 收住。** kernel 不再按张量的大小和对齐特化（11.4 节），变体只跟 batch 的
  布局类别有关，AITER 的 warmup 把它们都编出来。
- **AITER 的单元测试守着这一条。** `test_warmup_compiles_the_variants_of_a_serving_step`：
  warmup 之后跑 8 种 batch、带和不带快照，状态池大于 2 GiB，不允许出现新的编译。
- **适配层按 warmup 的方式调 kernel**：不带融合的输出 norm，快照偏移是 int32、快照行号是
  int64，输入对齐到 16 B。和 warmup 不一致的调法会编出另一个变体。
- **跑完有检查。** server 把就绪之后编了 1 s 以上的 Triton kernel 记成
  `to compile after serving started`；`run_perf.sh` 在每组计时的前后数这一行，有新增的组
  列进 `late_compiles.txt` 并在结尾打印（10.7 节）。

**FlashKDA 不可用时。** AITER 没有这两个入口、是没有 Triton 路径快照的旧版本、或者设了
`AITER_FDA_ENABLE=0`，warmup 会失败：适配层记一条 warning，每个 batch 留在 `chunk_kda`，
这时才预编 `chunk_kda`。三个长度（10240、4096、1664 个 token，对应它的状态 kernel 按 chunk
数分的三档），各跑一遍带快照和不带快照的。初始状态用的是真实的状态池，因为状态超过 2 GiB 时
Triton 编的是另一个变体；输入全零，池里的零状态不变。`_recompute_w_u` 在 gfx942 上改成固定
配置（10.5 节），省掉 35 个候选的编译，速度不变。

**实测。** 7 次干净环境的启动（10.6 节的 6 次和第二次全开）里，KDA 的 kernel 没有一次在计时
阶段里编。两次全开从启动到停，`to compile after serving started` 分别是 103 行和 111 行，全是
DSA 稀疏注意力的 kernel。FlashKDA 的预热在 8 张卡的启动里占 7 s。关掉 FlashKDA 的两次启动是 19 分
27 秒和 19 分 28 秒，比开着的（18 分 10 秒到 18 分 29 秒）多 1 分钟左右。

**没有覆盖的。** DSA 稀疏注意力的 Triton kernel 仍在第一次用到时编（10.8 节），它不是 KDA 的
kernel。`chunk_kda` 的 `chunk_gla_fwd_kernel_o` 还带 autotune，只在后备路径上。

### 11.6 对照 GDN 的参考实现

**参考的是什么。** GDN（Gated DeltaNet）是另一类模型的线性注意力层，K3.1 没有。
apinge/sglang 的 PR 62、111、130 和 131，以及上游 sgl-project/sglang 的 PR 39595 和 44103，
给 GDN 换了 kernel：

- prefill：5 个 Triton kernel 换成 AITER 的三段，FlyDSL 的 `gdn_prepare_fwd_flydsl`、FlyDSL
  的状态扫描 `chunk_gated_delta_rule_fwd_h_flydsl_opt`、输出的 `chunk_fwd_o_opt_vk`；
- decode：一层的 7 个 kernel 融成 2 个；
- prefill 的前端（拼接、卷积、SiLU、拆 q、k、v、L2 norm）合成一个 kernel，以及门控 RMSNorm
  的快路径；
- 上游的 PR 44103 另有一个单 kernel 的 `gdn_fused_prefill`，AITER 里只接 gfx950，这里
  用不了。

这些 kernel 在 gfx942 上对 GDN 是快的：一张 MI325X 上用 AITER 自己的测试，状态扫描 FlyDSL 是
Triton 的 1.18 到 3.07 倍，prepare 是 1.6 到 2.9 倍（9.7 节）。PR 里端到端的数字是作者在 GDN
模型上给的，这里没有 GDN 模型，没有复现。

**能搬给 KDA 的只有状态扫描。** KDA 的门控是每个通道一个值，GDN 是每个 head 一个值。AITER
里 GDN 的 prepare 和 output 两段用的是标量门，没有 KDA 的版本；只有中间的状态扫描带逐通道
门控的分支（参数 `gk`）。所以“照 GDN 的 PR 做 KDA prefill”能做到的形态是：SGLang 的
`chunk_kda`，把它的 Triton 状态扫描换成 FlyDSL 的那个，其余几段不变。PR 的其余部分碰不到
K3.1：门控 RMSNorm 的快路径改的是 `fla/layernorm_gated.py`，KDA 的输出 norm 走
`fla/fused_norm_gate.py`；`fused_gdn_gating` K3.1 不调，FlashKDA 把门控放在 kernel 里。

**量的是状态扫描这一段。** 两个 kernel 读同一份中间量（`chunk_kda` 前面几个 kernel 的
输出），12 个 head，一张 MI325X，每次调用读另一份输入（冷 L2），us。自写的脚本
`k5_vs_h.py`，不在仓库里，不是官方工具：

| batch | Triton 的状态扫描 | FlyDSL 的状态扫描 | Triton / FlyDSL |
|:---|---:|---:|---:|
| 1 x 64 | 24 | 16 | 1.47 |
| 1 x 1024 | 77 | 42 | 1.83 |
| 1 x 4096 | 211 | 137 | 1.54 |
| 1 x 16384 | 930 | 578 | 1.61 |
| 9170 + 7214 | 535 | 392 | 1.37 |
| 4 x 4096 | 269 | 266 | 1.01 |
| 5 x 3277 | 230 | 232 | 0.99 |
| 8 x 2047 | 270 | 182 | 1.48 |

两者的结果对得上：每个 chunk 的状态 `h` 相对差 4.0e-3 到 4.1e-3（FlyDSL 存 BF16 时是截断，
Triton 是舍入），`v_new` 1.3e-3，最终状态 0 到 3.8e-4。

**整条的下界。** 这条流水线没有搭出来。用“`chunk_kda` 整条，减去 Triton 的状态扫描，加上
FlyDSL 的状态扫描”估它的下界，和 FlashKDA 经适配层的时间比（us；`chunk_kda` 和 FlashKDA
两列出自 10.2 节的表，9170 + 7214 那一行带 2 个快照，状态扫描是不带快照量的）：

| batch | `chunk_kda` 整条 | 换上 FlyDSL 状态扫描之后的下界 | FlashKDA 整条 | 下界 / FlashKDA |
|:---|---:|---:|---:|---:|
| 1 x 16384 | 1511 | 1159 | 633 | 1.83 |
| 9170 + 7214 | 1088 | 945 | 639 | 1.48 |
| 4 x 4096 | 814 | 811 | 519 | 1.56 |
| 5 x 3277 | 780 | 782 | 469 | 1.67 |
| 8 x 2047 | 813 | 725 | 467 | 1.55 |

**为什么比不过。**

- 换掉的只是一段。`chunk_kda` 其余几段合计 543 到 581 us，本身就和 FlashKDA 整条（467 到
  639 us）差不多。
- 单条长序列上，状态扫描自己就是瓶颈。1 x 16384 时 FlyDSL 的状态扫描是 578 us，FlashKDA
  整条是 633 us；其余几段就算不花时间，也只快 9%。它的时间随序列长度线性增长（1 x 16384 是
  1 x 4096 的 4.2 倍），因为沿 chunk 是串行的：FlyDSL 把每一步做快了 1.6 倍，步数没有变。
  FlashKDA 把长序列切成段并发算（11.3 节），目标 benchmark 里占大头的正是一个请求的
  16384 个 token 的 batch。
- 多条序列的 batch 上这条路没有收益。4 x 4096 和 5 x 3277 本来就能占满 GPU，两种状态扫描
  一样快。
- `chunk_kda` 这类流水线在 kernel 之间把每个 chunk 的状态写进显存再读回来；FlashKDA 的状态
  留在寄存器里，输出投影在同一个 kernel 里做。

**这个结论的边界。**

- 它是估出来的下界，不是实测的整条流水线。下界没有算 FlyDSL 的状态扫描要求的内存布局带来的
  三次转置（`w`、`u` 和输出的 `v_new`，每次约 50 MB）。
- 没有试给 KDA 新写 FlyDSL 的 prepare 和 output 两段。要在 1 x 16384 上追平 FlashKDA，这两段
  合计得压到 55 us 以内，现在的 Triton 版是 581 us。GDN 那边优化后的这两段是 342 us，是 PR
  作者在 GDN 模型、TP2、12000 个 token 上给的数，只能当量级参考。
- FlyDSL 的状态扫描用的是 AITER 现有的配置，没有针对这个形状调过；FlashKDA 是调过的，调之前
  是 773 us，也低于下界。

### 11.7 Decode 这一侧

- **起点。** 一层 6 次 launch：宽的输入投影 GEMM、`f_a` 和 `b` 的小 GEMM、`f_b` 的小 GEMM、
  短卷积、delta rule 的状态更新、门控 norm。后四个合计 21.7 us 一层，占 decode kernel 时间的
  8.0%（10.3 节）。
- **GDN 的 PR 的做法是把这几个 kernel 融成一次 launch。先查了现成的**：上游已经有两个融合的
  KDA decode kernel，都只给 gfx950 放行，一个是 SGLang 仓库里的 HIP C++
  （`kda_decode_gfx950.cu`），一个是仓库里 vendored 的 FlyDSL kernel。两个在 gfx942 上都能
  编、能跑。单卡、冷 L2、每层的时间（自写的脚本，不在仓库里）：batch 1 是没融合的 13.0 us、
  HIP C++ 7.1 us、FlyDSL 9.2 us；batch 8 是 21.9、12.1、15.5 us。HIP C++ 在 8 个 batch 大小
  上都最快，和 gfx950 的默认一致，所以给 gfx942 放行的是它（10.3 节）。
- **没有另写一个 decode kernel。** HIP C++ 已经是每层 7 到 12 us，一次 launch 本身约 4 us
  （估的），余量很小。FlyDSL kernel 只测了默认选项。
- **AITER 的 Triton `fused_kda_decode`** 在 gfx942 上比它自己分开的三个 kernel 慢 4% 到 24%
  （AITER 自己的 benchmark，9.7 节），没有用。
- **合并的输入投影**（10.4 节）：256 个 token 以内的调用把 `[q, k, v, g]`、`f_a`、`b` 三组
  投影合成一个 GEMM，decode 每层少一次小 GEMM 的 launch，和 gfx950 的默认一致。代价是每张卡
  的权重多占 0.10 GB，KV cache 少 6400 个 token（0.52%）。
- **名字。** 融合 kernel 的文件、kernel、op 和 env 的取值都还带 `gfx950`，暂时照上游的做法不
  改名；gfx942 的 trace 里它叫 `kda_decode_gfx950_kernel`（10.3 节）。

### 11.8 端到端的收益和检查

**收益**（10.6 节）。8 张卡，干净环境，官方的 `run_perf.sh`，全开相对于只关这一项；总吞吐
扣掉了 DSA kernel 现编造成的停顿：

| KDA 的优化 | 总吞吐，0% 缓存的 32K、128K | 总吞吐，90% 缓存的 32K、128K | TTFT 中位，32K / 0%、128K / 0%、128K / 90% | decode 的一步 |
|:---|:---|:---|:---|:---|
| FlashKDA | +4.0%、+4.2% | 0.0%、+1.6% | -4.6%、-4.5%、-5.2% | 不变 |
| 融合的 decode | +1.6%、+0.5% | +2.9%、+2.3% | -0.6%、-0.8%、-0.3% | -3.0% 到 -3.2% |
| 合并的输入投影 | +0.6%、+0.1% | +1.1%、+0.9% | 在两次启动的浮动内 | -1.1% 到 -1.2% |

- 一个请求的 16384 个 token 的 prefill batch，关掉 FlashKDA 是 2033 和 2078 ms，开着是 1945
  和 1985 ms，少 88 和 93 ms。kernel 级算出来是 61 ms，差的 30 ms 左右没有拆。
- 融合的 decode 让 decode 的一步少 0.8 ms，和单卡上 batch 8 算出来的 0.68 ms 相符。
- **全量 36 组**（12-15，三次干净启动拼成，10.9 节）相对 12-11 的表：两次都没有现编停顿的
  29 组，总吞吐多 1.9% 到 4.3%（平均 3.3%），TPOT 平均低 3.2%，TTFT 平均低 2.3%；ITL 的中位数
  从 26.8 到 28.0 ms 降到 25.6 到 26.8 ms。12-11 的表已经带着第一版 FlashKDA，所以这是这一轮
  （调优和快照、融合的 decode、合并的输入投影）在它之上的增量。
- **KDA 还剩多少。** 12-14 调 FlashKDA 之前录的一份 trace（rank 0，32K 的输入；官方的
  `analyze_llm_torch_profile.py` 的分诊，别的小节没有）里，FlashKDA 的两个 kernel 占 prefill
  kernel 时间的 4.4%，融合的 decode 占 decode kernel 时间的 2.6%；调完之后没有再录。prefill
  里最大的三块是 RCCL 的 collective（23%）、BF16 GEMM（最大的一个变体 22%）和 W4A8 专家
  （20%）。所以 KDA 的 kernel 再换，端到端能动的也就一两个百分点。

**检查。**

- kernel 级，prefill：FlashKDA 对 `chunk_kda`，22 种 batch 上输出的 1 - 余弦都是 1.2e-5，
  留下的状态（最终状态和快照）相对差 2.5e-3 到 2.9e-3，带不带快照都一样（10.2 节）。两者的
  chunk 大小不同、求和顺序不同，不会逐位相同；谁更接近精确值没有量。
- kernel 级，decode：融合的 kernel 对没融合的四个，输出的相对差不超过 1.8e-4，BF16 逐位相同
  的占 99.93% 到 100%；卷积状态和 fp64 的参考实现逐位相同（10.3 节）。
- 8 张卡，全开的干净启动（10.7 节）：冒烟 4 项都过；40K token 的 prompt 的首 token logprob，
  和关掉 FlashKDA 的那次启动比，`|dlogprob|` 平均 0.196，过（线是 0.25）；GPQA-Diamond
  188 / 198。
- prefill 和 decode 的一致性（`check_prefill_decode.py`，10.7 节）：三种模式的平均 KL 是
  1.5e-3、1.5e-3、3.6e-3，在评测指南给的 1e-3 到 4e-3 之内。**有一个 token 的差异没有
  查清**，它所在的模式正是从 KDA 的状态快照接着算的那一个。

### 11.9 没做的和限制

- AITER 的改动没有在 gfx950 上验证；1 x 12288 上分段的自动选择比钉死的最优慢 8%。
- 只在 MI325X（gfx942，304 CU）上测过、调过。gfx942 里 CU 数不同的设备（MI308X 是 80 CU）读
  同一份 `configs/gfx942/` 的配置：门限是按每个 CU 的 block 数写的，会跟着缩放，但没有在那些
  设备上量过；12 个 head 时 MI308X 上单条长序列会从分 16 段变成不分段。
- server 里 16384-token 的 batch 上 FlashKDA 每层是 885 到 894 us，单卡单独跑是 653.5 us，
  差 36%：约 25% 是功耗上限（每卡 1000 W）下的降频，约 9% 是负载轻重交替时固件的时钟调节
  跟不上（附录 A）。两部分在 bench 里都能复现，和 kernel 的代码无关；固件内部的机制看
  不到。单独跑 kernel 得到的绝对值都要带着这个前提看，sysfs 上报的 sclk 也只是时间平均。
- MI300X / MI308X 上的验证和配置现在不做；如果以后把 Triton 的 prefill KDA 改动 upstream，
  再处理（用户 12-15 的决定）。
- 适配层没有 SGLang 的单元测试，靠 `bench_kda_prefill.py` 的数值对照、AITER 的单元测试和
  端到端的检查。
- 对照 GDN 的做法是下界的估算，没有搭出整条流水线；给 KDA 新写 FlyDSL 的 prepare 和 output
  没有试（11.6 节）。
- FlyDSL 的融合 decode 只测了默认选项。
- FlashKDA 生效时日志里有 `KDA prefill runs AITER's FlashKDA (gfx942).`；融合的 decode 生效时
  没有正面的一行，要看 trace 里的 kernel 名。
- `decode_cache_hit` 模式里那个 token 的差异没有查清（10.7 节）。
- FlashKDA 端到端一个 batch 省的 88 到 93 ms 比 kernel 级的 61 ms 多，多出来的没有拆。
- KDA 之外，DSA 稀疏注意力的 kernel 还会在计时阶段里现编（10.8 节）。

## 12. 总结：相对 `22df28ea35` 做了什么、各自的收益、36 组的对比（2026-12-16）

基线是提交 `22df28ea35`（12-11）和它的评测指南里的 36 组表。之后是两个提交：`365809c7af`
（12-11）和 `ab77bae630`（12-16），加上 AITER 的 `58f04bc52`。这一节把它们带来的东西汇在
一处：12.1 是做了什么，12.2 是每一项单独的收益，12.3 是 12-15 的表逐格对基线的表。

### 12.1 做了什么

| 阶段 | 优化 | 做法 | 提交 | 详见 |
|:---|:---|:---|:---|:---|
| Prefill | Indexer 的行拆分 | 打分和 top-k 按行分给 8 个 rank，按每行要打分的 key 数均衡，再汇集 | `365809c7af` | 5.5 节 |
| Prefill | MoE 按行分片的尾段 | 注意力输出改做 reduce-scatter；MoE 之前的读取和 latent 的尾段只在本 rank 的八分之一行上做 | `365809c7af` | 7.2 节 |
| Prefill | All-gather 超过 2 MiB 交给 RCCL | 上面两项的汇集（MoE 每层 2 次，indexer 每个 DSA 层 1 次）不再走 AITER 的实现 | `ab77bae630` | 9.4 节 |
| Prefill | FlashKDA | KDA 的 prefill 换成 AITER 的 FlashKDA：gfx942 的配置、分段门槛、kernel 内的快照，启动时预热全部变体 | `ab77bae630`，AITER `58f04bc52` | 10.2 节 |
| Decode | 融合的 KDA decode | 四个 kernel 合成一次 launch 的 HIP C++ kernel | `ab77bae630` | 10.3 节 |
| Decode | 合并的 KDA 输入投影 | 256 个 token 以内的调用把三组投影合成一个 GEMM | `ab77bae630` | 10.4 节 |

同一批提交里不提速的改动：

- `SGLANG_ROCM_RUNTIME_RESERVE_GB=10`：indexer 行拆分的前提，没有它并发的长 prompt 会让
  server 退出（5.5 节）。
- Indexer 的汇集和 gfx950 走同一条代码路径：每个 rank 一个等宽的 slot，汇集之后再去掉补齐
  的行，而不是各 rank 只送自己的行（`all_gatherv`）。它让每个 prefill batch 的 kernel 时间多
  0.6%，保留它是为了和 gfx950 用同一份代码。12-16 定下来保持不变；TP8 部署下两者的差别记在
  5.5 节。
- `chunk_kda` 里 `recompute_w_u` 的固定配置：只省编译，而且只在 FlashKDA 不可用时才走到
  （10.5 节）。
- 启动脚本里显式写出的三个参数（两个 linear-attn 后端和 `--mamba-ssm-dtype float32`）：取值
  和不写时相同。

### 12.2 每一项的收益

最终代码、干净环境、全开相对于只关这一项，各测一次（10.6 节）。每格的两个数是
32K / 1K / 0% 和 128K / 1K / 0%：

| 优化 | 对照：只关这一项时跑的是什么 | 总吞吐，扣掉现编的停顿 | TTFT 中位 | 一个 16384 个 token 的 prefill batch | decode 的一步 |
|:---|:---|:---|:---|:---|:---|
| Indexer 的行拆分，汇集走 RCCL | 每个 rank 算全部行，indexer 没有汇集 | +2.7%，+15.0% | -3.6%，-13.5% | -51 ms，-345 ms | 不变 |
| MoE 按行分片的尾段，汇集走 RCCL | 回到按列拆分，MoE 没有 all-gather | +4.1%，+5.8% | -6.1%，-5.9% | -125 ms，-125 ms | 不变 |
| 上面两项的汇集走 RCCL 而不是 AITER；已经含在上面两行里，不能再加 | 两项拆分都开着，它们的汇集走 AITER 的 all-gather | +3.0%，+4.2% | -5.3%，-4.6% | -116 ms，-88 ms | 不变 |
| FlashKDA | `chunk_kda` | +4.0%，+4.2% | -4.6%，-4.5% | -88 ms，-93 ms | 不变 |
| 融合的 KDA decode | 没融合的四个 kernel | +1.6%，+0.5% | -0.6%，-0.8% | -11 ms，-14 ms | -3.0%，-3.2% |
| 合并的 KDA 输入投影 | 宽的 GEMM 和小的 GEMM 分两次 | +0.6%，+0.1% | -0.2%，-0.3% | -4 ms，-7 ms | -1.1%，-1.2% |

- **第三行不是叠在前两行之上的第三份收益。** 每一行都是“全开”对“只关这一项”，而全开里
  汇集走的是 RCCL（2 MiB 的上限开着）。所以前两行是带着 RCCL 的汇集量的；第三行是两项拆分
  都不动、只把它们的汇集换回 AITER 的实现，总吞吐少 3.0% 和 4.2%。把三行相加会把这一份算
  两遍。旁证：12-11 汇集还走 AITER 时，两项拆分合在一起量到的是 +4.1% 和 +16.4%（9.2 节）；
  汇集走 RCCL 之后两项分别量再相加是 +6.8% 和 +20.8%，差的 2.7 和 4.4 个点就是第三行。
- 两项 decode 的优化在 90% 缓存的组上更明显：融合的 decode 让总吞吐多 2.9%（32K / 1K）和
  2.3%（128K / 1K），合并的输入投影是 1.1% 和 0.9%。
- 后四项合在一起对四项全关：总吞吐 +8.8%、+4.7%、+9.3%、+6.3%（依次是 32K / 1K 的 0% 和
  90% 缓存，128K / 1K 的 0% 和 90% 缓存）。
- kernel 级：FlashKDA 每层一个 16384 个 token 的 chunk 从 1511 us 到 633 us（10.2 节）；融合的
  decode 每层 batch 8 从 21.9 us 到 12.1 us（10.3 节）。
- FlashKDA 的预热只影响启动：开着时启动到就绪是 18 分 10 秒到 18 分 29 秒，关掉走
  `chunk_kda` 时是 19 分 27 秒和 19 分 28 秒；6 次对照的计时阶段里都没有 KDA kernel 的现编。

### 12.3 36 组：12-15 的表对 `22df28ea35` 的表

每格是评测指南在 `989be0e4db` 时的表里的数（12-15 测的，10.9 节），括号里是它相对 `22df28ea35` 的指南里
同一格的变化。`365809c7af` 的指南里的表和 `22df28ea35` 的相同。

| ISL/OSL | 缓存 | TTFT 平均，s | TTFT P90，s | TPOT 平均，ms | TPOT P90，ms | TPOT P99，ms | 输出 tok/s | 总 tok/s |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K/512 | 0% | 6.95（-13.6%） | 7.65（-13.9%） | 62.8（-11.4%） | 66.9（-11.7%） | 67.6（-12.0%） | 104.1（+13.4%） | 6785.6（+13.4%） |
| 32K/512 | 30% | 4.70（-11.7%） | 5.47（-13.7%） | 51.7（-10.4%） | 54.1（-10.3%） | 55.3（-8.7%） | 130.7（+11.9%） | 8515.2（+11.9%） |
| 32K/512 | 60% | 2.20（-14.4%） | 3.36（-14.1%） | 41.3（-9.2%） | 42.7（-9.5%） | 42.8（-9.3%） | 174.5（+10.7%） | 11374.8（+10.8%） |
| 32K/512 | 90% | 1.34（-11.3%） | 2.51（-11.3%） | 29.3（-5.5%） | 30.9（-5.5%） | 31.1（-5.2%） | 248.1（+6.1%） | 16171.2（+6.1%） |
| 32K/1K | 0% | 6.93（-13.9%） | 9.17（+3.1%） | 45.1（-8.0%） | 49.2（-4.3%） | 50.6（-2.5%） | 153.4（+9.6%） | 5074.7（+9.6%） |
| 32K/1K | 30% | 4.59（-13.9%） | 5.43（-14.6%） | 38.8（-8.5%） | 39.9（-8.7%） | 40.1（-8.4%） | 184.0（+9.9%） | 6088.7（+9.9%） |
| 32K/1K | 60% | 2.18（-15.5%） | 3.29（-21.1%） | 33.6（-7.4%） | 34.3（-7.5%） | 34.4（-7.5%） | 223.1（+8.6%） | 7381.3（+8.6%） |
| 32K/1K | 90% | 1.31（-0.8%） | 2.55（-9.9%） | 27.6（-5.5%） | 28.4（-5.0%） | 28.4（-5.3%） | 275.9（+5.5%） | 9127.6（+5.5%） |
| 32K/2K | 0% | 7.04（-12.7%） | 10.26（+14.6%） | 35.5（-6.8%） | 36.6（-6.9%） | 38.1（-3.8%） | 204.6（+7.9%） | 3487.0（+7.9%） |
| 32K/2K | 30% | 4.67（-14.2%） | 5.46（-13.9%） | 32.4（-6.6%） | 33.2（-6.5%） | 33.3（-7.0%） | 230.2（+7.9%） | 3922.6（+7.9%） |
| 32K/2K | 60% | 2.19（-14.8%） | 3.34（-14.4%） | 29.8（-6.0%） | 30.2（-6.2%） | 30.2（-6.2%） | 259.0（+7.0%） | 4414.1（+7.0%） |
| 32K/2K | 90% | 1.32（-10.8%） | 2.74（-2.8%） | 26.8（-4.6%） | 27.3（-4.2%） | 27.3（-4.5%） | 291.1（+5.1%） | 4961.3（+5.1%） |
| 64K/512 | 0% | 12.63（-17.4%） | 14.65（-15.9%） | 104.0（-15.8%） | 114.9（-13.9%） | 117.6（-12.0%） | 61.7（+19.1%） | 7967.1（+19.1%） |
| 64K/512 | 30% | 7.85（-17.5%） | 9.98（-16.7%） | 81.0（-16.6%） | 85.1（-16.8%） | 85.2（-16.8%） | 82.4（+19.9%） | 10637.3（+19.8%） |
| 64K/512 | 60% | 4.82（-22.0%） | 7.44（-11.7%） | 57.2（-14.9%） | 60.2（-15.7%） | 60.2（-15.9%） | 119.2（+19.0%） | 15396.8（+19.0%） |
| 64K/512 | 90% | 1.75（-14.2%） | 3.14（-27.0%） | 33.6（-8.9%） | 35.1（-9.3%） | 35.1（-9.3%） | 214.2（+10.4%） | 27673.5（+10.4%） |
| 64K/1K | 0% | 12.54（-17.9%） | 15.32（-12.6%） | 65.2（-13.4%） | 68.7（-14.0%） | 71.6（-10.7%） | 102.4（+16.4%） | 6666.0（+16.4%） |
| 64K/1K | 30% | 7.73（-18.7%） | 9.62（-19.4%） | 53.5（-14.0%） | 55.6（-14.2%） | 55.7（-14.2%） | 130.1（+17.0%） | 8466.8（+17.0%） |
| 64K/1K | 60% | 4.88（-21.0%） | 6.84（-19.0%） | 41.6（-12.1%） | 43.2（-12.6%） | 43.2（-12.7%） | 171.5（+14.9%） | 11161.9（+15.0%） |
| 64K/1K | 90% | 1.72（-18.1%） | 3.13（-16.3%） | 29.9（-6.9%） | 30.7（-7.3%） | 30.7（-7.3%） | 252.4（+8.2%） | 16426.5（+8.2%） |
| 64K/2K | 0% | 12.62（-16.6%） | 14.67（-12.6%） | 45.7（-10.9%） | 48.4（-9.4%） | 49.0（-8.8%） | 153.5（+13.2%） | 5072.6（+13.2%） |
| 64K/2K | 30% | 7.75（-18.5%） | 9.72（-18.4%） | 39.9（-10.9%） | 40.9（-11.3%） | 40.9（-11.3%） | 182.4（+13.2%） | 6026.4（+13.2%） |
| 64K/2K | 60% | 4.86（-21.5%） | 6.76（-20.2%） | 33.9（-9.1%） | 34.7（-9.9%） | 34.7（-9.9%） | 219.7（+11.2%） | 7259.3（+11.3%） |
| 64K/2K | 90% | 1.69（-18.0%） | 3.45（-3.6%） | 28.0（-5.7%） | 28.5（-5.6%） | 28.5（-5.6%） | 276.6（+6.4%） | 9139.7（+6.4%） |
| 128K/512 | 0% | 63.98（-21.7%） | 63.64（-21.4%） | 113.9（-21.7%） | 117.8（-21.8%） | 118.0（-21.8%） | 32.9（+28.0%） | 8452.7（+27.6%） |
| 128K/512 | 30% | 29.93（-24.7%） | 27.70（-24.8%） | 116.6（-23.6%） | 122.0（-23.8%） | 122.0（-23.9%） | 45.2（+31.4%） | 11619.5（+31.3%） |
| 128K/512 | 60% | 10.37（-27.8%） | 11.94（-28.2%） | 89.3（-24.8%） | 94.2（-25.5%） | 95.5（-26.0%） | 72.4（+33.6%） | 18629.0（+33.6%） |
| 128K/512 | 90% | 2.47（-29.0%） | 4.02（-26.9%） | 42.8（-17.9%） | 44.2（-18.6%） | 44.3（-18.6%） | 167.2（+23.5%） | 42987.2（+23.5%） |
| 128K/1K | 0% | 23.82（-22.3%） | 26.18（-23.1%） | 105.5（-21.2%） | 112.1（-21.2%） | 112.3（-21.4%） | 61.5（+26.8%） | 7944.6（+26.9%） |
| 128K/1K | 30% | 16.25（-24.7%） | 19.11（-25.8%） | 82.2（-22.1%） | 86.7（-22.3%） | 86.7（-22.3%） | 80.8（+28.7%） | 10433.8（+28.7%） |
| 128K/1K | 60% | 10.36（-28.6%） | 11.90（-28.4%） | 58.0（-20.5%） | 61.3（-20.0%） | 61.5（-20.4%） | 116.5（+27.7%） | 15041.7（+27.7%） |
| 128K/1K | 90% | 2.44（-30.3%） | 3.79（-30.8%） | 34.6（-13.3%） | 35.3（-13.9%） | 35.4（-13.9%） | 215.6（+17.0%） | 27833.5（+17.0%） |
| 128K/2K | 0% | 24.01（-22.5%） | 26.89（-24.3%） | 66.2（-18.3%） | 69.6（-18.6%） | 69.7（-19.0%） | 101.8（+23.1%） | 6623.0（+23.2%） |
| 128K/2K | 30% | 16.13（-25.2%） | 19.89（-22.4%） | 54.5（-18.2%） | 56.7（-18.7%） | 56.7（-18.7%） | 127.3（+23.5%） | 8280.1（+23.5%） |
| 128K/2K | 60% | 10.33（-27.7%） | 11.77（-25.6%） | 42.4（-16.0%） | 44.0（-15.7%） | 44.2（-15.6%） | 167.8（+21.2%） | 10914.2（+21.1%） |
| 128K/2K | 90% | 2.46（-29.3%） | 3.93（-27.5%） | 30.6（-9.5%） | 31.0（-9.9%） | 31.0（-9.9%） | 251.1（+11.7%） | 16333.0（+11.7%） |

汇总：

| | TTFT 平均 | TTFT P90 | TPOT 平均 | TPOT P90 | TPOT P99 | 总 tok/s |
|:---|---:|---:|---:|---:|---:|---:|
| 36 组的平均 | -19.0% | -17.1% | -12.7% | -12.7% | -12.4% | +15.8% |
| 32K 的 12 组 | -12.3% | -9.3% | -7.5% | -7.2% | -6.7% | +8.6% |
| 64K 的 12 组 | -18.4% | -16.1% | -11.6% | -11.7% | -11.2% | +14.1% |
| 128K 的 12 组 | -26.1% | -25.8% | -18.9% | -19.2% | -19.3% | +24.7% |
| 变化最大的一组 | -30.3% | -30.8% | -24.8% | -25.5% | -26.0% | +33.6% |
| 变化最小的一组 | -0.8% | +14.6% | -4.6% | -4.2% | -2.5% | +5.1% |

怎么读：

- **两张表之间不只差代码。** 基线的表是 `numa_balancing` 为 1 时测的；同一份代码在 4 个组上
  开和关相差 0.5% 以内（9.1 节）。12-15 的表是关着、干净环境、分三次启动测的（10.9 节）。
  两个提交之间启动脚本只多了显存预留和三个等于默认值的参数，`run_perf.sh` 的 benchmark
  定义没有变。
- **12-15 的表里有 5 个组带着 kernel 现编的停顿**（DSA 稀疏注意力，3.9 到 4.6 s）：32K/1K、
  32K/2K、64K/512、64K/1K、64K/2K，都是 0% 缓存。TTFT P90 上两格是正的（32K/1K 的 +3.1%，
  32K/2K 的 +14.6%）就是它；这 5 组的提升被低估了。基线的表里也有一组带停顿（128K/2K 的
  0% 缓存，5 s）。
- **32K/1K/90% 的 TTFT 平均只少 0.8%**：这一组的 TTFT 由请求怎么拼进同一个 batch 决定，
  不反映代码的速度（10.6 节）。
- **输入越长提升越大**（总吞吐 32K +8.6%，64K +14.1%，128K +24.7%）：indexer 的行拆分省的
  量和上下文长度成正比。**缓存命中越高提升越小**：时间主要在 decode 上，decode 的两项合计
  让一步快 4.2% 到 4.3%。
- **和 9.9 节的关系。** 9.9 节是 12-11 的代码（行拆分，加 FlashKDA 的第一版和 all-gather
  的上限）对同一张基线表，36 组的平均是 TTFT -17.0%、TPOT -9.9%、总吞吐 +12.3%。这里多
  出来的是 12-14 之后的部分：FlashKDA 的调优和快照、融合的 decode、合并的输入投影。
- **表是提交之前的代码测的**（`365809c7af` 加当时工作区的改动）。之后到 `ab77bae630` 之间的
  改动是注释、文档、单测的门槛、适配层改名、`preload` 对非 FP32 状态的处理和启动脚本里
  显式的 `--mamba-ssm-dtype float32`，不改变默认配置下跑的 kernel。提交之后的代码没有重测
  36 组，只做过一次热缓存的启动和冒烟。
- 逐格的变化是拿两个提交的指南里的表算的，脚本不在仓库里。

## 13. 四项 prefill 优化：MoE 行分片进阶、预量化后再汇集、indexer 的汇集、稀疏注意力的新 kernel（2026-12-22）

第 12 节的总结到 sglang `989be0e4db` 和 AITER `58f04bc524` 为止，下面叫“基线”。本节是在它们
之上加的四项，都只动 prefill，decode 的一步不变。对基线的合计：0% 缓存的总吞吐在 32K 输入上
+7.6%、128K 输入上 +12.4%（13.4 节）；GPQA-Diamond 186 / 198（13.5 节）。

### 13.1 改了什么

| 改动 | 文件 | 开关 | 细节在 |
|:---|:---|:---|:---|
| MoE 行分片进阶：前段按行算，输出留在本行 | sglang：`kimi_k3_amd/moe.py`、`kimi_k3.py`、`layer_boundary/residual/attn_bank.py`、`attn_bank_hip.py`、`environ.py`、启动脚本 | `SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT`、`SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM`，启动脚本默认设成 1 | 7.3 节 |
| 路由专家的输入预量化后再汇集 | AITER：`fused_moe.py`、`ops/pyhip/moe_a8w4.py`；sglang：`kimi_k3_amd/moe.py`、`moe_runner/aiter.py`、`token_dispatcher/standard.py`、`fused_moe_triton/layer.py` | 没有单独的开关，在行分片的前段里 | 13.3 节 |
| Indexer 的汇集换回 `all_gatherv` | sglang：`layers/attention/dsa/dsa_indexer.py` | 没有 | 5.5 节 |
| Prefill 稀疏注意力的 FlyDSL kernel | AITER：`ops/flydsl/kernels/sparse_mla_fp8raw_gfx942.py`、`ops/flydsl/sparse_mla_fp8raw.py`；sglang：`kernels/ops/attention/dsa/sparse_mla_prefill_gfx942.py`、`layers/attention/dsa_backend.py`、`environ.py`、启动脚本 | `SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL`，SGLang 默认关，启动脚本默认设成 1；条件不满足的调用留在 Triton | 13.2 节 |

测试：sglang 的 `test/registered/unit/layers/moe/test_aiter_runner.py` 和
`test/registered/kernels/ops/attention/test_triton_sparse_mla_hip.py`；AITER 的
`op_tests/test_pyhip_moe_a8w4_gfx942.py` 和 `op_tests/test_flydsl_sparse_mla_fp8raw.py`。
`utils/bench_sparse_mla.py` 多了一列新 kernel。

### 13.2 Prefill 的稀疏注意力：AITER 里新加的 FlyDSL kernel

**为什么换。** 5.3 节的 Triton kernel 一个 workgroup 只有一个 wave，一个 CU 的 4 个 SIMD 只用
到 1 个；一行要取 2048 x 576 字节的 key，时间主要花在取数上；它的几个特化还会在计时阶段
现编（9.10 节）。

**怎么算。** `aiter/ops/flydsl/kernels/sparse_mla_fp8raw_gfx942.py`，一个 query 行一个 4 个 wave
的 workgroup：

- 一行的索引表每 128 个 key 一步，4 个 wave 各管 32 个；key 直接取进寄存器，比计算早一步，
  计算藏在取数后面。
- QK 和 PV 都是 FP8 的 16x16x32 MFMA；PV 需要的转置用一条 one-hot 的 MFMA 做。
- 索引小于 0 的项不参与；一行没有有效的 key 时输出 0。
- 12 个 head 的版本在 `preload` 时编好并跑一遍 AITER 的自检，计时阶段不再现编。

**怎么接。** SGLang 只通过 AITER 调它：

- AITER 的封装 `aiter/ops/flydsl/sparse_mla_fp8raw.py` 给出三个入口：
  `flydsl_sparse_mla_fp8raw_supported`（这次调用接不接，只看形状和类型）、`_fwd`、`_warmup`。
- SGLang 一侧是 `sparse_mla_prefill_gfx942.py`。`dsa_backend.py` 在 backend 初始化时预热，
  prefill 的调用先问 `supports_sparse_mla_prefill_gfx942`，不接的落回 `triton_sparse_mla_fwd`，
  日志里记一次。
- 开关是 `SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL`：SGLang 默认关，启动脚本默认设成 1，启动前
  设成 0 就走 Triton。
- 开了之后走它的条件：gfx942、DSA 的 prefill 实现是 `triton`、`SGLANG_USE_AITER=1`、KV 是 FP8、
  不开 attention DCP。最多 16 个 head。
- 它挂在 `triton` 这个 prefill 实现下面，和上游把 gfx950 的 HIP kernel 放在 `triton_sparse_mla_fwd`
  里分发是同一个做法。`--dsa-prefill-backend aiter` 现在指的是汇编的 `mla_decode_fwd` 那条路径
  （5.6 节）；以后可以改成由它直接指定这个 kernel，代码里留了注释。
- Decode 不变，仍是 5.4 节的 Triton split-K kernel。

**来源，以及和参考 PR、Triton 的差别。** kernel 是参考 `ROCm/aiter#9550` 的 gfx942 kernel 写的
（FlyDSL，未合并）：FlyDSL 的辅助函数来自它，计算的组织方式是新的。数值上的做法不跟那个 PR，跟
SGLang 的 Triton kernel，因为两者读的是同一份 KV。gfx942 上 SGLang 默认把 KV 全量化：latent 和
rope 都直接转成 e4m3fnuz，scale 为 1；`#9550` 读的是带 scale 的 `fp8_ds_mla` 行。

| | `#9550` 的 gfx942 kernel | SGLang 的 Triton kernel | 新的 FlyDSL kernel |
|:---|:---|:---|:---|
| KV 行 | 656 字节：FP8 的 latent、4 个 FP32 的 scale、BF16 的 rope | 576 字节：latent 和 rope 都是 FP8，没有 scale | 同 Triton |
| q 的量化 | 每行每个 head 一个 2 的幂的 scale，把绝对值最大的 q 放到 [64, 128)；latent 部分是 FP8 的高位加 FP8 的残差，rope 部分是 BF16 | 逐个元素直接转 FP8，scale 为 1 | 同 Triton |
| softmax 的权重 | 乘上 V 的 scale，FP16 | 乘 240，FP8 | 同 Triton |
| 最大值 m 的范围 | 每 64 个 key 更新一次，4 个 wave 共用 | 每 64 个 key 更新一次，一行共用 | 4 个 wave 各有自己的 m，每 128 个 key 里各管 32 个，行末对齐后相加 |

**q 的量化换过一次。** 第一版照 `#9550` 给每行每个 head 一个 2 的幂的 scale（没有残差那一份），后来
改成和 Triton 一样直接转。FP8 是浮点格式，乘 2 的幂只改指数，只要不溢出、不下溢，舍入的结果相同；
K3.1 的 q 的 RMS 是 1.06、最大 14.7，小于 2^-6 的只占 1.8%。所以两种做法在真实数据上的误差相同，
速度也相同：

| 输出对精确 BF16 注意力的相对误差（一个 10784 个 token 的请求，24 个 DSA 层各 256 行） | 全部 | 最差的一层 |
|:---|---:|---:|
| Triton | 4.01e-2 | 1.12e-1 |
| FlyDSL 第一版，按 head 的 scale | 3.99e-2 | 1.12e-1 |
| FlyDSL 现在，直接转 | 3.99e-2 | 1.12e-1 |

超出 ±240 的 q 两边都按 240 算，实现不同：Triton 编出来的 kernel 置了 MODE 寄存器的 FP16_OVFL 位，
转换指令自己饱和；FlyDSL 的 kernel 不置这一位，同一条指令会给出 NaN，所以先把 q 钳到 ±240。

**和 Triton 逐步对照。** 读 KV、转 q、算分数、权重转 FP8、分母、累加、输出，每一步都相同；不同的
只有上表最后一行，m 的范围：

- 2048 个 key 分批算 softmax，每批先减去到目前为止的最大分数 m，权重是 P = 2^(S - m)，乘 240 之后
  转 FP8。FP8 在 128 到 240 之间的间隔是 16，减的 m 不同，舍入到的值就不同。
- 例：一行只有两个有效的 key，权重 1 和 0.75，在第 0 位和第 32 位。Triton 里它们共用 m，第二个是
  0.75 x 240 = 180，舍入成 176，也就是 0.733；FlyDSL 里第二个在另一个 wave，自己就是最大值，240
  不用舍入，行末再用 FP32 乘 0.75。换一组数也可能是 Triton 更准。
- 所以两者不逐位相同，但没有方向一致的偏差：一遍完整的 GPQA 里每一次 prefill（29568 次调用）都在
  同样的输入上再跑一次 Triton，两者的相对差中位数 6.6e-3、最大 1.3e-2，增益是 1 + 3.8e-5。
- 用模拟验证过没有别的差别：按两个 kernel 各自的步骤写 FP64 的模拟，只在 q、KV、P 转 FP8 这三处
  舍入，再和 kernel 的真实输出比（自写脚本，2026-12-22）：

  | 真实数据 | 和自己的模拟是同一个 BF16 值的比例 | FlyDSL 对“权重不舍入”的误差 | Triton 对“权重不舍入”的误差 | 两者之间 |
  |:---|:---|---:|---:|---:|
  | 12 道 GPQA 题，24 个 DSA 层的每一行 | 两个 kernel 都在 99.9% 以上 | 4.7e-3 | 5.5e-3 | 4.2e-3 |
  | 一个 131K token 的请求，一次 16384 行的调用里抽 512 行 | 同上 | 4.5e-3 | 5.6e-3 | 5.5e-3 |

- 这个差别比 FP8 本身带来的小得多：KV 和 q 转 FP8 让输出对精确 BF16 注意力差约 4e-2，两个 kernel
  都一样。

**耗时。** 单卡，`utils/bench_sparse_mla.py`，12 个 head，top-k 2048，合成数据，新的空缓存（us）：

| 一次调用的 token 数 | 新 kernel | Triton |
|---:|---:|---:|
| 8 | 43.5 | 25.7 |
| 64 | 44.8 | 60.4 |
| 152 | 47.8 | 118.8 |
| 256 | 76.0 | 355.9 |
| 304 | 89.3 | 358.0 |
| 1024 | 302.0 | 356.7 |
| 4096 | 1116.2 | 1292.0 |
| 16384 | 4221.7 | 4647.9 |

- 16384 行上这张表不代表 server 里的差距：合成的索引是均匀随机的，取数比真实的 top-k 更散；表里
  Triton 的自动调优选到 1 个 warp，而 server 按启动预热那个 356 行的请求选，跑的是更慢的 2 个 warp
  （5.3 节）。
- Server 的 trace（真实数据，rank 0，16384 行的调用各 120 次，中位）：Triton 2 个 warp 三次启动是 4843
  到 4883 us，新 kernel 两次启动是 2874 和 2882 us，少 41%（trace 是 q 改成直接转之前录的；改动前后
  一个 batch 的用时相同）。Triton 固定成 1 个 warp 是 3563 us，新 kernel 比它快 19%。
- 64 个 token 以下新 kernel 更慢。prefill 的调用很少这么小，没有按大小分流。
- DSA 只有 24 层，稀疏注意力在一个 16384 个 token 的 batch 里占的比例小（换之前 7.7%），所以 kernel
  快 41%，整个 batch 快约 3%（13.4 节）。

### 13.3 路由专家的输入：预量化后再汇集

7.3 节的前段在本 rank 的 `T/8` 行上算出 latent 下投影的输出，它要汇集回全部 `T` 行给路由
专家。专家的 kernel 本来就要把输入量化成 FP8，所以在汇集之前量化：

| | 汇集 BF16 | 预量化后汇集 |
|:---|:---|:---|
| 一行汇集多少 | 3584 个 BF16 加 top-k，7296 字节 | 3584 个 FP8、一个 FP32 的 scale 加 top-k，3716 字节 |
| 量化在哪做 | 专家的 kernel 之前，全部 `T` 行，每个 rank 都做一遍 | 汇集之前，本 rank 的 `T/8` 行 |
| 一个 16384 个 token 的 chunk，每个 rank 送出 | 14.9 MB | 7.6 MB |

- **AITER 一侧。** `aiter.fused_moe.moe_input_quantizer(w1, w2, w1_scale, w2_scale)` 返回这组
  专家的行量化函数；`fused_moe` 不接受预量化输入的配置返回 `None`。现在接的是
  `AITER_USE_PYHIP_A8W4_MOE=1` 下的 gfx942 W4A8 专家：行量化从 pyhip 的调用里提到了 AITER
  （`ops/pyhip/moe_a8w4.py` 的 `quantize_rows`），量化好的 FP8 行和 scale 作为
  `hidden_states` 和 `a1_scale` 交给 `fused_moe`，pyhip 的 kernel 直接读它们。
- **SGLang 一侧。** `_aiter_row_quantizer` 取这个函数；量化好的行经
  `GatheredFp8RowScale` 一路带到 `moe_runner/aiter.py`，在那里变成 `a1_scale`。
- **数值。** 一行的量化只看这一行，所以在 `T/8` 行上量化再汇集，和汇集之后在 `T` 行上量化，
  结果逐位相同。AITER 的 op 测试里预量化的调用和 BF16 的调用误差都是 0，分 8 段量化和整体
  量化逐位相同。
- **耗时**（2026-12-18，诊断 server，暖缓存，官方 `run_profile.sh` 的 trace）：一个 16384 行
  的 batch 从 1311 ms 到 1288 ms（-1.7%）；每层那次打包的汇集从 489 us 到 309 us；行量化从
  155 us（16384 行）到约 19 us（2048 行）。

### 13.4 端到端：四项的消融

**怎么测的。** 做法和 10.6 节相同，每次都是干净环境的首次启动：清掉安装产物和所有
kernel/JIT 缓存 → 按评测指南第 2 节重装 → 冷启动 → 官方 `run_perf.sh` 的四组是 server 收到的
第一批请求 → 冒烟 → `check_prefill_decode.py` → 两份 40K 的 logprob → 停。四组是 32K 和 128K 的
输入、1K 的输出、0% 和 90% 的缓存命中，每组 64 个请求、并发 8。2026-12-21 测的；之后代码里只加了
新 kernel 的开关和注释。

- 基线没有重跑：就是 10.6 节的“全开”（12-14）。12-16 在提交之后的代码上又从干净环境跑过一次，和它的
  总吞吐相差 0.2% 以内，一个 16384 个 token 的 batch 是 1943 / 1985 ms 对 1945 / 1985 ms。
- 每次只关一项的四次：MoE 行分片进阶是把两个开关设成 0（预量化在它的前段里，跟着不走）；其余三项
  当时没有开关，用不交付的改动：新 kernel 和 `all_gatherv` 是让对应的文件回到基线，预量化是让行量化
  函数返回 `None`，前段按 BF16 汇集。

**`run_perf.sh` 报的数。** 每格是 TTFT 平均 / P90（s），TPOT 平均 / P90（ms），总 tok/s：

| | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|:---|:---|:---|:---|
| 基线（10.6 节的全开） | 6.95 / 7.66，44.3 / 46.4，5150.0 | 1.41 / 2.85，27.6 / 28.3，9104.9 | 24.12 / 27.81，106.7 / 115.1，7855.0 | 2.48 / 4.09，34.6 / 35.4，27772.0 |
| 四项全开 | 6.07 / 6.58，41.6 / 43.3，5540.7 | 1.30 / 2.60，27.5 / 28.3，9151.3 | 21.27 / 23.39，94.1 / 99.8，8897.1 | 2.24 / 3.74，33.6 / 34.2，28766.8 |
| 关 MoE 行分片进阶 | 6.86 / 7.88，43.6 / 45.8，5235.7 | 1.30 / 2.72，27.6 / 28.5，9127.8 | 23.23 / 26.02，102.6 / 109.1，8162.2 | 2.45 / 4.16，34.4 / 35.1，27973.1 |
| 关预量化 | 6.15 / 6.68，41.8 / 43.6，5501.8 | 1.27 / 2.66，27.5 / 28.4，9164.5 | 21.46 / 23.77，95.2 / 101.1，8798.4 | 2.25 / 3.86，33.6 / 34.2，28743.2 |
| 关新 kernel | 6.56 / 9.52，43.4 / 47.8，5285.3 | 1.29 / 2.71，27.6 / 28.6，9116.6 | 21.92 / 24.35，97.1 / 103.1，8630.0 | 2.31 / 4.04，33.7 / 34.4，28587.9 |
| 关 `all_gatherv` | 6.11 / 6.62，41.7 / 43.4，5524.9 | 1.26 / 2.59，27.6 / 28.6，9142.2 | 21.19 / 23.57，94.6 / 100.4，8860.1 | 2.23 / 3.80，33.5 / 34.2，28803.0 |

计时阶段里现编的停顿（读法见 10.6 节）：基线的 128K / 1K / 0% 里两次共 8.7 s，32K / 1K / 90% 里
一次 4.0 s；关新 kernel 的 32K / 1K / 0% 里两次共 8.0 s；其余四次一次都没有。下面用不随停顿
变的读数。

**每一项的收益**（四项全开相对于只关这一项）。总吞吐，扣掉停顿；和脚本报的不同时，括号里是
脚本报的：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|:---|:---|:---|:---|
| MoE 行分片进阶（含预量化） | +5.8% | +0.3% | +9.0% | +2.8% |
| 其中：预量化 | +0.7% | -0.1% | +1.1% | +0.1% |
| 新 kernel | +2.8%（+4.8%） | +0.4% | +3.1% | +0.6% |
| `all_gatherv` | +0.3% | +0.1% | +0.4% | -0.1% |
| 四项合计（对基线） | +7.6% | -1.2%（+0.5%） | +12.4%（+13.3%） | +3.6% |

TTFT 中位。32K / 1K / 90% 不列，理由见 10.6 节：

| 优化 | 32K / 1K / 0% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|
| MoE 行分片进阶（含预量化） | -9.5% | -8.6% | -9.0% |
| 其中：预量化 | -1.3% | -1.2% | -0.5% |
| 新 kernel | -3.7% | -3.1% | -2.7% |
| `all_gatherv` | -0.6% | +0.1% | -0.2% |
| 四项合计（对基线） | -12.6% | -11.5% | -11.2% |
| 四项全开，s | 4.83 | 15.67 | 1.35 |
| 基线，s | 5.53 | 17.72 | 1.53 |

TPOT 中位：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% |
|:---|---:|---:|---:|---:|
| MoE 行分片进阶（含预量化） | -4.7% | -0.1% | -8.4% | -2.6% |
| 其中：预量化 | -0.6% | +0.2% | -1.2% | -0.2% |
| 新 kernel | -2.4% | -0.2% | -3.2% | -0.6% |
| `all_gatherv` | -0.3% | +0.1% | -0.7% | 0.0% |
| 四项合计（对基线） | -6.5% | 0.0% | -11.3% | -3.3% |
| 四项全开，ms | 42.6 | 27.7 | 98.6 | 34.1 |
| 基线，ms | 45.5 | 27.7 | 111.1 | 35.3 |

Decode 的一步（ITL 中位）在六次里都是 25.7 到 25.9 ms（32K）和 26.4 到 26.7 ms（128K），各项的
变化在 0.2% 以内：四项都只动 prefill。

一个请求的 16384 个 token 的 prefill batch 的用时（server 日志，中位，ms）：

| | 32K / 1K / 0% | 128K / 1K / 0% | 四项全开比它少 |
|:---|---:|---:|:---|
| 四项全开 | 1713 | 1761 | |
| 关 MoE 行分片进阶 | 1877 | 1923 | 164，162 |
| 关预量化 | 1735 | 1779 | 22，18 |
| 关新 kernel | 1775 | 1813 | 62，52 |
| 关 `all_gatherv` | 1731 | 1761 | 18，0 |
| 基线 | 1945 | 1985 | 232，224 |

怎么读：

- **MoE 行分片进阶是最大的一项**：每个 batch 少约 163 ms（8.6%），其中预量化约 20 ms。它和
  上下文长度无关，省的是每个 token 在 92 个 MoE 层里的工作量和每层的一次 all-gather。
- **新 kernel** 每个 batch 少 52 到 62 ms。24 个 DSA 层各一次 16384 行的调用，一次少约 2 ms，
  和 13.2 节 trace 里的 2.88 ms 对 4.85 ms 对得上。它还去掉了计时阶段的现编：关掉它的那一次里，
  32K / 1K / 0% 有两次共 8.0 s 的停顿，整个 server 日志里是 79 行；冒烟测试开头的 `/health`
  正好撞上一次 4.8 s 的现编，超过 10 秒的超时，那一次的冒烟没有跑（之后的
  `check_prefill_decode.py` 和 logprob 正常）。四项全开的 server 日志里是 0 行。
- **预量化**的 +0.7% 和 +1.1% 只比两次启动之间的浮动大一点；它在 batch 时间上的 18 到 22 ms 和
  13.3 节 trace 里的 23 ms 相符。
- **`all_gatherv` 在端到端上量不出来**：+0.3% 和 +0.4% 在两次启动的浮动里，128K 的 batch 时间
  没有变。trace 级的数是每个 batch 约 8.8 ms（5.5 节）。
- **各项相加和合计对得上**：0% 缓存的两组，总吞吐相加是 8.9% 和 12.5%，对基线测到的是 7.6% 和
  12.4%；batch 时间相加是 244 和 214 ms，测到 232 和 224 ms。
- 90% 缓存的两组里 prefill 占的比例小：128K / 1K / 90% 合计 +3.6%，32K / 1K / 90% 的 ±1% 在
  浮动里（基线那次正好有一次停顿）。
- 两次启动之间的浮动约 0.4%，表里比它小的格子不算数。
- 启动到就绪：五次是 17 分 36 秒到 19 分 26 秒。

### 13.5 GPQA-Diamond 和输出的检查

官方 `run_gpqa.sh`（EvalScope，32 个并发，reasoning effort max，temperature 1.0，top-p 0.95）。
**这次提交的代码是 186 / 198，93.9%**（官方分数 94.2%，相当于 186.5 题）：干净环境、冷启动、GPQA 是
第一批请求，64 分 30 秒，1.32 M 个 token；没有 1 秒以上的现编，每个 prefill batch 都走新 kernel。
2026-12-09 以来完整的运行（另有一遍带诊断代码的是 185，没有列）：

| 代码 | 各遍的正确数 | 平均 |
|:---|:---|---:|
| 基线和更早的分支 | 187、185、188、185、188 | 186.6 |
| 四项优化，q 按 head 的 scale | 187 | |
| 四项优化，q 直接转 | 181、186、183、184、184、**186** | 184.0 |

- **平均低 2.6 题，原因没有查清，留到后面查。** 每一遍的回答都不同，任意两遍有 7 到 8 题对错不同，每遍
  的波动约 2 题，所以可能只是采样的波动；下面的数值检查也没有发现两版代码有差别。但按题号分开看，前 32 题
  没有低（29.4 对 29.8），低的 3.0 题都在其余 166 题里（157.2 对 154.2，p = 0.04；分段是看过数据之后做的，
  这个 p 偏乐观）。GPQA 只有前 32 题的那个 prefill batch 超过 4096 个 token，会走 MoE 的两项；
  `all_gatherv` 最多影响 1 题；FlyDSL 注意力每个 batch 都走。所以要先查 FlyDSL 注意力。
- **有一条回答陷入了死循环，和 kernel 无关。** 这次提交的那一遍里，第 147 题在第 10,895 个推理 token
  之后一直重复“ PtF?”，直到 131072 个 token 的上限，按错算；其余 197 条没有空回答、乱码、泄漏的特殊
  token 或重复。把题目和循环之前的推理原样喂给两个 server，只差 prefill 用 FlyDSL 还是 Triton：写过
  一次“PtF?”之后再写一次的概率都是 99.7%，采样 160 次里一直没出来的是 77% 和 73%。是模型自己的
  退化。

数值检查（自写脚本，诊断 server，暖缓存）：

| 检查 | 基线 | 四项优化 |
|:---|---:|---:|
| 15 道 GPQA 题单独做 prefill，24 个 DSA 层的每一行：注意力输出对精确 BF16 注意力的相对误差 | 4.35e-2 | 4.32e-2 |
| 同一批输入，输出在精确值方向上的增益减 1 | -1.68e-2 | -1.68e-2 |
| 198 条 GPQA prompt 逐条单独发，prompt 每个 token 的平均 logprob；差 +0.00019 ± 0.00027 | -0.30558 | -0.30539 |
| 同上，32 条一起发，四项都走到；差 -0.00057 ± 0.00036，每边只有一个 server | -0.30598 | -0.30655 |

- 前向本身每次不完全一样（BF16 的舍入加上路由专家累加的次序不固定）：同一条 prompt 在同一版代码上
  发两次，首 token 的 top-20 logprob 平均差 0.24；两版代码之间也是 0.24。40K 的 prompt 上，同一个
  server 的两次相同请求差 0.249 和 0.275，基线对四项全开是 0.270 和 0.284。
- 冷启动之后的第一批请求里，31 条合并成的那个 prefill batch 要等约 9 s，之后同样大小的 batch 约 1.1 s，
  所以这一遍的平均 TTFT 是 1.99 s；server 先跑过长 prompt 的话约 0.55 s。基线也是这样。

### 13.6 测试和限制

**测试**（单卡，新的空缓存）：

| 测试 | 结果 |
|:---|:---|
| AITER `op_tests/test_flydsl_sparse_mla_fp8raw.py` | 通过；含只有一个 key 的行逐位相同、两个 key 的权重正好 2/3 和 1/3、q 超出 FP8 范围时按 240 算 |
| AITER `op_tests/test_pyhip_moe_a8w4_gfx942.py` | 通过；预量化的调用和 BF16 的调用误差都是 0 |
| SGLang `test_triton_sparse_mla_hip.py::test_sparse_mla_prefill_gfx942` | 通过；最差的一行对 FP64 参考 4.3e-2（Triton 4.5e-2） |
| SGLang `test/registered/unit/layers/moe/test_aiter_runner.py` | 13 个通过 |

`shard_front` 和 `_forward_row_front` 由 gfx950 和 gfx942 共用，改动前后的等价性在 CPU 上用假的
collective 和假的 kernel 比过：中间张量、调用序列和输出全部一致。新 kernel 的开关，开和关都在 8 卡上
启动过。

**限制。**

- 只在 8 张 MI325X、TP8 上测过。MI300X 和 MI308X 走同一条代码路径，没有测。
- 这台机器跑不了 gfx950：gfx950 那条路径的等价性只有上面 CPU 上的证据。
- **Attention DCP。** 四项在 DCP 下都不走，或者退回原来的路径，不妨碍以后开 DCP；开了之后这
  几项的收益没有：
  - 新 kernel 的条件里有 `attn_dcp_size == 1`，DCP 下 prefill 留在 Triton。
  - MoE 的按行分片要求 attention TP 等于 TP，否则回到原来的流程；预量化在它的前段里，跟着
    不走。
  - Indexer 的 `all_gatherv` 需要 attention-TP 组有 PyNCCL；没有时行拆分整个不做（各 rank 各算
    全部的行）。上游 main 在 #51707 之后子组也有 PyNCCL。
- 新 kernel 只接最多 16 个 head、576 字节的原始 FP8 行；别的调用留在 Triton。
- 预量化只在专家是 pyhip 的布局（`AITER_USE_PYHIP_A8W4_MOE=1`）时生效；expert parallelism 不走。
- 消融的每个对照只跑了一次。
- 36 组和 DeepSWE 没有在这版代码上重跑；加上 DFLASH 之后重跑的在 14.6、14.7 和 15.3 节。

## 14. DFLASH：投机解码的使能和优化（2026-12-23）

第 13 节到 sglang `b571b9fd58` 和 AITER `da1db2c37` 为止。本节在它们之上打开 DFLASH 投机解码：
draft 模型 `RadixArk/Kimi-K3.1-Dflash2-Preview` 每步给出 4 个候选 token，target 用一次前向验证
5 行（当前 token 加 4 个候选），平均每步接受约 3 个 token。启动脚本默认打开，`DFLASH=0` 关掉，
关掉时的参数和环境变量与 `b571b9fd58` 的启动脚本逐项相同。

### 14.1 一步怎么跑，改了什么

```text
 一步 DFLASH（b 条请求；verify 是 b x 5 行。右边是 b = 1 时的耗时，合计 27.0 ms）

 draft：5 层 MLA，窗口 1024                                              2.05 ms
   读：每条请求自己的 KV ring，1030 行，窗口内 1023 个位置   [改动 1]
   出：4 个候选 token
        |
        |  当前 token + 4 个候选
        v
 target verify：93 层，一张 CUDA graph                                   23.9 ms
   KDA x 69：短卷积 + 递推，一次 HIP launch                  [改动 2]
             状态池不动，每个 token 的输入记进 ReplaySSM ring
   DSA x 24：Triton 的 split-K 稀疏注意力，和普通 decode 相同
   MoE x 92：pyhip 的 a8w4，按行数查调优表                   [改动 3]
        |
        |  b x 5 行 logits
        v
 temperature -> top-p（不排序）-> block verification：接受 n 个          1.0 ms
        |                                                    [改动 4]
        v
 commit：69 层的 KDA 状态各用前 n 个 token 的记录重放，一次 launch       （含在上一行）
```

| 改动 | 文件 | 省了什么 | 细节在 |
|:---|:---|:---|:---|
| 1. Draft 的 KV ring 在 gfx942 上可用 | sglang：`dflash_ring_window_rail.py`（新）、`dflash_draft_ring.py`、`triton_backend.py`、`arg_groups/fields/spec.py` | 每卡 2.1 GB 的 draft KV；KV 容量 +16.7%（并发上限 8 时量的） | 14.2 节 |
| 2. KDA 的 verify 合成一次 launch | sglang：`kda_verify_gfx950.py`、`kda_backend.py`、`kda_backend_hip.py`、`kimi_k3_hook.py` | 每层 27.7 → 12.6 us，5 行的一步少 1.09 ms | 14.3 节 |
| 3. 专家的调优表补上 verify 的行数 | pyhip：`a8w4_moe_tuned.csv` | 15 行的一步少 4.2 ms | 14.4 节 |
| 4. Top-p 不排序 | sglang：上游 #46808，原样 cherry-pick（`86da3e70f5`） | 5 行 808 → 62 us，一步少 0.75 ms | 14.4 节 |
| 5. 启动参数：间隔、显存比例、graph 档位、ReplaySSM 的长度 | 启动脚本 | 8 条 128K 的请求能同时解码 | 14.5 节 |

改动 1 到 4 合起来，单条请求的一步从 28.8 ms 到 27.0 ms，15 行的一步从 37.0 ms 到 31.5 ms（同一负载的两份
trace：输入 8K、输出 64）。

### 14.2 Draft 的 KV ring

Draft 只看最近 1023 个位置，可是不开 ring 时，target 的 KV cache 每存一个 token，draft 也要跟着存一行。
Ring 给每条请求固定的 1030 行（窗口的 1024 加 1，再加一个 block 的 5），位置绕回来覆盖旧的：

```text
 行号 = 1 + 请求槽位 x 1030 + 位置 % 1030        第 0 行只接没人读的写入

 例：请求槽位 2，已有 5000 个 token
 位置   3977 ... 4119 | 4120 ... 4999 | 5000 ... 5004
 行号   2948 ... 3090 | 2061 ... 2940 | 2941 ... 2945
        \______ 窗口，1023 个 _______/ \_ 这一步写的 5 个 _/
```

- **上游的情况**：读 ring 的 kernel 只有两类，CUDA 的 `trtllm_mla` / `cutedsl_mla`，和 gfx950 在 DCP 下的
  Triton 窗口 verify。gfx942 不开 DCP 时 draft 走通用的 Triton 注意力，它按一张 CSR 行号表取 key。
- **做法**：注意力 kernel 不动，加一个小的 Triton kernel 直接按上面的公式写这张表。一步一次 launch，5 层
  共用，约 0.01 ms。
- **顺带省掉两块 graph 里的缓冲**：draft 的每层都是滑窗，不再建整段上下文的索引流（并发上限 50 时每卡
  1.95 GiB）；draft 从不走 `forward_decode`，不再建它的 split-KV 中间缓冲（1.46 GiB）。两个数是按形状算的。
- **效果**（并发上限 8，同一份代码开和不开 ring）：KV 容量 794,624 → 927,680 个 token；draft 的 KV
  2.13 → 0.03 GB；接受长度 3.57 对 3.54，32K / 1K 的吞吐在两次运行的浮动里。
- 并发上限 50 时 ring 是 52,544 行，每卡 0.14 GB。
- Draft KV 用 FP8。换成 BF16 量过：接受长度差 0.01 到 0.04，在浮动里，ring 的显存翻倍，没有用。

### 14.3 KDA 的 verify：一次 launch，中间状态不存

- **原来的路径**：每层两个 Triton kernel，短卷积一个、递推一个。
- **现在**：gfx950 已有的 HIP kernel `kda_verify_gfx950` 把两步放在一次 launch 里，对 gfx942 放开，kernel 的
  源码没有改。名字沿用上游的。只在 MI325X 上测过。
- `kimi_k3_hook.py` 取上游 #52518 的写法：SM100 用 `nv_cutedsl`，其他平台用 `triton`，HIP kernel 从 `triton`
  这个后端里分出来。本分支的底没有 #52518，不改的话 gfx942 会被指到只有 CUDA 能跑的 `nv_cutedsl`。

单层的卷积加递推，graph 重放：

| Verify 的行数 | 两个 Triton kernel，us | 一个 HIP kernel，us | 69 层合计少，ms |
|---:|---:|---:|---:|
| 5 | 27.7 | 12.6 | 1.04 |
| 10 | 28.0 | 12.9 | 1.04 |
| 20 | 28.2 | 16.0 | 0.84 |
| 40 | 29.5 | 21.4 | 0.56 |
| 100 | 37.4 | 31.4 | 0.42 |
| 250 | 57.4 | 48.0 | 0.65 |

**回滚：`--enable-linear-replayssm-spec`。** Verify 一次推进 5 个 token，接受几个要到采样之后才知道，KDA 的
状态得能退回第 n 个 token。一个 head 的状态 S 是 128 x 128 的 FP32，64 KB：

```text
 存快照：  S0 -> S1 -> S2 -> S3 -> S4 -> S5     5 份状态都留着，接受 n 个就取 Sn
           每卡 12.9 GiB（50 条请求，按形状算）

 ReplaySSM：S0 -> (S1 ... S5 只在 kernel 里，算完就丢)
           每个 token 记更新用的四样：k、v（BF16）、g（FP32）、beta，1028 字节，是一份状态的 1/64
           接受 n 个：从 S0 起用前 n 条记录重做 n 次更新，得到 Sn，写回池里
```

重放是 69 层一次 launch：1 条请求 42 us，每多一条约加 30 us，4 条 135 us（trace 里一步最多到 4 条）。

### 14.4 专家的调优表和 top-p

- **专家的调优表**。Verify 的行数是 5 的倍数，再按 graph 的档位补齐；pyhip 的表里原来没有这些点。缺的影响
  在 13 到 16 行：最近的点是 16 行，单 kernel 的配置在那里只比双 kernel 快 0.4 us，在 server 里却慢
  一半。用 pyhip 自带的 tuner 补了 5 到 250 行（步长 5）和 13 到 16 行，合并后只有 13 到 16 行换了配置，
  都换成双 kernel。15 行的一步里专家从 11.75 ms 到 7.58 ms。
- **20 行的点没有并进去**：tuner 按冷缓存、eager 量，选了单 kernel；放进 graph 里一步要多 3.2 ms。
- **Top-p**。投机解码的采样要对每一行做 top-p，原来每步把 163,840 个概率整个排序。上游 #46808 改成在概率上
  二分找阈值，结果相同。我们原样 cherry-pick，没有改动。

| 行数 | 排序，us | 二分，us |
|---:|---:|---:|
| 5 | 808 | 62 |
| 40 | 973 | 139 |
| 250 | 3136 | 644 |

### 14.5 启动参数和显存

| 参数 | 从 → 到 | 为什么 |
|:---|:---|:---|
| `--speculative-dflash-block-size` | 5 | draft 的配置就是 5。官方 AMD 低延迟配方用 8，针对的是 1 到 4 条请求；verify 的行数是并发乘 block，我们按并发 8 部署 |
| `--prefill-decode-interval` | 16 → 5 | 它数的是 decode 的步数。DFLASH 一步约 3.1 个 token，16 步是 50 个 token，prefill 被推迟；5 步约 16 个，和不开 DFLASH 时的节奏一样 |
| `--linear-replayssm-cache-len` | 16 → 8 | KDA 只要求是 2 的幂、放得下 5 行。每卡 2.87 → 1.43 GB，换成约 9 万个 token 的 KV |
| `--mem-fraction-static` | 0.90 → 0.905 | 和上一项合起来，KV 从 92 万到 109 万个 token，8 条 128K 输入加 2K 输出的请求（1,064,960）能同时解码 |

不开 DFLASH 时这四项都不变。Interval 的取舍（2026-12-21 的诊断数据，暖缓存，KV 1,077,760；不开 DFLASH 的一行
是 13.4 节的“四项全开”）：

| | 32K / 1K / 0%：TTFT s，TPOT ms，输出 tok/s | 128K / 1K / 0%：同左 |
|:---|:---|:---|
| 不开 DFLASH，16 | 6.07，41.6，167.5 | 21.27，94.1，68.9 |
| DFLASH，16 | 7.93，28.8，215.2 | 78.49，36.0，68.7 |
| DFLASH，8 | 6.79，29.3，220.4 | 40.48，64.6，75.8 |
| DFLASH，5 | 5.53，30.6，218.0 | 23.62，79.5，77.6 |

- 128K / 0% 这一组的瓶颈是 prefill：一条请求要 8 个 16384 的 chunk。Interval 为 16 时 decode 变快的时间
  全花在排队等 prefill 上，吞吐没有变；5 把它换成吞吐，TTFT 接近不开 DFLASH，TPOT 仍然低一些。
- 32K 对 interval 不敏感。

显存（每卡，启动日志，GB 是 GiB）：

| 配置 | KV 的 token 数 | 启动完成时可用 |
|:---|---:|---:|
| 不开 DFLASH，0.90 | 1,221,568 | 24.2 |
| DFLASH，0.90，ReplaySSM 长度 16 | 920,384 | 21.1 |
| DFLASH，0.91，长度 16 | 1,077,760 | 18.6 |
| **DFLASH，0.905，长度 8（现在）** | **1,089,728** | **19.7** |

- DFLASH 比不开多占的：graph 3.6 GB（不开时 decode 的 graph 0.82 GB），draft 权重 1.76 GB，
  ReplaySSM 1.43 GB，卷积窗口 0.45 GB，ring 0.14 GB。
- 试过少录 graph 的档位（24 档减到 17 档）：只省 0.13 GB，大头由最大的一档决定，没有采用。

### 14.6 端到端：和不开 DFLASH 比

两边除了 DFLASH 是同一份代码（第 13 节的四项都开），干净环境、冷启动。不开的一边是 12-21 的消融里“全开”的
那次启动，开的一边是 12-23 的 36 组里相同的 4 组；都是官方 `run_perf.sh`，64 条请求、并发 8：

| | 输出 tok/s | TPOT 平均，ms | TPOT P90，ms | TTFT 平均，s | TTFT P90，s |
|:---|:---|:---|:---|:---|:---|
| 32K / 1K，0% | 167.5 → **221.4（+32%）** | 41.6 → 29.7 | 43.3 → 35.3 | 6.07 → 6.10 | 6.58 → 9.75 |
| 32K / 1K，90% | 276.6 → **476.0（+72%）** | 27.5 → 15.5 | 28.3 → 17.9 | 1.30 → 0.83 | 2.60 → 1.89 |
| 128K / 1K，0% | 68.9 → **77.8（+13%）** | 94.1 → 79.0 | 99.8 → 90.7 | 21.27 → 23.78 | 23.39 → 35.30 |
| 128K / 1K，90% | 222.8 → **333.6（+50%）** | 33.6 → 21.4 | 34.2 → 24.7 | 2.24 → 2.28 | 3.74 → 3.34 |

- **提升多少看 decode 占多少时间**：90% 缓存时大部分时间在 decode，提升大；128K / 0% 的时间大部分在 prefill，
  DFLASH 不改 prefill，只有 13%。
- **0% 缓存时 TTFT 的 P90 变差**，32K 多 3.2 s，128K 多 11.9 s。不开 DFLASH 时 8 条请求每步都是 1 个 token，
  结束的时刻均匀错开，新请求来时几乎不用排队；开了之后每条接受的长度不同，会有两条挨着结束，后来的那条要等
  前一条的 prefill 做完。Server 日志里，最初 8 条都进来之后，做 prefill 时还有请求在排队的 batch 从 0% 和
  3% 变成 23% 和 37%（32K 和 128K）。P95 和 P99 没有变差。
- **接受长度**：每个 verify 步提交的 token 数，含 target 自己的 1 个，block 5 时最多 5；按总 token 数除以
  总步数算。草稿接受率是（接受长度 - 1）/ 4。

  | 测试 | 接受长度 | 草稿接受率 |
  |:---|---:|---:|
  | 36 组性能测试 | 3.09（各组 2.97 到 3.20） | 52% |
  | GPQA-Diamond | 2.92 | 48% |
  | DeepSWE | 2.75 | 44% |

  Model card 上 block 5 的 GPQA，同样的算法是 2.96；它另列的 3.28 是按请求平均的。
- **显存**：36 组里最满的卡最低剩 2.52 GiB，128K / 512 / 0% 开头的一次一秒读数，紧邻的读数是 6.5 和 7.9；128K 的
  12 组多数时候在 8.6 GiB 左右，其余时间最低 6.0。没有 OOM。不开 DFLASH 时最低是 6.5 到 7.6 GiB，余量比那时少。
- 整个 36 组 4 小时 2 分，1 秒以上的现编是 0；和 12-15 的表的对比在 15.3 节。

### 14.7 GPQA-Diamond、DeepSWE、测试和限制

**GPQA-Diamond**（官方 `run_gpqa.sh`，干净环境、冷启动、第一批请求）：**186 / 198，93.9%**，和不开 DFLASH 时提交
的那一遍相同，在它六遍的 181 到 186 之内（13.5 节）。

| | 正确 | 平均延迟，s | TPOT 平均，ms | 每条请求，tok/s | 生成的 token | 用时 |
|:---|---:|---:|---:|---:|---:|:---|
| 不开 DFLASH（12-22） | 186 | 242.27 | 39.6 | 27.61 | 1.32 M | 64 分 30 秒 |
| DFLASH | 186 | 151.01 | 25.5 | 39.08 | 1.17 M | 27 分 23 秒 |

- 198 条回答都正常结束，没有空回答、泄漏的特殊 token、乱码或结尾的重复。
- 用时由最长的几条回答决定：不开 DFLASH 的那一遍有一条重复到 131,072 个 token 的上限（13.5 节），这一遍最长
  的是 90,540，所以用时的差别不能全算在 DFLASH 上；TPOT 不受影响。
- 关掉 FlyDSL 稀疏注意力（`SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL=0`），其余相同，12-24 再跑一遍也是
  186 / 198，TPOT 25.7 ms，接受长度 2.89；两遍有 10 题对错不同，各多对 5 题。一遍对一遍分不清 2 到 3 题的
  差别，所以 13.5 节的问题还没有答案。
- 平均 TTFT 是 2.6 s：冷启动之后的第一批 31 条等了约 14 s（不开 DFLASH 时约 10.6 s），之后的中位数是 0.39 s。

**DeepSWE**（官方 `run_deepswe.sh`，干净环境，同一份代码两遍）。EvalScope 只算有结果的任务；自己算的一列把没有
结果的任务算作不过，分母固定是 113。评测指南只写最新一遍的 EvalScope 报告，即 **75.9%**：

| | EvalScope 的报告 | 自己算，没有结果的算不过 |
|:---|---:|---:|
| 12-23，加 12-24 补跑的 5 个 | 84 / 113，74.3% | 84 / 113，74.3% |
| **12-25** | **85 / 112，75.9%** | 85 / 113，75.2% |

- 12-23 的一遍，8 个任务并行，4 小时 27 分：108 个有结果，过 79 个（73.2%）；另外 5 个拉镜像时被仓库限流，没有结果。
- 12-24 补跑这 5 个：同一份代码，重新干净安装、冷启动，镜像先拉好，5 个并行，20 分钟，5 个都过。用的是 EvalScope
  的 `--use-cache`，只跑没有结果的任务，总分由它算。DeepSWE 论文的做法是这类错误不重新采样、从分子分母里都
  去掉，按那个口径是 79 / 108。
- 12-25 的一遍：重新干净安装、冷启动，镜像提前拉，5 小时 14 分，112 个有结果，过 85 个。没有结果的一个
  （`koota-query-predicates`）是模型的补丁让隐藏测试停不下来，两次都到 30 分钟的上限；12-12 那一遍这个任务也是这样
  超时的。

对照 12-14 的那一遍（第 12 节的代码，没有第 13 节的四项优化和 DFLASH）。第三行起都只算 12-14 有结果的 110 个任务：

| | 12-14 | 12-23 和补跑 | 12-25 |
|:---|---:|---:|---:|
| EvalScope 的报告：通过 / 有结果的任务 | 86 / 110，78.2% | 84 / 113，74.3% | 85 / 112，75.9% |
| 自己算：通过 / 全部 113 个 | 86 / 113，76.1% | 84 / 113，74.3% | 85 / 113，75.2% |
| 这 110 个任务，通过（12-25 没有结果的一个算不过） | 86 | 81 | 83 |
| Agent 的步数，合计 | 5742 | 5887 | 5994 |
| 每步输出的 token，平均 / 中位 | 917 / 342 | 893 / 334 | 891 / 331 |
| 返回非 0 的命令数 / 步数 | 18.6% | 17.5% | 17.4% |
| 命中缓存的 prompt token / 全部 prompt token | 98.0% | 98.0% | 98.0% |
| Agent 的用时，每个任务的中位数 | 1585 s | 908 s | 938 s |

- **12-23 比 12-14 低 4 个点（EvalScope 的分数），单看这两遍不能算显著。** 110 个任务里 16 个从过变不过，11 个从不过变过
  （双侧符号检验 p = 0.44）。但是把 12-12 的一遍也放进来（那一遍的分数不作数，宿主机的两个上限让 3 个任务
  失败），三遍里恰有一遍和另两遍不同的 34 个任务中，有 19 个是这一遍，按随机应当是 11 个左右
  （p = 0.006）：这一遍和前两遍的差别比前两遍之间大。
- **12-24 的排查没有找到变差的证据**（诊断，沿用已装的环境和 kernel 缓存）：
  - 三遍结果不一致的 34 个任务重跑。现在的代码过 24 和 28 个；关掉 DFLASH、FlyDSL 稀疏注意力和 MoE SP 的两个
    开关，过 22 个；前三遍（12-12、12-14、12-23）是 20、23、18 个。六遍合起来，现在的代码平均多过 1.7 +- 2.3 个。
  - 用现在的 server 给三遍的输出逐 token 打分（每遍 500 万个以上），唯一测得出的差别是 top-p 边界上概率并列的
    token：不开 DFLASH 时 PyTorch 采样器只留排在前面的，DFLASH 和 FlashInfer 一样全留。平均 logprob 差
    0.0013，约等于 top_p 从 0.95 变成 0.9504。扣掉它，剩 -0.0001 +- 0.0003。
- **12-23 的反常不像是代码引起的。** 110 个任务里结果不同的个数：12-23 对 12-25（同一份代码）30 个，是所有组合里最多的；
  12-23 对 12-12、12-14 是 26、27 个；12-25 对它们是 20、17 个，和两遍旧代码之间的 15 个接近。四遍（12-12、12-14、
  12-23、12-25）在这 110 个任务上过 83、86、81、83 个，单遍的标准差约 3.4 个。没有找到精度回退。
- **没有看到输出损坏**：上表的行为指标几遍几乎相同，没有乱码、泄漏的特殊 token 或重复；变成不过的 16 个里
  14 个是只差少数几个隐藏测试（按测试算的通过率 95% 以上）。
- DeepSWE 和 GPQA 的主要差别是多轮、长上下文、几乎每一步都从前缀缓存的 KDA 状态接着算。直接查这条路径的
  `utils/check_prefill_decode.py` 12-24 用现在的参数和代码补跑过（暖缓存，32 条 prompt，各生成 512 个 token），
  平均 KL：

  | | 不用缓存 | prefill 缓存命中 | decode 缓存命中 |
  |:---|---:|---:|---:|
  | 不开 DFLASH，第一遍 | 1.5e-3 | 1.9e-3 | 1.0e-3 |
  | 不开 DFLASH，第二遍 | 1.6e-3 | 1.6e-3 | 1.0e-3 |
  | DFLASH，一遍 | 1.6e-3 | 1.7e-3 | 2.3e-3 |

  前两种模式没有差别。**Decode 缓存命中在 DFLASH 下有一条 prompt 的 KL 是 3.0e-2**，不开时最大是 4.9e-3；
  去掉这一条，平均是 1.4e-3。后来查过，是 prefill 自己的噪声：同一段文本不用缓存 prefill 两次，单条 prompt
  的 KL 最高也有 4.8e-2。
- KV 用量最高 83%，最满的卡最低剩 6.53 GiB；没有报错、OOM 或 1 秒以上的现编。12-25 是 90% 和 8.65 GiB，没有报错或
  OOM；开始约两分钟后每张卡现编了一次 `_small_copy_kernel`，1.4 到 1.7 秒。

**多模态**：`test_multimodal.py` 12-24 在 DFLASH 的 server 上（干净环境、冷启动、第一批请求）5 / 5 通过。

**单元测试**（CPU）：ring、KDA 的分派、`kimi_k3_hook` 和启动参数的用例全部通过。Ring 的行号 kernel 和 KDA
verify 的 kernel 测试是 12-19 在 GPU 上跑过的，之后代码只整理过，没有在 GPU 上重跑这两个测试；整理后的
代码在 server 里跑过上面的 GPQA、36 组和 DeepSWE。

**限制。**

- 只在 8 张 MI325X、TP8 上测过。
- `frequency_penalty`、`presence_penalty`、`repetition_penalty` 在 DFLASH 下不起作用，`min_tokens` 只管第一个
  token。上游 main 的 #47020 和 #51788 修了，本分支没有取；我们的测试不用这几个参数。
- gfx942 上 DFLASH 和 attention DCP 不能同时开，这次改动之前就是这样：verify 的分片索引和 draft 在 DCP 下的
  滑窗读取，上游只有 gfx950 的实现。Ring 在 gfx942 上只接受不开 DCP；KDA verify 和调优表与 DCP 无关，以后开
  DCP 时可以直接用。
- 没有改的部分：target verify 的 DSA 层仍是 Triton 的 split-K kernel，draft 的注意力是通用的 Triton
  kernel，没有做成一个 kernel。

## 15. 总结：第 12 节之后的优化、各自的收益、36 组的增量对比（2026-12-23）

基线是第 12 节结束时的代码 `ab77bae630` 和它的 36 组表（12-15 测的，12.3 节）。这一节只算之后新增的部分：
四项 prefill 优化（第 13 节）和 DFLASH（第 14 节）。

### 15.1 做了什么

| 阶段 | 优化 | 做法 | 提交 | 详见 |
|:---|:---|:---|:---|:---|
| Prefill | MoE 行分片进阶 | 前段（router 和专家的输入投影）也按行算，输出留在本行到下一层读完 | `b571b9fd58` | 7.3 节 |
| Prefill | 预量化后再汇集 | 专家的输入先量化成 FP8 再 all-gather，字节数约减半 | `b571b9fd58`，AITER `da1db2c37` | 13.3 节 |
| Prefill | Indexer 的汇集用 `all_gatherv` | 各 rank 只送自己的行，不补齐 | `b571b9fd58` | 5.5 节 |
| Prefill | 稀疏注意力的 FlyDSL kernel | 24 个 DSA 层的 prefill 换成 AITER 里新写的 kernel | `b571b9fd58`，AITER `da1db2c37` | 13.2 节 |
| 投机解码 | DFLASH，block 5 | 每步验证 5 行，平均接受约 3 个 token | 本次提交 | 14.1 节 |
| 投机解码 | Draft 的 KV ring | draft 每条请求只留一个窗口的 KV | 本次提交 | 14.2 节 |
| 投机解码 | KDA 的 verify 合成一次 launch | gfx950 的 HIP kernel 对 gfx942 放开 | 本次提交 | 14.3 节 |
| 投机解码 | 专家的调优表补上 verify 的行数 | 13 到 16 行换成双 kernel 的配置 | pyhip 本次提交 | 14.4 节 |
| 投机解码 | Top-p 不排序 | 上游 #46808，在概率上二分找阈值 | `86da3e70f5` | 14.4 节 |
| 投机解码 | 启动参数 | Interval 5，ReplaySSM 长度 8，显存比例 0.905 | 本次提交 | 14.5 节 |

### 15.2 每一项的收益

总吞吐，四组都是 64 个请求、并发 8，干净环境的首次启动，扣掉现编的停顿。四项 prefill 优化是全开相对于只关这
一项（没有 DFLASH）；DFLASH 是在四项全开之上再打开它：

| 优化 | 32K / 1K / 0% | 32K / 1K / 90% | 128K / 1K / 0% | 128K / 1K / 90% | 出处 |
|:---|---:|---:|---:|---:|:---|
| MoE 行分片进阶 | +5.8% | +0.3% | +9.0% | +2.8% | 13.4 节 |
| 其中：预量化 | +0.7% | -0.1% | +1.1% | +0.1% | 13.4 节 |
| 稀疏注意力的 FlyDSL kernel | +2.8% | +0.4% | +3.1% | +0.6% | 13.4 节 |
| Indexer 的 `all_gatherv` | +0.3% | +0.1% | +0.4% | -0.1% | 13.4 节 |
| **四项 prefill 优化合计，对基线** | **+7.6%** | **-1.2%** | **+12.4%** | **+3.6%** | 13.4 节 |
| **DFLASH，14.1 节的各项合计** | **+32.2%** | **+72.1%** | **+12.9%** | **+49.7%** | 14.6 节 |
| **两段连乘，对基线** | **+42%** | **+70%** | **+27%** | **+55%** | |

“其中”的一行已经含在上一行里，不能再加。32K / 1K / 90% 的 -1.2% 在浮动里（13.4 节）。

DFLASH 内部的几项没有逐项关掉跑，只有 kernel 和一步的读数（14.2 到 14.4 节）：

| 优化 | 读数 |
|:---|:---|
| Draft 的 KV ring | KV 容量 794,624 → 927,680 个 token（并发上限 8） |
| KDA 的 verify | 每层 27.7 → 12.6 us，5 行的一步少 1.09 ms |
| 专家的调优表 | 15 行的一步少 4.2 ms；13 到 16 行以外不变 |
| Top-p 不排序 | 5 行 808 → 62 us，一步少 0.75 ms |
| 合起来 | 5 行的一步 28.8 → 27.0 ms，15 行 37.0 → 31.5 ms |

### 15.3 36 组：12-23 的表对 12-15 的表

每格是评测指南现在的表里的数（12-23 测的），括号里是它相对 12-15 的表（12.3 节）里同一格的变化。

| ISL/OSL | 缓存 | TTFT 平均，s | TTFT P90，s | TPOT 平均，ms | TPOT P90，ms | TPOT P99，ms | 输出 tok/s | 总 tok/s |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K/512 | 0% | 6.28（-9.6%） | 10.28（+34.4%） | 48.4（-22.9%） | 59.5（-11.1%） | 67.4（-0.3%） | 130.7（+25.6%） | 8514.8（+25.5%） |
| 32K/512 | 30% | 3.91（-16.8%） | 7.22（+32.0%） | 36.0（-30.4%） | 42.4（-21.6%） | 49.1（-11.2%） | 180.6（+38.2%） | 11768.3（+38.2%） |
| 32K/512 | 60% | 2.18（-0.9%） | 4.07（+21.1%） | 26.8（-35.1%） | 32.5（-23.9%） | 37.1（-13.3%） | 254.8（+46.0%） | 16608.0（+46.0%） |
| 32K/512 | 90% | 0.86（-35.8%） | 1.88（-25.1%） | 18.0（-38.6%） | 21.6（-30.1%） | 23.9（-23.2%） | 395.7（+59.5%） | 25790.5（+59.5%） |
| 32K/1K | 0% | 6.10（-12.0%） | 9.75（+6.3%） | 29.7（-34.1%） | 35.3（-28.3%） | 44.7（-11.7%） | 221.4（+44.3%） | 7326.6（+44.4%） |
| 32K/1K | 30% | 3.55（-22.7%） | 4.33（-20.3%） | 25.3（-34.8%） | 29.8（-25.3%） | 34.9（-13.0%） | 274.4（+49.1%） | 9077.9（+49.1%） |
| 32K/1K | 60% | 1.96（-10.1%） | 2.93（-10.9%） | 20.1（-40.2%） | 23.1（-32.7%） | 25.5（-25.9%） | 359.2（+61.0%） | 11885.2（+61.0%） |
| 32K/1K | 90% | 0.83（-36.6%） | 1.89（-25.9%） | 15.5（-43.8%） | 17.9（-37.0%） | 19.6（-31.0%） | 476.0（+72.5%） | 15750.2（+72.6%） |
| 32K/2K | 0% | 5.16（-26.7%） | 7.34（-28.5%） | 22.7（-36.1%） | 26.9（-26.5%） | 32.4（-15.0%） | 310.2（+51.6%） | 5286.3（+51.6%） |
| 32K/2K | 30% | 3.68（-21.2%） | 7.15（+31.0%） | 19.9（-38.6%） | 23.5（-29.2%） | 29.8（-10.5%） | 355.4（+54.4%） | 6057.0（+54.4%） |
| 32K/2K | 60% | 1.93（-11.9%） | 3.47（+3.9%） | 16.9（-43.3%） | 19.6（-35.1%） | 21.8（-27.8%） | 434.6（+67.8%） | 7407.2（+67.8%） |
| 32K/2K | 90% | 0.75（-43.2%） | 1.81（-33.9%） | 14.6（-45.5%） | 16.1（-41.0%） | 17.7（-35.2%） | 524.6（+80.2%） | 8941.4（+80.2%） |
| 64K/512 | 0% | 13.15（+4.1%） | 17.71（+20.9%） | 74.8（-28.1%） | 89.0（-22.5%） | 95.2（-19.0%） | 79.2（+28.4%） | 10229.6（+28.4%） |
| 64K/512 | 30% | 8.03（+2.3%） | 13.52（+35.5%） | 58.4（-27.9%） | 67.7（-20.4%） | 73.5（-13.7%） | 107.0（+29.9%） | 13823.8（+30.0%） |
| 64K/512 | 60% | 4.34（-10.0%） | 7.42（-0.3%） | 40.9（-28.5%） | 49.8（-17.3%） | 57.0（-5.3%） | 160.3（+34.5%） | 20701.4（+34.5%） |
| 64K/512 | 90% | 1.46（-16.6%） | 2.43（-22.6%） | 20.7（-38.4%） | 24.6（-29.9%） | 28.0（-20.2%） | 331.6（+54.8%） | 42836.9（+54.8%） |
| 64K/1K | 0% | 11.03（-12.0%） | 13.68（-10.7%） | 46.9（-28.1%） | 54.5（-20.7%） | 59.0（-17.6%） | 137.7（+34.5%） | 8959.8（+34.4%） |
| 64K/1K | 30% | 7.73（0.0%） | 13.01（+35.2%） | 36.4（-32.0%） | 43.9（-21.0%） | 48.9（-12.2%） | 180.6（+38.8%） | 11754.0（+38.8%） |
| 64K/1K | 60% | 4.46（-8.6%） | 6.17（-9.8%） | 26.9（-35.3%） | 32.0（-25.9%） | 33.1（-23.4%） | 252.5（+47.2%） | 16432.4（+47.2%） |
| 64K/1K | 90% | 1.23（-28.5%） | 2.33（-25.6%） | 17.3（-42.1%） | 19.9（-35.2%） | 22.1（-28.0%） | 421.3（+66.9%） | 27419.4（+66.9%） |
| 64K/2K | 0% | 10.78（-14.6%） | 17.69（+20.6%） | 30.8（-32.6%） | 35.2（-27.3%） | 40.7（-16.9%） | 219.2（+42.8%） | 7243.0（+42.8%） |
| 64K/2K | 30% | 6.76（-12.8%） | 8.84（-9.1%） | 25.9（-35.1%） | 29.7（-27.4%） | 39.8（-2.7%） | 268.4（+47.1%） | 8868.5（+47.2%） |
| 64K/2K | 60% | 4.08（-16.0%） | 6.91（+2.2%） | 21.0（-38.1%） | 24.2（-30.3%） | 28.5（-17.9%） | 339.7（+54.6%） | 11225.6（+54.6%） |
| 64K/2K | 90% | 1.21（-28.4%） | 2.21（-35.9%） | 15.6（-44.3%） | 17.3（-39.3%） | 19.1（-33.0%） | 478.6（+73.0%） | 15814.0（+73.0%） |
| 128K/512 | 0% | 48.12（-24.8%） | 55.08（-13.5%） | 96.1（-15.6%） | 111.6（-5.3%） | 123.8（+4.9%） | 41.5（+26.1%） | 10662.5（+26.1%） |
| 128K/512 | 30% | 21.61（-27.8%） | 25.43（-8.2%） | 95.3（-18.3%） | 113.8（-6.7%） | 121.5（-0.4%） | 57.7（+27.7%） | 14846.1（+27.8%） |
| 128K/512 | 60% | 9.90（-4.5%） | 14.23（+19.2%） | 66.9（-25.1%） | 79.8（-15.3%） | 87.5（-8.4%） | 92.1（+27.2%） | 23689.9（+27.2%） |
| 128K/512 | 90% | 2.76（+11.7%） | 6.14（+52.7%） | 27.9（-34.8%） | 34.9（-21.0%） | 38.3（-13.5%） | 235.9（+41.1%） | 60661.1（+41.1%） |
| 128K/1K | 0% | 23.78（-0.2%） | 35.30（+34.8%） | 79.0（-25.1%） | 90.7（-19.1%） | 98.1（-12.6%） | 77.8（+26.5%） | 10048.6（+26.5%） |
| 128K/1K | 30% | 16.19（-0.4%） | 25.15（+31.6%） | 59.9（-27.1%） | 68.8（-20.6%） | 75.6（-12.8%） | 104.7（+29.6%） | 13514.2（+29.5%） |
| 128K/1K | 60% | 10.01（-3.4%） | 16.26（+36.6%） | 40.5（-30.2%） | 50.0（-18.4%） | 54.1（-12.0%） | 158.3（+35.9%） | 20439.0（+35.9%） |
| 128K/1K | 90% | 2.28（-6.6%） | 3.34（-11.9%） | 21.4（-38.2%） | 24.7（-30.0%） | 27.8（-21.5%） | 333.6（+54.7%） | 43060.7（+54.7%） |
| 128K/2K | 0% | 21.59（-10.1%） | 29.67（+10.3%） | 48.5（-26.7%） | 58.2（-16.4%） | 74.3（+6.6%） | 133.7（+31.3%） | 8698.4（+31.3%） |
| 128K/2K | 30% | 14.33（-11.2%） | 22.79（+14.6%） | 38.8（-28.8%） | 45.3（-20.1%） | 56.6（-0.2%） | 172.5（+35.5%） | 11223.0（+35.5%） |
| 128K/2K | 60% | 9.07（-12.2%） | 15.13（+28.5%） | 28.4（-33.0%） | 33.6（-23.6%） | 41.1（-7.0%） | 241.5（+43.9%） | 15709.7（+43.9%） |
| 128K/2K | 90% | 2.17（-11.8%） | 3.24（-17.6%） | 18.1（-40.8%） | 20.2（-34.8%） | 26.5（-14.5%） | 399.2（+59.0%） | 25966.7（+59.0%） |

汇总：

| | TTFT 平均 | TTFT P90 | TPOT 平均 | TPOT P90 | TPOT P99 | 总 tok/s |
|:---|---:|---:|---:|---:|---:|---:|
| 36 组的平均 | -13.6% | +4.5% | -33.3% | -24.7% | -14.4% | +45.6% |
| 32K 的 12 组 | -20.6% | -1.3% | -36.9% | -28.5% | -18.2% | +54.2% |
| 64K 的 12 组 | -11.8% | 0.0% | -34.2% | -26.4% | -17.5% | +46.0% |
| 128K 的 12 组 | -8.4% | +14.8% | -28.6% | -19.3% | -7.6% | +36.5% |
| 0% 缓存的 9 组 | -11.8% | +8.3% | -27.7% | -19.7% | -9.1% | +34.6% |
| 30% 缓存的 9 组 | -12.3% | +15.8% | -30.3% | -21.4% | -8.5% | +38.9% |
| 60% 缓存的 9 组 | -8.6% | +10.1% | -34.3% | -24.7% | -15.7% | +46.5% |
| 90% 缓存的 9 组 | -21.7% | -16.2% | -40.7% | -33.2% | -24.5% | +62.4% |
| 变化最大的一组 | -43.2% | -35.9% | -45.5% | -41.0% | -35.2% | +80.2% |
| 变化最小的一组 | +11.7% | +52.7% | -15.6% | -5.3% | +6.6% | +25.5% |

怎么读：

- **四项 prefill 优化和 DFLASH 互补**：前者省 prefill，缓存命中越低越有用；后者省 decode，命中越高越有用。所以
  15.2 节里 0% 缓存的两组两段都有贡献，90% 的两组几乎都来自 DFLASH。
- **合起来是缓存命中越高、输入越短，提升越大**：总吞吐从 0% 缓存的 +34.6% 到 90% 的 +62.4%，从 128K 的 +36.5%
  到 32K 的 +54.2%。
- **TTFT 平均降 13.6%，但 P90 平均升 4.5%**：36 组里 P90 有 19 组变差，除了 128K / 512 / 90%（4.02 → 6.14 s，
  +52.7%）都是 0% 到 60% 缓存的组。原因是 DFLASH 让请求结束得不再均匀，后来的请求要排队（14.6 节）。
- **参考线**（TPOT 平均 50 ms、P90 70 ms，不是最终的）：平均超过的从 15 组减到 7 组，P90 超过的从 7 组减到
  5 组，都是 64K 和 128K 里输出短、缓存命中低的组。
- 36 组没有在“只有四项 prefill 优化”的代码上跑过，所以 15.3 节的表分不出两段，要分开看 15.2 节的 4 组。那 4 组的
  基线是同一份代码 12-14 的一次启动（10.6 节），和 12-15 的表不是同一次，两边的百分比因此差 0.4 到 2.6 个点。
- 两张表都是官方 `run_perf.sh`，负载定义没有变。12-15 的表分三次启动，有 5 组（32K / 1K、32K / 2K、64K 的三种
  输出，都是 0% 缓存）带着 4 到 5 s 的现编停顿，这 5 组的提升因此高估约 1 个点；12-23 的表是一次启动，没有停顿。
- 加上第 12 节，对最初的 `22df28ea35` 累计是：总吞吐 +67.6%，TTFT 平均 -30.4%，TPOT 平均 -42.1%（36 组的平均）。
- 逐格的变化是拿两张表算的，脚本不在仓库里。

## 附录 A：server 里的 kernel 比单独跑慢的原因：功耗上限下的降频和负载的轻重交替（2026-12-15 的诊断）

11.4 节拿 server 的 trace 核对 FlashKDA 的 bench 时发现：16384-token 的 batch 上，server 里
每层比单卡单独跑慢 36%。本附录是追查的做法和结果。它讲的是平台的行为，这台机器上所有“单独跑
一个 kernel”得到的数字都要带着它读，不只是 KDA。

怎么测的：

- server 上的负载用评测指南的官方脚本（`run_perf.sh`、`run_profile.sh`）发。诊断用的 server 是
  暖缓存启动的（kernel 缓存是之前的运行留下的），它的数字不进 36 组的正式数据。
- 单卡的 bench、时钟采样、trace 的拆分和对齐都是自写脚本（A.9），不是官方工具。
- 全程只读 GPU 的时钟和功耗（hwmon 和 `amd-smi metric`），没有改任何功耗设置。
- `numa_balancing` 是 0；单卡的 bench 都跑在没有 server 的时候。

### A.1 结论

- **36% = 约 25% + 约 9%，都来自平台的功耗管理，和 kernel 的代码无关。** server 和 bench 跑的
  是同一份编译产物；同一份二进制，只换层间的负载，FlashKDA 每层就在 650 到 950 us 之间变。
- **第一部分：功耗上限下的降频（约 +25%）。** MI325X 每卡的功耗上限是 1000 W，已经是能设的
  最大值。负载一重，固件就把 GFX 时钟从 2100 MHz 往下压，压到多少取决于跑的是什么 kernel：
  只跑 KDA 时约 1920 MHz，层间插上 GEMM 之后约 1530 MHz。同样的 KDA kernel 从 653.5 us 变成
  803 到 816 us / 层调用。
- **第二部分：负载轻重交替时时钟的起伏（server 里约 +9%）。** server 的一个 KDA 层约 14 ms，
  其中约 23% 的时间是 NCCL 的 kernel 在等对端，这段时间大部分 CU 闲着。固件调时钟的反应在
  毫秒级、有过冲：轻的那一段时钟升上去，重负载回来时被压到稳态以下，重 kernel 总落在低的那
  一段。
- **sysfs 上报的 sclk 是时间平均。** prefill 时读到 1587 到 1603 MHz，按耗时反推，KDA 实际
  拿到的大约是 1400 MHz。
- **GEMM 同样受影响**（单机复现里平均慢 10% 到 16%），这不是 KDA 特有的问题。端到端的数
  （TTFT、TPOT、吞吐）本来就是在这个条件下测的，不受这个结论影响；受影响的是单独跑 kernel
  得到的绝对值怎么读（A.7）。
- 固件内部怎么调（按什么窗口、什么阈值）看不到，以上是从外部量到的行为。

### A.2 现象

用最终代码起 server，官方 `run_profile.sh` 录两个 32K 请求。rank 0 的 trace 里 FlashKDA 的
kernel 是 `_flash_kda_prepare_kernel`、`_flash_kda_segment_kernel`（每层 3 次 launch）和
`_flash_kda_seg_scan_kernel`。取 prepare 的 grid 是 `[512,12]` 的 345 次层调用（16384 token
左右的 batch），按层求和：

| 来源 | FlashKDA，us / 层调用 |
|:---|---:|
| 单卡单独跑（稳态，A.3） | 653.5 |
| server，四份 trace（刚启动的、跑了 20 多分钟的、只录 GPU 事件的、带 3 ms 时钟采样的） | 885 到 894 |

- 四份 trace 一样，所以不是预热，不是 profiler 的开销，也不是采样的影响。
- 不是整体平移（前三份 trace）：每次层调用的合计，最快的是 814 到 820 us，和带负载的 bench
  一样；中位 877 到 880，p90 908 到 991，最大 1148 到 1170。一个 forward 的第一层最慢（平均
  1059 us）。
- 小 batch（407 token）只慢约一成。
- 12-10 的 trace 里旧的 `chunk_kda` 也是这样：server 里 1910 us / 层，单独跑 1505 us
  （1.27 倍）。

### A.3 稳态的单卡 bench：时钟落在哪里取决于跑的是什么

自写脚本 `bench_steady.py`：同一个 case（1 条 16384 token，4 套输入轮换，69 层的状态池逐层
轮换）在一次运行里不间断地跑，一个只录 GPU 事件的 profiler 会话覆盖全程；kernel 的设备时间按
开跑后的时间分桶，和同一时间段的时钟、功耗、结温对在一起，取时钟稳定之后的后半段。kernel
一个接一个（GPU 占用率 1.000）。us / 层调用：

| 条件 | 时长 | 上报的 sclk | 每卡功耗 | 结温 | FlashKDA | 对单独跑 |
|:---|---:|---:|---:|---:|---:|---:|
| 单卡，只跑 KDA | 31 s | 1920 MHz | 1000 W | 65 °C | 653.5 | — |
| 8 张卡同时，只跑 KDA | 31 s | 约 1900 MHz | 1000 W | 80 °C | 652 到 669（平均 659） | +0.8% |
| 单卡，层间插 8 个 GEMM（约 16 ms） | 169 s | 1531 到 1543 MHz | 1000 W | 70 °C | 803 到 808 | +23% 到 +24% |
| 8 张卡同时，层间插 8 个 GEMM | 169 s | 约 1520 MHz | 约 1000 W | 85 °C | 809 到 825（平均 816） | +24.8% |

- 时钟在 0.75 秒内落到位，之后只随升温缓慢下降（单卡只跑 KDA 30 秒内 +0.8%，8 卡带负载
  160 秒内 +2.7%）。“bench 时间太短、频率没稳就记了数”不是原因：之前短窗口的数和稳态差不到
  1%。
- 只跑 KDA、GPU 占满时它自己就顶到 1000 W，时钟约 1920 MHz；把时钟压到约 1530 MHz 的是 GEMM
  这类更耗电的 kernel。**同在 1000 W 的上限下，时钟落在哪里取决于跑的是什么。**
- 稳态满载时 FlashKDA 的 5 次 launch 随时钟的变化接近一致（1.22 到 1.27 倍）。
- 8 张卡同时跑和单卡一样（各卡的均值相差 2.5% 以内）。

### A.4 server 里各阶段的频率

诊断启动（暖缓存）。官方 `run_perf.sh` 跑 32K/512 的 0% 和 90% cache（各 64 个请求、并发 8）
和 64K/512 的 0% cache（只发 16 个请求），再用 `run_profile.sh --profile-activities GPU` 录
一份 trace。自写的 `clock_sampler.py` 每 20 ms 读一遍 8 张卡的 hwmon（profile 期间每 3 ms），
每个阶段的边界存一份 `amd-smi metric -g 0 -v`。带着采样跑的两组 32K 和干净环境的正式数据
一样（0% cache：TTFT 6.94 对 6.95 s，TPOT 62.8 对 62.8 ms；90% cache：TTFT 1.38 对 1.34 s，
TPOT 29.3 对 29.3 ms），采样没有改变结果。

8 张卡一致（各卡的平均 sclk 相差 1.2% 以内）：

| 阶段 | sclk | mclk 读数 | 每卡功耗 |
|:---|---:|---:|---:|
| 空载 | 2104 MHz，或约 132 MHz 的睡眠档 | 900 MHz | 135 到 167 W |
| 只有 prefill 的秒 | 1587 到 1603 MHz | 1359 到 1383 MHz | 917 到 945 W |
| 只有 decode 的秒（并发 8） | 2010 到 2017 MHz | 1500 MHz | 799 到 806 W |
| prefill 和 decode 交替的秒 | 1630 到 1775 MHz（两个台阶的时间平均） | 1375 到 1437 MHz | 836 到 930 W |

各 case 的采样落在哪个台阶：

| case | prefill 台阶（1500 到 1700 MHz） | decode 台阶（1900 到 2100 MHz） | 全程平均 sclk / 功耗 | 结温最高 |
|:---|:---|:---|---:|---:|
| 32K/512，0% cache | 56.1% 的采样（平均 1596 MHz，944 W） | 33.1%（1989 MHz，802 W） | 1716 MHz / 872 W | 76 °C |
| 32K/512，90% cache | 7.9%（1615 MHz，943 W） | 70.0%（2002 MHz，800 W） | 1786 MHz / 768 W | 73 °C |
| 64K/512，0% cache（16 个请求） | 62.6%（1593 MHz，945 W） | 23.3%（1998 MHz，770 W） | 1652 MHz / 855 W | 76 °C |

- prefill 时是 1587 到 1603 MHz，32K 和 64K 一样。90% cache 那组 prefill 的 batch 小（每条约
  3.3K token），另有 8.3% 的采样在 1752 MHz、962 W。decode 时约 2010 MHz、约 800 W，不受功耗
  限制。
- `amd-smi` 的计数（GPU 0，1 ms 一格）：空载 20 秒里处在功耗限制（PPT）状态的时间是 0；两组
  32K 的 507 秒里是 203 秒（40.0%）；64K 的 185 秒里是 105 秒（56.9%），和落在 prefill 台阶上
  的时间大致对得上。也就是 **prefill 基本全程处在功耗限制状态，尽管读到的平均功耗只有 917 到
  945 W**。温度类的计数（PROCHOT、socket、VR、HBM）在这几段里全是 0（GPU 0 的快照）；8 张卡
  自驱动加载以来 PPT 累计 13.5 到 26 小时。8 张卡的温度类累计值在 12:37 的快照里除了
  GPU 1 的 socket 一项是 1（1 ms 一格，也就是累计 1 ms）之外都是 0，之后 4 小时的全量运行
  里都没有再动（A.10）。
- 把 3 ms 的采样和 trace 里的 kernel 对齐（自写 `align.py`；trace 的墙上时间是
  `baseTimeNanoseconds` 加 `ts`）：采样那一刻 rank 0 在跑 GEMM、NCCL、MoE、KDA 时，sclk 的平均
  都在 1605 到 1617 MHz，功耗 911 到 921 W；按“距上一次 prepare 多少毫秒”分档也一样。
  **上报的读数在一层 14 ms 的周期里看不出起伏**，它是固件平滑过的值。
- 按上报的频率算，server 里的 KDA 应该是 653.5 x 1920 / 1596 ≈ 786 us，实际是 890 us；带负载
  的稳态 bench 上报的频率更低（1520 到 1545 MHz），却只要 804 到 816 us。上报的频率解释不了
  多出来的那一部分。

### A.5 轻重交替：复现，和用探针量周期内的时钟

server 里一个 KDA 层（取其中一次）是 14.05 ms、41 个 kernel：KDA 0.87 ms，GEMM 7 次共约
5.4 ms，MoE 3.6 ms，`ncclDevKernel_Generic_2` 5 次共约 3.25 ms（23%），其余是小 kernel。NCCL
的 kernel 只有 112 个 block，在等对端的时候大部分 CU 是闲的。

给 `bench_steady.py` 的层间负载加两种小 kernel。`L`：112 个 program、只做空转，学 NCCL 等对端
时的样子。`p`：同一个空转循环，约 0.1 ms，不读内存，耗时只取决于时钟，当探针用。`G` 是一个约
2 ms 的 GEMM。单卡，每组主循环 40 秒，取后半段：

| 层调用之后的序列 | 轻负载占比 | FlashKDA us / 层 | GEMM us | 上报的 sclk | 平均功耗 |
|:---|---:|---:|---:|---:|---:|
| `GGGGG` | 0 | 799.9 | 2045 | 1549 MHz | 1000 W |
| `GLLGGGLLLG`，L 0.81 ms | 24% | 950.1（+18.8%） | 2318（+13.3%） | 1465 MHz（-5.4%） | 858 W |
| `GLLGGGLLLG`，L 1.48 ms | 37% | 940.9（+17.6%） | 2366（+15.7%） | 1526 MHz（-1.5%） | 735 W |

夹入轻负载之后，KDA 和 GEMM 都慢了一成多，而上报的 sclk 只低几个百分点，平均功耗反而掉到
1000 W 以下。这和 server 里的特征一样：上报的 sclk 不低、平均功耗不到上限，CU 占满的 kernel
额外慢。量级上 bench 比 server 大，L 的长度没有调到和 server 对上。

探针的标定：稳态满载（`GGGGGGGGp`，上报 1531 MHz）探针 112.6 us；只有 KDA 和探针（上报
2002 MHz）88.2 us。“探针耗时 x 上报的时钟”两边相差 2.4%，探针确实跟着时钟走。把探针放进轻重
交替的周期（`pGpLLGpGpGpLLLGp`；上报 1491 MHz，854 W；FlashKDA 925.8 us / 层，对稳态满载
+14.6%），按周期里的顺序：

| 位置 | kernel | 耗时 us | 对稳态满载 | 换算的时钟 |
|:---|:---|---:|---:|---:|
| KDA 之后 | 探针 | 136.5 | +21.2% | 约 1260 MHz |
| | GEMM | 2080.0 | +0.1% | |
| | 探针 | 122.4 | +8.7% | 约 1410 MHz |
| 轻负载 | L，L | 905.7，771.6 | | |
| 轻负载之后 | GEMM | 2300.3 | +10.7% | |
| | 探针 | 中位 123.3，p90 206.7 | 中位 +9.5% | 中位约 1400 MHz |
| | GEMM | 2347.4 | +13.0% | |
| | 探针 | 125.3 | +11.3% | 约 1375 MHz |
| | GEMM | 2210.5 | +6.4% | |
| | 探针 | 118.2 | +5.0% | 约 1460 MHz |
| 轻负载 | L，L，L | 885.1，739.2，687.9 | | |
| 轻负载之后 | GEMM | 2411.4 | +16.0% | |
| | 探针 | 117.4 | +4.3% | 约 1470 MHz |

- 轻负载的那一段时钟在升：连续的 L 一个比一个快，2.3 ms 里快了约 22%，对应时钟升约 29%。
- 重负载回来之后时钟被压到稳态以下：探针比稳态慢 4% 到 21%，紧跟在轻负载之后的 GEMM 最慢
  （+11% 和 +16%），之后逐个恢复。
- 有约 0.1 ms 的偶发停顿（上表 p90 那一格）。server 的 trace 里也有：1725 次 KDA launch 里
  33 次多出 68 到 129 us。
- 稳态满载那一组里也看得到过冲：KDA 比 GEMM 省电，紧跟在它后面的第 1 个 GEMM 比后面的快
  9.7%，第 2 个慢 5.1%。
- 探针换算出的绝对值只当量级看：KDA 之后的探针最慢，而它后面的 GEMM 是周期里最快的，这一处
  说不通（探针的 112 个 program 落在哪些 CU 上不知道）。结论靠的是方向，和 GEMM、KDA 自己的
  耗时。

### A.6 量过、不是原因的

- cache 命中：每层读同一份输入只快 1.2%，每层之后清掉 cache 只慢 1.3%。一套输入 201 MB，
  4 套轮换共 805 MB，超过 4 MB 的 L2（每个 XCD）和 256 MB 的 L3。
- GPU 上别的 stream 并行：2,898 次 launch 里只有 26 次和小事件重叠。
- 分配器在 forward 中途向驱动申请显存：整个 profile 只有头 1.6 秒的 26 次 `hipMalloc`，
  没有 `hipFree`。
- 显存快满：先占掉 240 GiB 再跑，804.7 us，和基线一样。
- 输入的内存布局：q / k / v 按 server 的列切片给，800.2 us。
- 层间的权重各不相同：GEMM 轮换 128 份权重，801.9 us。
- 8 张卡同时满载，bench 时间太短（A.3）；预热，profiler 的开销，时钟采样（A.2、A.4）。
- 编译产物不同：server 和 bench 的 Triton 缓存里 FlashKDA 的 12 个变体，84 个文件逐字节
  相同。

### A.7 怎么读单独跑 kernel 得到的数

- 绝对值：单卡单独跑 KDA 的数（第 11 节里 0.65 ms 左右的那些）放到 server 的长 prefill 里要
  乘约 1.36。别的 kernel 单独跑时时钟落在哪里各不相同，没有通用的系数；第 3 到 8 节的 kernel
  数字都是单独跑的，没有在带负载的条件下重测。
- 相对比较：同一个 kernel 的两个版本在相同条件下比，结论成立。已核对的：FlashKDA 分段长度的
  排序在带负载的条件下不变（短窗口的数：自动 794、16 个 chunk 794、64 个 chunk 1071、不分段
  1638 us；单独跑时是 649 / 656 / 822 / 1258）；“特化对不特化”两个 arm 条件相同。gfx942 配置
  改动前后的 -11.4% 没有在带负载的条件下重测，server 里的证据是 prepare + segment 的 -17.5%
  （11.4 节）。
- 采样：判断时钟要看一段时间的分布，单个采样会落在任何一个台阶上；上报的 sclk 回答不了“重
  kernel 实际拿到多少时钟”，要用 kernel 自己的耗时或探针。
- 端到端的 36 组是在这个功耗上限下测的，12-11 的基线也是，它们就是系统的真实表现。

### A.8 平台上能调的，和软件上能做的（都没有动）

- `amd-smi set` 在这台机器上列出的相关开关（只看了 `--help`）：`--perf-determinism SCLKMAX`
  （给 GFX 时钟设一个软上限）、`--perf-level`、`--clk-limit`、`--power-cap`（最大 1000 W，
  现在已经是）。都要 root，是整机的设置，会同时影响 decode（decode 现在跑在约 2010 MHz）。
  要不要试由用户定。
- 软件这一侧：每层 5 次 NCCL kernel 共约 3.25 ms，占 rank 0 整个 profile 设备时间的 21.6%
  （FlashKDA 是 3.6%）。减少或合并它们除了省掉自身的时间，还会减轻轻重交替。
- 顺带看到的一处开销：KDA 的适配层每层把 q / k / v 现拷成连续的（它们是 conv 输出的列
  切片），约 86 us / 层，可以省。

### A.9 脚本和日志

都在本目录下，自写脚本，不是官方工具：

| 位置 | 内容 |
|:---|:---|
| `logs/checks/scripts_20261215/kda_clock_gap/scripts/` | `bench_steady.py`（稳态长跑，层间负载的 G / L / p 序列）、`clock_sampler.py`、`clock_report.py`、`align.py`、`diag_clock_run.sh`，以及拆 trace 和几组排除用的脚本 |
| `logs/checks/scripts_20261215/kda_clock_gap/logs/` | 各组的输出：`steady/`、`mix/`、`probe/`、`fill/`、`views/`、`tlb/` |
| `logs/checks/scripts_20261215/kda_spec_ab/trace/` | 从 trace 里取出的 FlashKDA 事件 |
| `logs/perf/diag_clock_20261215_1121/` | server 上的时钟采样（`clock.log`、`clock_profile.log`）、`amd-smi` 的计数（`smi_*.txt`）、三组的 `summary.csv` |
| `logs/profile/diag_clock_20261215_1121/` | 带 3 ms 采样的那份 trace（只录 GPU 事件） |

### A.10 全量运行的 4 小时里的频率和温度（12-15 的第 3 段）

36 组的第 3 段（23 组，64K 和 128K，10.9 节）全程开着只读的采样：`clock_sampler.py` 每
0.1 s 读一遍 8 张卡的 hwmon（12:37:13 到 16:44:22 UTC，148186 次；第一组的头 2 分钟没有采
到），开头和结尾各存一份 `amd-smi metric -v`。采样和 `amd-smi` 都不写 GPU；A.4 里对照过，
带着采样跑的组和不带的结果一样。按 `run_perf.sh` 在 `console.log` 里打的时间戳分组，报告
是自写的 `clock_groups.py` 和 `smi_diff.py`，不是官方工具。

**结论：4 小时里两个台阶都没有漂移，温度离限值很远，限制时钟的只有功耗上限。**

| 输入 / cache | prefill 台阶（1500 到 1700 MHz）占比 | 其上的 sclk / 功耗 | decode 台阶（1900 到 2100 MHz）占比 | 其上的 sclk / 功耗 | 结温 平均 / 最高 | 显存温度 平均 / 最高 |
|:---|:---|:---|:---|:---|:---|:---|
| 64K，cache 0%（2 组） | 42% 到 56% | 1592 MHz / 948 W | 33% 到 50% | 1989 到 1991 MHz / 804 到 813 W | 68.8 到 70.2 / 77 °C | 63.5 到 64.0 / 74 °C |
| 64K，cache 30/60%（6 组） | 25% 到 63% | 1600 到 1603 MHz / 952 到 957 W | 27% 到 68% | 1983 到 1996 MHz / 811 到 819 W | 66.6 到 71.2 / 77 °C | 62.7 到 64.1 / 74 °C |
| 64K，cache 90%（3 组） | 5% 到 15% | 1610 到 1613 MHz / 945 到 949 W | 59% 到 85% | 1998 到 2000 MHz / 808 到 814 W | 64.9 到 65.6 / 75 °C | 62.4 到 64.3 / 72 °C |
| 128K，cache 0%（3 组） | 58% 到 73% | 1590 到 1591 MHz / 946 到 949 W | 17% 到 33% | 1975 到 2011 MHz / 771 到 821 W | 71.1 到 72.6 / 77 °C | 63.1 到 64.3 / 75 °C |
| 128K，cache 30/60%（6 组） | 39% 到 72% | 1589 到 1592 MHz / 949 到 954 W | 16% 到 52% | 1973 到 1993 MHz / 816 到 827 W | 68.9 到 72.2 / 78 °C | 63.4 到 64.5 / 75 °C |
| 128K，cache 90%（3 组） | 17% 到 41% | 1620 到 1621 MHz / 960 W | 45% 到 77% | 1998 到 1999 MHz / 816 到 821 W | 66.1 到 68.1 / 78 °C | 62.9 到 64.5 / 73 °C |

- **频率。** prefill 台阶在 23 组里是 1589 到 1621 MHz、945 到 960 W，decode 台阶是 1973
  到 2011 MHz、771 到 827 W，和 A.4 在诊断启动上读到的一样（1587 到 1603 MHz、约 2010 MHz）。
  cache 90% 的组 prefill 的 batch 小，prefill 台阶高 20 到 30 MHz。按 20 分钟一档看，prefill
  台阶在 1590 到 1602 MHz 之间，decode 台阶在 1977 到 2000 MHz 之间，从头到尾没有趋势。
- **各卡。** 8 张卡的 prefill 台阶是 1585 到 1605 MHz（相差 1.3%），decode 台阶是 1982 到
  2002 MHz（相差 1.0%）。
- **温度。** 结温平均 65 到 73 °C，最高 78 °C（GPU 7；各卡的最高值是 70 到 78 °C），随
  prefill 的占比升降，不随时间升；显存温度平均 62 到 65 °C，最高 75 °C（GPU 4；各卡 63 到
  75 °C），4 小时里平均值升了 1.5 °C（62.9 到 64.4 °C）。驱动给的限值是结温 100 °C
  （critical）/ 110 °C（emergency），显存 110 / 120 °C：最高读数离 critical 还有 22 °C 和
  35 °C。
- **`amd-smi` 的计数**（两份快照之间 14787 s）：8 张卡处在功耗限制（PPT）状态的时间是
  6620 到 7103 s，占 44.8% 到 48.0%，和各卡落在 prefill 台阶上的采样占比（48.1% 到 49.3%）
  对得上。PROCHOT、socket、VR、HBM 四个温度类的计数在 8 张卡上都没有动。
- 功耗上限是每卡 1000 W（`power1_cap`，等于 `power1_cap_max` 和默认值），没有改过。

脚本在 `logs/checks/scripts_20261215/perf36_clock/scripts/`，逐组的表、每卡的表和 20 分钟
一档的表在同一目录的 `logs/` 下（`clock_groups_start3.txt`、带直方图的
`clock_groups_start3_detail.txt`、`smi_diff_start3.txt`）；采样的原始数据在
`logs/perf/tp8_20261215_0628/`（`clock_start3.log`、`smi_start3_begin.txt`、
`smi_start3_end.txt`）。第 1、2 段没有采样。
