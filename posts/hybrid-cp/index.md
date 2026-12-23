---
layout: post
title: "How Context Parallelism Changes from Full Attention to Hybrid Models"
description: "How context parallelism shifts from communication volume to layout compatibility across full attention, recurrent layers (Mamba-2, GDN, KDA), hybrid models, and SBHD vs. packed THD."
date: 2026-12-23
---
# How Context Parallelism Changes from Full Attention to Hybrid Models

Dec 23, 2026 · Sanghun Cho

**Contents**
- [Introduction: three questions for comparing architectures](#introduction-three-questions-for-comparing-architectures)
- [1. Full attention: a world where both Ring and Ulysses work](#1-full-attention-a-world-where-both-ring-and-ulysses-work)
- [2. Recurrent layers on their own: the assumptions flip](#2-recurrent-layers-on-their-own-the-assumptions-flip)
- [3. Hybrid: two worlds collide in one model](#3-hybrid-two-worlds-collide-in-one-model)
- [4. Data format as a second axis: SBHD and THD](#4-data-format-as-a-second-axis-sbhd-and-thd)
- [5. Decision table: architecture and data format](#5-decision-table-architecture-and-data-format)
- [6. Open problems](#6-open-problems)
- [References](#references)

## Introduction: three questions for comparing architectures

Hybrid models that mix attention with linear-attention or state-space-model (SSM) layers have become a mainstream way to make long context affordable. This post calls the linear-attention and SSM layers recurrent layers, because each carries a fixed-size state from token to token. Training them at long context means splitting the sequence across GPUs, yet most context-parallelism (CP) implementations were designed with attention alone in mind.

CP splits a sequence of L tokens across W GPUs, so each GPU holds activations for only L/W of them. CP is different from Megatron-LM’s sequence parallelism, which shards norm and dropout activations alongside tensor parallelism (TP). Per-token operations such as MLPs, norms, and projections need no activation communication under CP (their weight gradients are still reduced across CP ranks, as in data parallelism). Only token-mixing operations, such as attention, recurrences, and convolutions, need information held by other GPUs. Designing a CP strategy therefore comes down to deciding how to split the token-mixing layers.

The right CP strategy changes every time the architecture does. A choice that is obvious for full attention becomes a poor one for linear-attention and SSM layers, and in a hybrid model the two layer types want things that directly conflict.

This post walks through that shift in training (both the forward and backward passes) by asking the same three questions of each architecture:

1. **How does compute grow with sequence length L?** This decides whether communication can hide behind compute.
2. **What sequence layout does the layer want?** Load balance and state dependencies decide this.
3. **What does communication scale with?** Sequence length, hidden size, head count, or number of documents.

We go in order: full-attention models, recurrent layers on their own, then hybrid models. Finally, we add data format (padded SBHD vs packed THD, defined in Section 4) as a second axis, which shows exactly where each strategy breaks down.

The argument in brief: as architectures move from full attention to hybrids, the central CP problem shifts from communication volume to layout compatibility, that is, how each layer wants the sequence split across GPUs. The answer depends on data format:

- With padded SBHD, the natural default is for recurrent layers to consume attention’s zigzag shard directly (Section 1) without moving activations.
- With packed THD, the whole stack should stay in the recurrent layers’ contiguous layout (Section 2), and only attention should convert.

This matters beyond pretraining: reinforcement learning (RL) on reasoning and agentic tasks packs rollouts of widely varying length for the policy update, and inference prefill faces the same layout choice. Section 4 notes where each runs into it.

Existing material covers pieces of this picture: kernel papers for a single recurrent layer, pull requests in individual frameworks, and training-system papers for particular hybrids. This post ties them together along two axes, architecture and data format, and puts numbers on the resulting trade-offs for three real models. The numbers are communication volumes derived from public model configs and the parallel layout, not measured step times; how much of that traffic hides behind compute depends on the interconnect, overlap, and kernel efficiency.

Megatron [#6808](https://github.com/NVIDIA/Megatron-LM/pull/6808), an open PR adding the Mamba-2 state-passing CP discussed in Sections 2–4, is my own work; the other implementations come from public pull requests, papers, and framework code, each linked where it appears.

### Running examples

Three open hybrid models of similar size serve as running examples, one per recurrent-layer family.

| Model | Recurrent layer | Attention layer | Token-mixing layers | Parameters |
| --- | --- | --- | --- | --- |
| [Nemotron 3 Nano 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16) | Mamba-2 | Grouped-query attention (GQA) | 23 Mamba-2 + 6 GQA | 30B total, ~3.5B active |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) | Gated DeltaNet (GDN) | Gated GQA (full attention) | 30 GDN + 10 attention (3:1) | 35B total, 3B active |
| [Kimi Linear 48B-A3B](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base) | Kimi Delta Attention (KDA) | Multi-head latent attention (MLA) | 20 KDA + 7 MLA (≈3:1) | 48B total, 3B active |

All three are mixture-of-experts (MoE) models with roughly 3–3.5B active parameters, so they differ mainly in the recurrent layer, the attention variant, and how much attention they keep: about one in five token-mixing layers for Nemotron, one in four for Qwen and Kimi. Mamba-2’s state transition is a scalar per head, while GDN and KDA carry a d\_k×d\_k transition per head (d\_k is the per-head key dimension), which matters for the size of the messages exchanged by state passing (Section 2).

## 1. Full attention: a world where both Ring and Ulysses work

In full attention, compute grows as O(L²) while communication stays O(L), so the longer the context, the more easily communication hides behind compute. That is why two very different approaches both work well.

Ring attention keeps queries in place and passes key-value (KV) blocks around the ranks (GPUs) in a ring; each rank merges partial results with online softmax as blocks arrive. Ulysses instead uses an all-to-all to turn a sequence split into a head split, so each rank runs ordinary attention over the full sequence for a subset of heads, then runs a second all-to-all to return the output to the sequence split.

|  | Ring | Ulysses |
| --- | --- | --- |
| Communication | Rotate KV point-to-point (W−1 transfers) | Two all-to-alls: QKV in, O out |
| Overlap with compute | Overlaps well with block compute | Sits on the critical path, hard to hide |
| Scaling limit | No head-count limit | W ≤ head count (KV heads under GQA) |
| Kernel | Needs online-softmax block merging | Single-GPU kernel unchanged |
| Load balancing | Needs zigzag (explained below) | Not needed (each rank sees the full sequence) |
| Network | Fine across nodes | Relies on high intra-node bandwidth |

### Layout: causal imbalance gives rise to zigzag

If you split the sequence into W consecutive blocks, queries on early ranks attend to few keys and queries on late ranks to many, so compute is unbalanced. Zigzag instead splits the sequence into 2W chunks and gives rank r chunk r (front) and chunk 2W−1−r (back), pairing a light chunk with a heavy one so that compute is equal across ranks:

```
W=2, sequence cut into 4 chunks; chunk i attends to i+1 key chunks
Contiguous:  rank 0 ← chunks 0, 1 (work 1+2 = 3)    rank 1 ← chunks 2, 3 (work 3+4 = 7)
Zigzag:      rank 0 ← chunks 0, 3 (work 1+4 = 5)    rank 1 ← chunks 1, 2 (work 2+3 = 5)
```

### Where attention variants change the choice

Even within full attention, the variant changes which approach works better.

- **GQA and multi-query attention (MQA).** Nemotron 3 Nano and Qwen3.5 both have only 2 KV heads, so the Ulysses limit (W ≤ KV heads) is just 2. Going beyond it requires replicating KV, or capping the Ulysses degree and adding Ring on top in a 2D scheme. A similar head constraint returns for recurrent layers in Section 2; there the limit is looser, but it stacks with TP and hurts kernel occupancy.
- **MLA.** Kimi Linear’s compressed latent KV is small, so instead of rotating it around a ring, each rank can cheaply all-gather the full-sequence latent KV and up-project it locally.
- **Sliding window.** Per-query work is bounded by the window, so a contiguous split is already nearly balanced, and as long as the window is no longer than L/W each rank only needs a window’s worth of tokens from the previous rank. A halo exchange (sending just those boundary tokens to the next rank) then replaces the full KV rotation, the same pattern as the halo for the short convolution in recurrent layers (Section 2).
- **Sparse attention.** Because the keys each query selects are spread unevenly across positions, zigzag may no longer balance the load, and other partitions may replace it. None of the three running examples uses it, so it stays out of scope here.

In terms of the three questions, full attention is **O(L²) compute, zigzag layout (for Ring; Ulysses works with any layout), O(L) communication**. As long as communication stays hidden and head counts allow Ulysses, neither approach costs you much.

## 2. Recurrent layers on their own: the assumptions flip

Purely recurrent models are rare (Codestral Mamba, Falcon Mamba 7B, and the RWKV family are among the few), and today’s mainstream models are hybrids that mix in attention. This section looks at one side of the hybrid on its own and answers the three questions for recurrent layers alone. Its conclusions will clash with attention’s in Section 3.

For recurrent layers such as Mamba-2 (Nemotron 3 Nano), GDN (Qwen3.5), and KDA (Kimi Linear), all three answers change. Compute is O(L), the preferred layout is contiguous, and communication can be made independent of L.

### Layout: contiguous is already balanced

A recurrent layer does the same work per token. Processing a chunk costs the same whether it sits early or late in the sequence, so splitting the sequence in order already balances the load. **Recurrent layers do not need zigzag.** And because the recurrent state flows front to back, handing it from one rank to the next (state passing) is simplest when each rank owns one contiguous range.

### Communication: affine state summaries

The recurrence over any segment is affine in its initial state.

$$
S_{\text{out}} = A \, S_{\text{in}} + S_{\text{ext}}
$$

Each rank runs the recurrence over its local segment from a zero initial state to get (S\_ext, A). S\_ext is the segment’s final state when started from zero, with the same shape as the recurrent state S; A is the transition that carries an incoming state through the segment. All-gathering these summaries and running an exclusive scan recovers each rank’s true initial state: rank r composes the summaries of ranks 0 through r−1 in order. Since each token’s output is affine in S\_in, the outputs computed from a zero state need only a correction term linear in S\_in once the true S\_in is known. For Mamba-2’s scalar decay, the correction is one parallel pass that applies S\_in to each token’s C, scaled by the cumulative decay; for GDN and KDA it means carrying S\_in through each chunk’s d\_k×d\_k transition.

Two published schemes belong to this family: LASP-2 (Linear Attention Sequence Parallelism, [paper](https://arxiv.org/abs/2502.07563)), which all-gathers what it calls memory states (S here), and the KDA context parallelism in the technical report for Kimi K3, a later model that also uses KDA ([report](https://arxiv.org/abs/2607.24653)).

Comparing communication volumes with a Ulysses-style all-to-all makes the difference clear (from Megatron #6808):

```
A2A (Ulysses):  O(local_sequence × hidden)
State passing:  Conv: O(batch × channels × (d_conv − 1))
                SSD : O(batch × heads × headdim × dstate) [S_ext] + O(batch × heads) [A]
```

A2A is the Ulysses all-to-all; its `hidden` stands for the projected width, the width of the tensors it carries in and out of the kernel, several times the model’s hidden size (Section 4 gives the numbers for Nemotron 3 Nano). The state-passing terms are written for Mamba-2: Conv is the short causal convolution that Mamba-2, GDN, and KDA all apply before the recurrence, with kernel width `d_conv` (typically 4) and input width `channels`; SSD (structured state space duality) is Mamba-2’s chunked algorithm, with per-head channel size `headdim` and SSM state dimension `dstate`. For GDN and KDA the state is heads × d\_k × d\_v (heads here are value heads, 32 in Qwen3.5; d\_v is the per-head value dimension), and the volume is still independent of L.

Beyond the math, state passing brings in implementation pieces that attention CP never needed.

1. **State summary exchange.** For Nemotron 3 Nano’s Mamba-2, A is a scalar per head, so the message is light. For Qwen3.5’s GDN and Kimi Linear’s KDA, the delta rule (each step first erases the value stored along the current key, S ← (I − βkkᵀ)S + βkvᵀ) makes the transition a d\_k×d\_k matrix per head, a much heavier message.
2. **Conv halo exchange.** The short conv needs the last `d_conv` − 1 tokens of the previous segment.
3. **Reverse scan in backward.** The backward pass mirrors the forward: state gradients flow from the last rank back to the first through the same kind of scan. Intermediates that scale with sequence length are better recomputed than saved.
4. **Numerics.** State is kept in FP32. Because the scan is reassociated at rank boundaries, BF16 rounding differs from single-GPU runs, so verification should use a metric such as relative RMS rather than elementwise allclose.

### Why Ulysses falls behind

The conditions that justified Ulysses for attention no longer hold.

1. **The communication-to-compute ratio does not shrink.** Compute is O(L) and Ulysses’ activation exchange is O(L), so the ratio is fixed regardless of context length. State-passing communication is independent of L, so state passing’s advantage grows with L.
2. **It splits the axis that is already parallel.** Recurrent kernels parallelize over heads (and batch) and handle the sequence axis as a serial scan across chunks. Ulysses divides the heads by W but leaves the serial chain at full length L; state passing keeps all heads and shortens the chain to L/W. When TP already splits heads, the per-rank head count becomes very small and occupancy drops. FlashQLA starts from the same observation: with few heads, the serial inter-chunk dependency becomes the bottleneck ([paper](https://arxiv.org/abs/2611.32039)).
3. **Head and group constraints multiply with TP.** Mamba-2 must also split its `ngroups` head groups, whose heads share one input-dependent B (input) and C (output) matrix, much like KV groups in GQA. Nemotron 3 Nano has `ngroups=8`, so once TP × CP exceeds 8, Megatron must replicate B/C across CP ranks, and TP × CP can never exceed its 64 Mamba heads. GDN and KDA face the same constraint on key heads (16 in Qwen3.5).
4. **It is hard to overlap and to scale across nodes.** The all-to-alls sit right before and after the kernel, are hard to hide, and move O(L/W × projected width) per rank per layer, which becomes expensive once the CP group spans nodes. State passing is an all-gather that can be issued asynchronously and overlapped with local compute; each rank contributes a few MiB per layer and sequence (and receives W−1 times that), independent of L.

Ulysses still has real strengths. The kernel is untouched, so numerics match a single GPU. And since each rank holds whole documents, its communication does not depend on how many documents are packed into a sequence, which becomes important in Section 4.

In terms of the three questions, recurrent layers are **O(L) compute, contiguous layout, O(W × state) communication**. State passing is the structurally right choice.

## 3. Hybrid: two worlds collide in one model

In a hybrid model, attention wants zigzag and recurrent layers want contiguous, yet every layer must consume the same per-rank activation shard, which can have only one layout at a time. This conflict cannot arise in a pure-attention or a pure-recurrent model.

From the recurrent layer’s point of view, a zigzag shard means each rank holds two separate ranges. There are three techniques for handling this. Approaches that are often named separately (re-shard, permute, virtual, snake chain) each turn out to be an implementation variant of one of these three.

| Technique | Core idea | Activation movement | Implementation variants |
| --- | --- | --- | --- |
| 1. Head splitting (Ulysses) | Each rank holds the full sequence for a subset of heads | O(L/W × projected width) all-to-all per recurrent layer | Megatron’s default headwise path (`linear_cp_mode='headwise'`); NeMo Automodel Mamba-2 CP |
| 2. Relayout to contiguous | Convert zigzag to contiguous, then use ordinary state passing | O(L/W × hidden size) per layout transition for re-shard; O(L/W × projected width) per recurrent layer for permute | re-shard (at module entry), permute (inside the mixer, on the projected tensors) |
| 3. Zigzag-preserving state chain (state passing over 2W pieces) | Scan the affine summaries of 2W pieces in global order | None | virtual (Megatron #6808), snake chain (flash-linear-attention [#1221](https://github.com/fla-org/flash-linear-attention/pull/1221)); also FlashQLA and Attention Gym headtail |

Techniques 1 and 2 both move activations, but not always the same ones. Head splitting moves the projected tensors entering and leaving the kernel, several times the hidden size. Relayout moves whichever tensor it converts: hidden-size activations when it re-shards at module entry, but the same projected tensors as head splitting when it permutes inside the mixer. The named variants (re-shard, permute, virtual, snake chain) are explained in the subsections that follow.

![Three CP techniques for a hybrid stack at W=4: head splitting runs all-to-all around every recurrent layer, a contiguous stack relayouts only at attention boundaries, and a zigzag-preserving state chain moves no activations](hybrid-cp-techniques.png)

### Technique 1: head splitting

Splitting heads Ulysses-style gives each rank the whole sequence, so there is no layout conflict. But it carries every drawback from Section 2, and head-count constraints now apply on both the attention side and the recurrent side. If attention runs Ring with zigzag while recurrent layers run Ulysses, the zigzag order must still be undone before each recurrent layer and redone after it. Because each rank holds the whole sequence at that point, this is a local reindexing, not extra communication. NeMo Automodel’s Mamba-2 CP, which undoes and redoes DualChunkSwap (the zigzag reordering) around the SSM kernel, is an example ([docs](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/distributed/context_parallel/mamba)).

Unsloth’s context parallelism for GDN hybrids such as Qwen3.5 takes the same route: it extends its Ulysses backend to GDN layers, requires the linear key and value head counts to be divisible by W, and still does not support Mamba-2 ([#13920](https://github.com/unslothai/unsloth/pull/13920)).

### Technique 2: relayout to contiguous

Once the zigzag shard is converted to contiguous, the state passing from Section 2 applies as is. Re-shard and permute perform the same conversion and differ mainly in where it happens; permute also offers a choice of communication backend.

- **Where the conversion happens.** Re-shard converts at the module entry. Megatron (`main` @ [`ca20760`](https://github.com/NVIDIA/Megatron-LM/tree/ca20760ffb948f97f0f45369cf1c899adbd47ee9/megatron/core/context_parallel)) does this with `prepare_module_cp_input()` when a layer’s compute layout differs from the stack’s `global_cp_layout` (*chunkwise* is Megatron’s name for state-passing CP, as opposed to *headwise* head splitting). Permute converts inside the mixer, after the input projection and around the fused Conv+SSD kernel, as in Megatron #6808.
- **Which communication backend is used.** Permute can run the conversion as a single all-to-all (`permute_a2a`) or as point-to-point exchanges (`permute_p2p`).

Either way, relayout brings back the activation traffic that state passing was meant to remove, on the forward input and output and again in backward. If the conversion runs at every recurrent layer, the gains are limited. A re-shard at module entry still moves less than head splitting, because only the hidden-size input and output move; #6808’s permute converts the projected `zxBCdt` and `y`, so it moves about as much as head splitting. Both move far more than the state summaries alone.

#### Making relayout cheap

Two optimizations cut this cost a lot, and Megatron (`main` @ `ca20760`) ships both.

- **Convert only where the layout changes.** The hybrid stack tracks three layout settings: `attention_cp_layout` for attention, `linear_attention_cp_layout` for recurrent layers, and `global_cp_layout` for the residual stream between layers (with `linear_cp_layout` and `cp_partition_mode` kept as compatibility aliases). When `linear_cp_mode='chunkwise'` is set, `linear_attention_cp_layout` and `global_cp_layout` both default to `'contiguous'`, while `attention_cp_layout` defaults to `'zigzag'`. A layer converts only when its layout differs from `global_cp_layout`, so a run of recurrent layers shares one contiguous layout and conversions happen only on the way into and out of attention, which is usually the minority of layers.
- **Fuse the conversion with sequence parallelism.** Under sequence parallelism, a naive conversion gathers over TP, permutes over CP, and scatters over TP again. Megatron instead runs a single differentiable all-to-all over the TP × CP group for both SBHD and packed THD (via `THDCPLayoutPlan`, built once per packed batch and reused around every attention layer; even TP is required under SP).

On `main` (`ca20760`), this chunkwise path supports GDN, KDA (both via FLA’s `fla.ops.cp.build_cp_context`), and Gated DeltaProduct (GDP, which generalizes GDN’s delta-rule update to several Householder steps per token; [paper](https://arxiv.org/abs/2502.10297)). The Mamba-2 mixer still explicitly rejects `linear_cp_mode='chunkwise'`.

With both optimizations, the cost of Technique 2 scales with the number of layout transitions rather than the number of recurrent layers. For a model with N\_attn attention layers, none next to each other, the relayout costs 2 × N\_attn conversions of the local activation per pass, no matter how many recurrent layers there are. This closes much of the gap to Technique 3, whose remaining edge is that it moves no activations at all. Megatron [#7545](https://github.com/NVIDIA/Megatron-LM/pull/7545), still an open PR, proposes the same two optimizations for a Kimi-K3-style model with Kimi Linear’s 3:1 KDA-to-MLA ratio.

The same idea appears outside recurrent models. Layerwise Repacking keeps wide context-parallel (Ulysses) groups for full attention and node-local groups for the rest of a sparse-attention hybrid, and folds the layout change into full attention’s existing Ulysses exchanges so that no separate redistribution pass is added ([paper](https://arxiv.org/abs/2610.35989)). Its authors name linear-attention layers as a candidate for the same approach but have not tested it.

### Technique 3: zigzag-preserving state chain

Treat the zigzag layout as 2W contiguous pieces, build an affine summary per piece, and scan them in global order. No activations move; the only communication is an all-gather of 2W state summaries plus the conv halo: per layer and sequence, each rank receives about 12 MiB at W=4 for a Nemotron 3 Nano Mamba-2 layer and about twice that for GDN and KDA, independent of sequence length (derived in Section 4). The chain visits each rank twice—front pieces in rank order, then back pieces in reverse rank order—as illustrated in the diagram above and traced below for W=4.

```
Global chunk:  0    1    2    3  |  4    5    6    7      (W=4)
Owner rank:    r0   r1   r2   r3 |  r3   r2   r1   r0
State flow:    r0→r1→r2→r3 → r3(back)→r2(back)→r1(back)→r0(back)
```

Megatron #6808 (Mamba-2), flash-linear-attention (FLA) #1221 (KDA, GDN), FlashQLA (GDN), and Attention Gym’s headtail routing (KDA, via torchtitan [#4639](https://github.com/pytorch/torchtitan/pull/4639)) all use this technique, and they all end up with the same structure.

### Inside Technique 3: which axis holds the two pieces

Within this technique, the one choice that separates implementations is which tensor axis holds a rank’s front and back pieces. That choice has real consequences for performance and features.

|  | Stack on batch axis (virtual) | Concatenate on sequence axis (snake chain) |
| --- | --- | --- |
| Kernel parallelism | Grows to 2 × batch | Also grows with varlen kernels that parallelize over segments (FLA); unchanged with `seq_idx`-style kernels |
| Length constraint | Each piece a multiple of `chunk_size` (the kernel’s chunk length) | Total tokens divisible by 2W |
| Variable-length packed input (varlen) | Hard | Comes naturally |
| What changes | Kernels treat the two pieces as independent sequences | Kernels unchanged; summaries reordered into chain order |

**Stacking on the batch axis (virtual).** The two pieces become independent causal segments stacked along batch. The SSD kernels get 2 × batch program instances for the same token count, which halves the serial inter-chunk scan per sequence and can help SM occupancy when large CP makes the local sequence short (the kernel microbenchmark in #6808 found no occupancy speedup from doubling batch at its tested shapes). The price is a stricter shape constraint: each of the 2W pieces must be a multiple of `chunk_size`, so the sequence length must be a multiple of 2 × W × `chunk_size`.

**Concatenating on the sequence axis (snake chain).** The local input is `[front; back]`. Once the all-gathered summaries are reordered into chain order, the existing merge kernel (the one that scans the gathered summaries into initial states) walks them with the same indexing it uses for a contiguous split. FLA left its Triton kernels unchanged, and results are bit-identical to a contiguous split of the same chain length. The conv halo also moves in a single all-gather; because chunk W follows chunk W−1 in the chain, the back piece on rank W−1 simply reads the halo from its own front piece.

In short, **the batch axis fits fixed-shape batch kernels such as Megatron’s SSD; the sequence axis reuses varlen kernels and so extends to packed input.** Consistent with this, the sequence-axis implementation (FLA #1221) handles packed input with global zigzag, while the batch-axis one (#6808) does not support packed input yet (Section 4).

In terms of the three questions, a hybrid model has **mixed compute (O(L²) and O(L) layers side by side), conflicting layouts, and per-rank communication that ranges from O(L/W × projected width) for head splitting to O(W × state) for a state chain**. With one sequence per row (SBHD), Technique 3 is the only one that resolves the layout conflict without moving any activations; Section 4 shows where that changes for packed THD.

## 4. Data format as a second axis: SBHD and THD

The packed THD format, defined below, is no problem for full-attention models and for recurrent layers alone. In hybrids that shard it with per-document zigzag, however, state communication blows up with the number of documents.

The two formats differ in how a batch of variable-length documents is laid out. **SBHD** (sequence, batch, heads, head dim) is the padded format: each row of the batch holds one sequence, padded to a common length. **THD** (tokens, heads, head dim) is the packed format: documents are concatenated into one token stream with no padding, and their boundaries are passed separately as cumulative sequence lengths (`cu_seqlens`).

Packing wastes almost no compute on padding, which is why long-context training commonly uses THD, but it also means one CP shard can hold pieces of many documents. Under CP, THD is usually split with per-document zigzag: each document is cut into 2W chunks, and rank r takes chunk r and chunk 2W−1−r of every document (each document padded to a multiple of 2W). This is the layout Transformer Engine (TE) expects for THD attention under CP (`qkv_format="thd"` in code), called TE THD CP below. Global zigzag instead cuts the whole packed stream into 2W chunks, while a contiguous split cuts it into W consecutive ranges:

![Packed THD layouts under CP at W=4 with 3 packed documents: per-document zigzag sends state for every document across every rank boundary, while global zigzag and contiguous stack send only a constant number of boundary summaries](hybrid-cp-thd-layouts.png)

Packing also makes document boundaries easy to lose under CP. The Unsloth GDN change mentioned in Section 3 shows how carefully they must be handled: it passes the global `cu_seqlens` and `seq_idx` (Mamba’s per-token document index) to the convolution and scan, which run over the full sequence for each rank’s heads after the all-to-all, so that state never leaks across document boundaries. It disables packing under CP when the kernels cannot accept these boundary tensors (#13920).

The table summarizes how each case handles THD; after a short SBHD baseline, the subsections below walk through the recurrent and hybrid rows.

| Architecture | THD handling | Effect of document count |
| --- | --- | --- |
| Full attention | Per-document zigzag (TE THD CP) | None |
| Recurrent layers only | Contiguous; only documents crossing a boundary exchange state | None |
| Hybrid, per-document zigzag | Every document crosses every rank boundary | Communication scales with document count |
| Hybrid, global zigzag (zigzag over the whole packed stream) | Only documents crossing a boundary exchange state | None (needs attention support) |
| Hybrid, contiguous stack (stack kept in the contiguous layout) | Attention converts to per-document zigzag; recurrent layers stay contiguous | None (relayout cost at each attention boundary) |

When recurrent layers run state passing on a zigzag shard, choosing between it and a per-layer activation all-to-all comes down to the ratio of the two costs below, where an independent stateful sequence is a batch row in SBHD or a document in THD with per-document zigzag. Contiguous and global-zigzag splits avoid the per-document factor, as the subsections below show. Here M denotes the FP32 size of one state summary (S\_ext plus A). For Mamba-2, whose A is a scalar per head, M ≈ heads × `headdim` × `dstate` × 4 bytes, essentially the size of the state itself. For GDN and KDA, M is heads × d\_k × d\_v plus a d\_k×d\_k transition per value head (in FP32; in Qwen3.5, each of the 32 value heads carries its own decay and gate, even though there are 16 key heads), so in both running examples M is about twice the state.

```
State-passing cost ∝ (number of independent stateful sequences) × 2(W−1) × M
All-to-all cost    ∝ local token count × projected width
```

### SBHD: the ratio depends only on sequence length

Each row holds one sequence, so per-document zigzag and global zigzag are the same thing. Doubling the batch doubles the state messages, but it also doubles the all-to-all cost, so the ratio is set by sequence length alone. Since the state-passing volume does not grow with L while the all-to-all volume does, long sequences always favor state passing. **For SBHD, a zigzag-preserving state chain (virtual for Mamba-2 in Megatron #6808, snake chain for GDN and KDA in FLA #1221) is a solid default.**

### THD with recurrent layers alone: only boundary documents communicate

With a contiguous split, a document that starts and ends inside one rank’s piece is processed entirely locally. If any document starts inside a piece, the piece’s outgoing state no longer depends on S\_in, so the rank sends A=0, and that zero cuts the chain during the scan; only when one document spans the whole piece does A carry the incoming state through. Either way, each rank sends one summary, no matter how many documents it holds.

### Hybrid THD with per-document zigzag: document count becomes the variable

If each document is cut into 2W pieces, as in Megatron and TE THD CP, every document crosses every rank boundary. Every piece needs an incoming state except rank 0’s front pieces, which start their documents, and rank W−1’s back pieces, which continue directly from its own front pieces. With N\_docs documents in the pack, interior ranks therefore receive 2 × N\_docs states (1 × N\_docs each for rank 0 and rank W−1): up to 2 × N\_docs × M for Mamba-2, whose state is nearly its whole summary, and N\_docs × M for GDN and KDA, whose state is about half a summary.

This lower bound comes from the layout itself; only moving activations instead (Ulysses or relayout) avoids it. All-gather plus scan receives 2(W−1) × N\_docs × M on every rank, because the all-gather sends every other rank’s summaries, not just the previous rank’s: W−1 times the interior-rank minimum for Mamba-2 and about 2(W−1) times for GDN and KDA.

The all-to-all cost depends only on total token count, so state passing becomes the more expensive option on batches packed with many short documents. A rough estimate:

- For a Nemotron 3 Nano Mamba-2 layer, M = 64 heads × 64 (`headdim`) × 128 (`dstate`) × 4 B = 2 MiB. With W=4, each rank receives 2(W−1) = 6 summaries per document, about 12 MiB per document per layer in each of the forward and backward passes (the conv halo adds about 0.2 MiB).
- At L=128K and W=4, Megatron’s Mamba-2 all-to-all exchanges z, x, B, C, and dt on the way in (10,304 channels) and y on the way out (4,096 channels), so each rank receives 3/4 × 32K tokens × 14,400 channels × 2 bytes ≈ 675 MiB per layer.
- The crossover for Nemotron 3 Nano is therefore about 55 documents, and lower for shorter sequences.
- For GDN and KDA, assume the all-to-all carries q, k, v, gates, and output, as Megatron’s Mamba-2 path does. Qwen3.5’s summaries are then twice Nemotron’s because of the d\_k×d\_k transitions, while its all-to-all is only slightly wider, so its crossover drops to about 30. Kimi Linear’s wider q, k, v and per-channel gates cancel out most of that doubling, leaving it near 45.

Consistent with this document-count scaling, Megatron #6808 rejects packed sequences and `seq_idx` for now. Inference frameworks facing the same layout question during prefill also avoid zigzag for recurrent (linear-attention) layers. SGLang’s KDA prefill CP proposes a contiguous strategy (open PR [#34059](https://github.com/sgl-project/sglang/pull/34059)), and vLLM’s Qwen3.5 prefill CP RFC splits linear attention along batch instead of sequence ([#37995](https://github.com/vllm-project/vllm/issues/37995)).

### Hybrid THD with global zigzag: independent of document count

Applying zigzag to the entire packed stream, as FLA #1221 does, means only documents that cross a boundary exchange state, by the same principle as recurrent layers alone. Communication stays at O(W) summaries per layer, independent of document count. The obstacle is attention: TE’s THD attention CP assumes per-document partitioning, so attention-side load balancing and masking would need to be redone.

### Hybrid THD with a contiguous stack: only attention converts

Technique 2 with the optimizations from Section 3 (*Making relayout cheap*) avoids the document-count problem without changing attention. Keep the stack in the contiguous layout and let attention convert to per-document zigzag on entry and back on exit. Attention still sees the per-document zigzag that TE’s THD CP expects, while recurrent layers run on a contiguous split and exchange state only for documents that cross a boundary, as in the recurrent-only case.

Communication is then independent of document count; the cost is the activation relayout at each attention boundary (framework support and sequence-parallel limits are summarized in Section 5).

How much does this save, and when? The chart compares two of these THD options, the contiguous stack and per-document zigzag state passing, for each running example as the number of documents in a pack grows. The question matters most for batches with a wide mix of lengths, such as packed RL rollouts, where the number of documents per pack changes from step to step.

![Data each rank receives in one forward pass for the three running examples: the contiguous stack stays flat while per-document zigzag state passing grows with the number of documents, crossing over at about 5.4, 2.6, and 3.1 documents](hybrid-cp-chart.png)

*Chart: Past about 2.6 to 5.4 documents per pack, depending on the model, the contiguous stack moves less data than per-document state passing (plotted to 16 documents so the crossover region stays readable; the table below extends to 32; note that I have not found a public implementation of per-document zigzag state passing, Section 6). Estimated from model configs (hidden size, attention and recurrent layer counts, FP32 state summaries plus the conv halo); each rank receives 3/4 of its local tokens per conversion and 2(W−1) summaries per document per recurrent layer at W=4. The contiguous-stack line plots only the attention-boundary relayout cost; including the recurrent layers’ own constant boundary state passing (about 0.14–0.35 GiB per forward pass, roughly half of the 1-doc per-document zigzag column) shifts each crossover up by about 0.5 documents.*

*(Chart data, per-rank GiB received in one forward pass at 128K tokens, W=4, TP=1; backward adds the same again.)*

| Model | Contiguous stack (any doc count) | Per-doc zigzag, 1 doc | Per-doc zigzag, 4 docs | Per-doc zigzag, 16 docs | Per-doc zigzag, 32 docs | Crossover |
| --- | --- | --- | --- | --- | --- | --- |
| Nemotron 3 Nano 30B-A3B | 1.48 | 0.27 | 1.10 | 4.39 | 8.78 | ≈5.4 docs |
| Qwen3.5-35B-A3B | 1.88 | 0.71 | 2.85 | 11.4 | 22.8 | ≈2.6 docs |
| Kimi Linear 48B-A3B | 1.48 | 0.48 | 1.91 | 7.63 | 15.3 | ≈3.1 docs |

The contiguous stack costs the same at any document count, because only attention boundaries move activations (the recurrent layers’ boundary state passing adds a small constant independent of document count). Per-document state passing receives 2(W−1) summaries per document in every recurrent layer. Nemotron 3 Nano crosses over latest because its Mamba-2 summaries carry only a scalar transition, making each document cheap. Qwen3.5 and Kimi Linear cross over earlier because their d\_k×d\_k transitions double the per-layer cost per document. Qwen3.5 crosses slightly earlier than Kimi Linear mainly because its smaller hidden size (2,048 vs 2,304) makes each relayout cheaper; its slightly higher recurrent-to-attention ratio (30:10 vs 20:7) adds a little. Note that Kimi Linear’s 1.48 GiB assumes zigzag Ring attention for its 7 MLA layers; if MLA instead all-gathers its compressed latent KV directly on the contiguous layout (Section 5), that relayout traffic drops to zero.

These crossovers are about 10 to 15 times lower than the 30 to 55 documents estimated above against a per-layer all-to-all, mostly because a relayout moves only the hidden-size residual stream (2,688 channels for Nemotron 3 Nano, versus 14,400 in the Mamba-2 all-to-all), and also because it happens only around attention layers (12 conversions versus 23 all-to-alls per pass).

One important detail keeps this from being a pure volume contest: the state all-gather can be issued asynchronously and overlapped with local compute, while the relayout all-to-all sits on the critical path, so the effective crossover is somewhat higher than the volumes suggest. To carry the table to other settings, note that the crossover document count scales as L / W²: relayout received volume scales as ((W−1)/W) × (L/W), while per-document state all-gather volume scales as (W−1) × N\_docs, so the (W−1) factors cancel and the two meet at N\_docs ∝ L / W² (ignoring the small conv halo). Where the conversion is fused over TP × CP, sequence parallelism divides both by TP, so it leaves the ratio unchanged.

## 5. Decision table: architecture and data format

Architecture and data format alone are enough to pick a starting CP strategy, except for hybrid THD, where framework support also matters; the options below the table cover that case.

| Architecture | SBHD | THD |
| --- | --- | --- |
| Full attention | Ring + zigzag, or Ulysses (if head count allows) | Per-document zigzag Ring, or Ulysses |
| Purely recurrent model (rare) | State passing (contiguous) | State passing (contiguous, boundary documents only) |
| Hybrid, attention layers | Ring + zigzag (or all-gather of latent KV for MLA) | Per-document zigzag Ring (TE), or all-gather of latent KV with a per-document mask for MLA |
| Hybrid, recurrent layers | State passing (zigzag-preserving chain: virtual or snake chain), or a contiguous stack with attention-only relayout | Contiguous stack with attention-only relayout (default; see the options below) |

The MLA option runs on the contiguous layout, so it needs no relayout, but causal attention work is unbalanced across ranks when a pack holds few long documents.

### Hybrid THD: framework support and options in order of preference

Current public support for hybrid THD (as of December 22, 2026) varies a lot by recurrent layer and framework:

| Framework | Mamba-2 | GDN | KDA | GDP | Notes |
| --- | --- | --- | --- | --- | --- |
| Megatron-LM (`main` @ [`ca20760`](https://github.com/NVIDIA/Megatron-LM/commit/ca20760ffb948f97f0f45369cf1c899adbd47ee9)) | Head splitting (Ulysses) | Contiguous stack (or per-layer re-shard) | Contiguous stack (or per-layer re-shard) | Contiguous stack | Fused TP × CP SP conversion (even TP); GDN/KDA via FLA; MLA uses zigzag relayout |
| NeMo Automodel (Kimi K3 CP) | — | — | Contiguous (no relayout) | — | All-gathers MLA’s latent KV on the contiguous layout |
| Transformer Engine | — | Contiguous | — | — | Docs do not cover pairing with attention in a hybrid |

*(Notes for Megatron-LM `main` @ `ca20760`: GDN and KDA chunkwise CP require `micro_batch_size=1` on SBHD, and GDN chunkwise CP does not yet support CUDA graphs; MLA supports zigzag relayout on a contiguous stack but rejects `attention_cp_layout='contiguous'`. In the latest tagged release, `core_v0.20.1`, chunkwise CP covers only GDP.)*

Given what frameworks support today, pick in this order:

1. **Contiguous stack with attention-only relayout.** Use it wherever the framework supports your layer pair (GDP, GDN, and KDA on Megatron-LM `main` with `linear_cp_mode='chunkwise'`, which defaults `global_cp_layout` to `'contiguous'`). For KDA + MLA hybrids such as Kimi Linear, Megatron converts around MLA via zigzag relayout, while NeMo Automodel’s Kimi K3 CP avoids relayout altogether by all-gathering MLA’s latent KV on the contiguous layout.
2. **Relayout at every recurrent layer.** If the stack is kept in zigzag (`global_cp_layout='zigzag'`), Megatron’s chunkwise path for GDN and KDA re-shards to contiguous at each recurrent layer. Each conversion moves only hidden-size activations (2,048 channels for Qwen3.5), while a Ulysses all-to-all moves the wider q, k, v, gates, and output, so this usually moves less data than Ulysses and has no head limit. Its cost does not depend on document count, but it moves more than a contiguous stack, which converts only around attention.
3. **Ulysses for the recurrent layers.** Where neither of the above is available, Ulysses is the practical choice as long as TP × CP fits the head and group limits (Section 2); its communication does not depend on document count either. When TP is large and each rank has very few heads, it hits the head-divisibility limit and low kernel occupancy at the same time.
4. **Lower TP.** If Ulysses exceeds the head limits and the framework offers neither of the first two options for your recurrent layer (see the table above), reduce TP until it fits.

*Note on per-document zigzag state passing:* if a public implementation becomes available (Section 6), it would add one more option beside options 2 and 3. With one, you could switch per batch: state passing wins on batches of mostly long documents and the activation-moving option on batches of many short ones, so compare 2(W−1) × N\_docs × M with the activation volume of the option you use (relayout or all-to-all) for each batch and pick the smaller. The two paths are mathematically equivalent, so switching mid-training is safe; only rounding differs (Section 2, *Numerics*).

## 6. Open problems

Moving from full attention to hybrids shifted the central CP problem from communication volume to layout compatibility, and implementations are coming at it from two directions. One lets recurrent layers consume attention’s zigzag shard directly: Megatron #6808 (Mamba-2, virtual), FLA #1221 (KDA, GDN, snake chain), Attention Gym with torchtitan (KDA, headtail), and FlashQLA (GDN). The other keeps the stack in the recurrent layers’ contiguous layout and adapts only attention: Megatron-LM (`main` @ `ca20760`) converts around attention for GDP, GDN, and KDA, NeMo Automodel’s Kimi K3 CP keeps KDA contiguous and all-gathers MLA’s latent KV ([docs](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/kimi_k3/cp)), and Transformer Engine’s GDN CP uses the same contiguous token ownership on the recurrent side, though its documentation does not cover pairing it with attention in a hybrid ([docs](https://nvidia.github.io/TransformerEngine/examples/attention/linear_attention.html)).

Four gaps remain.

- **Mamba-2 (and native contiguous MLA) on the contiguous stack.** As shown in Section 5’s support table, Megatron’s Mamba-2 mixer still rejects `linear_cp_mode='chunkwise'` on `main` (`ca20760`), and Megatron’s context-parallel guide explicitly notes that Mamba lacks chunkwise CP even though it documents one for GDN ([docs](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel.md)). Bringing Mamba-2—and with it models like Nemotron 3 Nano—onto that path would give Mamba-2 hybrids the same document-count-independent THD behavior that GDP, GDN, and KDA already have there. A smaller gap remains for MLA: Megatron can relayout around MLA on a contiguous stack, but rejects `attention_cp_layout='contiguous'`, leaving relayout-free MLA latent-KV all-gather to NeMo Automodel’s Kimi K3 CP for now.
- **State passing on per-document zigzag.** This layout forces state traffic proportional to document count, and I have not found a public implementation that supports state passing on it at all. Because a contiguous stack with attention-only relayout already avoids the problem, this matters mainly where that relayout is unavailable.
- **Global zigzag support in attention.** With it, hybrid THD would keep communication at O(W) summaries per layer, just like recurrent layers alone.
- **Reducing received volume.** Replacing the all-gather with a point-to-point chain cuts received data down to the lower bound above (a factor of W−1 for Mamba-2, about 2(W−1) for GDN and KDA, since a chain passes states rather than summaries), at the cost of a serial chain of up to 2W−1 hops under zigzag; a parallel prefix scan sits in between, receiving about 2 log₂ W summaries per document (one per piece per step) over log₂ W steps. Either way, the extra serial steps make overlap with compute harder.

For long-context SBHD training, there is little reason not to use state passing for recurrent layers wherever the framework offers it (FLA #1221 for KDA and GDN; Megatron-LM `main` for GDP, and GDN/KDA at `micro_batch_size=1`; Mamba-2 in Megatron is still an open PR, #6808). For THD, keep the stack contiguous and convert only around attention where the framework supports it, and otherwise follow the remaining options in Section 5.

## References

- [Megatron-LM #6808: Add state-passing context parallelism for Mamba2](https://github.com/NVIDIA/Megatron-LM/pull/6808)
- [flash-linear-attention #1221: Support zigzag layout for context parallelism](https://github.com/fla-org/flash-linear-attention/pull/1221)
- [FlashQLA: Efficient Context Parallelism for Gated DeltaNet](https://arxiv.org/abs/2611.32039)
- [LASP-2: Rethinking Sequence Parallelism for Linear Attention and Its Hybrid](https://arxiv.org/abs/2502.07563)
- [Kimi K3 technical report (KDA Context Parallelism)](https://arxiv.org/abs/2607.24653)
- [torchtitan #4639: Support Kimi K3 KDA CP (built on Attention Gym)](https://github.com/pytorch/torchtitan/pull/4639)
- [NeMo Automodel: Mamba context parallel](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/distributed/context_parallel/mamba)
- [NeMo Automodel: Kimi K3 CP](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/kimi_k3/cp)
- [Transformer Engine: Linear Attention](https://nvidia.github.io/TransformerEngine/examples/attention/linear_attention.html)
- [SGLang #34059: KDA end-to-end context-parallel prefill for hybrid linear models (contiguous strategy)](https://github.com/sgl-project/sglang/pull/34059)
- [vLLM #37995: Prefill Context Parallel for Qwen3.5 Hybrid Attention](https://github.com/vllm-project/vllm/issues/37995)
- [Megatron-LM #7545: Improvements of Kimi-K3-style hybrid model context parallel](https://github.com/NVIDIA/Megatron-LM/pull/7545)
- [Megatron-LM (`main` @ `ca20760`): context-parallel layout conversion](https://github.com/NVIDIA/Megatron-LM/tree/ca20760ffb948f97f0f45369cf1c899adbd47ee9/megatron/core/context_parallel)
- [DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products](https://arxiv.org/abs/2502.10297)
- [Nemotron 3 Nano 30B-A3B model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16)
- [Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base)
- [Kimi Linear 48B-A3B model card](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base)
- [Layerwise Repacking: Variable-Length Hybrid-Attention Training without an Extra Redistribution Pass](https://arxiv.org/abs/2610.35989)
- [Unsloth #13920: Context parallel: Ulysses for Gated DeltaNet hybrids (Qwen3.5, Qwen3-Next)](https://github.com/unslothai/unsloth/pull/13920)
- [Megatron: Context Parallel guide](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel.md)
