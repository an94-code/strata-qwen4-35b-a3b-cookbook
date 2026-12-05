# case: qwen4-35b-a3b / q4_lite

Strata running **Qwen4-35B-A3B** (GGUF arch `qwen4exp`, compiled geometry `q4_lite`) on **one 12 GB laptop GPU + one 22 GB Turing card, external (measured 2.4 GB/s PCIe)**.

Status: **runs**. 32K–262K usable; 524K usable but the expert set already shrinks; 1M starts and is not usable yet (see below). No production tier is claimed.

## Shape

| | |
|---|---|
| layers | 40 trunk (+1 MTP block inside the file, `blk.40`) |
| heads | 16 Q / 2 KV, head_dim 256, rope 64 |
| experts | 256, top-8 routed + 1 shared, ff 512 |
| GDN | 30 layers (v_heads 32, k_heads 16, state 128) |
| QSA | 10 layers, indexer 4 heads × 128, top_k 2048 |
| gated residual | 4 branches, rank 256 |
| vocab | 248,320 |
| n-gram / PLE | 20B embedding table, 10.73 GiB, lives in **shard 2** (IQ4_NL) |

Everything above matches the published model card field by field, which is the first thing to re-check if a later Unsloth quant refuses to load: `q4_lite.hpp` is a *synthetic* target header, so agreement with the real file is an empirical result, not a given.

## Quant layout of `UD-IQ4_XS` (shard 1, 911 tensors)

| type | tensors | where |
|---|---:|---|
| Q8_0 | 302 | attention / GDN / hyper-connection projections |
| F32 | 335 | norms, routers, SSM vectors |
| BF16 | 24 | — |
| **IQ4_XS** | 80 | expert gate + up, all 40 layers |
| Q4_K | 40 | expert down, all 40 layers |
| Q5_K | 48 | MTP layer (`blk.40`) + embedding |
| Q6_K | 81 | output head and others |
| F16 | 1 | — |
| shard 2 | 1 | `per_layer_token_embd.weight`, IQ4_NL, 10.73 GiB |

`iq_pack --compat-bf16` reports 382 converted tensors: 302 rounded (242 `hc_*`, 60 `ssm_*`; **zero on experts, zero on attention, zero on the indexer**) and 80 F32→BF16 that are exact. `max |err| 0.015625`.

## Preparation results (checks worth repeating)

- `qwen4_split_gguf.py`: **1,021 tensors**, **18.55 GiB**, `block_count 40`, `nextn_predict_layers` gone, merged names gone.
- `make_profile.py --no-base --n-layer 40 --n-expert 256`: **81,944 B** (24 + 10,240×4 + 40×256×4).
- `iq_pack.py --compat-bf16`: **782 MB**, 10 files. Experts are **not** in the pack — the engine reads them from the trunk GGUF.

## Measured

See `../../data/measured.tsv` (official 0.1.74, 128-token runs). Headline: at 262K / `int8`, 10,240/10,240 experts resident, 16K prefill **2,730–2,770 t/s**, decode **171.1 t/s** steady (**168.0** floor), READY 21 s, working set 18.7 GiB.

Reference point: the PR author's 2×V100-16GB decode 101.7 t/s, 4K prefill 2,548, 16K prefill 4,083 with `--kv fp16`. Decode is comparable here; prefill is 16–29 % lower, which fits a 12 GB sm_89 card plus an older external card on a measured 2.4 GB/s link.

## What to expect to go wrong, in order

1. `qwen4exp.block_count = 41, the kernels are compiled for 40` → you are on a release tag, not PR #7774.
2. `no kernel image is available` on the laptop GPU → `-DCMAKE_CUDA_ARCHITECTURES` missing `89` (or the `;` was eaten by PowerShell).
3. `duplicate split shard number` → `--ple-gguf` was given shard 1 instead of shard 2.
4. `error 1453` on `--ple-io ram` → Windows quota; use `mmap`.
5. First-token decode 37 % low → a fresh process; measure in-process.


