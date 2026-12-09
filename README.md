# strata-qwen4-35b-a3b-cookbook

Reproducible measurements for **Strata / Qwen4-35B-A3B** (GGUF architecture `qwen4exp`, compiled geometry `q4_lite`) on a two-GPU Windows desktop: **RTX 4080 Laptop 12 GB (sm_89) + RTX 2080Ti 22 GB (sm_75, external card; measured 2.4 GB/s PCIe vs 24.1 GB/s on the internal 4080)**, 32 GB RAM.

Companion to [`strata-dual-gpu-cookbook`](https://github.com/an94-code/strata-dual-gpu-cookbook) (Qwen3.8-Flash-Next, `flash_next`). Same method, different shape.

> 🔴 **This is an observation set, not a recommended configuration.**
> The engine build here comes from a **pull request** (#7774; closed, not merged — see [Status](#status-2026-12-05)), two allocation flags were found not to reach the allocator, and the tiers were measured **6 times (131K, 524K), 4 times (32K, 262K), 5 times (1M q4_0) and once (1M int8)**. No "sweet spot" and no production recommendation is claimed. See [The three traps](#the-three-traps).

## What was run

| | |
|---|---|
| Engine | official shape engine **`strata-q4-lite 0.1.74`** (feed `sequence 145`, cuda13 build `4b13772d7b0a`) for the 0.1.74 rows; **`strata 0.1.73`**, built from PR #7774 head `ac85058cad203cbd5aa2ea726fe2156a162eb0ef`, for `data/measured-0173-prhead.tsv` (`-DSTRATA_GEOMETRY=q4_lite`, CUDA 13.0.48, MSVC 19.44) |
| Model | Unsloth `Qwen4-35B-A3B-GGUF` **UD-IQ4_XS**, shard 1 `20,516,282,464 B` (`sha256 513d029c…3120c`), shard 2 `11,520,258,240 B` (`sha256 419b9385…b4b4`) |
| Trunk view | `qwen4_split_gguf.py` → **18.55 GiB**, **1,021 tensors**, `block_count 40`, in-file MTP block and `per_layer_token_embd.weight` dropped |
| Pack | `iq_pack.py --compat-bf16` → **782 MB**, 10 files (`dense.bin` 772 MB, 901 tensors in the index, 252 native) |
| PLE | read from the **original shard 2** with `--ple-gguf`, `--ple-io mmap` |
| Both GPUs | 4080 Laptop 12,282 MiB / 2080Ti 22,528 MiB |

## Why the PR, and not the release tag

The published GGUF is `block_count 41` (40 trunk layers + `blk.40`, the MTP block) with `nextn_predict_layers 1`. In `v0.2.25`, `read_geometry` reads `block_count` straight into `n_layers` and the `qwen4exp` path never reads `nextn_predict_layers`; `geometry_unsupported()` compares field by field, so the file is **refused at load**:

```
qwen4exp.block_count = 41, the kernels are compiled for 40
```

Compiling for 41 is not a way out either: `geometry_checks` requires the layer count to be a multiple of `full_attention_interval`, and 41 % 4 ≠ 0. PR #7774 derives the trunk (`block_count - nextn_predict_layers`), ships `tools/qwen4_split_gguf.py` (splits the merged tensors **and** cuts the trunk), fixes the `qwen4` pre-tokenizer, and derives `qsa_pattn`'s `G` from the compiled geometry instead of pinning 12.

## Prompt cache in `serve` (2026-12-05)

The engine already ships the cache: `--prompt-cache 6` conversation checkpoints (~118 MB of RAM each, `--prompt-cache-every 16384`), plus a parked-conversation cache (4 slots, up to 8 GiB). Measured on a **202,705-token** prefix (same material, one process, clean cards):

| request | setting | reused tokens | prefill |
|---|---|---:|---:|
| cold | default 6 | 0 | 202,705 tok / 113.8 s |
| same conversation, one more question (tail change) | default 6 | **196,608** | 6,098 tok / 4.9 s (wall 5.2 s) |
| head changed (one line added at the top) | default 6 | **0** | 202,716 / 115.3 s |
| head changed | `--prompt-cache-spread` | **0** | 202,716 / 115.9 s |
| mid changed (one line inserted at 50 %) | `--prompt-cache-spread` | **0** | 202,718 / 116.1 s |

🔴 **Pit four — any non-tail edit is a full loss, not a slowdown.** The checkpoint match is a whole-prefix hash, not a partial one: change one character at the head, or insert anything mid-prefix (history edit, compaction, one different system line), and `cache_n` drops to 0 — at 200K that is **5.5 s → 116 s**. Only a plain tail append reuses (97 %). Plan for the re-prefill: keep long sessions append-only, or accept the full cost after any edit.

Two negative results, so nobody spends the time again:

- `--prompt-cache 40` changes nothing (4.94 → 4.98 s on the tail case, `cache_n` identical at 196,608) and costs ~4.7 GiB of RAM: MemAvailable minimum 1.01 → **0.57 GiB**. Default 6 is enough.
- `--prompt-cache-spread` changes nothing on head **or** mid edits (`cache_n=0` in both). It only moves where checkpoints are stored; it does not change what matches. Not worth a flag.

🔴 **Pit five — at 780K the numbers come back and the citations are invented.** Three hand-inserted facts at 5 % / 50 % / 95 % depth were retrieved by every KV type (see the [780K needle test](#needle-test-at-780k-2026-12-05)), but nothing else about those answers is trustworthy: `k8v4` returned the right values in the wrong order once out of two runs (**ordering unstable**), `q4_0` degenerated into an English chain-of-thought after the three numbers, and **every run invented its provenance** (book, chapter, characters). The verdict to carry is **"values retrieved, sources not trustworthy"** — not "retrieval passed with citations". Do not quote a 780K answer's source line as evidence of anything.

## Pictures (2026-12-05)

The engine package ships the CPU picture reader: **`strata-vision.exe`** (1,271,808 B, next to `strata.exe`). It needs the model's **mmproj** file — on this machine Unsloth's `mmproj-BF16.gguf` (**902,822,144 B**), which is tensor-identical to the one converted from the owner's `Qwen4-35B-A3B-Vision.strata` (893,190,144 B). The reader reports `own tower (qwen3vl_merger, 27 layers, width 1152) loaded in 0.7 s, on the CPU, 16 threads` — **a separate tower; it does not touch the trunk's 40 blocks**.

Wiring, in the run config (`serve --profile`):

```json
"vision": { "exe": "...\\strata-vision.exe", "mmproj": "...\\mmproj-BF16.gguf",
            "model": "...\\qwen4-35b-a3b-trunk40.gguf", "gpu": false, "max_tokens": 300 }
```

plus the switch **`--vision`** in the engine arguments. The ready line then says `images on`; serve starts the reader itself (no side-car to launch by hand). The default is the **CPU reader for a card under 23.5 GB**, which is this machine (largest card 22 GiB) — the GPU reader wants ~1–1.4 GB of VRAM the experts can use.

Measured (32K context, a 640×480 PNG with three lines of Chinese text and a crimson rectangle):

| what | value |
|---|---|
| reader READY | **0.80 s** (towards `1.41 s` to encode one picture on its own) |
| image tokens | **300** for 640×480 (the community figure for the same size is ~318) |
| first question | wall **3.40 s**, prompt 365 tok (300 image + 65 text), prefill 886 ms, decode 108 t/s |
| same picture, second question | wall **1.73 s** — the embedding is cached by the image hash, so it is encoded once per conversation |
| answer quality | both lines of the picture were read correctly and the line count (3) was right |
| VRAM | unchanged (3959 / 0 MiB before, during and after) — the reader runs on the CPU |

## Status (2026-12-05)

- PR #7774 is **closed** (GitHub reports `merged: false`); the work was absorbed upstream by another route.
- The official feed served by the current release (`app 0.2.27`) lists a `q4_lite` **shape engine 0.1.74** (packages published under `v0.2.26`, fed as `sequence 145`, channel `stable`). Its Windows CUDA12 package lists `sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_120` — i.e. both cards used here. The main engine in the same feed is still 0.1.73.
- **`data/measured-0173-prhead.tsv`** comes from **our own build** of head `ac85058` (`strata 0.1.73`); every row of the table in this README is from the official 0.1.74 shape engine (see below).
- **The trunk split is still required on 0.1.74.** Its pack tool refuses the raw shard: `this GGUF uses llama.cpp's merged tensors (attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject); write the trunk view with terminal/tools/qwen4_split_gguf.py and pack that file`. The engine itself raised no geometry error for `block_count 41` — it is the toolchain that insists on the trunk view.
- **Official-engine sweep** (0.1.74, clean cards, `--layer-split 13`, 16K prompt, 6 requests per tier): 32K **118.3** (prefill 2,447), 131K **120.9** (2,750), 262K **121.9** (2,752), 524K **118–141, does not converge** (2,699). All four kept 10,240 expert slots; free VRAM on the primary card was 2,741 / 2,477 / 1,999 / 2,399 MiB — i.e. the ~1.5 GiB display reserve plus our 512.
- **Engine A/B, same command:** with identical args, prompt file and a clean card, our 0.1.73 build gives **118.1** at 262K (`86.2 / 106.7 / 119.1 / 118.1 / 118.2 / 117.9`, last-three 0.3 %) against the official **121.9** — i.e. **+3.2 %**, inside the ±11 % process spread. An earlier pairing looked like +17 %; that was confounded, see next point.
- 🔴 **`STRATA_NO_ARENA_THP=1` was set in every batch file used for the first table** — it costs ~9 % and adds the scatter. The old set (`data/measured-0173-prhead.tsv`) carries it; the 0.1.74 rows do not. Full A/B: [The `STRATA_NO_ARENA_THP=1` trap](#the-strata_no_arena_thp1-trap-2026-12-05).

## Build

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="75;89" -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

- **Both architectures, quoted.** `75` alone gives a binary the 4080 cannot load: `no kernel image is available for execution on the device`. In PowerShell the quotes are part of the argument, not decoration — an unquoted `;` splits the command and cmake silently receives only `75`.
- **No `-DSTRATA_EXPERIMENTAL_SM60`.** That is the sm_6x/7x experimental path; the reference build used it for a V100 (sm_70). Add it only if `75;89` fails.

## Model preparation

```sh
python terminal/tools/qwen4_split_gguf.py --gguf <shard1>.gguf --out qwen4-35b-a3b-trunk40.gguf
python terminal/tools/iq_pack.py --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin
```

Checks that catch a wrong splitter (predicted before running, then confirmed):

- **tensor count 1,021** = 911 − 30 (`blk.40` holds 30 tensors, not the 6 named `nextn.*`) + 140 (merged tensors split in two: `attn_qkv_gate` 30, `ssm_beta_alpha` 30, `hc_attn_down_inject` 40, `hc_ffn_down_inject` 40);
- **size 18.55 GiB** = 19.10 GiB − 566.4 MiB (`blk.40`: 38.4 dense + 528.0 experts);
- `expert-profile.bin` is **81,944 B** = 24 + 10,240×4 + 40×256×4.

## Run

See `configs/` — one file per tier, each naming the engine it was measured on. **No `STRATA_NO_ARENA_THP`** in any of them (see [the trap](#the-strata_no_arena_thp1-trap-2026-12-05)). Two paths must be named explicitly:

- `--native-dense-gguf` **must** be the trunk view. With only `--native`, the engine adds the `--ple-gguf` file to the dense list as well and refuses every tensor it holds twice.
- `--ple-gguf` **must** be the original **shard 2** (the file that holds `per_layer_token_embd.weight`). Point it at shard 1 and the table is not found; the file is then treated as another dense shard and you get `duplicate split shard number`.

## Measured (two-GPU, 16K prompt, `--spec 2`)

All rows here were measured on the **official shape engine (0.1.74)** with clean cards and no `STRATA_NO_ARENA_THP`. The earlier 0.1.73 build's numbers are kept as `data/measured-0173-prhead.tsv` — history, not current. All rows use `--layer-split 13`; that is only the right split near 262K — see [Layer split is per window](#layer-split-is-per-window-2026-12-05) before copying the split.

| ctx | KV | split | engine | experts resident | free VRAM 4080 | prefill t/s | decode t/s @128 tok (floor–peak) | runs | PCIe GiB / 16K prompt |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 32,768 | fp16 | 13 | 0.1.74 | 10,240 | 2,741 MiB | 2,450–2,510 | 164.3 (**161.0**–167.3) | 6 + 6 | 0 |
| 131,072 | int8 | 13 | 0.1.74 | 10,240 | 2,477 | 2,730–2,780 | 169.9 (**169.4**–175.5) | 6 + 6 | 0 |
| 262,144 | int8 | 13 | 0.1.74 | 10,240 | 1,999 | 2,730–2,770 | 171.1 (**168.0**–173.5) | 6 + 6 | 0 |
| 409,600 | int8 | 13 | 0.1.74 | 10,240 (3,348 streamed) | 2,815 | 2,720–2,750 | 187.5 (**182.3**–198.8) | 6 | 5.3 |
| 524,288 | int8 | 13 | 0.1.74 | 10,240 (3,348 streamed) | 2,399 | 2,650–2,700 | **floor 181.1**; two modes 181–192 / 219–232 (12 runs, fast ones at runs 10–12; transition point unconfirmed) | 6 + 6 | **5.3** |
| 614,400 | int8 | 13 | 0.1.74 | 10,240 (6,696 streamed) | 2,071 | 2,140–2,160 | 171.2 (**163.9**–174.5) | 6 | 10.6 |
| 786,432 | int8 | 13 | 0.1.74 | 10,240 (6,696 streamed) | 1,445 | 2,100–2,190 | 172.0 (**162.3**–180.3); 64 tok 155.3; 8 tok 115.6 | 6 + 6 | **10.6** |
| 1,048,576 | int8 | 13 | 0.1.74 | 8,955 (11,924 streamed) | 647 | 1,775–1,906 | 112.5 (single, 128 tok); 8-token set 16.7–97.7 | 6 | **18.9** |
| 2,097,152 | int8 | 13 | 0.1.74 | **1,342 (20,296 streamed)** | 0 | 1,014 | 49.5 (single cold) — capacity-bound | 1 | **32.2** |
| 1,048,576 | q4_0 | 12 | 0.1.74 | 10,240 (6,784 streamed) | 2,415 | 1,600–1,715 | 150.9 (**132.9**–176.7); single 128-tok 161.7 | 6 + 6 (+6 yarn) | **10.8** |

### Engine 0.1.74 → 0.1.77: long prompts only (2026-12-09)

Two long-prompt A/Bs on the same box, same profile, only the `exe` swapped (0.1.74 `4b13772d7b0a` vs the 0.1.77 shape engine that ships as Strata 0.2.29). Both were 3 vs 3, `temperature 0`, whole-profile switch (two boots, not alternating per request):

| material | 0.1.74 decode | 0.1.77 decode | delta | ranges |
|---|---:|---:|---:|---|
| 60,036-character prompt, `max_tokens 96` | 108.6 (median of 3) | **124.4** (median of 3) | **+14.5%** | 107.4–112.2 vs 119.8–126.7 |
| 92,031-token prompt, `max_tokens 160` | 97.1 (median of 3) | **112.7** (median of 3) | **+16.1%** | 93.0–102.0 vs 102.2–115.3 |

Read this narrowly:

- **The gain is on the decode side, on long prompts only.** At 2,130 prompt tokens the two engines' ranges overlap (114.4 [108.2–119.8] vs 118.4 [116.4–121.3]) — **short prompts do not separate**, and this is not a "16% faster engine" claim.
- **The first token gets slightly slower:** 47.08 s → 47.63 s at 92,031 tokens (+0.55 s, ranges also non-overlapping). Prefill is not faster in this pair; the whole gain sits in decode.
- Content quality on long prompts is still **unmeasured** — no needle test was run on either prompt.

### KV type at 1M (single 128-token request each, split 13 except q4_0 = 12)

| KV | slots | free 4080 | free 2080Ti | MemAvailable min | streamed | prefill t/s | decode t/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | **2,850** | 649 MiB | 804 MiB | 4.39 GiB | **36,344** | 777 | 80.3 |
| int8 | 8,955 | 647 | 804 | 4.56 | 11,924 | 1,875 | 112.5 |
| fp8 | 8,955 | 647 | 804 | 4.51 | 11,924 | 1,700 | 109.1 |
| k8v4 | **10,087** | 1,209 | 804 | 4.48 | 7,396 | 1,936 | 145.8 |
| q4_0 | **10,240** | 2,415 | 1,750 | 4.41 | 6,784 | 1,692 | 161.7 |

fp16 does not fail — it starts and collapses: the cache falls to 2,850 slots and one request streams 36,344 experts. fp8 is byte-identical to int8 in every counter (same bytes per cell), so it buys nothing here. **k8v4 is the free lunch**: 10,087 slots, 1,209 MiB left on the primary card, 7,396 streamed, 145.8 t/s — between int8 and q4_0 on both counts. Quality was not tested in this round.
### Needle test at 780K (2026-12-05)

Material: the Liu Cixin trilogy (epub → 1,408,284 UTF-8 chars, 1.8 chars/token on this model). Whole book tokenizes to 797,190 tokens, over a 786,432 context, so it was trimmed to **780,000 tokens**. Three hand-inserted facts — absent from the book — sit at **5 % / 50 % / 95 %** token depth (positions 39,000 / 390,000 / 741,000): 7319, 4471, 8823. One question at the end asks for the three numbers in order; 128 tokens generated; same material, same question, same args for every row.

| KV | answer | order correct | prefill | decode | streamed |
|---|---|---|---:|---:|---:|
| int8 | 7319、4471、8823 | ✅ | 1,976 t/s (395 s) | 60.2 | 319,118 |
| q4_0 | 7319、4471、8823 | ✅ | 1,651 (472 s) | 53.5 | **0** |
| k8v4 run A | 8823、7319、4471 | ❌ | 1,783 (438 s) | 61.3 | 319,247 |
| k8v4 run B | 7319、4471、8823 | ✅ | 1,781 (436 s) | 56.9 | 319,165 |

**All three digits were retrieved at all three depths in every run** — no needle was lost. What differed: k8v4 returned the right values in the wrong order once and the right order once, so **its ordering is unstable**; int8 and q4_0 were right on their single run, but q4_0's answer degenerated into an English chain-of-thought after the three numbers. Every run also **invented provenance** (chapter, character, which book) — the numbers were real, the citations were not.

**Verdict — number retrieval passes at 780K; provenance is not trustworthy.**

- No tier lost a needle: all three digits came back at 5 % / 50 % / 95 % depth.
- What breaks is ordering and output discipline: k8v4's order flipped between two runs, and q4_0's answer slid into an English chain-of-thought after the three numbers.
- Every answer invented its citations (book, chapter, speakers). Report this as "values retrieved, sources hallucinated" — not as a retrieval pass with citations.
Side observation: at 780K, int8 and k8v4 stream ~319k experts per request (16K: 3,348), while **q4_0 streams 0** — the KV type decides whether the experts stay resident at this depth.
### 450K cross-model needle test (2026-12-05, same 450,000-token material)

Same santi prefix, same three hand-inserted facts at 5 % / 50 % / 95 % (5162 / 8347 / 2905), same question, 128 generated tokens.

| | engine | ctx | KV | answer | prefill | decode | streamed |
|---|---|---|---:|---|---:|---:|---:|
| A | Qwen4 official 0.1.74 | 524,288 | int8 | 5162、8347、2905 ✅ | **187.3 s** (2,403 t/s) | **70.9** | 92,070 |
| B | 3.8FN production 0.1.62 | 458,752 | k8v4 | inside <think>: all three, correct, **truncated** at 128 tokens | **647.4 s** (695 t/s) | **27.3** | **1,181,753** |

- **B needs its chat template.** The first attempt fed the raw stream + question and the model emitted <|im_end|> immediately (1 token, no answer). Wrapped in <|im_start|>user … <|im_end|> + <|im_start|>assistant, it answered — inside a <think> block, so 128 tokens were spent reasoning and the final line was cut at 5162、834.
- Both models **found all three needles**; neither lost one.
- Cost of the same 450K prompt: Qwen4 moves ~146 GiB over PCIe (92,070 x 1.625 MiB), 3.8FN moves ~1,485 GiB (1,181,753 x 1.317 MiB) — **~10x the transfer**, and its prefill is 3.5x longer. At this depth 3.8FN keeps only **540** expert slots.
- As before, both answers invent their provenance.
`runs` = consecutive requests in one process; the steady value is the mean of the last 3 (the first is the cold run). Per-tier raw rows, including 2080Ti free VRAM: `data/measured.tsv` (current, official engine) and `data/measured-0173-prhead.tsv` (0.1.73, kept as the earlier set).

⚠️ **Every number in `data/measured-0173-prhead.tsv` (and the earlier 0.1.73 batches) was taken with `STRATA_NO_ARENA_THP=1`** — the 0.1.74 rows above were not. Dropping it on our **0.1.73 build** raised 262K from 107.9 to 118.1 and cut the spread from 11.3 % to 0.3 % — see [Status](#status-2026-12-05). (The flag was only measured on 0.1.73; 0.1.74 + flag was not run.)

**Cross-process spread:** on our 0.1.73 build, 262K was run twice with byte-identical args and prompt — steady 104.5 (with the THP variable) and 116.3 t/s. Treat a single-process steady number as ±~11 % until a tier is re-run several processes deep.

**No ranking between tiers.** Each tier was measured in its own process and the process-to-process spread is ±11 %, so decode t/s must not be read as "tier A is faster than tier B" — the 32K (164.3) vs 262K (171.1) difference is inside that noise, and 524K's fast mode (~220) is not a win: its slow mode (181–192) sits on the line between 400K and 600K, and the two modes differ only in raw token time (552–709 ms for the same 128 tokens), with identical streaming and draft counts.

**Prefill also drifts.** 131K was measured in two rounds on the same config: 2,866 / 2,859 / 2,846, then 2,840 followed by 2,491–2,506. It is the same cold/hot effect as decode, so a single prefill number is a single run, not a property of the tier.

**Free VRAM is a startup snapshot and is not comparable across tiers.** 524K reports more free VRAM (2,399) than 262K (1,999) *despite* twice the KV — because at 524K the request path streamed **3,348** experts (`experts_streamed=3348` in the DONE line) while 32K/131K/262K streamed **0**. So "10,240 resident" at 524K is a startup statement; during a request a third of it goes back to host memory and returns over PCIe.

**Experts_streamed** accumulates **per chunk**, not as a distinct set: 16K = 4 chunks x ~837 = 3,348; 450K = ~110 chunks x 837 = 92,070; 780K = ~190 chunks x ~1,680 = 319k (more evictions per chunk at that depth). So the PCIe bill scales with prompt length, not with the ctx setting: ~5.3 GiB for 16K, **~146 GiB for 450K**, **~506 GiB for 780K** (at 1.625 MiB per slot-load). At 2.4 GB/s that is ~61 s and ~211 s of pure PCIe transfer respectively — a large part of the long-prompt prefill time.

**It is not disk traffic.** Measured on 524K with four consecutive requests: `Win32_Process.ReadTransferCount` stayed flat at 17,482 MiB (the startup load) and physical-disk reads between the first and last DONE totalled **13.4 MiB**. So the expert streaming is **page cache → VRAM over PCIe**: 3,348 × 1.625 MiB ≈ **5.3 GiB per request** (≈2.2 s at the 2.4 GB/s external link), not disk. The `PCIe GiB/req` column is that estimate; startup is ~12 GiB of disk read, once.

**Where full residency ends — not where usability ends.** Same command, only `--max-context` changes; `experts_streamed` in the DONE line: 32K/131K/262K **0** → 524K **3,348** (5.3 GiB PCIe) → 768K **6,696** (10.6 GiB) → 1M int8 **11,924** (18.9 GiB), and at 1M the cache itself drops to **8,955** slots.

🔴 **This is not a reason to stop at 262K.** The engine is built to use VRAM *and* host RAM together; moving experts from the host is its normal mode, not a defect. 262K is only the ceiling for "never leaves VRAM". **Usability has to be judged by behaviour** — steady decode across repeated runs, no errors — not by `experts_streamed = 0`. The 524K/1M "does not converge" rows above are a behavioural finding, not a residency one, and the PCIe bill is the first suspect.

**The 512K point is bimodal.** 12 consecutive requests at 524,288 gave 7 slow (181–192 t/s) and 5 fast (219–232), with the fast ones concentrated in the last third (runs 10–12 all fast). The transition point was not pursued — by the usability rule the floor is what matters, and 181 t/s is above 262K's 168. Its neighbours are stable: 400K 187.5 (182.3–198.8), 600K 171.2 (163.9–174.5), and the slow mode sits on the line between them. So 512K is a point anomaly at a power-of-two boundary, not a bandwidth effect.

**Spread is measurement uncertainty, not unusability.** Usability is read from two numbers: the **floor** (the slowest run) and the **first token** (the prefill). By that measure 262K = 168 t/s floor / ~6.0 s, 768K = 162 / 7.5 s, 1M q4_0 = 133 / 9.6 s — all usable; 1M is merely slow. The only tier that is not usable is 2M, and that is a **capacity** failure (1,342 slots), not a speed one.

**Generation length changes the decode number.** Same tier, same process, only the generated length changes — 768K: **115.6 t/s over 8 tokens → 155.3 over 64 → 172.0 over 128** (spread 15.7 % → 9.1 % → 8.9 %). A short generation is dominated by the first-token/verify overhead, so the table reports **128-token** decode for every tier that has it; the 1M int8 and 2M rows are still single 8-token runs (marked). First-token latency is the prefill itself for a 16K prompt: **~6.6 s** at 32K, **~5.9–6.2 s** at 131K/262K/524K, **~7.5 s** at 768K, **~9.6 s** at 1M.

READY ≈ 21 s. Process working set **18.6–18.8 GiB**, system free **4.1–4.5 GiB** of 32 GB (0.1.73 runs); at 32K the first run drops ~21 % below steady.

Reference on the PR author's 2×V100-16GB: decode 101.7 t/s, 4K prefill 2,548, 16K prefill 4,083.

## Layer split is per window (2026-12-05)

Every row in the table above ran at `--layer-split 13`. A second sweep over the same engine and model shows that one split for all windows is the wrong shape: **the best split moves with the window**, and carrying a short-window split into long context is expensive — at 700K, IQ4_XS goes **58.7 → 85.7 t/s (s12 → s15, +46 %)**, and Q4_K_XL **58.7 → 79.7 (+36 %)**.

Protocol: these were measured **single-turn** — one 16K-token prompt, 128 generated tokens, four requests in one process (first cold, the last three steady), no MTP. That is **not** the multi-turn, 128-step protocol behind `data/measured.tsv`; compare splits *inside* a window, not absolute t/s across the two.

| window | IQ4_XS | Q4_K_XL | Q5_K_XL |
|---|---|---|---|
| 32K | **s14** 85.7 | s12 72.0 | — |
| 262K | **s15** 87.3 | **s15** 79.7 | s13 67.7 |
| 512K | **s15** 86.7 | s12 80.3 | s14 64.0 |
| 700K | **s15** 85.7 | **s15** 79.7 (s12: 58.7, +36 %) | s15 61.3 |
| 1M | s15 85.3 (4080 free 957 MiB) / **s13 78.7** (1,929 MiB) | — | — |

What to ship: **32K s14; 262K–700K s15; 1M s13** when the primary card's headroom matters (1M s15 is 6.6 t/s faster but leaves **957 MiB** on the 4080), else s15.

The per-window files are `configs/window-*.json`. The older `configs/*.json` are the one-split sweep (12-05) and are kept as history — including the 1M split 11/12 pair that is the evidence behind Trap 3.

## Cross-session timings are not comparable until you record the clock (2026-12-06)

The same binary, same pack, same prompt, same `drafts 0 of 0` gave **151–157 tok/s in one session and 80–92 in another** — 1.8×. It was not the weights: the 4080 was at 2280 MHz in one and 825–930 MHz in the other.

Consequence: any A/B that compares two sessions is measuring the clock, not the change. Our first pass called the abliterated build "17.5% slower"; a same-session, back-to-back, clock-filtered rerun (drop pairs more than 150 MHz apart) put it at **0.3–1.6%**:

| window | abliterated | stock | difference |
|---|---|---|---|
| 32K | 150.9/156.5/150.7/144.6 | 154.4/158.5/153.8/148.7 | +1.3–2.8% |
| 128K | 151.0/155.0/149.1/145.0 | 146.1/156.4/151.6/147.5 | −3.4–+1.7% |
| 256K | 150.4/153.9/149.0/144.9 | 152.3/155.1/150.3/146.3 | +0.8–1.3% |
| 512K | 140.7/143.7 | 150.4/153.3 | +6.7–6.9% (A truncated at 128 tok) |
| 716K | 142.5/139.3/134.4 | 144.6/147.5/141.7 | +1.5–5.9% (same) |

Prefill agreed within 2% at every window. **Record `nvidia-smi` clock, power and temperature next to every throughput number**, and only compare runs inside one clock band.

## Thinking levels: four, and more is not better (2026-12-06)

Qwen4 takes OpenAI's `reasoning_effort`. The engine accepts `off/low/medium/high/xhigh/max`, and unknown strings are refused with HTTP 400 (not silently ignored). Measured on Qwen4-35B-A3B IQ4_XS, 32K window, temp 0:

| level sent | thinking chars | completion tokens | maps to (Qwen docs) |
|---|---:|---:|---|
| none / off | 0 | 92 | thinking disabled |
| low | 676 | — | low |
| medium | 1202 | 578 | high |
| high | 1202 | 576 | high |
| xhigh | 1477 | 694 | xhigh |
| max | 1477 | 694 | xhigh |

So there are **four real settings**, not six: `medium` and `max` are aliases. Expose `off / low / high / max`.

**A higher level is not a higher score.** Eight questions × four levels (greedy, max 4096, truths computed by script):

| question | off | low | high | max |
|---|---|---|---|---|
| 23×17 | ✓ | ✓ | ✓ | ✓ |
| +20% then −20% | ✓ | ✓ | ✓ | ✓ |
| 5 queens on 5×5, rotations and mirrors counted | ✓ 10 | ✗ 2 | ✗ 2 | ✗ 8 |
| 24 from 3,3,8,8 | ✓ | ✓ | ✓ | ✓ |
| fresh sudoku | ✗ | ✗ | ✗ | ✗ |
| 1–1000 divisible by 7 and containing digit 7 | ✗ 35 | ✓ 39 | ✓ 39 | ✓ 39 |
| 5-house elimination puzzle | ✓ | ✓ | ✓ | ✓ |
| 800-word story, 3 timeline contradictions | ✓ | ✓ | ✓ | ✓ |

Three findings worth keeping: **easy questions pay for thinking and buy nothing** (0→142 thinking tokens, same latency, same answers); **counting questions can get worse with thinking** (the 5-queens level took "up to rotation" and answered 2); **the right level is per question type, not per model**.

Same suite on the other two local models: `SC117 Q2_0` scored 4/8 at off, 6/8 at low and high, **7/8 at max** — the opposite direction; `APEX 4.7 35B` does not accept the parameter at all (identical output with and without) and scored 3/8. **Model choice outweighs level choice by a wide margin.**

## `.strata` on Turing: the kernel asks for 512 bytes too much (2026-12-06)

Qwen4 `.strata` packs start and answer on a single RTX 4080 (12 GB): Compact (11.49 GB), 32K, `--ple q4`, `--ple-io mmap`, **prefill of a 16,123-token prompt completed in 18 s** and the needles came back correct.

On a 2080 Ti (sm_75) the same model dies at the first prefill with `gdn_chunk kkt: invalid argument`. Upstream root cause (issue #8425): `gdn_chunk_kkt_kernel` requests **66,048 B** of dynamic shared memory, and Turing's opt-in limit is **65,536 B**; the extra 512 bytes come from the `ssm_state_size + 1` row pad. Not "Turing unsupported", a 512-byte overflow.

Quality note: Compact alone costs too much. On the same eight-question suite it scored **4/8** (story 2/3), consistent with its 89.29% top-1 against BF16.

## 0.1.75.1 measured on this box: no gain (2026-12-06)

The 0.2.28 release promises 1.5–4× faster prompt reading. On our GGUF path (trunk split + pack, 0.1.74 → 0.1.75.1, same configs):

- four windows, 16K prompt: best case **+9.3%** (32K), others under 5%;
- 1,039,439-token prompt: **655.1 s vs 649.3 s** — 0.9% slower;
- eight answer sets byte-identical (sha), three needles identical.

So the gain does not appear on this path. Likely it belongs to the app's own tier builds (`Compact`/`Balanced`/`Ultra`) rather than a GGUF trunk split; that is a hypothesis, not measured.

## Method: four numbers, and one rule that changes them all

Every tier reports exactly four numbers: **free VRAM (each card)**, **free system RAM**, **prefill**, **decode**.

**A cold first run is 19–21 % below the steady value** at 32K / 131K / 262K, and **42 %** at 524K (our runs; the gap grows with expert streaming). Same tier, same process, same prompt — 262K: `85.0 → 105.3 → 105.1 → 103.2` t/s. A fresh process reproduces the low number every time. So:

- a **cross-process single run** answers *"does it start"*, nothing else;
- **judge stability on ≥ 6 runs**, and read the *shape*: monotonic rise = warm-up (drop the first runs), non-monotonic = instability (no stretch of it is usable).

Two tiers moved from "unstable" to "warm-up" once the run count went from 3 to 6 (131K: 84 → 113.9 → 107; 524K: 56.6 → 101.8 → 99.0). 1M with `q4_0` did the opposite: `52.2 → 71.2 → 74.9 → 54.1 → 43.4` — it rises and then falls, which is not a warm-up and is why 1M is reported as **not usable**, not as "slow".

### Four-shot floor vs six-shot steady (2026-12-05)

The four-request protocol (first cold, last three steady) is good for comparability with the tables above, but it measures the **startup transient** as much as the steady state. Same engine, model and 700K window; only `--prefill` changes; six requests in one process, twice in each order (ABBA):

| chunk | r1 | r2 | r3 | r4 | r5 | r6 | four-shot floor (min r2–r4) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 73.5 | 83.5 | 89 | 90 | 87 | 88.5 | **83.5** |
| 8192 (`auto` picks this) | 94.5 | 96 | 93.5 | 92.5 | 90.5 | 88 | **92.5** |

Read with four shots, 8192 looks ~9 t/s (11 %) faster. Read with six, both settle at **~88–89**; the gap is the first three replies. Cold prefill was unchanged (1,837–1,991 t/s at both chunk sizes). So this lever buys a **startup transient**, not steady decode — and a four-shot floor alone should not decide a recommendation. When a four-shot gap is small enough to matter, run six and state which protocol the number comes from.

## The `STRATA_NO_ARENA_THP=1` trap (2026-12-05)

Every batch file behind our **first** table carried `set STRATA_NO_ARENA_THP=1` — copied from an earlier experiment and never questioned. Same command, same prompt file, clean cards, 262K int8, six requests in one process; only the exe or the variable changes:

| engine | `STRATA_NO_ARENA_THP` | six runs (t/s) | last three | spread |
|---|---|---:|---:|---:|
| 0.1.73 (our build) | unset | 86.2 / 106.7 / 119.1 / 118.1 / 118.2 / 117.9 | **118.1** | 0.3 % |
| 0.1.74 (official) | unset | 93.4 / 123.9 / 122.8 / 122.8 / 122.5 / 120.3 | **121.9** | 2.1 % |
| 0.1.73 (our build) | `1` | 84.1 / 115.7 / 106.5 / 104.8 / 103.4 / 115.6 | **107.9** | **11.3 %** |

- **Version is worth +3.2 %** (118.1 → 121.9), inside our ±11 % process spread — not a reason to switch on its own.
- **The variable is worth −8.6 % against the same engine** (118.1 → 107.9) and ~11 % against the official one, and it makes a flat tier jitter three times as much. We only measured the flag on our own build; the mechanism was not traced past the huge-page difference.

Engine-side evidence: with the flag the log says `large pages refused … using 4 KB pages`; without it, `large pages are resident without a lock`. We did not isolate the mechanism past that.

**Consequence:** every number in `data/measured-0173-prhead.tsv` (and the earlier 0.1.73 batches) is flag-on — treat those as ~9 % low and noisier. `data/measured.tsv` and every table in this README were measured with the flag **unset**; every future run should leave it unset and record whether it was set.

The `configs/*.json` files also carried `"STRATA_NO_ARENA_THP": "1"` in their `env` block; that line has been **removed** — shipping it would have taught readers to set the costly flag. `configs/` now has one file per tier, each naming its engine.

## The three traps

1. **`--vram-reserve-mib` and `--expert-cache` did not reach the allocator.** At 32K, `512` vs `1024` produce an identical 2,751 MiB free and an identical 10,240 slots; at 262K, `1024` vs `1536` and `--expert-cache 8192` likewise change nothing (`10,240` slots, `16,640 MiB` in the INFO line). The engine's own LOW warning recommends raising the reserve, and raising it does nothing. Whether this is a wiring bug or a precondition we missed is written up in a **draft issue (not yet filed)**; the effect on this table is that *no tier's free VRAM was tuned by us*.
2. **`--kv-resident` failed at load on engine 0.1.74 — it works on 0.1.77 (2026-12-08 update).** On 0.1.74, `--kv fp16 --kv-resident 20480` and `--kv int8 --kv-resident 20480` both abort with `cublasGemmEx` status 14. On **engine 0.1.77 (Strata 0.2.29)**, `--max-context 1048576 --kv int8 --kv-resident 20480` starts and runs: **10,240/10,240 experts resident**, decode **83.3 t/s** on a 2.2K prompt, no status 14, K/V 3.09 GiB in pinned RAM (MemAvail 8.96 GB at start). fp16 was not retested. `--ple-io ram` still fails earlier with Windows error 1453 (quota) on this 32 GB machine.
3. **More resident experts can be slower.** At 1M with `q4_0` KV: `--layer-split 12` keeps 9,609 experts and decodes at 52–79 t/s; `--layer-split 11` keeps **10,093** experts and decodes at 38–63. Decode follows the slowest card, not the residency rate: every layer moved onto the 2080Ti is a layer the faster sm_89 card does not execute.

## What did not work

- **1M context, int8 KV:** on 0.1.74 without `--kv-resident` this was experts → 6,761 and decode → 19 t/s. **2026-12-08, engine 0.1.77 with `--kv-resident 20480`:** 10,240/10,240 experts resident, decode 83.3 t/s on a 2.2K prompt — a working 1M path. **Long prompts measured 2026-12-08:** 92,025 tok → prefill **2,519 tok/s** (36.5 s), decode **119.5**, 60.3 GB read; 308,151 tok → prefill **2,304 tok/s** (133.7 s), decode **103.6**, 147.5 GB read (≈1.1 GB/s sustained).
  - **Clean-machine rows (2026-12-09):** QQ closed, voice stopped, 4080 at **7 MiB**, MemAvail **25.6 GB**, spectator window open, **3,840 expert slots**, **one request** per row, max 64 new tokens, fresh engine per row. 308,151 tok → prefill **2,339 tok/s**, decode **111.6**, 45.1 GB read, 4.55 GB free RAM; 524,277 tok → **2,032 / 94.0 / 61.5 GB / 4.48 GB**; 708,283 tok → **1,822 / 85.6 / 78.3 GB / 4.51 GB**; 924,409 tok → **1,624 / 90.4 / 86.2 GB / 4.40 GB**; 1,016,412 tok → **1,553 / 85.7 / 204.1 GB / 4.43 GB** (871/2,010 borrowed slots without a RAM copy). Single run per row; the decode column is not an ordering (924K's 90.4 vs 700K's 85.6 vs 1M's 85.7 is single-run noise). The earlier loaded-machine 524K runs (2,737 slots, QQ + whisper + SoVITS on the 4080) gave decode **47.0–66.9** and **351–711 GB** read — not comparable; record the 4080 occupancy and expert-slot count with every long-context number.
  - **Scope:** validated to **1,016,412 tokens = 96.9% of the 1,048,576 window**; a prompt that fills the window completely was not run (generation needs headroom). Memory, not speed, is the limit: free RAM after a 300K prompt was **0.49 GB** on the loaded machine and **4.55 GB** on the clean machine; after 524K **4.48 GB**, after 924K **4.40 GB**, after 1M **4.43 GB**. **Needle test (2026-12-09): four planted facts at 5/35/65/95% of a 1,016,526-token prompt → 4/4 exact retrieval** (single run; explicit facts only — reasoning/accuracy over long context is untested).
- **1M, `q4_0` KV:** starts with 9,609 experts, but decode never converges (43–79) — see trap #3. Superseded for the 1M use case by the int8 + `--kv-resident` path above; the `q4_0` shape is kept only as the measurement that shows residency and decode do not move together.
  - Context caveat: the engine warns `--max-context 1048576 is past the model's trained context of 262144 and no rope scaling is active`. Adding `--rope-scaling yarn --rope-scale 4` does **not** fix it — 6 runs on the official 0.1.74 gave `103.6 / 51.9 / 55.9 / 127.8 / 55.2 / 55.6`, i.e. still non-monotonic. The instability is not just missing YaRN.
- **Long prompts at 1M, `--kv-resident`:** the prompt path borrows 2,010 slots and **up to 2,010 of them have no RAM copy** (`streamed from the model file during every chunk`) — long-prompt prefill reads the model folder. Measured: 92,025 tok → 60.3 GB read, 308,151 tok → 147.5 GB (loaded machine); clean machine: 524,277 → **61.5 GB**, 708,283 → **78.3 GB**, 924,409 → **86.2 GB**, 1,016,412 → **204.1 GB**. No prefill stall was observed; the read total depends on how many borrowed slots lack a RAM copy (406/2,010 at 700K, 354/2,010 at 924K, 871/2,010 at 1M; the needle-test run at 1,016,526 tok read 227.5 GB). **A prompt filling the full 1,048,576 window is untested** (generation headroom). **Needle test (2026-12-09): 4/4 exact** — explicit-fact retrieval only; long-context reasoning/accuracy remains untested.
- **`--ple-io ram`:** Windows error 1453; `mmap` works.

## Next shape

The engine already carries a ladder of geometry headers: `q4_lite` (35B-A3B), `q4_mid` (122B-A10B class), `q4_big` (397B-A17B class), `q4_deep` (Flash-Next with 64 layers). Everything above the geometry flag — trunk view, merged-tensor split, PLE, `q4_0` KV, layer split — is expected to carry over unchanged.

A **dense** model (e.g. a 27B dense) is a different story: all five headers are MoE, and a dense model moves every weight per token. At ~14 GiB of Q4 weights and this pair's bandwidth, the arithmetic gives ≈28 ms/token ⇒ ~35 t/s ceiling, 25–30 in practice, against 104–116 t/s for the 3B-active MoE. Fine for chat; painful for agent loops.

## License — what covers what

- **Data and documentation** — `README.md`, `cases/`, `configs/`, `data/` — are licensed **CC BY 4.0** (`LICENSE`). Reuse and redistribution, including commercial, is fine with credit to this repository and the upstream engine authors (see "Why the PR" above), and an indication of changes.
- **Code** — currently none, but any scripts added later — is **MIT** (`LICENSE-MIT`).
- Neither licence covers the **engine binaries** (not redistributed here) or the **model weights** (their own licence; apache-2.0 per the published GGUF metadata).


