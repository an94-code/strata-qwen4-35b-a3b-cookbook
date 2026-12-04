# logs/

Kept out of git (see `.gitignore`): they are large and machine-specific. What to grep for instead, in the order it appears:

| line | meaning |
|---|---|
| `compiled geometry q4_lite` | the build really is the q4_lite one |
| `expert cache -> N slots` | residency: compare against 10,240 (40 × 256) |
| `lend sizing at chunk N` / `prompt chunk auto` | prefill block and borrowed slots |
| `K of them keep their experts in RAM` | how many experts are actually RAM-backed |
| `PLE` + `direct`/`mmap`/`ram` | which PLE I/O mode won; `direct` is the slow one |
| `LOW` / `free VRAM` | the engine's own warning when the small card is full |
| `strata generate:` + a message | every refusal path is prefixed like this |

Report a run with: engine version + git sha, geometry, ctx, kv, layer_split, the `expert cache ->` line, both cards' free VRAM, prefill and decode (in-process, ≥4 runs).
