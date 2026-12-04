# Where weights, experts and KV live, and how they move

This page is for deciding where each part of a model sits on the machine these notes were written on and how the parts that do not fit get to
where they are used. It covers KV in VRAM and in host RAM, sliding-window KV, expert pools, the CPU/GPU split of
missed experts, streaming experts over PCIe, and switching between prefill and decode. `STRATEGIES.md` is the log of
what was tried and kept; this page explains the techniques and when each one applies, and cites the measurements.

The baseline is RustingStrata (`origin/main` = `0da5d11`, 2026-12-02) and its open branches, with Strata as the
reference engine. A tag after a number says where it was measured: **[9070]** this machine, **[3060]** the RTX 3060 /
Ryzen 7600X box (60-65 GB/s DRAM), **[4070S]** an RTX 4070 SUPER. Where a technique lives on a branch, the branch
is named; `pr166` and `kv-stage` are the Qwen3.8-Flash-Next campaign (`kv-stage` = `pr166` + 4 commits, and
`kv-stage~1` still holds the campaign notes that its last commit deleted). The extraction reports behind this page
are `mined/placement-docs.md` (docs, source, Strata) and `mined/placement-branches.md` (branches, notes, commits).

## The machine's numbers

Every placement decision is a comparison of these rates. They are what a byte costs on each path.

| path | rate | source |
|---|---|---|
| VRAM, card | 16 GB (15.9 GiB usable), ~640 GB/s (spec) | the desktop holds 0.1-3.3 GB of it, 1.6-1.8 GB typical |
| PCIe host -> card | Gen3 x16, 15.75 GB/s raw | `sysfs` `current_link_speed`: root port `00:03.1` and the card's upstream switch port `0a:00.0` train at 8 GT/s x16. `0b:00.0` and the GPU `0c:00.0` report 32 GT/s; that is the link inside the card |
| DMA from registered (pinned) host pages | 14.1 GB/s [9070] | `9aa366f` (pr166), Qwen expert staging |
| one host thread copying into the 64 MB pinned ring | ~10 GB/s [9070]; more threads did not help | RustingStrata `docs/HIP.md` §Inkling 2 |
| ring copy out of an unpinned mmap | ~5.5 GB/s [9070]; GigaChat staging ~4 GB/s | `notes/handoff_qwen.md` item 2 (kv-stage~1); `883b45f` |
| GPU kernels reading host memory in place (zero copy) | 11.8 GB/s [9070], and they hold the compute units while they wait | `9aa366f`, rejected |
| DDR4 dual channel, read | 36 GB/s; CPU expert matvecs reach 29 GB/s [9070] | `docs/HIP.md` §Inkling 2 decode |
| CPU | Ryzen 7 5700X, 8 cores / 16 threads, AVX2, no AVX-512 | `lscpu` |
| hipMalloc granularity | 2 MiB: a 1.05 MiB matrix takes 1.90x, 1.54 MiB 1.30x, >= 4 MiB 1.0x | `ds-expert-pool:docs/HIP.md` |

Three ratios follow, and most of what is below is one of them applied:

- An expert byte read once is about 2.5x cheaper on the CPU from DRAM (29-36 GB/s) than copied over PCIe (10-14 GB/s)
  and then read again on the card. With per-copy overhead it is worse: copying one missed Inkling expert up for one
  use cost 2.5 ms against 0.25 ms on the CPU [9070].
- An expert byte used by many tokens is cheaper to copy once: the copy is paid once, the CPU pays per token.
- The CPU experts and the copies share the same DRAM bus. GigaChat's CPU experts took 112-132 ms alone and
  225-266 ms beside the staging copies [3060]; at 44 GB/s the CPU alone was at the bus limit. Running both sides at
  once does not add their bandwidths.

## Put the right things in VRAM first

What is used by every token goes on the card before anything else, because it is read every token at VRAM speed
and would otherwise cross PCIe or DRAM every token:

1. Non-expert weights: attention, norms, shared experts, dense FFN layers, the output head.
2. The KV cache for the context actually in use (see the next two sections; this is not `--ctx` worth if the engine
   can grow it).
3. Prefill scratch for the chosen chunk: about 0.55 GB per 1024 rows on Inkling 2 [9070], 1.46 GB at chunk 4096
   and 5.4 GB at 16384 on Qwen3.8-Flash-Next [9070].
4. `--vram-margin` for the desktop. Under 3 GB free the desktop crashed during the Inkling margin sweep [9070].
5. Everything left goes to routed experts, ranked by how often they are used.

The engines do not follow this order literally. RustingStrata sizes the expert budget as free VRAM after load minus the
margin minus a per-architecture reserve (DeepSeek-family 80%, 95% with >= 8 GB free; GLM and Gemma 4 90%; Inkling
weights 60/90% then the pool after state). The per-engine table is in RustingStrata `docs/VRAM.md` on `vram-margin`.

Each GB of VRAM moved from KV or scratch to experts holds about 700 more experts on Qwen-class models (Strata
`docs/DETAILS.md`), and the hit rate decides decode: Qwen3.8-Flash-Next at 30K went from 25.1 to 31.3 tok/s decode
when `STRATA_EXPERT_MB` rose from 4000 to 7500 (1632 -> 3121 slots, hit rate 50.4 -> 70.7%) [9070].

Allocate experts from large chunks, not one buffer per matrix. With per-matrix `hipMalloc` the GigaChat expert cache
used ~1.6x the bytes it counted, and budget 8 filled 14.5 of 16 GiB in the first prompt chunk; carving experts from
64 MiB chunks (`STRATA_DS_ARENA`, `ds-expert-pool` `35a06dc`) dropped the peak at budget 4 from 8.5 to 6.8 GiB at the
same speed, and budget 8 peaked at 10.5 GiB [9070].

## Size KV in VRAM

Decode reads the whole KV of every full-attention layer each token, so KV that is in use belongs in VRAM. KV that
is reserved but not reached is VRAM taken from experts.

**Format.** `--kv q8` holds about half of f16 (345 vs 650 MB at 32K) for ~6% slower 32K decode and ~14% slower 32K
prefill. q4 (28%) and q2 (19%) were rejected on quality ("KV quantization makes the model much worse"). FP8 KV
(e4m3, per-32 scale) is the same size as q8_0 and less accurate on Gaussian blocks (2.38% vs 0.52% rel-L2), so it
is not worth a path (`docs-fp8`). On Inkling 2 any non-f16 cache falls back to the generic `ink_attn` kernel.

**Grow with the text instead of reserving `--ctx`.** A plain MoE slot in RustingStrata allocates the full `--ctx` up
front; dense models under `serve --parallel` grow from 512 rows (merged: Qwen3-4B, 64 slots fit instead of 12,
1725 vs 528 tok/s total [3060]). For MoE models growing is opt-in:

| technique | model | result | status |
|---|---|---|---|
| host-staged grow: copy the old rows to host RAM, free, allocate the larger cache, copy back; removes the old+new transient | Inkling 2 | pp4096 1139 -> 1217-1346, pp65536 659 -> 694-710; pool at 64K q8 1664 -> 1849 slots [9070] | `pr166`, `kv-stage` (`b7b38c5`) |
| `STRATA_KV_GROW_MOE=1`: one MoE slot starts at 512 rows and grows; expert slots take the rest | Qwen3.8-Flash-Next | `bench`: decode +2.6-5.2% (8K 35.8 -> 37.7, 64K 42.3 -> 44.7), +289 slots at 32K. `serve`: +10% at 8K but prefill drops past 32K (64K 547 vs 663, 120K 418 vs 643) and 120K decode 14.8 vs 22.2 [9070] | `pr166`, off; the serve loss is unexplained |
| release expert slots when a growth fails, host-stage the kept slots, retry once | Qwen MoE | a forced 120K run completes (ten 65-125 MB releases) where it used to abort [9070] | `pr166` |
| KV loan from the pool (drop the KV term from the pool's floor) | Inkling 2 | 185 slots reachable against 254 planned; the no-reserve build ran 280 tok/s prefill at 64K | dropped |

The 2.5x prefill figure for KV-grow in `handoff_kv_grow.md` came from a pre-merge tree at chunk 4096 and should not be
quoted for the flag (`notes/kv-grow-measured.md`).

Do not fall back from a growing cache to a fixed cap after the fact: `kv_store` writes absolute positions.

## Use sliding-window KV where the model has it

A sliding-window layer only attends the last `n_swa` positions, so its KV can be a ring of `n_swa` rows (position
`p` in row `p % n_swa`) instead of `--ctx` rows. With a 1-in-6 or 1-in-5 global layer mix, that makes the KV cost
nearly the global layers' alone.

| model | layer mix | what RustingStrata does with the KV |
|---|---|---|
| Inkling 2 | sliding window with sinks, full attention every sixth layer | GPU: ring of `n_swa` rows per sliding slot; only full-attention slots grow; the pool's KV floor counts only those. CPU path drains rows past `2*n_swa`. Prefill kernels count the ring row instead of a modulo per key (`a3a6968`). |
| Kolibri 1.1 | window of 513 on four of every five layers, an indexer picking 2048 keys on the fifth | rows pruned past `4*n_swa` |
| Gemma 4 | per-layer `sliding_window_pattern` | its forward is the CPU reference with matvecs sent to the GPU (`src/gemma4/forward.rs`): K/V is a full-length host `Vec` per layer and attention runs on the CPU, windowed on sliding layers. Windowing saves compute only. `--kv`, `--chunk`, `--parallel` have no effect on it. This is the likely reason its prefill is 70-80 tok/s |
| GigaChat 4 | three Gated DeltaNet layers then one MLA layer with one latent K/V head; the indexer picks 2048 keys | latent K/V in VRAM sized by `--ctx`; what grows with depth is the indexer's cost |
| Flint (main engine) | per-layer `swa` from the GGUF | windowed attention; every attention layer still allocates `kv0` rows (`gpu_model.rs`, `Mixer::Attn`), sliding or not |

On Inkling the payoff in compute is visible: sliding layers stay at 7.39 ms at positions 2048-6144 while full layers
grow 47.5 ns per key [9070]. The VRAM it saves has not been measured as a slot count on any model. Ring allocation in the main engine (Flint) and an on-card
attention path for Gemma 4 are open.

A related mechanism on `pr166` (`8b72204`): when a Qwen slot's cache cannot grow, it slides its window down in
128-row steps with positions kept absolute; logits and 40 greedy tokens matched a full cache. It is a fallback for a
full card; the model itself has no sliding layers.

## Put KV in host RAM only for long contexts, and do the attention where the KV is

Moving live KV off the card means each decode token reads it over a slower path. At 64K q8 on Qwen3.8-Flash-Next a
token reads 1.14 GB of KV; at 31 tok/s that is ~35 GB/s, about the whole DRAM bandwidth and 2.5x what PCIe Gen3
gives (`plan-borrowing.md` §"Keep resident K/V on the device"). So:

- **Reading host KV from the GPU over PCIe does not work at depth.** Rejected by arithmetic for the resident history.
- **Running decode attention on the CPU over host KV** reads at DRAM speed and sends only queries and results over
  PCIe. RustingStrata has it as `STRATA_KV_HOST=N|all` (layers from N on, mapped pinned 2 MB pages, CPU attention,
  `attn_merge` on the card; PR #106): 14.7 tok/s at 52K on Qwen3.8-27B [4070S]. Its prefill copies each host layer's
  prefix into a VRAM buffer pair and runs the normal kernel: 52K prefill 183 -> 658-698 tok/s [4070S]. **HIP got it
  on 2026-12-04** (`0d8cb1f`), backed by the same CUDA design; Vulkan still implements neither `alloc_host` nor
  `attn_host`. Measured at 256K context on Qwen4-35B-A3B [9070], against the same run with the K/V in VRAM: decode
  59.85 against 61.3 tok/s (−2.4 %), prefill 4.3 % ahead, the K/V bytes freed for experts, and KL divergence at 32K
  0.0077 against 0.0074 for f16 (`runs/qwen4-hip-256k-kv`, `runs/qwen4-hip-kld`). It competes with CPU experts for the
  same 36 GB/s, so it pays only past the context VRAM holds, and its prefill staging prefix is still a copy.
- **A VRAM window over a host copy** keeps the recent positions on the card and streams older blocks. Strata does
  this (`--kv-streaming`, auto from 64K, a 32,768-token window): 87.5-92.1% of block reads hit VRAM, 180-280 MiB
  per request read from RAM, 3.6 GB of RAM at 256K [9070]. The window is what gave Strata 3698 slots against
  RustingStrata's fewer at 32K on Qwen. RustingStrata has no equivalent.

On this machine host KV is only worth it when the alternative is no context at all or an expert pool too small to
decode at a useful rate. Inkling at `--ctx 262144` reserved so much KV that no pool was left and ran at CPU speed
without saying so.

## Choose which experts stay on the card

**Pool by routing frequency, with a saved profile.** Keep each layer's most-used experts in VRAM slots; count
routing, decay the counts, swap a few per token, save the counts per model. On Inkling 2 at a 12 GB budget the pool
holds 68% of the experts and keeps 98% of a token's uses in VRAM: decode 39.8 tok/s with fixed slabs, 49.7 with a
pool learned from nothing, 60.5 with a profile from one earlier run [9070]. A static placement from the profile
(no re-adapting in a run) made speculative tests deterministic and decode the same or faster (`86f23a1`).

**Adapt after a prompt, but protect what decode learned.** A prompt routes differently from a reply. Resetting the
counts after prefill cost Qwen's first reply 20.8 tok/s at 31.8% hit rate against 29.9-31.1 at 60-62% (#139); now a
prompt moves at most 10% of the slots (`STRATA_PREFILL_PROTECT=0` lets it place freely). One swap of clearly hotter
experts right after prefill gave Qwen3-80B decode 73-79 -> 92 tok/s CUDA, 49 -> 70 Vulkan (`1ce38a6`, card not named).
Adapt cadence (8/16, 4/16, 8 swaps/64) made no difference on Qwen3.8-Flash-Next (21.0 tok/s each).

**Residency changes greedy text.** Two more resident experts (4771 vs 4769) changed Qwen's greedy output after ~20
tokens, because a CPU-computed expert rounds differently. `--fixed-experts` is the parity mode everywhere.

## Split the missed experts between CPU and GPU

A routed expert not in VRAM can run on the CPU from the mapped file or be copied up and run on the card. The rates
above decide it, per expert, by how many tokens use it:

| phase | use per missed expert | cheaper side | measured |
|---|---|---|---|
| decode, one token | one matvec | CPU | Inkling: a copy cost 2.5 ms vs 0.25 ms on the CPU; picking by measured cost instead of balancing time took decode 34.5 -> 39.5 [9070]. Every miss on the CPU: RTX 2060 2.4 -> 6.1 tok/s, RTX 3060 at 27% VRAM 11.6 -> 16.5 (`389a929`) |
| prefill chunk, heavy experts | many rows | GPU (copy once) | Inkling staging in 2048-row chunks, see streaming |
| prefill chunk, light experts | few rows | CPU | Qwen, CPU takes the misses with the fewest (token, expert) pairs: pp4096 1042 -> 1291, pp9000 1024 -> 1153 [9070]; GigaChat per-layer: 525.6 -> 569.2 [3060] |
| batched decode (`serve --parallel`) | a few rows | both | Qwen, 28 clients: all misses on the CPU 96-100 tok/s, balanced share 167-168 [3060] |

How the share is chosen, in increasing order of risk to reproducibility:

- **Fixed:** Inkling gives every miss of a single decode token to the CPU unless `STRATA_DS_STAGE=1` (`share()` in
  `src/inkling2/forward.rs`), so a hit and a miss compute the same way every run (`49bb2e2`). Prompt chunks use a
  moving share that starts at 0.3; `STRATA_DS_CPU_SHARE` fixes both.
- **Per layer by token count:** GigaChat prefill; the middle layers have almost no misses, the last 13 most of them.
- **Balanced by timing:** Qwen's `PF_CPU_FRAC` starts at 0.4 and moves 0.02 per layer toward the side that finished
  first; Inkling's `STRATA_DS_STAGE=1` minimises `max((n_miss - s) * cpu, s * up)` from moving averages. Output then
  depends on timings. This is why `kv-stage` made the Qwen prefill share opt-in (`STRATA_PREFILL_CPU=1`) while
  `pr166` still has it on.

Strata's equivalent is `--pcie-frac`, the share of misses fetched over PCIe; on RDNA4 0.15 beat 0.55 by 10-26% decode
(8K-32K) on an R9700.

## Stream experts over PCIe

What decides the copy speed is where the bytes come from:

| source | rate / result | status |
|---|---|---|
| page cache via the 64 MB pinned ring (one host memcpy, then DMA) | ~5.5-10 GB/s [9070] | default |
| expert ranges `mlock`ed and registered with `hipHostRegister`, DMA straight from them | Qwen3.8-Flash-Next 4K 331 -> 676, 32K 458 -> 566 tok/s prefill, 57.6 GB locked (`STRATA_MLOCK_EXPERTS`, `pr166`); GigaChat `STRATA_DS_PIN` ~4 -> ~8 GB/s, pp4096 369 -> 452, 21.2 GB locked (`ds-expert-pool`); Inkling `STRATA_INK_PIN` 834 -> 855, 15.8 GB locked (merged) [9070] | opt-in; only when the model fits in RAM |
| GPU reads registered host pages directly (zero copy) | 11.8 vs 14.1 GB/s DMA, pp9000 953 -> 879 [9070] | rejected |
| a separate pinned RAM tier for staged experts | took RAM from the page cache of a model that did not fit: GigaChat prefill 538 -> 123-137 [3060, 30 GB] | reverted |
| huge pages on the expert map | null: file THP not in this kernel; anon THP 562 vs 565 tok/s | rejected |

Keep the page cache honest about what fits. Qwen3.8-Flash-Next is 112 GB, but its 50.7 GB n-gram table is read
sparsely; counting it made `fits_ram()` false, so every staged expert was dropped from the page cache after use.
Leaving it out took 32K prefill 323 -> 458 tok/s and minor faults 5.3 M -> 1.5 M [9070] (`6491b7d`, `pr166`).

Hide the copies behind compute:

- **Side stream, double-buffered staging.** Inkling copies a chunk's misses into two halves of 32 staging slots
  while the resident experts run: pp4096 775 -> 834, against 1105 with no copies at all [9070]. On Qwen the same
  idea (`beside`) gave +2% at 32K; on GigaChat nothing.
- **More staging slots are not free:** 64 or 96 instead of 32 were slower (838, 823) because each is a pool slot.
- **Prefetch a chunk's experts from disk as whole matrices** (`will_need` per matrix): GigaChat cold first prefill
  18.8-19.7 s -> 12.3-13.4 s [3060].
- **Warm up at load:** one untimed 512-token prefill so the first request does not read experts off disk
  (first request 125 -> 202 tok/s cold [3060]).

## Switch strategy between prefill and decode

Prefill and decode want different placements: prefill amortises a copy over the chunk's rows, decode does not.
What RustingStrata switches by phase today:

| switch | prefill | decode | where |
|---|---|---|---|
| staging | Inkling stages the chunk's misses into slots in rounds; GigaChat streams them through three 64 MB slots and never evicts during a chunk (pp3584 308 -> 374 [3060]) | every miss to the CPU, no copies | merged |
| CPU share | light experts to the CPU, per layer | its own share (Qwen starts at 0.5) | GigaChat merged; Qwen `pr166`/`kv-stage` |
| chunk size | per engine: Qwen 4096, Inkling 2048 rows (pp4096 278 -> 767 from 256 rows, peak 13.47 -> 14.61 GB [9070]), GigaChat best at 1536 [9070], Gemma 4 256, GLM 512, Hy4/Kolibri 1024 | one token | `calibrate` picks chunk, MTP drafts and the short threshold; a candidate must beat the default by >2% |
| short prompts | below `--short` (default 32) a prompt runs token by token | — | merged |
| attention kernel | Qwen QSA gather from 8K positions: 32K +14%, 64K +49%, 120K +85%; -5% at 8K [9070] | unchanged | `pr166` (`STRATA_QSA_GATHER`) |
| placement | at most 10% of slots move for a prompt; one swap after it | decode counts kept | merged |

What RustingStrata does not do: re-place experts wholesale for prefill and restore them for decode, or lend
decode's VRAM to prefill. Strata lends expert-cache slots to the prompt (slot 0 stays) and can unload the output head
for the prompt (`--prefill-head-alias`). RustingStrata has `lend`/`refill` over `ExpertCache` on `pr166`, exercised
on Qwen3.6-35B (449.5 MB, 248 slots lent, hit 61.2% vs 58.9%) but never wired into serve, and it cannot engage on
Qwen3.8-Flash-Next because a 2 GB pool cap leaves pools under the 128-slot keep.

## Measure a placement change

A placement switch is an environment variable or a flag, so it is one `leo-ab` experiment. Set `vram_margin_mb` so
the summary shows each arm's headroom, and keep the default `invalid_markers` so an arm that fell back to the CPU is
listed as INVALID instead of compared:

```toml
name = "ink-pin"
mode = "bench"
model = "<models dir>/Inkling-2-Mini-UD-Q4_K_XL.gguf"
bin = "<RustingStrata checkout>/target/release/rustingstrata"
args = ["--gpu", "--backend", "hip", "--pp", "4096", "--tg", "64", "--reps", "1", "--vram-margin", "3000"]
rounds = 2
vram_margin_mb = 3000

[[arm]]
label = "ring"

[[arm]]
label = "pin"
env = { STRATA_INK_PIN = "1" }
```

```sh
bin/leo-ab run ink-pin.toml --dry-run    # the four cells and their commands
bin/leo-ab run ink-pin.toml
```

The model path is an example; use the file you have. Check `leo-preflight` first, since the card is shared.

## What is not known yet

- PCIe copy rate as a function of chunk size and threads on this card, measured with a plain copy benchmark, not
  inferred from engine runs.
- VRAM saved by ring-allocated sliding-window KV, as slots, on Inkling 2 and Kolibri; and what the main engine and
  Gemma 4 would gain from ring allocation.
- Why host KV (`STRATA_KV_HOST`) loses decode at 256K even though it frees the K/V bytes: the CPU attention and the
  CPU experts contend for DRAM. The split of the two has not been measured.
- The host-KV prefill path still copies each host layer's prefix into a VRAM buffer; the cost of that prefix copy at
  depth is not measured.
- Why `STRATA_KV_GROW_MOE` loses prefill past 32K under `serve` and not under `bench`.
- Prefill borrowing of expert slots or of the output head in RustingStrata.
- `STRATA_MOE_PREFETCH`, `STRATA_COLD_KEEP` and `STRATA_DIRECT_ROWS` on this machine.
