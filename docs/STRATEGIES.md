# Speeding up a MoE engine on this machine: what to try, what it costs, how to measure it

This is what 23 Claude sessions between 2026-11-23 and 2026-12-02 learned while tuning RustingStrata on
one home desktop: Inkling 2 Mini (UD-Q4_K_XL) and Qwen3.8-Flash-Next (UD-IQ4_XS, 112 GB of which 60 GB are
experts), with Strata as the reference engine. The machine is one RX 9070 XT (16 GB, gfx1201) that also
drives the desktop, 94 GB of dual-channel DDR4 without swap, and PCIe 3.0. The notes are kept as a
record of one machine; the numbers are not a claim about any other. A model larger than the card
runs as a mixture-of-experts split: the most used experts sit in VRAM ("the pool"), the rest are copied
up per use or run on the CPU. Almost every payoff below is about where an expert is when a token needs it.
The tables were extended on 2026-12-04 with the Qwen4-35B-A3B runs in `runs/qwen4-hip-*` and a survey of
the engine's branches since 2026-11-26; those rows say which of the two they came from.

The source material was session reports kept outside this repository; the numbers below are from tool
output, and the rows they came from say which run.
A number marked **[T]** was seen in tool output; **[C]** is a claim or estimate nobody measured. Each
number is against the baseline named in its row, and payoffs do not add up: `STRATA_KV_GROW_MOE` gave
+152 % prefill at 4K on a branch without the memory-accounting fix and +4-6 % decode once it was
measured on the fixed tree. Per-knob detail for Inkling is in RustingStrata's `docs/HIP.md`; this
document does not repeat its tables.

## Decide whether a change is worth a measurement

One measurement cycle is expensive here, so the order of work matters more than the speed of any one
step. Across the 23 sessions there were 241 release builds with a median of 103 s each (about 5.5 h
in total, extrapolated from the 49 that printed their time), 206 direct `bench` runs, and 113 `sleep`
calls plus 448 polls waiting on them. Loading the 112 GB Qwen model takes 1-3 min, one serve ladder
of 8K/32K/64K/120K prompts 5-13 min, a 120K prefill alone 6-7 min. A served Inkling arm reads
16.8 GB through the page cache and can wait up to 180 s for its load.

Three habits cut the most of that cost:

1. **Measure before building.** The standing rule these sessions ran under was "do the measurement now first".
   A control run settles questions that reasoning does not: the serve-vs-bench decode gap (30 against
   21 tok/s) took eight A/B runs on hypotheses before one bench with the server's own prompt showed it
   was the prompt (hit rate 20.8 % on filler prose against 69 % on repeated text), not a serve bug.
2. **Re-measure the baseline after every fix that lands.** A plan written against an old profile
   prices its items against time that has since gone. The `beside` copy overlap was predicted from
   895 against 435 tok/s and measured +2 % once the accounting fix had removed most of the copies;
   the attention tile-skip measured -7 %.
3. **Check the arithmetic against the reference engine.** A spike closed itself as a no-go on a cost
   estimate 64x too high (priced per row instead of per block). The user's remark that Strata runs
   the very same model at 3x the speed was the check that found it.

## Choose a strategy by payoff and cost

The strategies are ordered by what they returned here, largest first. Cost means what the change
takes from the machine (VRAM, locked RAM, desktop headroom), from correctness (bit parity with the
Vulkan backend, greedy determinism), and from development time.

### Place the experts better

Expert placement decided most of the throughput on both models. The changes are small in code and
large in effect, and most cost RAM or VRAM headroom, not correctness.

| change | payoff | cost | verdict |
|---|---|---|---|
| `fits_ram` stops counting Qwen's 50.7 GB n-gram table (6491b7d) | 32K 323/16.4 → 458/27.2 tok/s prefill/decode (+42 %/+66 %), minor faults 5.3 M → 1.5 M [T] | an 81-line accounting fix | kept |
| `STRATA_MLOCK_EXPERTS=1` (Qwen) | 4K 331/23.9 → 676/31.5, 32K 458 → 566 prefill [T] | pins 57.6 GB of 94 GB; a plain `bench` does not set it, only the launchers | kept, opt-in |
| Inkling expert pool with a saved routing profile | decode 39.8 → 60.5 tok/s at a 12 GB budget [T] | greedy text no longer bit-identical to Vulkan; first start without a profile 49.7 | kept (`docs/HIP.md`, "The expert pool") |
| VRAM margin 3500 → 2500 → 1500 MB (Inkling) | decode 45.4 / 49.9 / 53.0, pp4096 794 / 828 / 860 [T] | 4.8 / 3.7 / 2.7 GB left for the desktop | 2500 default; under 3 GB free the desktop crashed |
| `STRATA_EXPERT_MB` 4000 → 7500 (Qwen, 30K) | decode 25.1 → 31.3, hit rate 50.4 → 70.7 % [T] | VRAM | explains Strata's slot advantage |
| `STRATA_INK_PIN=1` | pp4096 834 → 855, decode +1-2 tok/s [T] | 15.8 GB RAM locked while loaded | launcher sets it |
| scratch lent from the pool tail | +2.3 points hit rate on a 21 GB model [T] | complex; inert on the 112 GB model (pools capped at 2 GB) | kept as fallback |
| `MADV_HUGEPAGE`, anonymous THP copy of the experts | none: 4K 704 vs 676, worker 18.4 vs 18.7 ms [T] | the kernel lacks `READ_ONLY_THP_FOR_FS` | dead end |
| zero-copy expert reads, `--threads` 6/12/16, reset/adapt cadence | none or slower [T] | | dead end |

### Batch the prompt and hide the copies

Prefill on a model larger than VRAM is bound by expert copies. Bigger chunks reuse each copied expert
for more rows, and a second stream overlaps the copies with compute. Each step costs VRAM, which
competes with the pool.

| change | payoff | cost | verdict |
|---|---|---|---|
| Inkling prompt chunk 256 → 2048 rows (`STRATA_DS_PF_TOKENS`) | pp4096 278 → 767 [T] | 0.55 GB VRAM per 1024 rows; 4096 rows (891) left the desktop 1.6 GB | 2048 kept |
| copies on a side stream (`htod_side`) | pp4096 775 → 834 [T] | | kept |
| pinned `htod` path (lost in a merge, restored 6f99e11) | Qwen 32K prefill 555 → 1002 [T] | a merge can drop it with no error and no test failure | re-measure after every merge |
| CPU takes a share of the experts during prefill | +10-12 % at 4K/9K, +13-17 % at 64K-256K [T] | changed greedy text after ~6 tokens; review made it opt-in (`STRATA_PREFILL_CPU=1`) | opt-in |
| 64 or 96 staging slots instead of 32 | 838, 823 against 855 [T] | each staging slot is one pool slot less | dead end |
| Qwen chunk 16384 | | scratch 5.4 GB takes expert slots | not worth it |

### Replace or fix a kernel

Kernel work paid where a kernel was wrong or did the work in the wrong shape. It did not pay where
the profile showed a kernel at under ~15 % of the time.

| change | payoff | cost | verdict |
|---|---|---|---|
| Inkling: the kernels CUDA used with two cards (`kp16` prompt attention, tiled controllers) | pp4096 ~900 → ~1650, decode within noise [T] | sums in another order: greedy text may differ at a near tie | default |
| Qwen QSA gather prefill kernel (`STRATA_QSA_GATHER`) | 32K +14 %, 64K +49 %, 120K +85 %; gap to Strata at 120K 5.9x → 3.2x [T]; 8K -5 % | fp32, so no bit parity with the f16 tile path | default from 8192 positions |
| f16 GQA decode kernel returned zeros on HIP | drafter decode 13.0 → 63.9 (acceptance 0 % → 100 %) [T] | one-line guard | fixed |
| QSA mask tiling at head dim 256 | dropped keys 112-127 of every 128 (correctness) | the old test passed `qm=0` | fixed |
| attention tile-skip, softmax rescale skip, `ink_mix` rewrite | -7 %, -2 to -6 %, +2 % [T] | | reverted |
| parallel graph branches (Inkling) | decode 66 → 16 [T] | | dead end |
| `STRATA_VERIFY_GEMM=2` on HIP | 17-23 % slower [T] | | documented, off |
| int8 WMMA prefill GEMM, chunked delta-rule scan | ceiling ~4 % of prefill [C from kernel share]; int8 6.6-16x slower in the inner loop [T] | | not built (`docs/HIP.md`) |
| dense GEMV rows per warp sized to two blocks per CU (`rpw_dense`, `6bb2333`) | Qwen4-35B-A3B decode 76.4 → 87.7 tok/s at 512, 71.2 → 81.2 at 4096; prefill within noise [T] (`runs/qwen4-hip-rpw`, 3 rounds) | the CU count comes back as WGPs on RDNA and is doubled for gfx10-12; below that the rule sizes launches for half the card. The best rows-per-warp is the one giving ~2 blocks a CU, not a fixed row threshold: `hc_attn_up 8192x256` Q8_0 measures 12.9/25.5/22.5/6.7/9.2 µs at rows-per-warp 1/2/4/8/16 [T, engine microbench] | kept |
| the same rule for MoE GEMVs, plus the CU count fixed (`7c20ce2`) | Qwen4 decode +4.9 % at 512, +3.9 % at 4096 over `d5aff37`; prefill within noise [T] (`runs/qwen4-hip-moe-rpw`, 3 rounds) | MoE shapes with `cols <= 512` still take rows-per-warp 2 outright, because the rule lands wrong there | kept |
| dense weights in 64 MiB first-fit chunks instead of one `hipMalloc` each (`arena.rs`, `745188c`) | 518 MB back from allocation rounding: load plan 4256 → 3738 MB, 487 dense tensors under 2 MiB in Qwen4 share chunks, decode within noise, hit rate 95.8 → 96.3 % [T] (`runs/qwen4-hip-arena`) | a tensor of half a chunk or more, or one the backend converts, still takes its own buffer (`STRATA_WEIGHT_ARENA=0` restores the old path) | kept |

### Speculative decoding

A drafter pays only when the text repeats or the verify step is cheap. On this machine verifying a
block is expensive, so every drafter was measured on realistic text before it was kept.

| change | payoff | cost | verdict |
|---|---|---|---|
| Qwen DFlash2 `--mtp 5` at 8K | 37.2 → 42.2 tok/s (72 % accepted); mtp 3: 40.1, mtp 7: 39.9 [T] | | use 5, not yet the default |
| Qwen4-35B-A3B native MTP, `--mtp` 0..3 at pp 512 and 4096, `STRATA_MLOCK_EXPERTS=1` | at a 512-token prompt decode 95.5 (mtp 0) → 109.9 (mtp 1) → 106.5 (mtp 2) → 101.7 (mtp 3) [T, ±0.2 %]; at 4096 the peak is mtp 2 (97.0 against 90.1, +7.7 %), mtp 3 only +2.7 %; prefill −1.7 to −2.1 % at 4096, and pp512 prefill falls 745 → 707 as mtp rises [T] (`runs/qwen4-hip-mtp`, 2 rounds) | the MTP block is fed during prefill, so prefill pays; expert hit rate drops 1.6-2.7 points at 4096 because the drafted rows change which experts are wanted | mtp 1 at short prompts, mtp 2 at 4K and up; not a default |
| Inkling n-gram drafter, copy/paste and fresh code | 56.5 → 64.5 and 50.8 → 55.0 [T] | on the repeating bench text 63.4 → 74.6 at 92.7 % acceptance, which no real request reaches | opt-in |
| Inkling n-gram controllers on a multi-turn edit and prose scenario | -5 to -17 % against no drafter (49.3) [T]; pinned on -27 % | | stays opt-in (b8247d3 on `dspark-fix`) |
| Inkling DSpark / DFlash2 block 8 | -33 to -69 % everywhere [T] | verify costs ~26 ms + 11.3 ms per row against 17.4 ms per plain token | dead end until a cheaper verify; porting `step_fast`'s mailbox to n rows is ~1 week [C] |

### Size the KV cache

The KV cache competes with the pool for VRAM. Growing it with the text gives the pool more slots on
short prompts. Quantizing it below q8 was rejected on quality ("KV quantization makes the model much
worse, we won't do that").

| change | payoff | cost | verdict |
|---|---|---|---|
| `STRATA_KV_GROW_MOE` (Qwen) | bench +2.6-5.2 % decode, +289 slots at 32K [T]; under serve prefill drops past 32K (120K: 418 vs 643) and decode 14.8 vs 22.2 [T] | grew into an OOM once at margin 2048; falling back to a fixed cap is unsafe because `kv_store` writes absolute positions | off by default; the serve regression is unexplained |
| Inkling host-staged KV grow | +5-7 % (1139/659 → 1217-1346/694-710) [T] | | kept |
| Inkling KV loan from the pool | worth 185 slots at 64K against the 254 the plan assumed [T] | | dropped |
| Qwen4-35B-A3B q8 KV at 256K context | decode +11.4 %, prefill +4.4 % against f16 KV at the same 256K [T] (`runs/qwen4-hip-256k-kv`, 2 rounds); KL divergence against llama.cpp at 32K 0.0077 against 0.0074 for f16 (±0.0002), same top-token 94.08 % [T] | q8 is the floor here; the earlier "much worse" verdict was about taking KV below q8 | kept |
| Qwen4-35B-A3B K/V in mapped host RAM (`STRATA_KV_HOST`, `0d8cb1f`) | decode −2.4 % at 256K with the K/V out of VRAM, so the experts get the slots [T] (`runs/qwen4-hip-256k-kv`); KL at 32K 0.0077 against 0.0074 f16, same top-token 94.08 % [T] | needs the CPU decode attention and pinned 2 MB pages; it competes with CPU experts for the same 36 GB/s, and is worth it only past the context VRAM holds | kept, opt-in |

### Copy a rival's configuration

The Inkling gap to PolyStrata looked like 2x. About a third of it was PolyStrata's lossy settings
(attention requantized to q5_0, bf16 loop, tail-skip 4); at identical settings the gap was 1.3x decode
and 1.65x at pp4096 [T]. Strata's no-drafter numbers need its `--spec 2`, its default config drafts
with DFlash2, and both engines were checked to decode greedily before their numbers were compared.
A rival's number is a target only at the same settings, and finding out what its settings are is
part of the cost of the comparison.

## Run a comparison that holds up

Most of the re-runs came from comparisons that measured something other than the change. The rules
below each answer a failure from the sessions; `leo-ab` enforces the ones a program can check:

```sh
bin/leo-preflight                                   # quiet enough to measure now?
bin/leo-ab run examples/env-knob.toml --dry-run     # the cells and exact commands
bin/leo-ab run examples/env-knob.toml               # results in runs/kv-grow-moe/<stamp>/summary.md
```

**Start from a quiet machine.** The card also drives the desktop, and `hipMemGetInfo` does not count
the desktop's VRAM: a test pass sized from it crashed the GPU driver on 2026-11-23. Keep 3 GB free by
the card's sysfs counter, keep the 1-minute load under 3, and run nothing else on the card. A
regression suite at load 11-18 turned a chunk-size matrix into garbage (decode 0.8 tok/s), an rsync
moved prefill 4-8 %, an orphaned subagent poll loop spinning one core for 25 h produced a 357 against
993 outlier, and two agents on the same card read the same binary at 39.8 and 51.2 tok/s.
`leo-preflight` checks all of this; `leo-ab` runs it before every cell.

**Interleave the arms and measure the noise.** Two runs of the same configuration differ by 1-10 %
here, and more when the desktop's VRAM use changes between them (a browser moved one result from 1504
to 1268 tok/s). `leo-ab` runs the arms in ABBA order and prints the first arm's spread as the noise
floor; a delta inside it is not a result. Use three rounds for a change expected under 5 %.

**Hold every setting but the one under test.** Stray `--ctx 16384 --kv q8` flags cost about 60 % on
one run; `STRATA_DS_PROF=1` costs throughput; bench uses chunk 2048 where serve uses 4096; a plain
`bench` does not set `STRATA_MLOCK_EXPERTS`, which the launchers do. Pin chunk, ctx, kv and mtp in the
experiment's base arguments. `leo-ab` stops when two arms' bench records differ in a field no arm sets.

**Start every arm from the same routing profile.** A run without a saved profile and one with it
differ by about 30 % in prefill and 20 % in decode on Inkling (330 against 436, 50 against 60 tok/s), and every run rewrites the profile on
exit, so the arm that runs second inherits the first one's routing. `leo-ab` gives each run a private
cache dir with a copy of one profile snapshot (`profile = "current" | "cold" | DIR`).

**Use the prompts the change is for.** Bench's built-in prose routes few experts, so expert-cache
results on it do not transfer; repeated filler gives an n-gram drafter 92.7 % acceptance; `bench`
drafts only 3-4 times per 120 tokens, which made one controller A/B measure nothing. Use
`--prompt-file` with real source or prose, or serve mode with a multi-turn scenario.

**Know which binary ran.** The launcher pointed at a vanished worktree, the main checkout held an
`inkling-port` build, and a "growing KV" result turned out to come from the fixed-KV run.
`leo-bin` keeps one binary per commit (and per uncommitted diff), and `leo-ab` stores the binary's
hash and commit in every result and warns when two arms run the same binary with the same settings.

**Keep run data on disk, not in /tmp.** `/tmp` is tmpfs on this machine: up to 48 GB of the 94 GB of
RAM, with no swap behind it. Logs, traces, copied binaries and benchmark output kept there lower the
RAM that the next run sees, and the engine sizes its RAM tier, `fits_ram` and the mlock decision from
free RAM, so a series that writes into `/tmp` drifts against itself. A worktree with its `target/`
on `/tmp` (as `/tmp/rs-inkling` was) holds several GB of RAM. `/tmp` is also cleared by a reboot: the
2026-12-02 reboot deleted 45 of the 51 scripts written there, with the results of the series they
ran. Results go under `runs/` in this repo, binaries under `bins/`, build trees under
`~/.cache/leo-build`; `leo-preflight` fails when `/tmp` holds more than 4 GB.

**Check the reply, not only the speed.** Serve mode already sent every arm the same greedy,
thinking-off requests. `leo-ab` now stores a hash of each arm's reply (`reply_check = true`, the default)
and names an arm whose text differs from the base's: a gain that changed the output is not a gain, and
that is the "greedy text may differ" cost the strategy tables list for kernel reorderings and lossy
settings. It cannot judge quality, only sameness; a change meant to alter the text has no baseline to
match, so set `reply_check = false` there.

**Ask the earlier runs before spending a cell.** `bin/leo-cells` reads every `runs/<series>/<stamp>/`
and prints what was measured, and `leo-ab run` prints what earlier series did with the same arms
before its first cell. Record the judgement once with `leo-cells --verdict kept|reverted|dead-end --why
"..." <rundir>`; `--for new.toml` then shows it beside the numbers. Failures carry one class
(`oom`, `cpu_fallback`, `timeout`, `no_record`, `preflight`, `harness`, `mismatch`, `vram_watch`) in
every result, so a series that died the same way twice is visible.

**Check the flag exists before the cell fails.** With `flag_ok = ["<flag>", ...]` the run asks the real binary
(`bench --help`, or `flag_ok_argv`) and refuses, exit 4, a flag no arm lists the engine does not know. A
renamed flag after a rebase otherwise costs a cell and reads as an engine error. A flag the help hides
passes unchecked.

**Report a result with its conditions.** A number without its baseline, context length, budget and
the desktop's VRAM use at the time cannot be compared later. A disturbed run is dropped and redone,
not averaged in, and a noisy number does not go into a doc.

## Delegate the work that a command can check

Subagents did most of the implementation (16 deepseek-exec runs, 8 Opus or general-purpose, 3 GLM
reviews). A delegated task worked when it had a written spec, the files to change, and a command that
proved it done: the accounting fix, mlock, the gather kernel, the GQA fix and the OOM release all came
back usable. Open questions did not: a parallel-branches agent ran for about two hours without
reporting a 4x slowdown, a spike closed itself on wrong arithmetic, and a sliding-window agent never
ran its change on hardware. Every returned diff was re-read and its test re-run in the parent session,
which caught all of these.

Rules that came out of it: never pass `model` to deepseek-exec (it routes to Claude and used up the
weekly quota on 2026-11-30); give every agent a stop rule and a time budget; no agent starts GPU work
while another holds the card; an agent's waits need a timeout, and its background loops must end with
it. Keep a patch of every agent's diff before running an A/B that checks out other commits: the mlock
diff was lost to a `git checkout` and had to be re-applied from the agent's transcript.

**Look at what the kernels cost.** `leo-kernel` reads the resource fields clang records in each
`.amdgcn` the engine cache holds: VGPRs, LDS, spill slots and private bytes. On gfx1201 that is
1536 VGPRs per SIMD in 24-VGPR blocks and 16 wave slots, so every step above 96 VGPRs costs a slot and
64 KiB is the LDS work-group cap. These are the ISA's limits, the same on every board with the target
(R9700 and 9070 XT are one die; only the cache-side numbers in AMD's RDNA4 material are the R9700's).
`leo-kernel --only-spilled` names the kernels pushed into scratch, and an experiment with
`kernel_resources = true` stores each cell's summary in its result. On this machine's cache the big
prefill attention kernels sit at 256 VGPRs (5 wave slots) with 111-910 spill slots, so they are the
first place a register budget buys something.

## Find where the time goes

`leo-rocprof run` profiles one run and lists kernels by total time; `leo-rocprof diff` puts two
profiles side by side. The kernel trace does not include `hipMemcpyAsync`, so the staging copies that
dominate prefill on a model larger than VRAM do not appear in it. Compare wall time (from `leo-ab`)
against total kernel time to see how much is copies and CPU. The tracer also slows the loop it traces
(about 7x on Qwen4-35B-A3B decode, GPU 12% busy), so kernel durations are usable but the gaps
between kernels are not; a host wait (CPU worker, spin) reads far too long. On Inkling decode the CPU
worker's share is in `STRATA_DS_PROF=1` output; on Qwen it is `worker busy` in the bench log. Neither
should be set in an A/B run, since both cost throughput.

## What is open

These are measured gaps without a cause or a fix, in the order they would pay:

- No full 8K/32K/64K/120K ladder against Strata exists on the current tree; the last pair (main
  against kv-stage, 2026-12-02) has RustingStrata at 646-690 prefill against Strata's 1440-2230 from
  an older run, because Strata's watchdog stopped both of its attempts at a 2048 MB reserve.
- Qwen decode at 64K (19.5 tok/s) is out of line with 32K and 120K (33.9, 32.2).
- `STRATA_KV_GROW_MOE` loses prefill past 32K under serve but not under bench.
- Inkling drafters wait for a cheaper verify step.
- GigaChat4 (Q4_K_M, 23.25 GB, 192 experts per layer) needs the expert-cache path; which of the Qwen
  and Inkling work carries over has not been measured yet.
