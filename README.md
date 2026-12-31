# llm_engine_optimization

Tools that answer "did that change actually make the engine faster" on a home machine: one desktop,
one consumer card, no second machine to hold a baseline. The engine they were built around is
RustingStrata, running Qwen3.8-Flash-Next and Inkling 2 Mini with the experts mixed between an RX
9070 XT 16 GB and 94 GB of DDR4; the notes come from its tuning sessions of November 2026. A change
is an experiment file: two arms that differ in one setting, interleaved runs with a measured noise
floor, the same routing profile for every arm, and a record of which binary produced which number.
The loop is the one [ROCm Hyperloom](#related-work) runs, adapted for one card in a desktop that
also uses it. The tools are based on RustingStrata: bench mode reads its `strata.bench.v1` record and
the kernel tools read the kernels hiprtc leaves in its cache. The measurement rules and the A/B itself
are engine-agnostic, and serve mode runs any engine with an OpenAI-compatible endpoint. Two more
engines are checked out alongside it and are the obvious next test of that claim: Strata through its
serve endpoint, which needs only an arm with `cmd`; and llama.cpp, whose `llama-bench -o json` is a
different record that `leo-ab.metrics` does not read yet.

```sh
bin/leo-preflight
# ok    vram free 14345/16304 MB  load 0.72  ram avail 82602 MB  /tmp 1987 MB
bin/leo-ab run examples/env-knob.toml --dry-run     # the cells and commands it would run
bin/leo-ab run examples/env-knob.toml               # run it
```

`docs/STRATEGIES.md` lists what was tried, what each change returned and what it cost, and the
rules a measurement has to follow here. `docs/PLACEMENT.md` explains where weights, experts and KV
should live on this machine and how to move what does not fit, with the RustingStrata measurements behind each rule.

These are the tools the notes were made with, not a product: the measurement rules come first and the
code is small enough to read before you run it. They were checked on one machine (RX 9070 XT, gfx1201,
ROCm on Linux) and make assumptions about it that are named in [Port to another card](#port-to-another-card).
They need Python 3.11 or newer and bash. Bench mode needs nothing else. Serve mode starts each arm's
server as a child of `leo-ab`, waits for `/v1/models`, times the requests with `leo-harness` and stops
it on the way out; the server must be the one in the arm's `bin`/`cmd`, not one already running.

## Give an agent the measuring rules

`skills/leo/` is an agent skill, not a README: the order to run the tools in, the rules that make a run
comparable, and the steps to write an experiment and record a verdict. A Claude Code user installs it by
linking it into their skills directory, and every later session picks it up by its description:

```sh
ln -s "$PWD/skills/leo" ~/.claude/skills/leo
```

Any other agent framework can read `skills/leo/SKILL.md` directly; it is plain Markdown with a short
front matter. `docs/KERNEL-WORKFLOW.md` is the longer procedure for reviewing one kernel; it assumes RustingStrata's
`src/cuda/kernels.cu`, which hiprtc compiles at run time into `~/.cache/rusting_strata/<hash>.amdgcn`.

The loop a session runs, with the command that proves each step:

```sh
bin/leo-preflight                                   # quiet card, or stop here
bin/leo-rocprof run runs/prof-attn -- <test-or-bench-cmd>   # which kernel has the time
bin/leo-kernel --only-spilled                       # what the compiler gave it
bin/leo-cells --for examples/kernel-attn.toml       # what was already measured
bin/leo-ab run examples/kernel-attn.toml            # the A/B, three rounds for a kernel
bin/leo-cells --verdict kept --why "..." RUNDIR     # write the judgement back
```

A kernel edit goes to a subagent with its device test as the acceptance check
(`STRATA_TEST_BACKENDS=hip cargo test --release --test inkling2_prefill`); the A/B stays in the main
session, because two agents on one card measured 39.8 against 51.2 tok/s on the same binary.
`examples/kernel-attn.toml` is a working two-arm kernel experiment with `kernel_resources = true`.

## Check that the machine is quiet

`leo-preflight` prints one line and exits 1 when a run now would not be comparable: under 3 GB of VRAM
free by the card's sysfs counter (which, unlike `hipMemGetInfo`, counts the desktop), 1-minute load
of a quarter of the threads or more (3 at least), a listener on an engine port (8081 8082 8083 8090), a `rustingstrata` or `strata` process,
or more than 4 GB held in `/tmp`. `--json` gives the same facts for a log; thresholds are flags or
`LEO_VRAM_FREE_MB`, `LEO_MAX_LOAD`, `LEO_MAX_TMPFS_MB`. With an AMD iGPU and an NVIDIA card, the larger card
is used and the line names it; `LEO_GPU=amd|nvidia` forces one.

## Record a run from start to end

`leo-watch` wraps any command and samples the machine four times a second until it ends: VRAM, GPU load,
power, temperatures and clocks (AMD, or NVIDIA through one running `nvidia-smi`), CPU load, free RAM, and
the command's RSS and disk reads. It prints one line with the VRAM before and at the peak, and with `-o`
also writes every sample as CSV and a summary as JSON. State the peak when two runs are compared: a
smaller expert cache looks like a slower build.

```sh
bin/leo-watch -o runs/before -- rustingstrata bench --model m.gguf --gpu
bin/leo-watch --show runs/*.json        # one line a run
```

## Compare two settings

An experiment is a TOML file with the base command and two or more arms. Each arm may add environment
variables (`env`), flags (`args`), use another binary (`bin`) or model (`model`), or in serve mode run
another engine entirely (`cmd`, with its own `port`). `examples/env-knob.toml` is the smallest one:

```toml
name = "kv-grow-moe"
mode = "bench"
model = "<models dir>/UD-IQ4_XS-v3.1/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
bin = "<RustingStrata checkout>/target/release/rustingstrata"
args = ["--gpu", "--backend", "hip", "--pp", "4096,32768", "--tg", "64", "--reps", "1", "--chunk", "4096", ...]
rounds = 2
profile = "current"

[[arm]]
label = "base"

[[arm]]
label = "grow"
env = { STRATA_KV_GROW_MOE = "1" }
```

`leo-ab run` executes rounds of all arms, reversing the order every other round (base, grow, grow,
base), and prints the medians with the first arm's spread as the noise floor. The table below is
from the test run against a stub engine, not a real measurement:

```
| metric | base (median, spread) | grow (median, vs base) |
|---|---|---|
| pp512 prefill | 807.2 (±0.7%) | 792.3 (-1.8%) |
| pp512 decode | 50.05 (±3.0%) | 60.8 (+21.5%) |
```

A delta no larger than the spread is printed as `within noise`. A first cell that runs cold (a model bigger
than RAM, a cold disk cache) widens that spread; `warmup = true` runs one throwaway cell of the first arm
before round 1 and leaves it out of the medians. The summary warns when an arm's cells differ by over 30 %. Before each cell it runs
`leo-preflight` (waiting up to `settle_s`, 60 s, for the previous process to release the card) and
stops when the check fails; `leo-ab resume RUNDIR` continues from the first missing cell. During a cell
it samples VRAM every 2 s, records the peak, and stops the engine when free VRAM drops under
`vram_watch_mb` (256; keep it under the engine's own VRAM margin, or a full card stops every cell). It stops the series when two arms' bench records differ in ctx, chunk, kv,
mtp, tg, reps, backend or model although no arm sets that flag, because that is a configuration
mistake and not a result. A field the engine derives from an arm's flag counts as set: two arms with
different `--pp` have different ctx (pp plus the model's reserve) and that is the experiment. List
the field in `allow_differ` to admit any other difference on purpose.

An engine that runs out of VRAM on the GPU prints a line such as `falling back to host chunk path`
or `runs on the CPU`, then exits 0 with a much lower speed. A cell whose `engine.log` contains one of
`invalid_markers` (default those two, `[]` disables the check) is invalid: it is left out of the
medians like a failed one, the header counts it separately, and the summary lists the log line. It does
not stop the series, and `resume` does not rerun it. An engine that exits 0 but writes no `bench.json`
is an error.

With `vram_margin_mb` set, the card's total VRAM minus the margin is a ceiling for the cell. Peak VRAM is
sampled every `sample_s` (2 s) starting immediately; a cell above the ceiling stays in the medians,
because its speed is real, but the summary lists it as over the margin and the table gains a
`VRAM headroom MB` row (negative when it is over). `LEO_VRAM_CARD` points the sampler at a directory
holding `mem_info_vram_total` and `mem_info_vram_used` instead of the card's sysfs node.

Each cell runs with its own `XDG_CACHE_HOME`: links to the real cache, and a private copy of the
engine's routing profiles taken once at the start (`profile = "current"`), none (`"cold"`), or from a
directory. Every arm starts from the same profile, and `~/.cache/rusting_strata` keeps the user's own.
Kernels a cell compiles are copied back to the real cache.

The remaining keys and their defaults are in the docstring at the top of `bin/leo-ab`:
`rounds` 2, `port` 8083, `sizes` (serve) 500,8000,32000, `max_tokens` 64, `load_timeout` 900 s,
`cell_timeout` 3600 s, `vram_margin_mb` (off), `sample_s` 2, `invalid_markers` (see above),
`allow_differ` [], `preflight` (extra `leo-preflight` flags) [].

## Compare two commits without rebuilding

`leo-bin` builds a commit once and keeps the binary, so an A/B between versions is two paths in the
experiment file and no checkout:

```sh
bin/leo-bin build <RustingStrata checkout> origin/main     # clean commit, in leo-bin's own worktree
bin/leo-bin snap  <a branch's worktree>          # a tree as it is, uncommitted edits included
bin/leo-bin ls
```

The last line printed is the binary path. `build` uses one build worktree per repository under
`~/.cache/leo-build/<repo>/` with its own target dir, so later commits build incrementally; it appears
in `git worktree list`. `snap` adds the hash of `git diff HEAD` to the key and saves the diff beside
the binary. Each binary has a `leo-bin.json` (commit, subject, diff hash, cargo arguments, build time),
which `leo-ab` copies into every result. `examples/two-commits.toml` shows the experiment side.

## Compare against Strata

Serve mode starts each arm's server, waits for `/v1/models`, and sends the same streamed, greedy,
thinking-off requests to every arm with `leo-harness`; the first prompt size is a warm-up and is left
out of the summary. An arm with `cmd` runs that command instead of the base binary and gets none of
the base `env` or `args`, so `STRATA_*` variables meant for RustingStrata do not reach Strata. See
`examples/vs-strata-serve.toml`. `leo-harness` also runs on its own against any OpenAI-compatible
server, and `--prompt-file` replaces its filler paragraph with real text.

## Ask what earlier runs measured

`bin/leo-cells` indexes `runs/` without a second store: one line per series with its arms, cells and
failure classes, and `--for` on a planned experiment prints the arms it has already measured.

```sh
bin/leo-cells                                   # every series, newest first
bin/leo-cells --model Qwen3.6 --env STRATA_EXPERT_MB=* --verbose
bin/leo-cells --for runs/qwen36-hip-baseline.toml
bin/leo-cells --verdict kept --why "margin 1 GB wins at 4K and 32K" runs/qwen36-hip-baseline/20261203-182215
```

`leo-ab run` prints the same priors before its first cell. A serve arm whose greedy reply differs from
the base's is named in the summary (a hash of each reply is stored; `reply_check = false` for a change
meant to alter the text). `flag_ok` refuses a flag the built binary's help does not list, before a cell.

## Check what the kernels cost

`bin/leo-kernel` reads the VGPR, LDS and spill fields clang writes into every `.amdgcn` in the engine
cache, and the RDNA/CDNA occupancy steps they cross. `kernel_resources = true` stores each cell's
summary; `--only-spilled` is the short list.

```sh
bin/leo-kernel --top 20                          # the whole cache, worst first
bin/leo-kernel --only-spilled                    # names pushed into scratch
bin/leo-kernel --json path/to/engine-cache       # one object or a directory, as JSON
```

## Find which kernel changed

```sh
bin/leo-rocprof run runs/prof/base -- <RustingStrata checkout>/target/release/rustingstrata bench --model M --gpu --pp 4096 --tg 0 --reps 1
bin/leo-rocprof diff runs/prof/base runs/prof/new
# total kernel time 35612.9 -> 27761.4 ms (-22.0%)
#    base ms     new ms     delta         calls  kernel
#    15703.0     7851.5   -7851.5     96/96      attn_prefill_256
```

The kernel trace does not include `hipMemcpyAsync`; the staging copies are visible only as the
difference between wall time and kernel time. It also slows the traced loop several-fold (about 7x on
Qwen4-35B-A3B decode), so read per-kernel durations, not the gaps between kernels: a wait for the host
reads much longer traced than it is. Time host waits from the engine's own clock.

## Where results go

Run results go to `runs/<experiment>/<timestamp>/`: `experiment.toml` as run, `results.jsonl` with one
line per cell (preflight state, binary provenance, environment, command, the engine's record, peak
VRAM and RSS), `summary.md`, and `cells/r<round>-<arm>/` with each cell's command and engine log.
Cached binaries go to `bins/`. Both are on disk and ignored by git; `LEO_RUNS` and `LEO_BINS` move them.

Nothing goes to `/tmp`. On the machine these were built for `/tmp` is RAM (tmpfs, up to 48 GB, no
swap), so run data kept there lowers the free RAM that the next run's memory placement is computed
from, and a reboot deletes it. `tests/run.sh` is the check that needs no GPU and no model.

## Tools that are not here

The engine's own `bench --json-out` and `calibrate` are the measurement primitives; these tools wrap
them. `strata-128k-test` in `~/.local/bin` is the long-context ladder for Strata alone. The model
launchers (`rustingstrata-serve`, `strata-serve`) own their start and stop and hold the VRAM-budget
arithmetic for daily use; they are not under version control.

## Licence

MIT. See `LICENSE`.

## Related work

The structure comes from [ROCm Hyperloom](https://github.com/AMD-AGI/Hyperloom), AMD's harness for
autonomous inference optimization on Instinct GPUs: profile a workload, search configurations and
kernel changes, validate every candidate end to end, and carry what worked into a knowledge base so
the next session does not rediscover dead ends. The leo tools are the same loop reduced to one
machine: `leo-preflight` is the grounding step, `leo-rocprof` and `leo-kernel` the profiling,
`leo-ab` the validation, and `leo-cells` the knowledge base, stored as the run directories on disk
rather than a database.

What differs is the target. Hyperloom runs vLLM, SGLang and xDiT on a server with many GPUs and
hosts a fleet of agents; where one candidate fails, another is started. Here there is one card that
also drives the desktop, no second machine for a baseline, and no way to run two servers at once. So
the serial part is the expensive part, and most of what these tools add is the measurement
discipline around it: the noise floor from repeated interleaved rounds, the same routing profile for
every arm, a preflight that refuses to measure a busy card, and a record of which binary produced
which number. A result is what `leo-ab` reports outside the noise floor of the same run; a vendor's
speedup claim, or a kernel's resource count, is not one.

The leo tools are an independent implementation, about 1,700 lines of Python and Bash, written from
the RustingStrata work in `docs/` rather than from Hyperloom's code; the overlap is in the loop. There
is no claim of parity with it, or of the breadth of what it checks.

## Port to another card

Everything above was shaped by this machine: one AMD card on Linux, 94 GB of no-swap RAM, a desktop
on the same VRAM, and an engine that JIT-compiles HIP kernels so the kernel cache is plain ELF files.
An NVIDIA version needs the changes below; nothing needs to change in the measurement rules.
`docs/PORTING.md` is the plan for them, and the four commits it describes have been made: the card's
counters live in `bin/leo-gpu`, `leo-rocprof` reads nsys tables, and `leo-kernel` reads a cubin
through `cuobjdump -res-usage`. The NVIDIA code paths are covered by fixtures in `tests/` and have
not been run on a card.

| area | what is AMD now | what a port needs |
|---|---|---|
| VRAM sampling (`leo-preflight`, `leo-ab/margin_limit`) | `/sys/class/drm/card*/device/mem_info_vram_{total,used}` on amdgpu, through `bin/leo-gpu` | `nvidia-smi --query-gpu=memory.total,used,free`; NVML is the cheaper equivalent and not yet wired |
| recording a run (`leo-watch`) | `gpu_busy_percent`, `mem_busy_percent` and hwmon under the same directory, through `leo-gpu.Sensors` | one `nvidia-smi --query-gpu=... -lms` for the whole run; no GTT, and one GPU temperature instead of edge, junction and memory |
| which process holds the card | kfd's per-process list under `/sys/class/kfd/kfd/proc/` | `nvidia-smi --query-compute-apps=pid,process_name,used_memory`; the engine names stay the same |
| cache and kernel objects (`leo-kernel`, `leo-ab` `promote`) | `.amdgcn` files in the engine JIT cache, AMDHSA msgpack metadata in the ELF note, gfx target in the file | `.cubin` or the cache format the engine writes, CUDA's `.nv.info` and the ELF note, a compiler target such as `sm_120`; the wave-slot rules become registers and shared memory per block |
| occupancy rules (`leo-kernel`) | 1536 VGPRs per SIMD in 24-VGPR blocks, 16 wave slots, 64 KiB LDS per group | 65536 registers per SM, so `min(16, 1536 // ceil(vgprs/24))` becomes `65536 // (vgprs * 64)` resident warps, and the 64 KiB LDS cap becomes 48 KiB per block without the dynamic-shared-memory opt-in |
| engine record | `strata.bench.v1`: `ctx`, `chunk`, `kv`, `mtp`, `results[].pp`, prefill/decode means | the same fields from another engine's `--json-out`; `leo-ab.metrics` is the only place that reads them |
| profiling (`leo-rocprof`) | `rocprofv3 --kernel-trace --stats`, `*kernel_stats.csv` | `nsys profile --stats` and `nsys stats --report cuda_gpu_kern_sum`; `show` and `diff` read either table, and `run --tool nsys` drives nsys |
| whether the machine is quiet (`leo-preflight`) | loadavg, `/proc/meminfo`, `/tmp` as tmpfs, `scaling_governor` and boost under `/sys/devices/system/cpu` | the cpufreq files exist on x86 either way; a Windows machine needs a different preflight entirely |
| the engine's own hook | `--prompt-file`, `STRATA_WORKER_PROF`, and `leo-ab`'s `promote` of newly compiled kernels | the harness runs any engine with a `bench --json-out` or a serve endpoint; the record shape is read only in `leo-ab.metrics` and `leo-cells.metric_values` |

The pieces to keep are `leo-ab`'s scheduling and summary, `leo-cells`, and `leo-bin`: none of them
reads hardware except through the two VRAM functions. Open an issue with the card and driver row
before changing those rules; a card with more than one compute context, or a machine with two cards,
changes what "the card is quiet" means and should be decided once rather than per port.

A change found on an NVIDIA card is worth reporting back as a record in the same shape, engine name
included, so `leo-cells` can index it even when the port is not merged.
