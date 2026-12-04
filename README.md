# llm_engine_optimization

Tools and notes for making a local LLM inference engine faster on the machine these notes were written on (RX 9070 XT 16 GB, 94 GB
RAM), distilled from the RustingStrata tuning sessions of November 2026. The tools turn the loop of
"change a setting, build, run, compare" into one experiment file and one command, and keep the
comparison honest: a quiet machine, interleaved runs with a measured noise floor, the same routing
profile for every arm, and a record of which binary produced which number.

```sh
bin/leo-preflight
# ok    vram free 14345/16304 MB  load 0.72  ram avail 82602 MB  /tmp 1987 MB
bin/leo-ab run examples/env-knob.toml --dry-run     # the cells and commands it would run
bin/leo-ab run examples/env-knob.toml               # run it
```

`docs/STRATEGIES.md` lists what was tried, what each change returned and what it cost, and the
rules a measurement has to follow here. `docs/PLACEMENT.md` explains where weights, experts and KV
should live on this machine and how to move what does not fit, with the RustingStrata measurements behind each rule. `mined/` holds the three session-log reports it was written from.

## Work on a kernel from Claude Code

Start Claude Code in this directory and the project's `CLAUDE.md` gives it the measuring rules for every
turn: check the machine first, do not displace a server, keep results under `runs/`, and treat only an
`leo-ab` delta outside the noise floor as a result. `docs/KERNEL-WORKFLOW.md` is the full procedure for
reviewing or optimizing one kernel; it assumes RustingStrata's `src/cuda/kernels.cu`, which hiprtc
compiles at run time into `~/.cache/rusting_strata/<hash>.amdgcn`.

```sh
cd ~/Projects/llm_engine_optimization
claude                       # loads ./CLAUDE.md, then ask for the kernel by name
```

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
3 or more, a listener on an engine port (8081 8082 8083 8090), a `rustingstrata` or `strata` process,
or more than 4 GB held in `/tmp`. `--json` gives the same facts for a log; thresholds are flags or
`LEO_VRAM_FREE_MB`, `LEO_MAX_LOAD`, `LEO_MAX_TMPFS_MB`.

## Compare two settings

An experiment is a TOML file with the base command and two or more arms. Each arm may add environment
variables (`env`), flags (`args`), use another binary (`bin`) or model (`model`), or in serve mode run
another engine entirely (`cmd`, with its own `port`). `examples/env-knob.toml` is the smallest one:

```toml
name = "kv-grow-moe"
mode = "bench"
model = "~/models/UD-IQ4_XS-v3.1/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
bin = "~/git_extern/RustingStrata/target/release/rustingstrata"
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

A delta no larger than the spread is printed as `within noise`. Before each cell it runs
`leo-preflight` (waiting up to `settle_s`, 60 s, for the previous process to release the card) and
stops when the check fails; `leo-ab resume RUNDIR` continues from the first missing cell. During a cell
it samples VRAM every 2 s, records the peak, and stops the engine when free VRAM drops under
`vram_watch_mb` (1024). It stops the series when two arms' bench records differ in ctx, chunk, kv,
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
bin/leo-bin build ~/git_extern/RustingStrata origin/main     # clean commit, in leo-bin's own worktree
bin/leo-bin snap  ~/git_extern/RustingStrata/.claude/worktrees/kv-stage   # a tree as it is, uncommitted edits included
bin/leo-bin ls
```

The last line printed is the binary path. `build` uses one build worktree per repository under
`~/.cache/leo-build/<repo>/` with its own target dir, so later commits build incrementally; it appears
in `git worktree list`. `snap` adds the hash of `git diff HEAD` to the key and saves the diff beside
the binary. Each binary has a `leo-bin.json` (commit, subject, diff hash, cargo arguments, build time),
which `leo-ab` copies into every result. `examples/two-commits.toml` shows the experiment side.

## Compare against Strata

Serve mode starts each arm under `svc`, waits for `/v1/models`, and sends the same streamed, greedy,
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
bin/leo-rocprof run runs/prof/base -- ~/git_extern/RustingStrata/target/release/rustingstrata bench --model M --gpu --pp 4096 --tg 0 --reps 1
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

Nothing goes to `/tmp`. On this machine `/tmp` is RAM (tmpfs, up to 48 GB, no swap), so run data
kept there lowers the free RAM that the next run's memory placement is computed from, and a reboot
deletes it.

## Tools that are not here

The engine's own `bench --json-out` and `calibrate` are the measurement primitives; these tools wrap
them. `strata-128k-test` in `~/.local/bin` is the long-context ladder for Strata alone. The model
launchers (`rustingstrata-serve`, `strata-serve`) own their start and stop and hold the VRAM-budget
arithmetic for daily use; they are not under version control.
