---
name: leo
description: Measure and compare an inference engine's settings or kernels on the local GPU with the leo tools in this repository. Use when the user wants to know whether a change makes an engine faster, asks to A/B a flag, environment variable or two builds, wants a kernel profiled or its register and shared-memory cost read, or wants to know what an earlier run measured. Covers the order to run the tools in, the rules that make a measurement comparable on a machine that also runs a desktop, and how to record the verdict. NOT for a first build of an engine (that is its own build system) and NOT for choosing an engine's algorithm without measuring it.
base-directory: ..
---

# leo: measure before concluding

The repository this skill comes from is a set of small command-line tools that make one measurement
comparable: a quiet card, interleaved rounds, a noise floor from the same run, and a record of which
binary produced which number. The tools were written against RustingStrata, a MoE engine that JIT-compiles
kernels; the measuring rules apply to any engine with a streaming OpenAI endpoint, and the kernel tools
apply to any engine that leaves its compiled kernels in a cache directory.

The rule the whole skill exists for: **a number is a result only when `bin/leo-ab` reports it outside the
noise floor of the same run.** A prediction, a kernel's register count and an engine's own speedup claim
are not measurements; when you report one, say which it is.

## Run the order below, and stop when a step fails

Each step answers one question, and a later step is wasted if an earlier one fails. Run the preflight
before anything touches the card; do not relax its thresholds to get a run going, because a BUSY line
means the measurement would not be comparable.

```sh
bin/leo-preflight                          # quiet card? BUSY means stop and say what holds it
bin/leo-cells --for experiments/x.toml     # what earlier runs already measured for these arms
bin/leo-ab run experiments/x.toml --dry-run  # the cells and exact commands it would run
bin/leo-ab run experiments/x.toml          # the measurement; results in runs/<name>/<stamp>/
bin/leo-cells --verdict kept --why "..." runs/<name>/<stamp>
```

A run outside `leo-ab` goes through `bin/leo-watch -o runs/x -- command`, which records the peak VRAM, load, power and
memory over the whole run. State the peak VRAM of both sides whenever two runs are compared.

When a server or another process holds the card, name it (`ss -ltnp`, `rocm-smi --showmeminfo vram` on
AMD, `nvidia-smi --query-compute-apps` on NVIDIA) and stop. Do not stop a process you did not start unless
the user asks for that one. `LEO_GPU=amd|nvidia|auto` selects the reader `bin/leo-gpu` uses.

## Write the experiment file

An experiment is a TOML file with a base command and two or more arms that each change it. `examples/`
has a bench file, a serve file, a two-commit file and a second-engine file; start from the closest one.
Pin every run-wide setting in `args` (context, chunk, KV type, drafts, prompt) so the engine's own
calibration cannot pick a different value per arm; `leo-ab` stops with exit 3 when two records differ in a
field no arm sets, and names the field to add to `allow_differ` when the difference is the experiment.

```toml
name = "kv-grow-moe"
mode = "bench"                     # bench: the engine's own --json-out record; serve: a real endpoint
model = "<models dir>/model.gguf"
bin = "<engine checkout>/target/release/engine"
args = ["--gpu", "--pp", "4096,32768", "--tg", "64", "--reps", "1"]
rounds = 2                         # two rounds interleave ABBA; three for a change under 5 %
profile = "current"                # one routing profile for every arm, copied per cell

[[arm]]
label = "base"

[[arm]]
label = "grow"
env = { STRATA_KV_GROW_MOE = "1" }
```

`mode = "serve"` starts each arm's server as a child of `leo-ab`, waits for `/v1/models`, sends the same
greedy requests through `leo-harness`, and hashes each reply. An arm whose reply text differs from the
base arm's is named in the summary: a faster arm that answers differently is not a like-for-like gain.

## Read the summary for the noise floor, then the delta

`leo-ab` writes `summary.md` beside `results.jsonl`. The first arm's spread over rounds is the noise
floor, and a delta no larger than it prints as `within noise`. Read three things before believing a row:
the noise floor, whether every cell succeeded (a failed or INVALID cell is left out of the medians, not
averaged in), and whether any cell ran over the VRAM margin or under a different CPU clock than the first.

An arm that varies the prompt length (a `--pp` sweep) measures different points. Its rows are printed
as its own values with a note that they are not a comparison; do not subtract them from the base arm.

## Find where the time went

Profile before guessing at a kernel. Do not set the engine's per-stage timers inside an A/B run; they
cost throughput.

```sh
bin/leo-rocprof run runs/prof -- <engine bench command>   # per-kernel table; rocprofv3 or nsys
bin/leo-rocprof diff runs/prof/base runs/prof/new         # per-kernel ms before and after
bin/leo-kernel --only-spilled                             # kernels pushed into scratch
bin/leo-kernel --json <engine cache>                      # registers, shared memory, occupancy
```

Both profilers slow the loop they trace several-fold and omit the asynchronous copies. Read per-kernel
durations, not the gaps between kernels, and time host waits from the engine's own clock. On CUDA,
`leo-kernel` needs `cuobjdump` on the path and `--block N` (and `--arch sm_XX` if the file name does not
carry it); without either it reports no occupancy rather than a guess.

## Report the result with its conditions

Record the judgement into the run directory so the next session starts from it, and say in your answer
what the baseline was, the context length, the VRAM margin and the noise floor. A disturbed run is
dropped and redone, not averaged in. Never present the engine's own claim, a model's resource count or
an engine's own table in a doc as a measurement.

`docs/STRATEGIES.md` lists what was tried and what it returned on the machine these tools were built on,
marked `[T]` for seen in tool output and `[C]` for an estimate. Read it before proposing a change; a
listed dead end is a reason not to spend a cell.

## What this repository assumes

Results go under `runs/`, scratch under `/tmp/claude/<topic>/`; nothing large goes to `/tmp` on a machine
where it is RAM. The tools wrap an engine with a `bench --json-out` record and a `serve` endpoint; the
record reader is `leo-ab.metrics` and those three fields are the only engine-specific part of the A/B.
For another vendor than this card, `docs/PORTING.md` records what is verified and what is not.
