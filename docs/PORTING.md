# Port the leo tools to another GPU vendor

Status: the four commits below are made (`a8da68c`, `014cf6b`, `5e66728`, `32d503c`). The NVIDIA
paths are exercised by fixtures in `tests/`, and `leo-kernel`'s CUDA reader has since been run on 110
real NVRTC cubins the engine compiled here, against a genuine `cuobjdump` 12.9 (`~/.local/lib/cuda-tools`).
Nothing has run on an NVIDIA card. Two places
differ from the plan as written, both named under the step that made them: the NVIDIA sampler is
`nvidia-smi` rather than NVML (NVML is the cheaper call and the next change), and `leo-kernel` takes
the CUDA target from `--arch` or the file name because `cuobjdump -res-usage` does not print it.

The tools were written against one AMD card and one engine, and the README's "Port to another card"
table lists what an NVIDIA port touches. This page is the plan for that port as four commits: it
names the one new file, the functions each step changes, and the check that proves each step did not
change what the tools measure. The goal is that `leo-ab run` reads the same on either card and that
an experiment file that does not name a backend runs on either; a file that pins `--backend hip`
still runs on HIP only, and every example in `examples/` pins it today.

The plan keeps the command-line interface and the JSON keys. Everything a user or a script sees
today keeps working; the vendor knowledge moves behind one boundary. Two tools branch on the vendor
after the plan and are meant to: `leo-rocprof` picks rocprofv3 or nsys, and `leo-kernel` picks a
reader per code object. The rule below governs the card's counters and the driver's command line,
not a profiler or a disassembler.

## Put the card's counters in one file

`bin/leo-ab` loads its siblings from their own files, so a new `bin/leo-gpu` costs nothing in
structure. It is the only file that reads a vendor's counter: no other tool may read
`/sys/class/drm`, run `nvidia-smi`, or pick a kernel suffix. The rule matters because the port is
otherwise scattered across six files, and a reader of `leo-ab` would have to know which card it was
written for to understand `margin_limit`.

The provider has four entry points, and every consumer in the tree fits one of them:

| entry point | returns | used by |
|---|---|---|
| `card()` | `{"kind": "amd"\|"nvidia", "name", "total_mb", "used_mb", "free_mb"}` | `leo-ab.margin_limit`, the start of `Watch.run`, `leo-preflight` |
| `used_mb()` | one integer, cheap enough for a 2 s sampler | the loop in `leo-ab.Watch.run` |
| `holders()` | `(readable, ["pid:MB:cmd", ...])` for processes holding over 1 GiB | `leo-preflight` |
| `KERNEL_SUFFIXES` | `(".amdgcn", ".cubin")` | `leo-ab.kernel_summary`, `leo-ab.promote` |

`Watch.run` reads the total once and `used_mb()` every interval, because the floor it tests is free
VRAM, `total - used` (`bin/leo-ab:239-254`). `used_mb()` must read the counter on every call and
must not cache a value in the provider: the margin test hands the stub a new `mem_info_vram_used`
mid-cell and expects the sampler to trip (`tests/stub-engine:19-21`, `tests/margin.toml.in`).

`holders()` returns the readable flag because today's preflight has a third state: when
`/sys/class/kfd/kfd/proc` is empty in a view, its JSON `holder` field carries
`(kernel process list not readable: aggregate VRAM only)` (`bin/leo-preflight:81-83,117`). A plain
list cannot express that, and step 2 promises the JSON stays as it is.

The provider picks a vendor from `LEO_GPU=amd|nvidia|auto` (default `auto`): AMD if
`/sys/class/drm/card*/device/mem_info_vram_total` exists, NVIDIA if `nvidia-smi` answers, else no card.
When both answer, the card with the larger total VRAM wins (a Ryzen iGPU has 512 MB). Each reader can be redirected for a test: `LEO_VRAM_CARD` keeps its present meaning (a
directory holding `mem_info_vram_total` and `mem_info_vram_used`), and `LEO_NVIDIA_SMI` points at a
fake `nvidia-smi`.

On NVIDIA, `card()` and `holders()` ask `nvidia-smi --query-gpu=...` and `--query-compute-apps=...`.
The two-second sampler has two possible backings, and the plan picks one explicitly. The first is
`nvidia-smi` per sample. A process spawn every two seconds beside a benchmark is the kind of
background load this repo's own rules say moves results by several percent, and `nvidia-smi` takes
tens of milliseconds. The second is NVML through `ctypes` (`nvmlDeviceGetMemoryInfo`), which is the
cheap call the README's port table already names and needs no process.

The code as committed takes the first: `used_mb()` runs `nvidia-smi` on every pass. That is wrong
for a two-second sampler beside a measurement, and the fix is the NVML call with `nvidia-smi` as the
fallback when `libnvidia-ml.so` does not load. It is not made yet because nothing on this machine can
test either path; the fixture covers the `nvidia-smi` one. NVIDIA has no equivalent of the kernel's
per-process VRAM list that is cheap enough to sample, so `holders()` is called once at preflight
whatever backs the counter.

## Step 1: move AMD behind the provider

The first commit adds `bin/leo-gpu` with the AMD reader and the NVIDIA reader behind fixtures, and
changes `leo-ab` to call it. Nothing else moves, and no test changes. This is the step to read
first, because a mistake here is a silent change to what the sampler records.

- `vram_card()` (`bin/leo-ab:210`) and `margin_limit()` (`:219`) become `prov.card()`.
- `Watch.run` (`:239`) calls `prov.used_mb()` in place of reading `mem_info_vram_used`.
- `LEO_VRAM_CARD` is passed through to the provider unchanged, so `tests/run.sh:84` keeps working.

The check is `tests/run.sh` unchanged and green. The margin cells are what prove the sampler still
works: the stub writes a new `mem_info_vram_used` during a cell and the summary must still list
`big: over the margin` and not `small`. A dry run of `runs/qwen4-hip-mtp.toml` is a second check,
comparing the printed cell commands only; the line above them is a live preflight read and differs
between two invocations for reasons that have nothing to do with this change (`bin/leo-ab:657`).

Moving the AMD reader unifies two copies that differ today: `leo-ab` sorts the sysfs glob and
honours `LEO_VRAM_CARD` (`:210-216`), and the preflight takes the first match and does not
(`bin/leo-preflight:47-49`). After the move the preflight honours `LEO_VRAM_CARD` too, which changes
a path only the tests exercise.

## Step 2: put the preflight's card reads on the provider

`leo-preflight` stays bash, and its existing flags, text line, JSON object and exit code keep
working, because `leo-ab.preflight()` parses `ok` and `reasons` and stores the whole object in every
cell record. The VRAM and holder blocks move into `bin/leo-gpu --shell`, which prints shell
assignments the script evaluates with `%q`-style quoting: the holder carries arbitrary `/proc`
cmdline text, including quotes. The card-independent checks stay in bash: load and available RAM
(`:57-58`), `/tmp`, ports, engine names, and the clock (`:96-102`). The clock stays because
`leo-ab`s `clock_lines` compares `pf["clock"]` from every stored cell (`bin/leo-ab:561`).

The script gains `--device N` and `--gpu amd|nvidia|auto`. With no counter found, the reason reads
`no GPU memory counter (amd: sysfs, nvidia: nvidia-smi)` in place of `no amdgpu sysfs VRAM counter`
(`bin/leo-preflight:105`). Nothing parses that string except a person reading a BUSY line. The
docstring line that claims an `amd-smi` fallback (`:20`) is stale — no such call exists in the
script — and is corrected in the same commit.

Add `tests/fake-nvidia-smi` and two checks: `LEO_GPU=nvidia LEO_NVIDIA_SMI=... bin/leo-preflight
--json` reports the free VRAM and the holder of a card in use, and exits 1 with a BUSY reason when
free memory is under the floor. The fake covers the `nvidia-smi` path only; the NVML path is
checked on a real card, which is why it is the fallback and not the default in the plan.

## Step 3: find the kernels a cell compiled on either backend

The engine writes its compiled kernels under `<XDG_CACHE_HOME>/rusting_strata/` on both backends:
`<hash>.amdgcn` through hiprtc, and `<hash>.cubin` through NVRTC (`src/cuda/mod.rs`, `ptx()`). Both
are one file per compiled variant, so the cache isolation and the routing-profile snapshot in
`make_cache` (`bin/leo-ab:260`) need no change.

`kernel_summary` (`:294`) and `promote` (`:284`) iterate `prov.KERNEL_SUFFIXES` in place of the
literal `".amdgcn"`, and `leo-rocprof` gains an nsys reader beside its rocprofv3 one. `show` and
`diff` keep their interface: `stats()` (`bin/leo-rocprof:20`) returns `{name: (calls, ms)}` from
`nsys stats --report cuda_gpu_kern_sum --format csv` as it does from `*kernel_stats.csv`. The column
names and units differ (`Instances` and `Total Time (ns)` against `Calls` and `TotalDurationNs`), and
the report name differed in older nsys releases (`cuda_kern_sum`); the reader accepts the CSV header
it finds and refuses one it does not know, rather than guessing. `run` gains `--tool
auto|rocprof|nsys`, and `auto` picks what is on the path.

The check is a checked-in fixture, `tests/fixtures/nsys_kern_sum.csv`, run through `stats()` by a
new check in `tests/run.sh`; the GPU side of `run` is not exercised without a card.

The traced-loop cost does not go away. `rocprofv3 --kernel-trace` slows the loop it traces about
sevenfold on Qwen4, and nsys serializes packets the same way; both omit the asynchronous copies. The
docstring already says to read per-kernel durations and take host waits from the engine's clock, and
that sentence holds for both tools with only the names changed.

## Step 4: give `leo-kernel` a reader per vendor

`leo-kernel` is the one tool that does not port by adding a file. Its present design reads the
resource fields out of the code object itself, with no compiler invocation, which works on AMD
because every clang/HIP build writes them into an AMDHSA metadata note in the ELF. A CUDA `.cubin`
carries the same facts in its own ELF sections (`.nv.info`, `REGCOUNT`, `LOCAL`, `STACK`, `SHARED`,
`MAXNTID`), but that layout is only described through `cuobjdump`, and there is no NVIDIA machine
here to develop or test a parser on. The plan therefore runs `cuobjdump -res-usage` and parses its
text. That is a choice with two costs, both stated in `--help`: `leo-kernel` needs the CUDA toolkit
installed (the engine needs only `libnvrtc`, so a machine can run the engine and fail `leo-kernel`),
and the text does not print the block size, which the occupancy model needs (below). An in-process
reader of `.nv.info` was written and dropped: CUDA publishes no attribute numbering for it, and two
real cubins from this machine encode `EIATTR_NAME` and `EIATTR_REGCOUNT` with different codes (an
8-byte name where the other has a register count), so a reader that guessed would be wrong silently.

The reader is chosen by trying each one on the file, not by the suffix: the AMD reader reports no
metadata for a cubin, and the CUDA reader is only asked when `cuobjdump` is present. That keeps the
one-file rule above intact for the suffix set and lets a directory mix both kinds of object.

The row keeps its keys so that a record written on one card is readable on the other, with two
additions. `gfx` becomes the target string on either vendor (`gfx1201`, `sm_120`), `waves` becomes
`waves_or_blocks` with `arch` beside it, and `leo-ab.kernel_summary` (`:306`) accepts both spellings
for one release. `one_per_name` ranks on `(spills, vgpr, lds_kib)`, which the CUDA rows carry
(`bin/leo-kernel:207-216`).

The step also changes the parts of `leo-kernel` that are written for gfx strings: `files()` hardcodes
`rglob("*.amdgcn")` (`:202`), `--gfx` and the default-target filter compare against a gfx target
(`:255-256`), `show()` labels every non-RDNA target with the CDNA occupancy text and ranks on
`waves` or `occupancy` (`:219-240`), and the stderr hint "a CUDA or plain ELF object would need a
reader like this one" (`:183`) becomes false. All four are listed here so the commit is not
mistaken for a reader alone.

| field | AMD source | CUDA source |
|---|---|---|
| `vgpr` | `vgpr_count` in the note | `REG:` in `cuobjdump -res-usage` |
| `sgpr` | `sgpr_count` | absent; reported as 0 |
| `spills` | `vgpr_spill_count` or private bytes | `LOCAL:` or `STACK:` above zero |
| `lds_kib` | `group_segment_fixed_size` | `SHARED:` |
| `waves_or_blocks` | 1536 VGPRs per SIMD in 24-VGPR blocks, 16 wave slots | a per-target table, below |

The CUDA occupancy number is a model, not a measurement, and it is only reported for targets the
table knows (`sm_70` and later). Its inputs are registers per thread, the block size, and static
shared memory. The block size is not in the `cuobjdump` text, so the reader takes it from `--block N`
and reports no occupancy without it; the engine runs 128, 256 and 512-thread blocks, not only 256
(`src/cuda/mod.rs`, `gemv_block_from`). The target is missing from that text too, so it comes from
`--arch`, or from an `sm_<n>` in the file name; with neither, the rows carry no occupancy. The model applies the same ceilings the
AMD row does for its own ISA: registers are allocated per warp in 256-register units after rounding
to the architecture's granule, threads per SM cap the warps (64 on `sm_70` and later), shared memory
per block is 48 KiB without the opt-in and the target's `max_smem` with it (96 KB on Ampere, 64 KB
on Turing, per the engine's own comments). Both readers report static shared memory only, and this
engine's attention kernels size dynamic `extern __shared__` at launch, so the shared term is a floor
on both vendors; the docstring says so in the same sentence as the model.

The check is a checked-in `cuobjdump -res-usage` fixture and a check in `tests/run.sh` that the
reader returns the expected rows and blocks per SM for one known kernel shape.

## Leave the engine-level tools alone

`leo-cells`, `leo-bin` and `leo-harness` do not read the card and take no change. `leo-ab`'s rounds,
ABBA order, frozen binaries, routing-profile snapshot, invalid markers and reply check are
engine-level and already work on either backend: the engine's record carries `backend: "cuda"` and a
`device` list, and `metrics()` (`bin/leo-ab:457`) reads only `pp`, `prefill_tok_s.mean`,
`decode_tok_s.mean` and the expert hit rate.

A CUDA arm is `"--backend", "cuda"` in the arm's args, and arm args are appended to the base args
(`bin/leo-ab:134`), so a base that pins `--backend hip` must drop it first, or the command line
carries both and the result depends on which flag the engine keeps. No example in `examples/` is
cross-vendor today for this reason; making one is part of the port's acceptance, not of the four
commits.

The estimate is about 500 lines across five files and four commits, and the largest single piece is
the CUDA reader in `leo-kernel`. The plan is worth doing in this order because steps 1 to 3 can land
and be used on AMD alone, and step 4 can land later without blocking a contributor who only wants to
run experiments.

## What this plan does not solve

A machine with two cards changes what "the card is quiet" means, and `leo-ab` has no way to pin a
cell to one device. That needs a `device` key in the experiment file and an export of
`CUDA_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` in `command()` (`bin/leo-ab:124`). It is a separate
change, and a machine with MIG, or with the desktop on a different card than the run, needs it
before any number from that machine is comparable.

Windows is not covered. The provider reads `/proc/loadavg`, `/proc/meminfo` and the sysfs CPU files;
a Windows port would need a different preflight entirely.

Nothing in the four steps can be measured on this machine: it has no NVIDIA card, and `nvidia-smi`
and `nsys` are not installed. The NVIDIA paths are exercised by fixtures only, and each commit says
so in its body. The NVML path, the exact nsys CSV columns and the `cuobjdump` text are from
documentation, not from a run. A number from the CUDA reader is unverified until someone runs
`tests/run.sh` and `bin/leo-preflight` on an NVIDIA box and reports the output; that report is the
acceptance for the port, not this page.

## Check a port on a new machine

Run these in order on the new machine, and stop at the first that fails.

```sh
bin/leo-preflight                    # a clean line, not BUSY, with the card's free VRAM
tests/run.sh                         # the stub suite; no GPU or model needed
bin/leo-ab run <experiment>.toml --dry-run   # the cells it would run, nothing started
```

Then run one experiment with two rounds and compare its summary with the same experiment on the AMD
machine. A delta between the machines is not a result; what is being checked is that the table fills
in, the noise floor appears, and the preflight gate holds. Only then run
`bin/leo-kernel --json <engine cache>`, because a fresh machine has no cache until a cell has
compiled one. Step 4 needs `cuobjdump` on the path; serve mode needs nothing beyond the server.
