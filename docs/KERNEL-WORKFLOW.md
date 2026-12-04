# Working on a kernel from Claude Code

This page is the procedure for reviewing or optimizing one GPU kernel with Claude Code on the machine these notes were written on. It
covers the order of the steps, the commands each step runs, and the check that decides whether a kernel
change is real. `README.md` describes the tools themselves; this page says how a session uses them
together.

The kernel work here is RustingStrata's: `src/cuda/kernels.cu` is compiled at run time by hiprtc for
gfx1201, and every compiled code object is cached as `~/.cache/rusting_strata/<hash>.amdgcn`. `leo-kernel`
reads the resource fields out of that file, so no compiler invocation is needed to inspect a kernel, and
`leo-rocprof` reads the traces the tests leave behind.

## Set up the project instructions

Claude Code loads `CLAUDE.md` from the project directory it is started in. Put the measuring rules there
once; every session started in this directory then has them:

```sh
cd ~/Projects/llm_engine_optimization
cat > CLAUDE.md <<'EOF'
# llm_engine_optimization

readme: README.md. Kernel work: docs/KERNEL-WORKFLOW.md.

Before any GPU run: `bin/leo-preflight`. A BUSY line means the measurement is not comparable; say so
and stop, do not override the thresholds to get a run going.

Never start a server or a benchmark while a server holds the card. State what holds it (`ss -ltnp`,
`svc status`, `rocm-smi --showmeminfo vram`) instead of stopping it, unless told to stop that one.

Results go under runs/; scratch goes under /tmp/claude/<topic>/. Do not write run data to /tmp.

An improvement is what `bin/leo-ab` reports outside the noise floor of the same run. A prediction, a
kernel resource count and a backend's own speedup claim are not measurements; say which one a number is.

Ask before changing a default (values in docs/STRATEGIES.md marked kept) and before touching another
tree. Commit only when asked; follow the subject style of `git log`.
EOF
```

Keep that file short. It is loaded into every turn, so a rule that is not about measurement belongs in
the page it cites, not in `CLAUDE.md`.

## Run the sequence

1. **See where the time goes.** Profile first, so the kernel under review is chosen by its share of the
time and not by its name in a commit.

   ```sh
   cd ~/git_extern/RustingStrata
   STRATA_TEST_BACKENDS=hip cargo test --release --test inkling2_prefill   # compiles and runs the kernel
   cd ~/Projects/llm_engine_optimization
   bin/leo-rocprof run runs/prof-attn -- env STRATA_TEST_BACKENDS=hip \
     ~/git_extern/RustingStrata/target/release/deps/inkling2_prefill-<hash>
   ```

   `leo-rocprof run` prints the per-kernel table. The test above is one launch; a kernel worth tuning
   shows up under a real bench or serve run, which the engine's own `bench --json-out` and
   `STRATA_DS_PROF` (per-stage timers on deepseek, hy4 and the Inkling expert pool) measure.

2. **Read the kernel's resources.** The code object hiprtc wrote is the ground truth for what the
   compiler did, and it is already on disk.

   ```sh
   bin/leo-kernel --only-spilled                       # names pushed into scratch
   bin/leo-kernel --json ~/.cache/rusting_strata/<hash>.amdgcn | jq '.kernels[] | select(.name|test("prefill"))'
   ```

   On gfx1201, 1536 VGPRs per SIMD in 24-VGPR blocks allow 16 wave slots at 96 VGPRs or fewer, so each
   step costs a slot: 120 VGPRs is 13 slots, 240 is 6, 256 is 5. LDS above 64 KiB per work-group fails to
   launch. A kernel with spill slots is paying for registers through scratch memory, which on this card
   is a memory round trip per spilled value.

3. **Find whether an arm already exists.** Before writing one, ask what the earlier runs measured:

   ```sh
   bin/leo-cells --model Qwen3.6 --env STRATA_DS_FAST_KERNELS=*
   bin/leo-cells --verdict dead-end --verbose
   ```

   A dead end that was measured is a reason not to repeat it; a gap is the opening.

4. **Make the experiment.** A switch that already exists is a two-arm TOML file, run with `leo-ab`; a
   source change is a worktree and two binaries. `examples/` has both shapes (`env-knob.toml`,
   `two-commits.toml`). Set `kernel_resources = true` when the change is in a kernel, so each cell's
   VGPR, LDS and spill summary goes into its result next to the speed.

   ```sh
   bin/leo-ab run examples/kernel-attn.toml --dry-run   # the cells and commands, nothing run
   bin/leo-ab run examples/kernel-attn.toml             # needs a quiet card; asks before each cell
   ```

5. **Judge, then record.** The summary's table is the answer: a delta inside the first arm's spread is not
   a result. Write the judgement back so the next session starts from it:

   ```sh
   bin/leo-cells --verdict kept --why "kp16 at 20 VGPRs less: 4K decode +6%, prefill within noise" \
     runs/kernel-attn/20261204-120000
   ```

   A kernel that is faster and changes the reply text fails the serve-mode reply check; that is the
   correctness boundary, and a change meant to alter the text sets `reply_check = false` deliberately.

## Hand a kernel to a subagent

A kernel edit is a good delegation because a test proves whether it computes the same numbers. Give the
agent the change, the files and the command, and run the numbers yourself afterwards.

- **The edit.** RustingStrata has kernel tests that run on the device against the CPU reference
  (`cargo test --release --test inkling2_prefill`, `STRATA_TEST_BACKENDS=hip`). Tell the agent to run the
  test for the kernel it touched and to paste the real output. It does not need the GPU for the compile,
  which is where most mistakes show.
- **The measurement.** Run `leo-ab` from this session, not the agent's: two agents on one card produced
  39.8 against 51.2 tok/s on the same binary, and an agent's background loop is what produced the day's
  worst outlier.
- **The review.** A second model reading `git diff` of the kernel is worth one pass, because the test
  proves equality only for the shapes it covers.

## What a kernel change has to clear

- The device test passes and covers the shapes the kernel is launched with; `STRATA_DS_ATTN_*` switches
  select variants, and a variant left untested is a kernel that can be launched but not verified.
- `leo-ab` puts the change outside the noise floor on the bench or serve prompt it was made for, and
  does not lose on the others.
- The new code object's resource count explains the speed: fewer VGPRs, fewer spill slots, less LDS, or
  the same numbers with fewer instructions. A gain with no resource or instruction change is a
  measurement to repeat before it is believed.
- The reply text is unchanged in serve mode unless the change is meant to alter it.

## The commands in one place

| Want | Command |
|---|---|
| Is the machine quiet | `bin/leo-preflight` |
| What the kernels cost | `bin/leo-kernel --only-spilled` |
| Where the time went | `bin/leo-rocprof run OUT -- <cmd>`, then `bin/leo-rocprof diff BASE NEW` |
| What was already measured | `bin/leo-cells --for exp.toml` |
| Compare settings | `bin/leo-ab run exp.toml` |
| Record the judgement | `bin/leo-cells --verdict kept\|reverted\|dead-end --why "..." RUNDIR` |
| Run one kernel's device test | `STRATA_TEST_BACKENDS=hip cargo test --release --test <name>` in RustingStrata |
