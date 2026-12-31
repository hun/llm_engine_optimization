#!/usr/bin/env bash
# Check leo-ab and leo-bin against a stub engine. Needs no GPU and no model; takes about a minute.
#
#   tests/run.sh
#
# The preflight is replaced by a fake one, so the checks pass on a busy machine too.
# What it checks: ABBA order and a real difference reported; a field mismatch stops the series
# (exit 3); an A/A pair is warned about and lands within noise; a preflight failure stops the run and
# resume finishes it; serve mode with a second engine command; the user's routing profile is not
# changed and new kernels reach the real cache; a CPU fallback in the engine log makes a cell
# invalid and leaves it out of the medians; an engine that exits 0 without a bench.json is an error;
# peak VRAM over a margin is reported with its headroom and kept in the medians; binaries are run
# from the frozen copy; leo-bin caches a commit and a dirty tree and refuses a target dir on /tmp.
# The scratch dir is under runs/ (on disk); it is removed when every check passes.
set -uo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$REPO/runs"
D=$(mktemp -d -p "$REPO/runs" test.XXXXXX)
export LEO_RUNS=$D/runs
fails=0
check() { if eval "$2"; then echo "ok    $1"; else echo "FAIL  $1"; fails=$((fails + 1)); fi; }

cp "$REPO/tests/stub-engine" "$D/stub-engine"; chmod +x "$D/stub-engine"
mkdir -p "$D/fakecache/rusting_strata"
printf old > "$D/fakecache/rusting_strata/inkling2-profile-test.f32"
for f in "$REPO"/tests/*.toml.in; do sed "s#@DIR@#$D#g" "$f" > "$D/$(basename "${f%.in}")"; done
AB=$REPO/bin/leo-ab
# A fake preflight: passes unless FAKE_PF_FAIL is set, whatever the card is doing.
cat > "$D/fake-preflight" <<'EOF2'
#!/usr/bin/env bash
if [ -n "${FAKE_PF_FAIL:-}" ]; then
  [ "${1:-}" = --json ] && echo '{"ok":false,"reasons":"fake failure"}' || echo "BUSY fake"; exit 1
fi
[ "${1:-}" = --json ] && echo '{"ok":true,"reasons":""}' || echo "ok fake"
EOF2
chmod +x "$D/fake-preflight"
export LEO_PREFLIGHT=$D/fake-preflight

out=$("$AB" run "$D/bench.toml" 2>&1); rc=$?
check "bench: exit 0" '[ $rc -eq 0 ]'
check "bench: ABBA order" '[ "$(echo "$out" | grep -oE "round [0-9] (base|fast)" | tr "\n" ,)" = "round 1 base,round 1 fast,round 2 fast,round 2 base," ]'
check "bench: decode difference reported, not within noise" 'echo "$out" | grep -E "^\| pp512 decode" | grep -qv "within noise"'
check "bench: frozen binary ran" 'grep -q "/bin/[0-9a-f]\{16\}/stub-engine" "$D"/runs/stub-bench/*/cells/r1-base/cmd.sh'
check "profile: user copy unchanged" '[ "$(cat "$D/fakecache/rusting_strata/inkling2-profile-test.f32")" = old ]'
check "kernels: promoted to real cache" '[ -f "$D/fakecache/rusting_strata/new60.amdgcn" ]'

out=$("$AB" run "$D/chunk.toml" 2>&1); rc=$?
check "mismatch: exit 3" '[ $rc -eq 3 ]'
check "mismatch: names the field" 'echo "$out" | grep -q "STOP: .*chunk"'
check "mismatch: names the allow_differ key" 'echo "$out" | grep -q "chunk.*allow_differ"'

# ctx follows from --pp, so a pp sweep is the experiment, not a mismatch, and each arm's own
# point is printed instead of being dropped because the first arm has no cell for it.
out=$("$AB" run "$D/pp-sweep.toml" 2>&1); rc=$?
check "pp sweep: exit 0" '[ $rc -eq 0 ]'
check "pp sweep: ctx from --pp not a mismatch" '! echo "$out" | grep -q "STOP: .*ctx"'
check "pp sweep: large arm's pp4096 decode printed" 'echo "$out" | grep -E "^\| pp4096 decode" | grep -qE "\| - \| [0-9.]+"'
check "pp sweep: row marked as its own point" 'echo "$out" | grep -q "not a comparison"'

out=$(FAKE_PF_FAIL=1 "$AB" run "$D/aa.toml" 2>&1); rc=$?
check "preflight failure: exit 1" '[ $rc -eq 1 ]'
check "preflight failure: offers resume" 'echo "$out" | grep -q "resume with"'
run=$(ls -d "$D"/runs/stub-aa/*)
out=$("$AB" resume "$run" 2>&1); rc=$?
check "resume: exit 0" '[ $rc -eq 0 ]'
check "A/A: warned" 'echo "$out" | grep -q "same binary with the same settings"'
check "A/A: decode within noise" 'echo "$out" | grep -E "^\| pp512 decode" | grep -q "within noise"'

out=$("$AB" run "$D/serve.toml" 2>&1); rc=$?
check "serve: exit 0" '[ $rc -eq 0 ]'
check "serve: warm-up left out, 8000 reported" 'echo "$out" | grep -q "^| 8000 decode" && ! echo "$out" | grep -q "^| 100 "'
check "serve: engine stopped" '! ss -lnt 2>/dev/null | grep -q ":8097 "'

# The preflight asks bin/leo-gpu for the card; a fake nvidia-smi stands in for an NVIDIA box.
out=$(LEO_GPU=nvidia LEO_NVIDIA_SMI="$REPO/tests/fake-nvidia-smi" FAKE_SMI_USED=2000 \
  "$REPO/bin/leo-preflight" --json --max-tmpfs-mb 100000 --max-load 999 2>&1)
check "preflight nvidia: reads the card" 'echo "$out" | grep -q "\"vram_free_mb\":14304"'
check "preflight nvidia: names the holder" 'echo "$out" | grep -q "4242:2000MB:python"'
check "preflight nvidia: holder makes it busy" 'echo "$out" | grep -q "card held by 4242"'
out=$(LEO_GPU=nvidia LEO_NVIDIA_SMI="$REPO/tests/fake-nvidia-smi" FAKE_SMI_USED=600 \
  "$REPO/bin/leo-preflight" --json --max-tmpfs-mb 100000 --max-load 999 2>&1)
check "preflight nvidia: quiet card passes" 'echo "$out" | grep -q "\"ok\":true"'

# A cold first cell is named, and `warmup = true` absorbs it: the throwaway cell takes the cold start.
out=$(STUB_COLD_FILE="$D/cold-marker" "$AB" run "$D/cold.toml" 2>&1); rc=$?
check "cold: exit 0" '[ $rc -eq 0 ]'
check "cold: spread warning names the round and the fix" 'echo "$out" | grep -q "warning: base cells differ.*pp512 prefill (low in round 1).*warmup = true"'
out=$(STUB_COLD_FILE="$D/cold-marker2" "$AB" run "$D/warmup.toml" 2>&1); rc=$?
check "warmup: exit 0" '[ $rc -eq 0 ]'
check "warmup: runs first, then ABBA" '[ "$(echo "$out" | grep -oE "^  (warmup|round [0-9]) (base|fast)" | tr -s " " | tr "\n" ,)" = " warmup base, round 1 base, round 1 fast, round 2 fast, round 2 base," ]'
check "warmup: counted as no measurement" 'echo "$out" | grep -q "cells ok 4 of 4"'
check "warmup: cold start does not trigger the spread warning" '! echo "$out" | grep -q "cells differ by over"'
out=$("$AB" run "$D/warmup.toml" --dry-run 2>&1)
check "warmup: dry run lists it" 'echo "$out" | grep -q "^  warmup base"'

out=$("$AB" run "$D/fallback.toml" 2>&1); rc=$?
check "fallback: exit 0" '[ $rc -eq 0 ]'
check "fallback: fb cells listed INVALID" 'echo "$out" | grep -q "round 1 fb: INVALID"'
check "fallback: header counts invalid 2" 'echo "$out" | grep -q "invalid 2"'
check "fallback: fb column of pp512 decode is -" 'echo "$out" | grep -E "^\| pp512 decode" | grep -qE "\| - \|"'
check "fallback: base cells not invalid" '! echo "$out" | grep -q "round [0-9] base: INVALID"'

mkdir -p "$D/card"
printf '%s' "$((16000 * 1048576))" > "$D/card/mem_info_vram_total"
printf '%s' "$((1000 * 1048576))" > "$D/card/mem_info_vram_used"
out=$(LEO_VRAM_CARD=$D/card "$AB" run "$D/margin.toml" 2>&1); rc=$?
check "margin: exit 0" '[ $rc -eq 0 ]'
check "margin: big over the margin listed" 'echo "$out" | grep -q "big: over the margin"'
check "margin: small not over the margin" '! echo "$out" | grep -q "small: over the margin"'
check "margin: VRAM headroom row present" 'echo "$out" | grep -q "^| VRAM headroom MB"'

# A small AMD iGPU beside an NVIDIA card: auto picks the bigger card, and either can be forced.
mkdir -p "$D/igpu"
printf '%s' "$((512 * 1048576))" > "$D/igpu/mem_info_vram_total"
printf '%s' "$((15 * 1048576))" > "$D/igpu/mem_info_vram_used"
gpu() { LEO_VRAM_CARD=$D/igpu LEO_NVIDIA_SMI="$REPO/tests/fake-nvidia-smi" "$@" "$REPO/bin/leo-gpu"; }
check "gpu auto: iGPU beside a 12 GB NVIDIA card picks the NVIDIA card" 'gpu env FAKE_SMI_TOTAL=12288 | grep -q "\"kind\": \"nvidia\""'
check "gpu auto: a bigger AMD card wins over a small NVIDIA one" 'gpu env FAKE_SMI_TOTAL=256 | grep -q "\"kind\": \"amd\""'
check "gpu amd forced" 'gpu env LEO_GPU=amd FAKE_SMI_TOTAL=12288 | grep -q "\"kind\": \"amd\""'
out=$(LEO_VRAM_CARD=$D/igpu LEO_NVIDIA_SMI="$REPO/tests/fake-nvidia-smi" FAKE_SMI_TOTAL=12288 FAKE_SMI_USED=600 \
  "$REPO/bin/leo-preflight" --max-tmpfs-mb 100000 --max-load 999 2>&1)
check "preflight: names the card it chose" 'echo "$out" | grep -q "^ok    nvidia Fake RTX vram free"'

# leo-watch: the command's exit status, the peak from the running nvidia-smi, a missing sensor, and no reader left behind.
nv() { LEO_GPU=nvidia LEO_NVIDIA_SMI="$REPO/tests/fake-nvidia-smi" "$@"; }
out=$(nv "$REPO/bin/leo-watch" -i 0.1 -o "$D/watch/nv" -- bash -c 'sleep 1; exit 3' 2>&1); rc=$?
check "watch: passes the exit status on" '[ $rc -eq 3 ]'
check "watch nvidia: before and peak VRAM" 'echo "$out" | grep -q "VRAM MB before 2000 peak 3000 of 16304, GPU 97%, 213 W (max 213), gpu max 71 C"'
check "watch nvidia: a sensor the card lacks stays empty" 'python3 -I -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); sys.exit(not (len(r) > 4 and all(x[\"sclk_mhz\"] == \"\" and x[\"mclk_mhz\"] == \"10501.0\" for x in r)))" "$D/watch/nv.csv"'
check "watch nvidia: its nvidia-smi is gone" '! pgrep -f "$REPO/tests/fake-nvidia-smi.*-lms" >/dev/null'
nv env FAKE_SMI_LINES=3 "$REPO/bin/leo-watch" -i 0.1 -o "$D/watch/dead" -- sleep 1 2>/dev/null
check "watch nvidia: no stale values once nvidia-smi ends" 'python3 -I -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); sys.exit(not (r[0][\"vram_mb\"] and not r[-1][\"vram_mb\"]))" "$D/watch/dead.csv"'
out=$(LEO_GPU=amd LEO_VRAM_CARD=$D/card "$REPO/bin/leo-watch" -- sleep 0.6 2>&1)
check "watch amd: reads the card's directory" 'echo "$out" | grep -q "VRAM MB before 1000 peak 1000 of 16000"'
out=$(LEO_GPU=nvidia LEO_NVIDIA_SMI=/nonexistent "$REPO/bin/leo-watch" -- true 2>&1); rc=$?
check "watch: runs without a card" '[ $rc -eq 0 ] && echo "$out" | grep -q "no GPU counters"'
check "watch: --show prints a saved run" '"$REPO/bin/leo-watch" --show "$D/watch/nv.json" | grep -q "^nv: .*peak 3000"'

# A cubin named by hash: the SM comes from e_flags (bits 8-15), here 0x6005604 as on an sm_86 cubin.
python3 -I - "$D/0235ddf2f450379e.cubin" <<'EOF2'
import struct, sys
h = bytearray(64)
h[:8] = b"\x7fELF\x02\x01\x01\x00"
struct.pack_into("<I", h, 48, 0x6005604)
open(sys.argv[1], "wb").write(bytes(h))
EOF2
cat > "$D/cuobin-hash-cuobjdump" <<'EOF2'
#!/usr/bin/env bash
cat "$REPO/tests/fixtures/cuobjdump-real-sm86.txt"
EOF2
mkdir -p "$D/cuobin2"; cp "$D/cuobin-hash-cuobjdump" "$D/cuobin2/cuobjdump"; chmod +x "$D/cuobin2/cuobjdump"
sed -i "s#\$REPO#$REPO#" "$D/cuobin2/cuobjdump"
out=$(PATH="$D/cuobin2:$PATH" "$REPO/bin/leo-kernel" --block 256 --json "$D/0235ddf2f450379e.cubin" 2>&1)
check "kernel cuda: SM read from the ELF header of a hash-named cubin" 'echo "$out" | grep -q "\"gfx\": \"sm_86\"" && echo "$out" | grep -q "waves_or_blocks"'

# Without cuobjdump the message still names the target read from the header.
mkdir -p "$D/nocuobin"
out=$(PATH="$D/nocuobin:/usr/bin:/bin" "$REPO/bin/leo-kernel" "$D/0235ddf2f450379e.cubin" 2>&1)
check "kernel cuda: no cuobjdump still names the target" 'echo "$out" | grep -q "cuobjdump is not on the path (target sm_86)"'

# Both profilers' per-kernel tables read through the same show/diff (the GPU side needs a card).
# The CUDA reader: a fake cuobjdump answers, so the parse and the blocks-per-SM model are checked here.
mkdir -p "$D/cuobin"
cat > "$D/cuobin/cuobjdump" <<'EOF2'
#!/usr/bin/env bash
[ "${1:-}" = "-res-usage" ] || exit 1
cat "$REPO/tests/fixtures/cuobjdump-res-usage.txt"
EOF2
chmod +x "$D/cuobin/cuobjdump"
sed -i "s#\$REPO#$REPO#" "$D/cuobin/cuobjdump"
out=$(PATH="$D/cuobin:$PATH" "$REPO/bin/leo-kernel" --block 256 --arch sm_120 "$REPO/tests/fixtures/cuobjdump-res-usage.txt" 2>&1)
check "kernel cuda: reads the reg and shared fields" 'echo "$out" | grep -q "128.*64.0"'
check "kernel cuda: blocks per SM for 80 regs" 'echo "$out" | grep -q "80.*48.0 *2 "'
check "kernel cuda: blocks per SM for 128 regs" 'echo "$out" | grep -q "128.*64.0 *1 "'
# The same parse over real cuobjdump output (an NVRTC sm_86 cubin, 2026-12-05), long form with CONSTANT[].
cat > "$D/cuobin/cuobjdump" <<'EOF2'
#!/usr/bin/env bash
cat "$REPO/tests/fixtures/cuobjdump-real-sm86.txt"
EOF2
chmod +x "$D/cuobin/cuobjdump"
sed -i "s#\$REPO#$REPO#" "$D/cuobin/cuobjdump"
out=$(PATH="$D/cuobin:$PATH" "$REPO/bin/leo-kernel" --block 256 --arch sm_86 --json "$REPO/tests/fixtures/cuobjdump-real-sm86.txt" 2>&1)
check "kernel cuda: real output, kernel named" 'echo "$out" | grep -q "\"name\": \"qsa_pool\""'
check "kernel cuda: real output, regs read" 'echo "$out" | grep -q "\"name\": \"qsa_pool\", .*\"vgpr\": 38"'
out=$("$REPO/bin/leo-rocprof" show "$REPO/tests/fixtures/nsys_kern_sum.csv" 2>&1)
check "rocprof: reads an nsys kernel table" 'echo "$out" | grep -q "1680.0.*gemm_q4_k"'
out=$("$REPO/bin/leo-rocprof" diff "$REPO/tests/fixtures/rocprof_kern_stats.csv" "$REPO/tests/fixtures/nsys_kern_sum.csv" 2>&1)
check "rocprof: diff across the two tables" 'echo "$out" | grep -q "moe_combine"'

out=$("$AB" run "$D/nojson.toml" 2>&1); rc=$?
check "nojson: reports no bench.json" 'echo "$out" | grep -q "no bench.json written"'

# A code object with known resource fields, made without a compiler or a GPU.
python3 "$REPO/tests/kernel-fixture.py" "$D/kernel.amdgcn" --spill
out=$("$REPO/bin/leo-kernel" --json "$D/kernel.amdgcn" 2>/dev/null)
check "kernel: reads both kernels" '[ "$(echo "$out" | python3 -c "import json,sys; print(len(json.load(sys.stdin)[\"kernels\"]))")" = 2 ]'
check "kernel: spill flagged" 'echo "$out" | grep -q "\"name\": \"attn_big\".*\"spills\": true"'
check "kernel: 200 VGPRs is 7 wave slots" 'echo "$out" | grep -q "\"vgpr\": 200.*\"waves\": 7"'

# A flag the binary does not list is refused before a cell runs (exit 4).
printf '#!/usr/bin/env bash\n[ "${1:-}" = bench ] && [ "${2:-}" = --help ] && { echo "usage: stub bench --gpu --pp N"; exit 0; }\nexec "%s/stub-engine" "$@"\n' "$D" > "$D/help-engine"
chmod +x "$D/help-engine"
{
  printf 'name = "stub-flagbad"\nmode = "bench"\nmodel = "%s/m.gguf"\nbin = "%s/help-engine"\nargs = ["--gpu", "--pp", "512"]\nrounds = 1\ncache_dir = "%s/fakecache/rusting_strata"\npreflight = ["--max-tmpfs-mb", "100000"]\nflag_ok = ["base"]\n' "$D" "$D" "$D"
  printf '[[arm]]\nlabel = "base"\n[[arm]]\nlabel = "typo"\nargs = ["--gpu", "--pp", "512", "--nonexistent"]\n'
} > "$D/flagbad.toml"
out=$("$AB" run "$D/flagbad.toml" 2>&1); rc=$?
check "flag_ok: exit 4" '[ $rc -eq 4 ]'
check "flag_ok: names the flag" 'echo "$out" | grep -q -- "--nonexistent"'

# The index reads what was measured, and the verdict is the one thing written back.
out=$("$REPO/bin/leo-cells" 2>&1)
check "cells: lists the bench series" 'echo "$out" | grep -q "stub-bench"'
run=$(ls -d "$LEO_RUNS"/stub-bench/* | head -1)
"$REPO/bin/leo-cells" --verdict kept --why "test" "$run" >/dev/null
check "cells: verdict written" 'grep -q "kept" "$run/verdict.json"'
check "cells: verdict shown" '"$REPO/bin/leo-cells" --verbose | grep -q "verdict: kept -- test"'
check "cells: unknown verdict refused" '! "$REPO/bin/leo-cells" --verdict none "$run" 2>/dev/null'

# A serve arm that changes the reply text is named, even when it is faster.
out=$("$AB" run "$D/replies.toml" 2>&1); rc=$?
check "replies: exit 0" '[ $rc -eq 0 ]'
check "replies: corrupt arm named" 'echo "$out" | grep -q "corrupt: greedy reply differs from base"'
check "replies: honest fast arm not named" '! echo "$out" | grep -q "fast: greedy reply differs"'


# leo-bin on a throwaway crate
if command -v cargo >/dev/null; then
  export LEO_BINS=$D/bins LEO_BUILD=$D/build LEO_BIN_NAME=mini
  (cd "$D" && cargo new -q --bin mini && cd mini && git add -A && git -c user.name=t -c user.email=t@t commit -qm first)
  b1=$("$REPO/bin/leo-bin" build "$D/mini" HEAD 2>/dev/null | tail -1)
  check "leo-bin: build" '[ -x "$b1" ]'
  b2=$("$REPO/bin/leo-bin" build "$D/mini" HEAD 2>&1 | tail -2)
  check "leo-bin: cache hit" 'echo "$b2" | grep -q "^cached:"'
  sed -i 's/Hello/Hi/' "$D/mini/src/main.rs"
  b3=$(CARGO_TARGET_DIR=$D/mini-target "$REPO/bin/leo-bin" snap "$D/mini" 2>/dev/null | tail -1)
  check "leo-bin: dirty snapshot keyed by diff" 'echo "$b3" | grep -q -- "-d[0-9a-f]\{8\}/mini$" && [ -f "$(dirname "$b3")/diff.patch" ]'
  sed -i 's/Hi/Ho/' "$D/mini/src/main.rs"
  b4=$(CARGO_TARGET_DIR=/tmp/leo-never "$REPO/bin/leo-bin" snap "$D/mini" 2>&1 | tail -1)
  check "leo-bin: refuses a target dir on /tmp" 'echo "$b4" | grep -q "on /tmp"'
  git -C "$D/mini" worktree remove --force "$D/build/mini/wt" 2>/dev/null
fi

if [ $fails -eq 0 ]; then
  rm -rf -- "$D"
  echo "all checks passed"
else
  echo "$fails check(s) failed; scratch kept in $D"
  exit 1
fi
