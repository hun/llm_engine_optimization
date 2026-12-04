# llm_engine_optimization

readme: README.md. Kernel work: docs/KERNEL-WORKFLOW.md.

Before any GPU run: `bin/leo-preflight`. A BUSY line means the measurement is not comparable; say so
and stop, do not relax the thresholds to get a run going.

Never start a server or a benchmark while a server holds the card. State what holds it
(`ss -ltnp`, `svc status`, `rocm-smi --showmeminfo vram`) instead of stopping it, unless told to stop
that one.

Results go under `runs/`; scratch goes under `/tmp/claude/<topic>/`. Do not write run data to `/tmp`.

An improvement is what `bin/leo-ab` reports outside the noise floor of the same run. A prediction, a
kernel resource count and a backend's own speedup claim are not measurements; say which one a number is.

Ask before changing a default marked kept in docs/STRATEGIES.md, and before touching another tree.
Commit only when asked; follow the subject style of `git log`.
