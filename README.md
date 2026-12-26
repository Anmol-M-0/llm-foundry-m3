# LLM Foundry M3: complete archive

| where | what |
|---|---|
| `project/` | the whole repository as committed, plus the generated data and all runs |
| `project/docs/STATUS.md` | **start here**: results, gaps, decisions needed |
| `project/docs/WORKLOG.md` | every step and the reason for each decision, M1 to M3 (M3 is sections 17-28) |
| `project/docs/worklog/COMMANDS*.md` | commands and their output (`COMMANDS-M3.md` is this session) |
| `project/docs/results/m3/` | result tables, training logs, allocator benchmark and profile, test logs |
| `project/data/decision-seed/` | original M3 data |
| `project/data/decisions/` | the processed data: seven splits, built from it |
| `project/runs/` | final models with configs, metrics, calibration and seals |
| `project-history.bundle` | git history: `git clone project-history.bundle -b m3-decision-model repo` |
| `inputs/` | the files you uploaded, unchanged |
| `development/` | exploratory, stopped and benchmark runs. Not evidence for the results |
| `record/` | raw output of background jobs, and outputs too long for the command log |
| `SHA256SUMS` | checksums: `sha256sum -c SHA256SUMS` |

**Left out**
- Compiled programs and build folders. Rebuild with `cargo build --release -p foundry-cli`.
- Private details such as your email address, and lookups in your saved memories.
- Raw internal thinking. The reasons for each decision are written up in the work log.
- The last few commands, which built and checked this archive after the log was exported.

`project/runs/m2-logs` and the `tinyworld-*` runs came with your M2 upload or are from M2.
