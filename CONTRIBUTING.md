# PlantVision RTL — engineering and collaboration rules

The project adapts transferable principles from the Rehabilitation App *Team Engineering Rules (Reviewer Draft)*. Frontend/backend-specific rules and historical blockers from that document do **not** apply to this RTL repository.

## 1. Scope, ownership and protected files

- Each contribution follows its assigned GitHub issue; never bundle unrelated changes or refactor the repository without approval.
- `README.md`, `Makefile`, `doc/spec/`, and `.github/workflows/` have a designated maintainer. Propose modifications in the issue and obtain approval; never alter CI settings to conceal a code failure.
- Nông Lâm repository and PlantVillage/PlantDoc originals are read-only. Do not commit private or unlicensed data, checkpoints, generated files, secrets or local environments.

## 2. Markdown discipline and code documentation

- **Prefer editing one existing canonical document** over writing another Markdown file. Use issue comments and PR descriptions for progress, handoff, changes, decisions and test logs.
- Root Markdown is limited to `README.md`, `AGENTS.md` and `CONTRIBUTING.md`. Keep specifications and required reports under `doc/`. Do not create throwaway `notes.md`, `tmp.md`, `todo.md`, `summary.md`, `handoff.md`, `draft.md` or a separate `.md` for every small task.
- New standalone `.md` files require a named course deliverable or a clear long-lived reason, linked issue and reviewer approval. Update the existing spec instead of generating duplicates.
- **Docstring-style documentation is the default**: Python module/function/class `"""docstrings"""`; C++ Doxygen `///` or `/** ... */`; SystemVerilog module/interface/task/function header `/** ... */` (the language has no native docstring syntax). State purpose, inputs/outputs, clock/reset/timing, errors and constraints as relevant.
- Reserve inline comments for tricky *why* explanations (CDC, fixed-point rounding, bus timing, edge cases). Avoid comments merely repeating the code, commented-out dead code and AI-generated narration. Do not replace useful hardware timing notes with empty docstrings.

## 3. Pull requests and real review

- Work on `feature/<issue>-topic`, `test/<issue>-topic`, `docs/<issue>-topic`, or `chore/<topic>`. Propose changes through a PR; target `main` or an explicitly documented parent PR for a stack. Do not push directly to main, force-push, delete main, or bypass checks.
- Complete the PR template: scope, changed files, interface implications, reproducible tests, risks/blockers, use and validation of AI assistance, and data safety.
- Request **one independent human reviewer**, resolve blocking threads, and rerun checks after review changes. Do not self-approve. Bots cannot replace human review.
- Current branch-protection enforcement has not been reverified. Follow team PR/review policy regardless of technical enforcement; follow `doc/BRANCH_RULES.md`.

## 4. Tests and claims

- Acceptance testbenches for each RTL module must be written by someone **other than the module author**.
- Keep unit, RTL integration, model-to-RTL comparison, VGA frame capture, and PPA evidence distinct. For each report state **PASS / FAIL / BLOCKED / NOT RUN**, toolchain/version, exact command, observed result and log.
- `make check` checks only repository/documentation conventions. The current `make sim`, `make synth`, and `make demo` must genuinely execute; report the exact tested revision and scope.
- Python/C++ golden models may verify/reference RTL but must not impersonate CNN or VGA hardware in the final demo. Do not label simulation as testing an FPGA/ASIC.

## 5. Boundaries, numerical contract and data

- RTL variants `rtl/pa1/` (1-MAC) and `rtl/pa2/` (4-MAC) share a specified top-level interface and identical weights, sample sequence, quantization and memory assumptions.
- CNN accelerator executes the inference arithmetic in RTL. VGA RTL produces RGB/HSYNC/VSYNC; C++ harness only drives inputs and captures/exports these signals.
- Train/tune only on approved, leakage-checked splits. Preserve leaf grouping, duplicate audit and canonical semantic mapping. Freeze spec v1.0 only after group review of data mapping, pilot, fixed-point arithmetic and top-level interfaces. PlantDoc TEST is held out; unknown class mapping remains **REVIEW**.
- Record actual cells, area, FFs, depth, bit toggles, cycles/image and throughput once synthesis/simulation is real. Do not fabricate PPA or accuracy. Use identical clock and documented assumptions in PA1/PA2 comparisons; report actual SKY130 metrics separately from generic synthesis.

## 6. Handoff and blockers

- Keep progress in the issue/PR rather than new Markdown status files. Report achieved scope, blockers, impacts and exact next steps early.
- A demo is ready only after integrated end-to-end evidence, not from passing scaffold CI or showing a mocked UI.
