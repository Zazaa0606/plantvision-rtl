# Branch policy — protect-main (2026-11-09)

## Historical GitHub enforcement status (2026-11-09): NOT ENFORCED
Repository: `Zazaa0606/plantvision-rtl` (Private at the historical check). The settings page was observed Public on 2026-12-13; current branch protection has not been reverified. No visibility or ruleset change is proposed here.

The GitHub Settings → Rulesets page explicitly warns: **rulesets will not be enforced on this private repository until moving to a GitHub Team organization account**. An attempt to save a disabled `protect-main` ruleset through the web UI returned **"You can’t perform that action at this time."** Thus, there is **no verified saved or active GitHub ruleset** at this stage. Do not imply direct commits to `main` are blocked. This document records the intended workflow, not a technical guarantee.

## Mandatory team procedure pending enforcement

- Every feature or fix starts on `feature/<issue>-topic` / `test/<issue>-topic`.
- Open a PR against `main`, with linked issue, spec impact, commands and real logs, independent review and CI checks.
- Require at least 1 independent approving reviewer; do not self-approve; resolve conversations before merge.
- Re-run checks after changes; stale approval must be revisited.
- Do not force-push or delete `main`; do not directly push to main except the one-time initial bootstrap.
- Acceptance TB must be authored by someone other than the corresponding RTL module designer.
- The `repo-check` workflow checks repository policy and the Python VGA timing reference, not RTL. Separate CI workflows run RTL simulation, synthesis and the synthetic system demo.

## Intended ruleset when eligible

Name: `protect-main`, target: default branch `main`, require PR + 1 approval, dismiss stale approvals, conversation resolution, linear history, block force-push and deletions, required status check `spec-scaffold` (extend with RTL checks after implemented).

Settings: https://github.com/Zazaa0606/plantvision-rtl/settings/rules
