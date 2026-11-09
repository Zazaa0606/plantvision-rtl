# Contribution rules
1. Base branch: `main`; branch names `feature/<issue>-description`, `test/<issue>-description` or `docs/<issue>-description`. Do not push directly to main after initial setup.
2. Every change requires a PR, 1 independent reviewer, resolved conversations, CI PASS, no self-approval, no force-push/delete, no bypass.
3. The author of a RTL module **must not write its acceptance TB**. Cross-own tests; every team member must understand all modules.
4. PR must cite issue, spec change, input/output interface, test command/output, failure log, AI tools and their mistakes/verification, dataset safety.
5. PlantVillage/Cropped-PlantDoc are read-only references; respect leaf grouping, duplicate audit and canonical semantic mapping. PlantDoc TEST is held out from training, tuning and calibration.
6. Do not commit raw third-party images, ZIP, checkpoints, private weights, giant waveforms, derived image dumps or secrets.
7. PPA PA1 vs PA2 uses identical model, weights, sample sequence, memory assumptions and clock. Report actual SKY130 cells, µm², flip-flops, depth, cycles/image and VCD toggles. No fabricated metrics.
8. `make check` is only a scaffold check. `make sim/synth/demo` must genuinely run before claims of success.
9. Spec v1.0 can be frozen only after data mapping, pilot, fixed-point arithmetic and top-level interfaces have been reviewed by the group.
