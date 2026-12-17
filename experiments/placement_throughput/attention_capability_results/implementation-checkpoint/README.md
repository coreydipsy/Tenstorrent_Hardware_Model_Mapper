# Attention capability preparation evidence

**No new accelerator measurements are present.** The shared hardware lock
remained held by another controller. The first new-model run stopped at its
availability preflight, before opening a device or creating worker runs.

- `models.json`: complete pinned TinyLlama/Mistral downloads, weight hashes,
  readable tensor headers/tokenizers and geometry-only attention plan results.
- `environment.json`: installed Python/TTNN/Torch/Transformers and native runtime
  binary hash; verified without opening a device.
- `cpu-tests.json`, `cpu-tests-*.log`: 117 passing CPU tests, including production
  attention dispatch with recording operators and manual-study failure controls.
- `queue-safety-tests.log`: five additional passing queue-safety tests.
- `hardware-availability.json`: seven failed lock checks over three minutes.
- `status.json`: current source fingerprints and explicit pending hardware status.
- `setup-notes.json`: implementation/setup changes and original preparation issues.
- `prepared-studies.tar.gz`: frozen manifests and 128-token prompts for TinyLlama,
  Mistral and both Qwen sizes. These are plans, not completed studies.
- `SHA256SUMS`: publication integrity checks.

The detailed implementation, limits and run commands are in
[the attention checkpoint](../../../../docs/data-placement/attention-capability-checkpoint.md).
Both new projection programs are experimental until accelerator numerical and
trace acceptance. Previous whole-model attention-L1 rejections remain unresolved.
No model name was used to decide the new geometry's eligibility, and no new
calibration was fitted or promoted. Converted weights and correctness tensors
are excluded from this compact checkpoint.
