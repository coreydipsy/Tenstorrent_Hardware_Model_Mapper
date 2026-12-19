# Continuous integration

This repository is a research artifact for AutoShard. The inherited upstream TT-Metal workflow definitions are preserved unchanged in `archived-tt-metal-workflows/`, outside GitHub Actions' active `.github/workflows/` directory.

The upstream workflows target Tenstorrent's internal infrastructure, including specialized hardware runners, private services and credentials, and build/test inputs that are not part of this public artifact. They are not valid end-to-end tests for AutoShard and should not be automatically scheduled here.

For the supported host-only checks, figure regeneration and hardware reproduction instructions, see [AutoShard reproducibility](../docs/autoshard/REPRODUCIBILITY.md) and the [root README](../README.md). Future project-specific workflows can be added under `.github/workflows/` independently. The archived upstream definitions can be restored from Git history if needed.
