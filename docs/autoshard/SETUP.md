# AutoShard Environment Setup Guide

This guide documents the software, firmware, hardware, and model environment required to build and run AutoShard on Tenstorrent Wormhole hardware.

> **Reproducibility Note:** Hardware specifications, driver/firmware versions, and Python dependencies below were verified on a two-card Wormhole evaluation host. The base runtime is upstream [Tenstorrent TT-Metal](https://github.com/tenstorrent/tt-metal) (`v0.65` era). Our evaluation used a companion TT-Metal build at revision `38cbce4d3b` (`dp` branch) which is not publicly mirrored; external researchers should build a compatible upstream `tenstorrent/tt-metal` release and set `TT_METAL_RUNTIME_ROOT` accordingly.

---

## 1. Hardware Configuration & Topology

| Component | Verified Specification |
|---|---|
| Host OS | Ubuntu 22.04.5 LTS, Linux kernel `6.8.0-149-generic` (`x86_64`), 91.97 GB RAM |
| Accelerator Boards | 2 × Tenstorrent Wormhole `n300` cards (4 physical chips total) |
| PCIe / Remote Topology | Local PCIe chips `{0, 1}`, Ethernet-connected remote chips `{2, 3}` |
| Supported Mesh Shapes | `1x1` (`N150`), `1x2` (submesh of `1x4`), `1x4` (`N300x1x4`), `2x2` (`N150x4`) |
| Mesh Graph Descriptor | `tt_metal/fabric/mesh_graph_descriptors/n300_2x2_count2_mesh_graph_descriptor.textproto` |
| Kernel Driver (`TT-KMD`) | `2.4.1` |
| System Tools | `tt-smi 4.0.0`, `pyluwen 0.8.1`, `tt_umd 0.9.2` |
| Wormhole Firmware | Bundle `19.5.0` (`ARC 2.25.0`, `ETH 0x75000`, `SPIBOOTROM 0x30d0000`, `DM_APP 0x50c0000`) |

### Architectural Bandwidth & Latency Constants (Unfitted)
- **Interleaved DRAM activation bandwidth (`BW_DRAM_act`):** `190.0 GB/s` (from TT-Metalium `tech_reports/LLMs/llms.md` §4.6.1).
- **L1 / NoC bandwidth (`BW_L1_NOC`):** `512.0 GB/s` (Wormhole bisection bandwidth from `ttnn/core/operation.cpp`).
- **Traced dispatch overhead (`tau_disp`):** `3.00 µs` per op (midpoint of `[0, 6] µs` traced op-to-op latency in `llms.md` §4.5.5).

---

## 2. Software & TT-Metal Runtime Setup

1. Install Tenstorrent KMD (`2.4.1` or compatible) and `tt-smi` (`>= 4.0.0`) following [INSTALLING.md](../../INSTALLING.md).
2. Clone and build [Tenstorrent TT-Metal](https://github.com/tenstorrent/tt-metal) (`./build_metal.sh --build-all`).
3. Clone this repository:
   ```bash
   git clone https://github.com/coreydipsy/Tenstorrent_Hardware_Model_Mapper.git
   cd Tenstorrent_Hardware_Model_Mapper
   ```
4. Create a Python `3.11.15` environment and install the verified dependencies:
   ```bash
   conda create -n metalium python=3.11.15 -y
   conda activate metalium
   pip install \
     torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu
   pip install \
     transformers==4.53.0 numpy==1.26.4 scipy==1.17.1 matplotlib==3.11.0 \
     pytest==9.0.3 pytest-benchmark==5.2.3 pytest-timeout==2.4.0 loguru==0.6.0
   pip install -e /path/to/tt-metal
   ```

---

## 3. Environment Variables

Use the template at [`docs/autoshard/env.template.sh`](env.template.sh):

```bash
cp docs/autoshard/env.template.sh env.local.sh
# Edit TT_METAL_RUNTIME_ROOT and HF_MODEL for your local paths
source env.local.sh
```

Critical environment rules:
- Set **either** `HF_MODEL` **or** `LLAMA_DIR`, never both (`ModelArgs.__init__` in `models/tt_transformers/tt/model_config.py` asserts they are mutually exclusive; `simple_text_demo_auto_shard.py` requires `HF_MODEL`).
- For `1x4` / `2x2` (and `1x2` submesh on `N300x1x4`), ensure `TT_MESH_GRAPH_DESC_PATH` points to `n300_2x2_count2_mesh_graph_descriptor.textproto` and open the full `1x4` parent mesh when creating `1x2` submeshes.

---

## 4. Model Checkpoints & Caching

Evaluated checkpoints (download via `huggingface-cli download`; gated Llama/Gemma models require accepting the model license on HuggingFace and using your own token locally):

| Paper Model Name | HuggingFace Repo ID | Evaluated Meshes |
|---|---|---|
| `Llama-3.2-1B` | `meta-llama/Llama-3.2-1B-Instruct` | `1x1`, `1x4` |
| `Qwen2.5-1.5B` | `Qwen/Qwen2.5-1.5B` | `1x1`, `1x2`, `1x4`, `2x2` |
| `Phi-3.5-mini-instruct` | `microsoft/Phi-3.5-mini-instruct` | `1x1`, `1x4` |
| `Qwen2.5-7B` | `Qwen/Qwen2.5-7B` | `1x1`, `1x4`, `2x2` |
| `Llama-3.1-8B` | `meta-llama/Llama-3.1-8B-Instruct` | `1x1`, `1x2`, `1x4`, `2x2` |
| `Gemma-3-27B` | `google/gemma-3-27b-it` | `1x4`, `2x2` |

TT-Transformers repacks weights on first load and caches compiled TTNN kernels under `TT_METAL_CACHE` (default `~/.cache/ttnn`).

---

## 5. Hardware Initialization, Reset & Troubleshooting

1. **Preflight health check:** `python experiments/placement_throughput/fabric_health.py` (verify `FAULTS: "0x0"` and `DDR_STATUS: "0x2222222"` via `tt-smi -s`).
2. **Board reset on Fabric / Ethernet hangs:** `tt-smi -r`, then confirm `ETH_STATUS0` / `ETH_STATUS1` links are active.
3. **Submesh Fabric error (`Device 2 is not active`):** Open the full `[1, 4]` parent mesh with all physical device IDs (`[0, 1, 2, 3]`) and create `[1, 2]` submeshes via `create_submesh`.
