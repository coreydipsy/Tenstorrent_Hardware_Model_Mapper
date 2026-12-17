#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plot the completed no-DP sweep and append its figures to the workshop deck.

CPU only. Requires matplotlib, numpy, Pillow and python-pptx. Existing presentation
slides are preserved; repeat invocations replace only slides added by this script.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import ast
import re
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pptx import Presentation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MODELS = {"llama": "Llama-3.1-8B", "qwen": "Qwen2.5-7B"}
VARIANTS = ("auto", "1x1", "1x2", "2x2", "1x4")
CASES = ("short", "short_long_output", "medium", "long", "very_long", "long_short_output", "batch4")
CONTEXT_CASES = ("short", "medium", "long", "very_long")
LENGTHS = (128, 2048, 8192, 16384)
STYLE = {
    "auto": dict(color="#2463A6", marker="D", linestyle="-", linewidth=2.6, markersize=5),
    "1x1": dict(color="#8A939D", marker="v", linestyle="-", linewidth=1.7, markersize=6),
    "1x2": dict(color="#D47A24", marker="s", linestyle="-", linewidth=1.7, markersize=6),
    "2x2": dict(color="#7B5AA6", marker="^", linestyle="-", linewidth=1.7, markersize=6),
    "1x4": dict(
        color="#24846A",
        marker="o",
        linestyle="--",
        linewidth=2.0,
        markersize=8,
        markerfacecolor="white",
        markeredgewidth=1.5,
    ),
}
LABEL = {v: "AUTO" if v == "auto" else f"Forced {v.replace('x', '×')}" for v in VARIANTS}
TAG = "long-context-20261026::"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def snapshot_and_validate(source, output):
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ("results.jsonl", "results.csv", "manifest.json", "attempts.jsonl", "status.json", "execution.json"):
        path = source / name
        target = data / name
        shutil.copy2(path, target)
        sources[name] = dict(source=str(path), snapshot=str(target.relative_to(output)), sha256=sha256(target))
    rows = [json.loads(line) for line in (data / "results.jsonl").read_text().splitlines()]
    manifest = json.loads((data / "manifest.json").read_text())
    status = json.loads((data / "status.json").read_text())
    execution = json.loads((data / "execution.json").read_text())
    assert status == dict(state="complete", completed=210, total=210, failed=0), status
    assert execution["manifest_sha256"] == sha256(data / "manifest.json")
    assert len(rows) == len({row["id"] for row in rows}) == 210
    assert {row["id"] for row in rows} == {item["id"] for item in manifest["runs"]}
    counts = Counter((row["model"], row["case"], row["variant"]) for row in rows)
    assert len(counts) == 70 and set(counts.values()) == {3}
    by_id = {item["id"]: item for item in manifest["runs"]}
    for row in rows:
        item = by_id[row["id"]]
        assert row["status"] == "ok" and row["returncode"] == 0
        assert row["repeat"] in (1, 2, 3)
        for key in ("batch", "prompt_tokens", "decode_steps"):
            assert row[key] == item["case"][key]
        assert item["environment"]["AUTO_DP"] == "0"
        assert item["environment"]["AUTO_SHARD_OPTIMIZED"] == "0"
        assert item["environment"]["FORCE_HOST_SAMPLING"] == "1"
        assert item["command"][item["command"].index("--data_parallel") + 1] == "1"
        assert item["command"][item["command"].index("--stop_at_eos") + 1] == "0"
        assert row["timed_decode_steps"] == row["decode_steps"] - 1
        expected = row["batch"] * row["ttft_ms"] + row["timed_decode_steps"] * row["decode_ms"]
        assert np.isclose(row["timed_phase_proxy_ms"], expected, rtol=0, atol=0.001)
        assert row["variant"] == "auto" or row["selected_mesh"] == row["variant"]
        # Validate the workload actually prepared at execution, not only the command.
        text = Path(row["log"]).read_text(errors="replace")
        expected_tokens = f"prompt tokens min={row['prompt_tokens']}, max={row['prompt_tokens']}"
        assert expected_tokens in text and "auto-shard: prepared DP=1, 1 batches" in text
    attempts = [json.loads(line) for line in (data / "attempts.jsonl").read_text().splitlines()]
    return rows, sources, attempts


def select(rows, model, case, variant):
    result = sorted(
        (r for r in rows if (r["model"], r["case"], r["variant"]) == (model, case, variant)), key=lambda r: r["repeat"]
    )
    assert [row["repeat"] for row in result] == [1, 2, 3]
    return result


def metric(row, name):
    if name == "prefill_s":
        return row["batch"] * row["ttft_ms"] / 1000
    if name == "timed_s":
        return row["timed_phase_proxy_ms"] / 1000
    return row[name]


def stats(rows, name):
    values = np.array([metric(row, name) for row in rows])
    return float(np.median(values)), float(values.min()), float(values.max())


def make_summary(rows):
    summary, comparisons = [], []
    for model in MODELS:
        for case in CASES:
            groups = {variant: select(rows, model, case, variant) for variant in VARIANTS}
            for variant, group in groups.items():
                for name in ("timed_s", "prefill_s", "decode_ms", "decode_tok_s"):
                    median, low, high = stats(group, name)
                    summary.append(
                        dict(
                            model=model,
                            case=case,
                            variant=variant,
                            metric=name,
                            n=3,
                            median=median,
                            minimum=low,
                            maximum=high,
                            sample_std=float(np.std([metric(row, name) for row in group], ddof=1)),
                        )
                    )
            medians = {variant: stats(group, "timed_s")[0] for variant, group in groups.items()}
            best = min(VARIANTS[1:], key=medians.get)
            ratios = [
                100 * (metric(a, "timed_s") / metric(b, "timed_s") - 1) for a, b in zip(groups["auto"], groups[best])
            ]
            comparisons.append(
                dict(
                    model=model,
                    case=case,
                    prompt_tokens=groups["auto"][0]["prompt_tokens"],
                    decode_steps=groups["auto"][0]["decode_steps"],
                    batch=groups["auto"][0]["batch"],
                    best_forced_mesh=best,
                    auto_meshes=[r["selected_mesh"] for r in groups["auto"]],
                    auto_median_s=medians["auto"],
                    best_forced_median_s=medians[best],
                    gap_percent=100 * (medians["auto"] / medians[best] - 1),
                    paired_gap_percent=ratios,
                )
            )
    return summary, comparisons


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.titlesize": 19,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#777777",
            "text.color": "#202A35",
            "axes.labelcolor": "#202A35",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def base(title, subtitle):
    fig = plt.figure(figsize=(13.333333, 7.5))
    fig.text(0.065, 0.945, title, fontsize=24, fontweight="bold", va="top")
    fig.text(0.065, 0.885, subtitle, fontsize=13, va="top", color="#52606D")
    return fig


def legend(fig):
    handles = [Line2D([], [], label=LABEL[v], **STYLE[v]) for v in VARIANTS]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.117),
        ncol=5,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.5,
    )


def save(fig, output, name, footer, description, notes):
    fig.text(0.065, 0.032, footer, fontsize=10.5, color="#52606D", va="bottom", linespacing=1.5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    clipped = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
            clipped.append(text.get_text())
    assert not clipped, f"Text outside {name} canvas: {clipped}"
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(plots / f"{name}.{extension}", dpi=210)
    plt.close(fig)
    return dict(name=name, description=description, notes=notes)


def context_figure(rows, output, name, title, metric_name, ylabel, footer):
    fig = base(title, "Batch 1 • 128 requested decode steps • DP disabled • three fresh-process repetitions")
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.245, top=0.765, wspace=0.18)
    for ax, (model, display) in zip(axes, MODELS.items()):
        # Draw AUTO last; hollow 1x4 markers remain visible where the curves coincide.
        for variant in (*VARIANTS[1:], "auto"):
            result = [stats(select(rows, model, case, variant), metric_name) for case in CONTEXT_CASES]
            med, low, high = np.array(result).T
            ax.errorbar(
                LENGTHS,
                med,
                yerr=[med - low, high - med],
                capsize=3,
                elinewidth=1,
                zorder=6 if variant == "auto" else 3,
                **STYLE[variant],
            )
        ax.set_title(display, pad=14)
        ax.set_xscale("log", base=2)
        ax.set_xticks(LENGTHS, ["128", "2K", "8K", "16K"])
        ax.set_xlim(100, 21000)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Prompt length (tokens; log₂ scale)", labelpad=10)
        ax.grid(axis="y", color="#E3E7EB")
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel, labelpad=12)
    legend(fig)
    return save(
        fig,
        output,
        name,
        footer,
        f"{title}. Two panels compare AUTO and four forced meshes for Llama and Qwen at 128, 2048, 8192 and "
        "16384 prompt tokens. Median and observed min–max of three successful runs per point.",
        f"Metric: {metric_name}. Batch 1, D=128. All forced configurations use auto-shard and cost-model-selected "
        "layer placements. Cache capacity is the next power of two covering S+D, shared within each workload. "
        "No data parallelism. Performance precision, full layers, trace enabled, host sampling, EOS disabled. "
        "Timings exclude warmup/compilation and the first decode iteration. Whiskers are observed ranges, not "
        "confidence intervals. Standalone PNG/PDF/SVG and exact statistics accompany the deck.",
    )


def selection_figure(rows, comparisons, output):
    matches = sum(mesh == row["best_forced_mesh"] for row in comparisons for mesh in row["auto_meshes"])
    fig = base(
        "AUTO chooses the fastest measured mesh in every workload",
        "Each column is one workload • cell = median time / fastest forced-mesh median • lower is faster",
    )
    axes = [fig.add_axes([0.14, 0.315, 0.33, 0.44]), fig.add_axes([0.60, 0.315, 0.33, 0.44])]
    labels = []
    for row in comparisons[:7]:
        prompt = {128: "128", 2048: "2K", 16384: "16K", 8192: "8K"}[row["prompt_tokens"]]
        labels.append(f"S={prompt}\nD={row['decode_steps']}\nB={row['batch']}")
    cmap = LinearSegmentedColormap.from_list("mesh_slowdown", ["#EFF8F2", "#DEE9ED", "#FBD9AD", "#CD897C"])
    plot_values = []
    for ax, (model, display) in zip(axes, MODELS.items()):
        group = [row for row in comparisons if row["model"] == model]
        values = np.array(
            [
                [
                    stats(select(rows, model, case, mesh), "timed_s")[0] / group[j]["best_forced_median_s"]
                    for j, case in enumerate(CASES)
                ]
                for mesh in VARIANTS[1:]
            ]
        )
        assert np.allclose(values.min(axis=0), 1)
        im = ax.imshow(values, cmap=cmap, norm=Normalize(1, 3), aspect="auto", interpolation="nearest")
        for i, mesh in enumerate(VARIANTS[1:]):
            for j, row in enumerate(group):
                selected = all(choice == mesh for choice in row["auto_meshes"])
                if selected:
                    ax.add_patch(
                        Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#24846A", linewidth=2.3)
                    )
                ax.text(
                    j,
                    i,
                    f"{values[i,j]:.2f}×" + ("\nAUTO" if selected else ""),
                    ha="center",
                    va="center",
                    fontsize=12,
                    linespacing=1.4,
                    color="#145943" if selected else "#202A35",
                    fontweight="bold" if selected else "normal",
                )
                plot_values.append(
                    dict(
                        model=model,
                        case=row["case"],
                        mesh=mesh,
                        median_time_s=stats(select(rows, model, row["case"], mesh), "timed_s")[0],
                        time_relative_to_fastest=float(values[i, j]),
                        selected_by_auto=selected,
                    )
                )
        ax.set_xticks(range(7), labels, fontsize=11)
        ax.set_yticks(range(4), ["1×1 (1 chip)", "1×2 (2 chips)", "2×2 (4 chips)", "1×4 (4 chips)"], fontsize=11.5)
        ax.tick_params(axis="both", length=0, pad=8)
        ax.set_xticks(np.arange(-0.5, 7), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(display, pad=14)
    cax = fig.add_axes([0.941, 0.315, 0.014, 0.44])
    fig.colorbar(im, cax=cax, ticks=[1, 1.5, 2, 2.5, 3]).ax.set_yticklabels(["1.0×", "1.5×", "2.0×", "2.5×", "3.0×"])
    fig.text(
        0.51,
        0.175,
        "1.00× = fastest measured mesh. Green border + AUTO = the mesh the selector chose.",
        ha="center",
        fontsize=13,
        color="#145943",
        fontweight="bold",
    )
    write_json(output / "data/mesh_selection_heatmap.json", plot_values)
    footer = (
        f"AUTO selects the 1.00× cell in all 14 workloads ({matches}/42 repeat selections). S = prompt tokens; D = decode steps; B = batch.\n"
        "Each cell uses three forced-mesh runs. Timed cost = batch prefill + (D−1) × mean decode time; compilation and first decode excluded.\n"
        "All four candidates use auto-shard layer placements with DP=1. This comparison evaluates mesh selection among the tested meshes."
    )
    return save(
        fig,
        output,
        "10_mesh_selection_comparison",
        footer,
        "Measured forced-mesh times relative to the best mesh in each workload. Every column has a 1.00x winner. "
        "Green borders and AUTO labels show that all 42 selections chose the measured winner, 1x4.",
        "Each column represents one model/S/D/B workload, and each row represents a forced mesh. "
        "Cell values are median timed-phase cost divided by the smallest forced-mesh median in that column. "
        "All forced-mesh medians use three successful runs. AUTO is an annotation of the selected mesh, not another timing row. "
        "Consequently this directly evaluates selection and does not confound it with timing differences between separate "
        "AUTO and forced runs on the same mesh. 1.00x is fastest; 2.00x means twice as slow. All 42 selections chose "
        "the fastest measured mesh in their workload. Layer-placement optimality and the isolated contribution of the "
        "context-cost correction require different experiments.",
    )


def kv_tensor_bytes(layers, kv_heads, head_dim, tokens, batch=1, head_shards=1, bytes_per_element=1.0625):
    if min(layers, kv_heads, head_dim, batch, head_shards) < 1 or tokens < 0 or kv_heads % head_shards:
        raise ValueError("Invalid KV tensor dimensions")
    return 2 * layers * (kv_heads // head_shards) * head_dim * tokens * batch * bytes_per_element


def kv_metadata(rows, source, output):
    """Use frozen model configuration and executed layouts; import no accelerator runtime."""
    snapshot = json.loads((source / "memory_estimates.json").read_text())
    details = snapshot["model_details"]
    manifest = json.loads((output / "data/manifest.json").read_text())["runs"]
    by_id = {item["id"]: item for item in manifest}
    root = Path(manifest[0]["cwd"])
    directory = output / "data/kv_sources"
    directory.mkdir(exist_ok=True)
    sources = {}
    paths = {
        "attention": root / "models/tt_transformers/tt/auto_shard/attention_auto_shard.py",
        "model_config": root / "models/tt_transformers/tt/model_config.py",
        "dtype_sizes": root / "models/tt_transformers/tt/auto_shard/cost_model/sharding.py",
    }
    for label, path in paths.items():
        target = directory / f"{label}.py"
        shutil.copy2(path, target)
        sources[label] = dict(source=str(path), snapshot=str(target.relative_to(output)), sha256=sha256(target))
    tree = ast.parse(paths["dtype_sizes"].read_text())
    dtype_sizes = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_BYTES_PER_ELEM" for t in node.targets)
    )
    for model in MODELS:
        hf_name = next(item["environment"]["HF_MODEL"] for item in manifest if item["model"] == model)
        cache = Path.home() / ".cache/huggingface/hub" / ("models--" + hf_name.replace("/", "--"))
        revision = (cache / "refs/main").read_text().strip()
        config_path = cache / "snapshots" / revision / "config.json"
        config = json.loads(config_path.read_text())
        target = directory / f"{model}_hf_config.json"
        shutil.copy2(config_path, target)
        sources[model] = dict(source=str(config_path), snapshot=str(target.relative_to(output)), sha256=sha256(target))
        detail = details[model]
        assert (detail["layers"], detail["kv_heads"], detail["head_dim"]) == (
            config["num_hidden_layers"],
            config["num_key_value_heads"],
            config.get("head_dim", config["hidden_size"] // config["num_attention_heads"]),
        )
        assert detail["dtypes"]["kv"] == "bfloat8_b"
        assert not (
            root / "models/tt_transformers/model_params" / hf_name.split("/")[-1] / "performance_decoder_config.json"
        ).exists()
        detail["kv_bytes_per_element"] = dtype_sizes[detail["dtypes"]["kv"]]
    values = []
    for model in MODELS:
        detail = details[model]
        for case in CASES:
            for variant in VARIANTS:
                group = select(rows, model, case, variant)
                axes = set()
                for row in group:
                    for line in Path(row["log"]).read_text(errors="replace").splitlines():
                        if (
                            "cached attention sharding" in line
                            or "AttentionShapes" in line
                            and "auto-shard: picked Placement" in line
                        ):
                            match = re.search(r"Placement\(intermediate_axis=(None|\d+), model_axis=(None|\d+)\)", line)
                            if match:
                                axes.add(match.groups())
                assert len(axes) == 1, (model, case, variant, axes)
                intermediate, model_axis = axes.pop()
                mesh = group[0]["selected_mesh"]
                mesh_shape = tuple(map(int, mesh.split("x")))
                head_shards = 1 if intermediate == "None" else mesh_shape[int(intermediate)]
                item = by_id[group[0]["id"]]
                command = item["command"]
                pages = json.loads(command[command.index("--page_params") + 1])
                capacity = pages["page_block_size"] * pages["page_max_num_blocks_per_dp"] // group[0]["batch"]
                assert capacity == int(command[command.index("--max_seq_len") + 1])
                row = group[0]
                kwargs = dict(
                    layers=detail["layers"],
                    kv_heads=detail["kv_heads"],
                    head_dim=detail["head_dim"],
                    batch=row["batch"],
                    head_shards=head_shards,
                    bytes_per_element=detail["kv_bytes_per_element"],
                )
                reserved = kv_tensor_bytes(tokens=capacity, **kwargs)
                occupied = kv_tensor_bytes(tokens=row["prompt_tokens"] + row["decode_steps"], **kwargs)
                assert occupied <= reserved
                values.append(
                    dict(
                        model=model,
                        case=case,
                        variant=variant,
                        mesh=mesh,
                        head_shards=head_shards,
                        layers=detail["layers"],
                        kv_heads=detail["kv_heads"],
                        head_dim=detail["head_dim"],
                        bytes_per_element=detail["kv_bytes_per_element"],
                        batch=row["batch"],
                        prompt_tokens=row["prompt_tokens"],
                        decode_steps=row["decode_steps"],
                        reserved_tokens_per_sequence=capacity,
                        kv_reserved_bytes_per_chip=reserved,
                        kv_populated_payload_bytes_per_chip=occupied,
                        replication_factor=mesh_shape[0] * mesh_shape[1] // head_shards,
                    )
                )
    write_json(output / "data/kv_cache_sizes.json", values)
    write_json(output / "data/kv_model_details.json", details)
    write_json(output / "data/kv_sources.json", sources)
    import csv

    with (output / "data/kv_cache_sizes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    # Independent identities catch missing K/V factors, accidental batch double-counting and wrong sharding divisors.
    assert kv_tensor_bytes(32, 8, 128, 32768, head_shards=4) / 2**20 == 544
    assert kv_tensor_bytes(28, 4, 128, 32768, head_shards=4) / 2**20 == 238
    assert kv_tensor_bytes(32, 8, 128, 16512, head_shards=4) / 2**20 == 274.125
    assert kv_tensor_bytes(32, 8, 128, 32768, batch=4, head_shards=4) == 4 * kv_tensor_bytes(
        32, 8, 128, 32768, head_shards=4
    )
    return details, values


def kv_figures(details, values, output):
    dense = np.arange(128, 16385)
    capacities = np.array([1 << (int(s) + 128 - 1).bit_length() for s in dense])
    fig = base(
        "KV cache: populated tokens versus reserved capacity",
        "AUTO 1×4 • batch 1, 128 decode steps • analytic tensor sizes, including BFLOAT8_B block exponents",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.30, top=0.75, wspace=0.18)
    for ax, (model, display) in zip(axes, MODELS.items()):
        detail = details[model]
        kwargs = dict(
            layers=detail["layers"],
            kv_heads=detail["kv_heads"],
            head_dim=detail["head_dim"],
            head_shards=4,
            bytes_per_element=detail["kv_bytes_per_element"],
        )
        per_token = kv_tensor_bytes(tokens=1, **kwargs)
        content = (dense + 128) * per_token / 2**20
        reserved = capacities * per_token / 2**20
        ax.step(dense, reserved, where="post", color="#D47A24", linewidth=2.2, label="Reserved tensor capacity")
        ax.plot(dense, content, color="#2463A6", linewidth=2.5, label="Populated slots at S+128 tokens")
        actual = [
            next(v for v in values if v["model"] == model and v["case"] == case and v["variant"] == "auto")
            for case in CONTEXT_CASES
        ]
        ax.scatter(
            LENGTHS,
            [v["kv_reserved_bytes_per_chip"] / 2**20 for v in actual],
            marker="s",
            color="#D47A24",
            s=40,
            zorder=4,
        )
        ax.scatter(
            LENGTHS,
            [v["kv_populated_payload_bytes_per_chip"] / 2**20 for v in actual],
            marker="o",
            color="#2463A6",
            s=40,
            zorder=4,
        )
        ax.annotate(
            f"{reserved[-1]:.0f} MiB reserved",
            (dense[-1], reserved[-1]),
            xytext=(-8, 9),
            textcoords="offset points",
            ha="right",
            fontsize=12,
            color="#A05811",
        )
        ax.annotate(
            f"{content[-1]:.0f} MiB populated",
            (dense[-1], content[-1]),
            xytext=(-8, -18),
            textcoords="offset points",
            ha="right",
            fontsize=12,
            color="#2463A6",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=2),
        )
        ax.set_title(f"{display}\n{per_token/1024:g} KiB per token per chip", fontsize=17, pad=12)
        ax.set_xlim(0, 17500)
        ax.set_ylim(0, 610)
        ax.set_xticks([0, 4096, 8192, 12288, 16384], ["0", "4K", "8K", "12K", "16K"])
        ax.set_xlabel("Prompt length S (tokens)", labelpad=10)
        ax.grid(axis="y", color="#E3E7EB")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("KV size per chip, all layers (MiB)", labelpad=12)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.52, 0.12), ncol=2, frameon=False
    )
    first = save(
        fig,
        output,
        "12_kv_content_and_capacity",
        "Our runs reserve the next power of two covering S+128. Markers identify the four prompt lengths in the hardware sweep.\n"
        "KV tensors are allocated before inference and stay fixed during a request; populated token slots grow during decoding.\n"
        "Calculated tensor sizes, not memory-profiler samples. Weights, page tables and allocator alignment are excluded.",
        "Analytic KV-cache populated payload and reserved tensor capacity per chip on AUTO's 1x4 mesh. "
        "At 16K prompt plus 128 decode steps, Llama has 274 MiB of populated payload in 544 MiB reserved; "
        "Qwen has 120 MiB of populated payload in 238 MiB reserved.",
        "Each chip stores 2*layers*(KV_heads/head_shards)*head_dim*token_slots*1.0625 bytes. "
        "AUTO has four head shards in all executed logs. Llama: 32 layers, 8 KV heads, head_dim 128; "
        "Qwen: 28 layers, 4 KV heads, head_dim 128. BFLOAT8_B includes block exponent overhead at "
        "1.0625 bytes/element. Populated payload is a conceptual token-occupancy size, not incremental "
        "physical allocation. The paged cache reserves batch*next_power_of_two(S+D) tokens upfront. "
        "Orange steps show this policy for D=128, and markers are the four actual prompt lengths. "
        "No hardware memory measurements or new hardware runs were performed for these plots.",
    )
    fig = base(
        "Head sharding reduces KV-cache memory per chip",
        "Batch 1, 128 decode steps • same cache capacity policy on all meshes • analytic allocated K/V tensor sizes",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.30, top=0.765, wspace=0.18)
    for ax, (model, display) in zip(axes, MODELS.items()):
        detail = details[model]
        for mesh, shards, color, marker, label in (
            ("1x1", 1, "#8A939D", "v", "1×1: one head shard"),
            ("1x2", 2, "#D47A24", "s", "1×2 / 2×2: two head shards"),
            ("1x4", 4, "#24846A", "o", "AUTO / 1×4: four head shards"),
        ):
            per_token = kv_tensor_bytes(
                detail["layers"],
                detail["kv_heads"],
                detail["head_dim"],
                1,
                head_shards=shards,
                bytes_per_element=detail["kv_bytes_per_element"],
            )
            ax.step(dense, capacities * per_token / 2**20, where="post", color=color, linewidth=2, label=label)
            points = [
                next(v for v in values if v["model"] == model and v["case"] == case and v["variant"] == mesh)
                for case in CONTEXT_CASES
            ]
            assert all(v["head_shards"] == shards for v in points)
            if mesh == "1x2":
                assert all(
                    next(v for v in values if v["model"] == model and v["case"] == case and v["variant"] == "2x2")[
                        "kv_reserved_bytes_per_chip"
                    ]
                    == point["kv_reserved_bytes_per_chip"]
                    for case, point in zip(CONTEXT_CASES, points)
                )
            yy = [v["kv_reserved_bytes_per_chip"] / 2**20 for v in points]
            ax.scatter(LENGTHS, yy, color=color, marker=marker, s=38, zorder=4)
            ax.annotate(
                f"{yy[-1]:.0f} MiB",
                (16384, yy[-1]),
                xytext=(-7, 8),
                textcoords="offset points",
                ha="right",
                fontsize=12,
                color=color,
            )
        ax.set_title(display, pad=14)
        ax.set_xlim(0, 17500)
        ax.set_ylim(0, 2400)
        ax.set_xticks([0, 4096, 8192, 12288, 16384], ["0", "4K", "8K", "12K", "16K"])
        ax.set_xlabel("Prompt length S (tokens)", labelpad=10)
        ax.grid(axis="y", color="#E3E7EB")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reserved KV per chip, all layers (MiB)", labelpad=12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.12),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    second = save(
        fig,
        output,
        "13_kv_sharding_impact",
        "Execution logs confirm 1, 2 and 4 KV-head shards. 2×2 duplicates KV across the other axis, giving the same per-chip size as 1×2.\n"
        "At fixed capacity and sharding, batch 4 reserves 4× as much KV as batch 1. BFLOAT8_B includes block exponents (1.0625 B/element).\n"
        "Calculated K/V tensor storage, not profiled total DRAM. Weights, page tables and allocator alignment are excluded.",
        "Per-chip reserved KV tensor sizes for one, two or four head shards. The 2x2 mesh has the same "
        "local KV head count as 1x2, with an extra replicated axis. At the 16K workload's 32K capacity, "
        "Llama reserves 2176, 1088 and 544 MiB per chip; Qwen reserves 952, 476 and 238 MiB.",
        "The attention implementation creates two tensors of shape [page_blocks, local_KV_heads, "
        "page_block_size, head_dim] per layer and replicates each local-sized tensor to the mesh. "
        "Executed placements split heads over one axis only: one shard for 1x1, two for 1x2 and 2x2, "
        "four for 1x4 and AUTO. Thus the 2x2 mesh uses two copies of each head partition across its "
        "unused axis; aggregate KV storage is twice the unique payload there, while per-chip memory "
        "equals 1x2. B=4 scales memory by four at the same capacity. These are tensor-size calculations "
        "derived from the actual page parameters, model configs and execution layouts, not hardware profiling.",
    )
    return [first, second]


def ablation_figure(rows, output):
    fig = base(
        "Output length and batch size: controlled workload changes",
        "All five mesh configurations • DP disabled • full model layers • three fresh-process repetitions",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.26, top=0.765, wspace=0.22)
    specs = (
        ("Output length: prompt = 128, batch = 1", ("short", "short_long_output"), "D"),
        ("Batch size: prompt = 2K, decode = 128", ("medium", "batch4"), "B"),
    )
    for ax, (title, cases, kind) in zip(axes, specs):
        combinations = [(model, case) for model in MODELS for case in cases]
        x = np.arange(4)
        width = 0.155
        for i, variant in enumerate(VARIANTS):
            result = [stats(select(rows, model, case, variant), "timed_s") for model, case in combinations]
            med, low, high = np.array(result).T
            positions = x + (i - 2) * width
            ax.bar(positions, med, width=width * 0.92, color=STYLE[variant]["color"], zorder=3)
            ax.errorbar(
                positions,
                med,
                yerr=[med - low, high - med],
                fmt="none",
                ecolor="#333333",
                elinewidth=0.9,
                capsize=2,
                zorder=4,
            )
        labels = []
        for model, case in combinations:
            row = select(rows, model, case, "auto")[0]
            value = row["decode_steps"] if kind == "D" else row["batch"]
            labels.append(f"{model.title()}\n{kind}={value}")
        ax.set_xticks(x, labels, fontsize=12)
        ax.set_title(title, fontsize=17, pad=14)
        ax.set_ylabel("Timed-phase proxy (s)", labelpad=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#E3E7EB")
        ax.set_axisbelow(True)
    legend(fig)
    return save(
        fig,
        output,
        "11_decode_and_batch_controls",
        "Bars: median; whiskers: observed min–max (n=3). D = requested decode steps; B = concurrent sequences in one replica.\n"
        "Timed-phase proxy = B × reported TTFT + (D−1) × mean decode time. Right panel reports total batch time; DP=1.",
        "Two controlled experiments: 128 versus 512 decode steps at 128 prompt tokens and batch 1; batch 1 "
        "versus batch 4 at 2048 prompt tokens and 128 decode steps. All five mesh configurations are compared.",
        "The timing metric excludes compilation and the first decode iteration. The batch experiment keeps "
        "DP=1, so global batch equals per-replica batch. Each forced/AUTO comparison uses identical batch "
        "size and request count. Different batch sizes represent different total work, not matched request "
        "counts across bars. Medians of sums are computed per run, not by summing component medians.",
    )


def append_deck(deck, output, figures):
    before_sha = sha256(deck)
    presentation = Presentation(deck)
    preserved = []
    # Remove only this script's previously appended slides when regenerating.
    for slide_id in list(presentation.slides._sldIdLst):
        slide = presentation.part.related_slide(slide_id.rId)
        if any(shape.name.startswith(TAG) for shape in slide.shapes):
            presentation.part.drop_rel(slide_id.rId)
            presentation.slides._sldIdLst.remove(slide_id)
        else:
            preserved.append(slide._element.xml)
    for item in figures:
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        shape = slide.shapes.add_picture(
            str(output / "plots" / f"{item['name']}.png"),
            0,
            0,
            width=presentation.slide_width,
            height=presentation.slide_height,
        )
        shape.name = TAG + item["name"]
        shape._element.nvPicPr.cNvPr.set("descr", item["description"])
        slide.notes_slide.notes_text_frame.text = item["notes"]
    presentation.core_properties.subject = "DP/TP and long-context no-DP auto-shard measurements"
    temporary = deck.with_name(deck.stem + ".long_context.tmp.pptx")
    presentation.save(temporary)
    check = Presentation(temporary)
    assert len(check.slides) == len(preserved) + len(figures)
    assert [s._element.xml for s in list(check.slides)[: len(preserved)]] == preserved
    assert [s.shapes[0].name for s in list(check.slides)[-len(figures) :]] == [TAG + f["name"] for f in figures]
    assert sha256(deck) == before_sha, "Presentation changed concurrently; merge before replacing it"
    backup = deck.with_name(deck.stem + ".before_long_context.pptx")
    if not backup.exists():
        shutil.copy2(deck, backup)
    temporary.replace(deck)
    return dict(
        path=str(deck),
        backup=str(backup),
        preserved_slides=len(preserved),
        added_slides=len(figures),
        total_slides=len(check.slides),
        sha256=sha256(deck),
    )


def contact_sheet(output, figures):
    sheet = Image.new("RGB", (1600, ((len(figures) + 1) // 2) * 475), "#E3E7EB")
    for i, item in enumerate(figures):
        with Image.open(output / "plots" / f"{item['name']}.png") as image:
            thumb = ImageOps.contain(image.convert("RGB"), (790, 445))
            x, y = (i % 2) * 800 + 5, (i // 2) * 475 + 25
            sheet.paste(thumb, (x, y))
            ImageDraw.Draw(sheet).text((x + 5, y - 18), item["name"], fill="#202A35")
    sheet.save(output / "contact_sheet.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated"),
    )
    parser.add_argument("--deck", type=Path, default=ROOT / "experiments/dp_figures_20261025/tt_mapper_workshop.pptx")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--plots-only", action="store_true", help="Generate assets without changing a local presentation"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, sources, attempts = snapshot_and_validate(args.results_dir, args.output)
    summary, comparisons = make_summary(rows)
    write_json(args.output / "data" / "summary.json", summary)
    write_json(args.output / "data" / "mesh_comparisons.json", comparisons)
    import csv

    for name, values in (("summary", summary), ("mesh_comparisons", comparisons)):
        with (args.output / "data" / f"{name}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    configure_style()
    kv_details, kv_values = kv_metadata(rows, args.results_dir, args.output)
    figures = [
        context_figure(
            rows,
            args.output,
            "07_long_context_timed_phase",
            "Long-context runs: prefill + decode time",
            "timed_s",
            "Timed-phase proxy (s)",
            "Points: median; whiskers: observed min–max (n=3). Forced meshes use auto-shard and choose layer placements.\n"
            "Timed-phase proxy = batch prefill + 127 × mean decode iteration. Compilation and the first decode step are excluded.",
        ),
        context_figure(
            rows,
            args.output,
            "08_long_context_prefill",
            "Prefill time rises with prompt length",
            "prefill_s",
            "Measured prefill time (s)",
            "Points: median; whiskers: observed min–max (n=3). Batch 1: measured prefill equals the reported TTFT.\n"
            "Warmup and compilation excluded. Identical tokens, precision, trace mode and host sampling within each workload; DP=1.",
        ),
        context_figure(
            rows,
            args.output,
            "09_long_context_decode",
            "Decode latency across longer prompt histories",
            "decode_ms",
            "Steady-state decode time (ms/token)",
            "Each run averages 127 timed decode iterations; the first decode iteration is excluded.\n"
            "Points: median; whiskers: observed min–max (n=3). Batch 1; trace enabled and host sampling; DP=1.",
        ),
        selection_figure(rows, comparisons, args.output),
        ablation_figure(rows, args.output),
    ]
    figures.extend(kv_figures(kv_details, kv_values, args.output))
    contact_sheet(args.output, figures)
    deck = dict(status="figures_only") if args.plots_only else append_deck(args.deck, args.output, figures)
    provenance = dict(
        created=datetime.now(timezone.utc).isoformat(),
        sources=sources,
        deck=deck,
        figures=figures,
        completed_runs=len(rows),
        unsuccessful_attempts=sum(r["status"] != "ok" for r in attempts),
        final_failures=0,
        repetitions_per_configuration=3,
        data_parallel=1,
        method="Median and observed min–max from three successful fresh-process runs; ranges are not confidence intervals.",
        baseline="Minimum forced-mesh median among 1x1, 1x2, 2x2 and 1x4 at identical model/S/D/B; "
        "each forced configuration uses cost-model-selected layer placements.",
        metric="Per-run timed-phase proxy in ms = batch × printed TTFT_ms + (decode_steps−1) × printed average decode_ms; "
        "excludes compilation and the first decode iteration; printed values are rounded.",
        cache_policy="Seven earlier successful runs retained; subsequent attempts clear model tensor caches. "
        "HF weights and compiled kernels preserved. No warmup/compilation time is included in plotted metrics.",
        kv_method="Analytic K/V tensor sizes from checkpoint dimensions, BFLOAT8_B tile size, manifest page allocation "
        "and attention head-sharding placements in execution logs. Reserved memory is allocated upfront; populated "
        "payload is conceptual token occupancy. Excludes weights, page tables and allocator alignment. No memory "
        "profiler measurements or new hardware runs.",
    )
    write_json(args.output / "provenance.json", provenance)
    print(
        json.dumps(
            dict(
                deck=deck,
                figures=len(figures),
                runs=len(rows),
                max_positive_gap_percent=max(r["gap_percent"] for r in comparisons),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
