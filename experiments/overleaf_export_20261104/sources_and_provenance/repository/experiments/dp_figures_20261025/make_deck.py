"""Rebuild the plots-only DP deck from canonical measurement CSVs.

Requires matplotlib, pandas, numpy, Pillow, and python-pptx.
Run from any directory; outputs are placed beside this script.
"""
from pathlib import Path
import hashlib
import json
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
from pptx import Presentation
from pptx.util import Inches

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FIGURES = OUT / 'plots'
SOURCES = OUT / 'data'
FIGURES.mkdir(exist_ok=True)
SOURCES.mkdir(exist_ok=True)
PATHS = {
    'fixed_global': ROOT / 'experiments/global_batch_20261022/results.csv',
    'automatic': ROOT / 'experiments/global_batch_auto_20261023/measurements.csv',
    'reference': ROOT / 'experiments/global_batch_reference_20261023/measurements.csv',
    'candidates': ROOT / 'experiments/global_batch_reference_20261023/candidates.json',
}
provenance = {}
for label, path in PATHS.items():
    target = SOURCES / (label + path.suffix)
    shutil.copy2(path, target)
    provenance[label] = {'source': str(path.relative_to(ROOT)), 'snapshot': str(target.relative_to(OUT)),
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
fixed = pd.read_csv(SOURCES / 'fixed_global.csv')
auto = pd.read_csv(SOURCES / 'automatic.csv')
reference = pd.read_csv(SOURCES / 'reference.csv')
candidates = json.loads((SOURCES / 'candidates.json').read_text())
all_runs = pd.concat([auto, reference], ignore_index=True)
assert not all_runs.id.duplicated().any()
assert (all_runs.micro_batch * all_runs.dp == all_runs.global_batch).all()
valid = all_runs[all_runs.status.eq('ok')].copy()
assert len(valid) == 375
counts = valid.groupby(['model', 'global_batch', 'shape', 'dp']).size()
assert len(counts) == 125 and counts.eq(3).all()

MODELS = {'llama': 'Llama-3.1-8B', 'qwen': 'Qwen2.5-7B', 'phi': 'Phi-3.5-mini'}
COLORS = ['#2463A6', '#D47A24', '#24846A']
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.titlesize': 19,
    'axes.labelsize': 16, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
    'legend.fontsize': 14, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#777777', 'text.color': '#202A35', 'axes.labelcolor': '#202A35',
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42,
})
slides = []


def base(title, subtitle):
    fig = plt.figure(figsize=(13.333333, 7.5))
    fig.text(.065, .945, title, fontsize=24, fontweight='semibold', va='top')
    fig.text(.065, .885, subtitle, fontsize=13, va='top', color='#52606D')
    return fig


def save(fig, name, footer, description):
    fig.text(.065, .035, footer, fontsize=10.5, color='#52606D', va='bottom', linespacing=1.5)
    # Keep the exact 16:9 canvas: no tight cropping or subsequent aspect-ratio distortion.
    fig.savefig(FIGURES / (name + '.png'), dpi=210)
    fig.savefig(FIGURES / (name + '.pdf'))
    slides.append({'name': name, 'description': description})
    plt.close(fig)


def stats(frame, metric='decode_tok_s'):
    values = frame.loc[frame.status.eq('ok'), metric].dropna().to_numpy()
    if not len(values):
        return np.nan, np.nan, np.nan
    median = float(np.median(values))
    return median, median - float(values.min()), float(values.max()) - median


# 1. Earlier, separate experiment: same global workload across three four-chip plans.
fig = base('DP vs TP at the same global batch',
           'Initial fixed-global experiment • all configurations use four chips • higher throughput is better')
axes = fig.subplots(1, 2)
fig.subplots_adjust(left=.085, right=.965, bottom=.22, top=.75, wspace=.24)
for ax, batch in zip(axes, [4, 8]):
    for i, (dp, label, color) in enumerate(zip([1, 2, 4], ['TP4 / DP1', 'TP2 / DP2', 'TP1 / DP4'], COLORS)):
        result = [stats(fixed[(fixed.model == model) & (fixed.global_batch == batch) & (fixed.dp == dp)])
                  for model in MODELS]
        med, low, high = np.asarray(result).T
        x = np.arange(3) + (i - 1) * .25
        ax.bar(x, med, width=.23, color=color, label=label, zorder=3)
        ax.errorbar(x, med, yerr=[low, high], fmt='none', ecolor='#333333', capsize=3, zorder=4)
        for xx, yy in zip(x, med):
            ax.text(xx, yy + batch * 1.1, f'{yy:.0f}', ha='center', va='bottom', fontsize=11)
    ax.set_title(f'Global batch = {batch}', pad=13)
    ax.set_xticks(range(3), ['Llama 8B', 'Qwen 7B', 'Phi 3.5'])
    ax.set_ylim(0, 230 if batch == 4 else 440)
    ax.set_ylabel('Aggregate decode throughput (tok/s)')
    ax.grid(axis='y', color='#E3E7EB', zorder=0)
    ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.52, .115), ncol=3, frameon=False)
save(fig, '01_matched_global_batch',
     'Bars: median; whiskers: observed min–max. Three successful repeats, except Llama G8 / DP4 (two).\n'
     'Global batch = micro batch × DP. Source: fixed-global sweep (53 successful samples); not pooled with later sweeps.',
     'Separate initial experiment at global batches 4 and 8. Bars compare TP4/DP1, TP2/DP2, TP1/DP4 on four chips.')


# 2–3. Actual automatically selected plan, with a genuine gap at Qwen global batch 64.
for metric, title, ylabel, filename in [
    ('decode_tok_s', 'Throughput of the auto-selected plans', 'Aggregate decode throughput (tok/s)', '02_auto_throughput'),
    ('decode_ms', 'Decode latency of the auto-selected plans', 'Decode iteration latency (ms)', '03_auto_latency'),
]:
    fig = base(title, 'Global batch is held fixed during selection; micro batch and DP degree are selected together')
    ax = fig.add_axes([.09, .22, .86, .59])
    for (model, label), color, marker in zip(MODELS.items(), COLORS, ['o', 's', '^']):
        result = [stats(auto[(auto.model == model) & (auto.global_batch == batch)], metric) for batch in BATCHES]
        med, low, high = np.asarray(result).T
        ax.errorbar(BATCHES, med, yerr=[low, high], color=color, marker=marker, markersize=7,
                    linewidth=2.2, capsize=3, label=label, zorder=3)
    ax.set_xscale('log', base=2)
    ax.set_xticks(BATCHES)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(.9, 145)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:,.0f}'))
    ax.set_xlabel('Global batch (concurrent requests)', labelpad=10)
    ax.set_ylabel(ylabel, labelpad=12)
    ax.grid(axis='y', color='#E3E7EB')
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False)
    save(fig, filename,
         'Points: median of three successful repeats; whiskers: observed min–max. Qwen G64 is unavailable (gap), not zero.\n'
         'Selected plans: G1–32 → TP4/DP1; G64 → TP2/DP2; G128 → TP1/DP4. Source: auto sweep, 69 successful samples.',
         f'{ylabel} for auto-selected plans. Missing Qwen global batch 64 is not interpolated. Latency excludes prefill.')


# 4–6. Every feasible candidate, normalized within the same model/global workload.
PLANS = [
    ('1x4', 1, 'TP4 / DP1  (1×4; 4 chips)'),
    ('2x2', 1, 'TP4 / DP1  (2×2; 4 chips)'),
    ('1x2', 2, 'TP2 / DP2  (4 chips)'),
    ('1x1', 4, 'TP1 / DP4  (4 chips)'),
    ('1x2', 1, 'TP2 / DP1  (2 chips)'),
    ('1x1', 2, 'TP1 / DP2  (2 chips)'),
    ('1x1', 1, 'TP1 / DP1  (1 chip)'),
]
plot_values = []
for model_index, (model, display) in enumerate(MODELS.items(), 4):
    fig = base(f'{display}: candidates at matched global batches',
               'Median decode throughput as a percentage of the best measured candidate in each column')
    ax = fig.add_axes([.31, .235, .59, .575])
    values = np.full((len(PLANS), len(BATCHES)), np.nan)
    selected = set()
    admitted = set()
    model_candidates = [r for r in candidates if r['model'] == model]
    for c in model_candidates:
        idx = next(i for i, (shape, dp, _) in enumerate(PLANS) if shape == c['shape'] and dp == c['dp'])
        j = BATCHES.index(c['global_batch'])
        admitted.add((idx, j))
        if c['rank'] == 1:
            selected.add((idx, j))
    for j, batch in enumerate(BATCHES):
        group = valid[(valid.model == model) & (valid.global_batch == batch)]
        medians = group.groupby(['shape', 'dp']).decode_tok_s.median()
        best = medians.max()
        for i, (shape, dp, _) in enumerate(PLANS):
            if (shape, dp) in medians.index:
                throughput = float(medians.loc[(shape, dp)])
                values[i, j] = throughput / best * 100
                plot_values.append(dict(model=model, global_batch=batch, shape=shape, dp=dp,
                                        median_decode_tok_s=throughput, percent_of_best=values[i, j],
                                        automatically_selected=(i, j) in selected))
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#F0F1F3')
    im = ax.imshow(values, cmap=cmap, norm=Normalize(0, 100), aspect='auto', interpolation='nearest')
    for i in range(len(PLANS)):
        for j in range(len(BATCHES)):
            if np.isfinite(values[i, j]):
                suffix = ' *' if (i, j) in selected else ''
                ax.text(j, i, f'{values[i,j]:.0f}%{suffix}', ha='center', va='center', fontsize=13,
                        color='white' if values[i,j] >= 65 else '#202A35',
                        fontweight='bold' if (i, j) in selected else 'normal')
            elif (i, j) in admitted:
                ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor='#F8E5C4', edgecolor='white'))
                ax.text(j, i, 'missing *', ha='center', va='center', fontsize=10.5, color='#704B14')
            else:
                ax.text(j, i, '—', ha='center', va='center', fontsize=15, color='#8A939D')
    ax.set_xticks(range(len(BATCHES)), BATCHES)
    ax.set_yticks(range(len(PLANS)), [label for _, _, label in PLANS], fontsize=12)
    ax.set_xlabel('Global batch (concurrent requests)', labelpad=10)
    ax.tick_params(axis='both', length=0, pad=8)
    ax.set_xticks(np.arange(-.5, len(BATCHES)), minor=True)
    ax.set_yticks(np.arange(-.5, len(PLANS)), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes([.925, .235, .017, .575])
    fig.colorbar(im, cax=cax, ticks=[0, 25, 50, 75, 100]).ax.tick_params(labelsize=11)
    fig.text(.31, .123, '* auto-selected plan     — outside the supported candidate set', fontsize=12, color='#52606D')
    caveat = ('Qwen G64: selected TP2/DP2 unavailable; 100% uses only the two measured alternatives.'
              if model == 'qwen' else '100% = highest measured median among the tested candidates at that global batch.')
    save(fig, f'{model_index:02d}_{model}_candidate_comparison',
         f'{caveat}\n'
         'Three successful repeats per measured cell. Auto + reference sweeps. G128 has only one candidate; optimizer costs prefill + decode.',
         f'All supported candidates for {display}; percentages normalize decode throughput within each global batch. '
         'Auto-selection is marked with an asterisk. Grey cells are unsupported; amber is missing measured data.')

pd.DataFrame(plot_values).to_csv(SOURCES / 'candidate_plot_values.csv', index=False)

prs = Presentation()
prs.slide_width = Inches(13.333333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = 'DP results — plots'
prs.core_properties.subject = 'Fixed-global-batch DP/TP inference measurements'
prs.core_properties.author = 'Abhi Pomalapally'
for item in slides:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shape = slide.shapes.add_picture(str(FIGURES / (item['name'] + '.png')), 0, 0,
                                    width=prs.slide_width, height=prs.slide_height)
    shape._element.nvPicPr.cNvPr.set('descr', item['description'])
deck = OUT / 'tt_mapper_workshop.pptx'
prs.save(deck)
check = Presentation(deck)
assert len(check.slides) == 6
assert all(len(slide.shapes) == 1 and slide.shapes[0].shape_type == 13 for slide in check.slides)

# Local contact sheet for visual inspection; not an extra presentation slide.
sheet = Image.new('RGB', (1600, 3 * 475), '#E3E7EB')
for i, item in enumerate(slides):
    with Image.open(FIGURES / (item['name'] + '.png')) as im:
        thumb = ImageOps.contain(im.convert('RGB'), (790, 445))
        x, y = (i % 2) * 800 + 5, (i // 2) * 475 + 25
        sheet.paste(thumb, (x, y))
        ImageDraw.Draw(sheet).text((x+5, y-18), item['name'], fill='#202A35')
sheet.save(OUT / 'contact_sheet.png')
(OUT / 'provenance.json').write_text(json.dumps({'sources': provenance, 'slides': slides,
    'method': 'Successful samples only; median and observed min–max, not confidence intervals. Earlier sweep kept separate.',
    'auto_successful': 69, 'reference_successful': 306, 'unmeasured': 'Qwen G64 TP2/DP2'}, indent=2)+'\n')
print(f'Created {deck} ({deck.stat().st_size:,} bytes); six image-only slides.')
