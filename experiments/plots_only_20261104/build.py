"""Caption-free scientific plot PNG export; no hardware work or Drive writes."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageOps

ROOT = Path('/home/abhi/tt-metal')
OUT = Path(__file__).resolve().parent
EXPORT = OUT / 'Plots_PNG'
STAGE = OUT / 'staging'
STAGE.mkdir(parents=True, exist_ok=True)
records = []
active = ''
original_save = Figure.savefig

DP_NAMES = {
 '01_matched_global_batch': 'initial_matched_global_batch',
 '02_auto_throughput': 'host_sampling_auto_throughput',
 '03_auto_latency': 'host_sampling_auto_decode_latency',
 '04_llama_candidate_comparison': 'llama_host_candidate_comparison',
 '05_qwen_candidate_comparison': 'qwen_host_candidate_comparison',
 '06_phi_candidate_comparison': 'phi_host_candidate_comparison',
}
LC_NAMES = {
 '07_long_context_timed_phase': 'host_timed_phase',
 '08_long_context_prefill': 'host_prefill',
 '09_long_context_decode': 'host_decode',
 '10_mesh_selection_comparison': 'host_mesh_selection',
 '11_decode_and_batch_controls': 'host_output_length_and_batch_controls',
 '12_kv_content_and_capacity': 'analytical_kv_content_and_capacity',
 '13_kv_sharding_impact': 'analytical_kv_sharding_impact',
}
NEW_NAMES = {
 'mesh_vs_auto': 'mesh_and_timing_vs_auto_and_2x2',
 'all_runs': 'all_workloads_1x4_vs_2x2_timing_ratio',
 'prefill': 'host_prefill_1x4_vs_2x2_and_auto',
 'decode': 'host_decode_1x4_vs_2x2_and_auto',
}

def record(path, source, method, removed=()):
    with Image.open(path) as im:
        assert im.format == 'PNG' and im.width > 1000 and im.height > 300
        size = list(im.size)
    records.append(dict(path=str(path.relative_to(EXPORT)), source=source, method=method,
                        removed_figure_text=list(removed), pixels=size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

def save_clean(fig, original_path, **kwargs):
    original_path = Path(original_path)
    if original_path.suffix != '.png':
        return
    if active == 'dp':
        folder, name = 'DP', DP_NAMES[original_path.stem]
    elif active == 'lc':
        folder, name = 'Long_context', LC_NAMES[original_path.stem]
    elif active == 'new':
        folder, name = 'Heuristics/Max_TP_1x4', NEW_NAMES[original_path.stem]
    else:
        raise ValueError(active)
    removed = [t.get_text() for t in fig.texts]
    for t in list(fig.texts):
        t.remove()
    path = EXPORT / folder / (name + '.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    original_save(fig, path, dpi=300, bbox_inches='tight', pad_inches=.08, facecolor='white')
    record(path, str(original_path), 'Re-rendered original plotting code; figure captions/titles removed; axes and legends retained', removed)

Figure.savefig = save_clean

def execute_prefix(source, cutoff, tag):
    global active
    active = tag
    target = STAGE / tag
    target.mkdir(exist_ok=True)
    tree = ast.parse(source.read_text())
    body = []
    for node in tree.body:
        if node.lineno >= cutoff:
            break
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('OUT', 'ROOT') for t in node.targets):
            name = node.targets[0].id
            node.value = ast.parse('Path(' + repr(str(target if name == 'OUT' else ROOT)) + ')', mode='eval').body
        body.append(node)
    ns = {'__file__': str(source), '__name__': 'plot_export'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(source), 'exec'), ns)

# Execute only data loading and plot construction, stopping before presentation creation.
execute_prefix(ROOT/'experiments/dp_figures_20261025/make_deck.py', 224, 'dp')
execute_prefix(ROOT/'experiments/max_tp_1x4_slides_20261104/build.py', 141, 'new')

active = 'lc'
source = ROOT/'experiments/long_context_figures_20261026/make_figures.py'
spec = importlib.util.spec_from_file_location('lc_export', source)
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)
target = STAGE/'lc'
(target/'data').mkdir(parents=True, exist_ok=True)
data = source.parent/'data'
rows = [json.loads(line) for line in (data/'results.jsonl').read_text().splitlines()]
assert len(rows) == 210 and all(r['status'] == 'ok' for r in rows)
lc.configure_style()
def lc_save(fig, output, name, footer, description, notes):
    save_clean(fig, output/'plots'/(name+'.png'))
    plt.close(fig)
    return dict(name=name)
lc.save = lc_save
for stem, metric, ylabel in [('07_long_context_timed_phase','timed_s','Timed-phase proxy (s)'),
                            ('08_long_context_prefill','prefill_s','Measured prefill time (s)'),
                            ('09_long_context_decode','decode_ms','Steady-state decode time (ms/token)')]:
    lc.context_figure(rows, target, stem, '', metric, ylabel, '')
lc.selection_figure(rows, json.loads((data/'mesh_comparisons.json').read_text()), target)
lc.ablation_figure(rows, target)
lc.kv_figures(json.loads((data/'kv_model_details.json').read_text()),
              json.loads((data/'kv_cache_sizes.json').read_text()), target)
Figure.savefig = original_save

# These source figures already contain only plots: narrative captions are separate PPTX shapes.
existing = [
 ('DP/qwen_default_initial_candidate_comparison','suite_updates_20261027/plots/qwen_original'),
 ('DP/qwen_default_revised_candidate_comparison','qwen_updates_20261028/plots/dp_complete'),
 ('Long_context/default_sampling_mesh_selection_across_models','qwen_default_slide19_20261028/heatmap'),
 ('Long_context/qwen_default_calibrated_mesh_selection','results_slides_20261028/plots/lc_selection'),
 ('Long_context/qwen_default_calibrated_prefill_and_decode','results_slides_20261028/plots/lc_timing'),
 ('Heuristics/Memory_first/mesh_and_timing_vs_auto','heuristic_mesh_slides_20261028/memory_first'),
 ('Heuristics/Memory_first/host_prefill_vs_auto','results_slides_20261028/plots/memory_prefill'),
 ('Heuristics/Memory_first/host_decode_vs_auto','results_slides_20261028/plots/memory_decode'),
 ('Heuristics/Memory_first/host_auto_time_savings_all_workloads','results_slides_20261028/plots/memory_all_four'),
 ('Heuristics/Memory_first/host_timed_phase_vs_auto','results_slides_20261028/plots/memory_timed'),
 ('Heuristics/Max_TP_2x2/mesh_and_timing_vs_auto','heuristic_mesh_slides_20261028/max_tp'),
 ('Heuristics/Max_TP_2x2/host_prefill_vs_auto','suite_updates_20261027/plots/max_tp_prefill'),
 ('Heuristics/Max_TP_2x2/host_decode_vs_auto','suite_updates_20261027/plots/max_tp_decode'),
 ('Heuristics/Max_TP_2x2/host_auto_time_savings_all_workloads','suite_updates_20261027/plots/max_tp_savings'),
 ('Heuristics/Max_TP_2x2/host_timed_phase_vs_auto','suite_updates_20261027/plots/max_tp_timed'),
 ('Heuristics/Comparisons/qwen_default_auto_time_savings_vs_memory_first_and_max_tp_2x2','results_slides_20261028/plots/qwen_default_heuristics'),
 ('Heuristics/Comparisons/qwen_default_heuristics_prefill_and_decode','results_slides_20261028/plots/qwen_default_heuristic_timing'),
]
for i, (name, rel) in enumerate(existing):
    pdf = ROOT/'experiments'/(rel+'.pdf')
    cropped = STAGE/f'figure_{i:02d}.pdf'
    subprocess.run(['pdfcrop','--margins','4',str(pdf),str(cropped)],check=True,stdout=subprocess.DEVNULL)
    output = EXPORT/name
    output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['pdftoppm','-png','-singlefile','-r','300',str(cropped),str(output)],check=True)
    record(output.with_suffix('.png'),str(pdf.relative_to(ROOT)), 'Rasterized original caption-free vector plot at 300 dpi with tight bounds')

assert len(records) == 34
assert len({r['path'] for r in records}) == 34
assert all(p.suffix == '.png' for p in EXPORT.rglob('*') if p.is_file())
(OUT/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
for sheet_index in range(3):
    items=records[sheet_index*12:(sheet_index+1)*12]
    canvas=Image.new('RGB',(1600,340*((len(items)+2)//3)),'#e5e7eb')
    draw=ImageDraw.Draw(canvas)
    for index,r in enumerate(items):
        x=(index%3)*533;y=(index//3)*340
        with Image.open(EXPORT/r['path']) as im:
            thumb=ImageOps.contain(im.convert('RGB'),(520,292))
            canvas.paste(thumb,(x+(520-thumb.width)//2,y+25))
        draw.text((x+5,y+4),r['path'].split('/')[-1][:65],fill='black')
    canvas.save(OUT/f'qa_contact_{sheet_index+1}.png')
print(json.dumps({'plots':len(records),'folders':{str(p.relative_to(EXPORT)):len(list(p.glob('*.png'))) for p in EXPORT.rglob('*') if p.is_dir()}},indent=2))
