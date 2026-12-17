"""Re-render existing scientific plots, changing visible AUTO text only."""
from pathlib import Path
import ast, hashlib, importlib.util, json, os, pickle, re, shutil, subprocess, zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

ROOT=Path('/home/abhi/tt-metal');OUT=Path(__file__).resolve().parent
EXPORT=OUT/'Plots_PNG';STAGE=OUT/'staging';STAGE.mkdir(exist_ok=True)
folders=json.loads((OUT/'drive_before.json').read_text())
remote={f['id']:dict(f,folder=group['folder']) for group in folders for f in group['files']}
original=json.loads((ROOT/'experiments/plots_only_20261104/drive_upload_results.json').read_text())
mapping={r['path']:r['result']['structuredContent']['id'] for r in original}
latest=json.loads((ROOT/'experiments/heuristics_per_model_20261109/drive_verified.json').read_text())['verified']
for f in latest:mapping['Heuristics/'+f['name']]=f['id']
mapping['DP/dp_llama_qwen.png']='1pVovjENc9Wp1xKEjaanh9SvfQCdYKnNn'

def target(logical):
    r=remote[mapping[logical]]
    return EXPORT/r['folder']/r['title']

# Initialize a complete local mirror from the verified source assets.
for item in original:
    source=ROOT/'experiments/plots_only_20261104/Plots_PNG'/item['path']
    if mapping[item['path']]=='1Ftxa4bpIybHi3FDBehWbJBAs42vTxNQ6':
        source=ROOT/'experiments/heuristics_per_model_20261104/long_context/long_context_llama_qwen.png'
    dest=target(item['path']);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
for f in latest:
    dest=target('Heuristics/'+f['name']);dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/'experiments/heuristics_per_model_20261109/plots'/f['name'],dest)
shutil.copy2(ROOT/'experiments/dp_combined_20261104/dp_llama_qwen.png',target('DP/dp_llama_qwen.png'))

job={};changes=[];original_save=Figure.savefig
def translate(s):return re.sub(r'\bAUTO\b','Auto-Shard',s)
def data_hash(fig):
    arrays=[]
    for ax in fig.axes:
        for obj in ax.images:arrays.append(np.asarray(obj.get_array()))
        for obj in ax.lines:arrays.extend([np.asarray(obj.get_xdata()),np.asarray(obj.get_ydata())])
        for obj in ax.collections:
            arrays.append(np.asarray(obj.get_offsets()))
            if obj.get_array() is not None:arrays.append(np.asarray(obj.get_array()))
    return hashlib.sha256(pickle.dumps(arrays)).hexdigest()

def save_plot(fig,path,**kwargs):
    path=Path(path)
    if path.suffix!='.png':return
    logical=job.get(path.stem)
    if logical is None:raise ValueError('Unmapped plot '+str(path))
    for text in list(fig.texts):text.remove()
    fig.canvas.draw();before=data_hash(fig)
    renamed=[]
    for text in fig.findobj(Text):
        value=text.get_text()
        if translate(value)!=value:
            renamed.append(value);text.set_text(translate(value))
    # Fixed tick formatters restore their strings on draw: update those as well.
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            for minor in (False,True):
                labels=[t.get_text() for t in axis.get_ticklabels(minor=minor)]
                if any(re.search(r'\bAUTO\b',s) for s in labels):
                    axis.set_ticks(axis.get_ticklocs(minor=minor),labels=[translate(s) for s in labels],minor=minor)
    fig.canvas.draw()
    # Keep selected-mesh annotations inside their cells despite the longer name.
    fits=[]
    for ax in fig.axes:
        if not ax.images:continue
        cell_width=abs(ax.transData.transform((1,0))[0]-ax.transData.transform((0,0))[0])
        for text in ax.texts:
            if 'Auto-Shard' not in text.get_text():continue
            width=text.get_window_extent(fig.canvas.get_renderer()).width
            if width>cell_width*.90:
                text.set_fontsize(text.get_fontsize()*cell_width*.90/width)
            fits.append((ax,text))
    fig.canvas.draw()
    assert data_hash(fig)==before
    remaining=[t.get_text() for t in fig.findobj(Text) if re.search(r'\bAUTO\b',t.get_text())]
    assert not remaining, remaining
    for ax,text in fits:
        cell_width=abs(ax.transData.transform((1,0))[0]-ax.transData.transform((0,0))[0])
        assert text.get_window_extent(fig.canvas.get_renderer()).width<=cell_width*.94
    dest=target(logical)
    if renamed or (os.environ.get('MODEL_WORKLOAD_PLOTS')=='1' and logical.startswith('Heuristics/') and logical.count('/')==1):
        original_save(fig,dest,dpi=300,bbox_inches='tight',pad_inches=.09,facecolor='white')
        changes.append(dict(logical=logical,id=mapping[logical],path=str(dest),name=dest.name,
                            folder=remote[mapping[logical]]['folder'],replaced=renamed,
                            data_hash=before,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size))
    # Some source builders inspect their saved PNG; provide the same bytes in staging.
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.resolve()!=dest.resolve():shutil.copy2(dest,path)

Figure.savefig=save_plot
def execute(source,start=1,end=10**9,ns=None,trim=None):
    source=ROOT/source;tree=ast.parse(source.read_text());body=[]
    for node in tree.body:
        if not start<=node.lineno<end:continue
        if trim and isinstance(node,ast.For):node.body=[n for n in node.body if n.lineno<trim]
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('OUT','ROOT'):
            name=node.targets[0].id;node.value=ast.parse('Path('+repr(str(STAGE/source.parent.name if name=='OUT' else ROOT))+')',mode='eval').body
            (STAGE/source.parent.name).mkdir(exist_ok=True)
        body.append(node)
    ns={} if ns is None else ns
    ns.update(__file__=str(source),__name__='plot_export')
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(source),'exec'),ns)
    return ns

# Original long-context plots, from numerical snapshots and original plotting functions.
source=ROOT/'experiments/long_context_figures_20261026/make_figures.py'
spec=importlib.util.spec_from_file_location('lc_original',source);lc=importlib.util.module_from_spec(spec);spec.loader.exec_module(lc)
job={
 '07_long_context_timed_phase':'Long_context/host_timed_phase.png',
 '08_long_context_prefill':'Long_context/host_prefill.png',
 '09_long_context_decode':'Long_context/host_decode.png',
 '10_mesh_selection_comparison':'Long_context/host_mesh_selection.png',
 '11_decode_and_batch_controls':'Long_context/host_output_length_and_batch_controls.png',
 '12_kv_content_and_capacity':'Long_context/analytical_kv_content_and_capacity.png',
 '13_kv_sharding_impact':'Long_context/analytical_kv_sharding_impact.png'}
data=source.parent/'data';rows=[json.loads(x) for x in (data/'results.jsonl').read_text().splitlines()]
output=STAGE/'lc';(output/'data').mkdir(parents=True,exist_ok=True)
lc.configure_style()
def lc_save(fig,output,name,*unused):
    save_plot(fig,output/(name+'.png'));plt.close(fig);return {'name':name}
lc.save=lc_save
for stem,metric,ylabel in [('07_long_context_timed_phase','timed_s','Timed-phase proxy (s)'),
 ('08_long_context_prefill','prefill_s','Measured prefill time (s)'),('09_long_context_decode','decode_ms','Steady-state decode time (ms/token)')]:
    lc.context_figure(rows,output,stem,'',metric,ylabel,'')
lc.selection_figure(rows,json.loads((data/'mesh_comparisons.json').read_text()),output)
lc.ablation_figure(rows,output)
lc.kv_figures(json.loads((data/'kv_model_details.json').read_text()),json.loads((data/'kv_cache_sizes.json').read_text()),output)

job={'mesh_vs_auto':'Heuristics/Max_TP_1x4/mesh_and_timing_vs_auto_and_2x2.png',
 'all_runs':'Heuristics/Max_TP_1x4/all_workloads_1x4_vs_2x2_timing_ratio.png',
 'prefill':'Heuristics/Max_TP_1x4/host_prefill_1x4_vs_2x2_and_auto.png',
 'decode':'Heuristics/Max_TP_1x4/host_decode_1x4_vs_2x2_and_auto.png'}
execute('experiments/max_tp_1x4_slides_20261104/build.py',end=141)

job={'memory_first':'Heuristics/Memory_first/mesh_and_timing_vs_auto.png','max_tp':'Heuristics/Max_TP_2x2/mesh_and_timing_vs_auto.png'}
ns=execute('experiments/heuristic_mesh_slides_20261028/build.py',end=57)
ns['records']=[]
execute('experiments/heuristic_mesh_slides_20261028/build.py',start=62,end=63,trim=98,ns=ns)

# Qwen calibrated long-context charts and the memory-first/follow-up timing figures.
ns=dict(Path=Path,np=np,pd=pd,plt=plt,Rectangle=Rectangle,LinearSegmentedColormap=LinearSegmentedColormap)
source=ROOT/'experiments/results_slides_20261028/build_deck.py'
execute(source,start=40,end=52,ns=ns)
ns.update(lc=pd.read_csv(ROOT/'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv'),near=7,exact=6)
execute(source,start=113,end=126,ns=ns)
job={'lc_selection':'Long_context/qwen_default_calibrated_mesh_selection.png','lc_timing':'Long_context/qwen_default_calibrated_prefill_and_decode.png'}
execute(source,start=135,end=148,ns=ns);save_plot(ns['fig'],STAGE/'lc_selection.png');plt.close(ns['fig'])
execute(source,start=186,end=201,ns=ns);save_plot(ns['fig'],STAGE/'lc_timing.png');plt.close(ns['fig'])
follow=pd.read_csv(ROOT/'experiments/heuristic_followups_20261028/generated/results.csv')
llama=pd.read_csv(ROOT/'experiments/max_tp_20261026/llama1b/generated/results.csv')
old=pd.DataFrame(list({r['id']:r for r in map(json.loads,(ROOT/'experiments/memory_first_20261025/generated/results.jsonl').read_text().splitlines())}.values()))
ns.update(mem=pd.concat([old,follow[follow.model.eq('llama1b')],llama[llama.objective.eq('analytical')]],ignore_index=True),
          MODELS={'llama':'Llama-3.1-8B','qwen':'Qwen2.5-7B','phi':'Phi-3.5-mini','llama1b':'Llama-3.2-1B'},
          originals=[None]*30,memory_notes='')
def populate_chart(target,title,subtitle,fig,name,*unused):
    save_plot(fig,STAGE/(name+'.png'));plt.close(fig)
ns['populate_chart']=populate_chart
job={x:'Heuristics/Memory_first/'+y+'.png' for x,y in [('memory_timed','host_timed_phase_vs_auto'),('memory_prefill','host_prefill_vs_auto'),('memory_decode','host_decode_vs_auto')]}
execute('experiments/results_slides_20261028/followups_fragment.py',start=98,end=122,ns=ns)
qauto=ns['lc'][ns['lc'].variant.eq('auto')].copy();qauto['objective']='analytical'
ns['qwen']=pd.concat([follow[follow.model.eq('qwen')],qauto],ignore_index=True)
job={'qwen_default_heuristic_timing':'Heuristics/Comparisons/qwen_default_heuristics_prefill_and_decode.png'}
execute('experiments/results_slides_20261028/followups_fragment.py',start=185,end=196,ns=ns)
save_plot(ns['fig'],STAGE/'qwen_default_heuristic_timing.png');plt.close(ns['fig'])

# The current combined Llama/Qwen chart has model-only titles.
job={'long_context_llama_qwen':'Long_context/default_sampling_mesh_selection_across_models.png'}
ns=execute('experiments/qwen_default_slide19_20261028/build.py',end=70)
for ax in ns['axes']:ax.set_title(re.sub(r' \((host|default)\)$','',ax.get_title()),pad=14,fontsize=18)
save_plot(ns['fig'],STAGE/'long_context_llama_qwen.png');plt.close(ns['fig'])

job={Path(f['name']).stem:'Heuristics/'+f['name'] for f in latest}
execute('experiments/model_workload_plots_20261109/build.py' if os.environ.get('MODEL_WORKLOAD_PLOTS')=='1'
        else 'experiments/heuristics_per_model_20261109/build.py')
Figure.savefig=original_save

assert len({r['id'] for r in changes})==len(changes)==20, len(changes)
assert len(list(EXPORT.rglob('*.png')))==39
(OUT/'updates.json').write_text(json.dumps(changes,indent=2)+'\n')
archive=OUT/'heuristic_comparison_plots.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in latest:z.write(target('Heuristics/'+f['name']),arcname=f['name'])
with zipfile.ZipFile(archive) as z:assert len(z.namelist())==4 and z.testzip() is None
for page in range(2):
    items=changes[page*10:(page+1)*10]
    sheet=Image.new('RGB',(1600,380*5),'#e5e7eb');draw=ImageDraw.Draw(sheet)
    for i,item in enumerate(items):
        with Image.open(item['path']) as im:thumb=ImageOps.contain(im.convert('RGB'),(785,340))
        x=i%2*800;y=i//2*380
        sheet.paste(thumb,(x+(785-thumb.width)//2,y+25))
        draw.text((x+5,y+5),item['folder']+'/'+item['name'],fill='black')
    sheet.save(OUT/f'qa_{page+1}.png')
print('Updated 20 affected PNGs; retained 19 unaffected plots; refreshed four-model ZIP.')
