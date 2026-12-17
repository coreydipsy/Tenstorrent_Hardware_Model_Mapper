# Executed by build_deck.py after replacing the three Qwen long-context slides.
from matplotlib.lines import Line2D

more_sources={
 'followups':ROOT/'experiments/heuristic_followups_20261028/generated/results.csv',
 'followup_status':ROOT/'experiments/heuristic_followups_20261028/generated/status.json',
 'memory_original':ROOT/'experiments/memory_first_20261025/generated/results.jsonl',
 'llama1b_max_auto':ROOT/'experiments/max_tp_20261026/llama1b/generated/results.csv',
 'dp_current':ROOT/'experiments/qwen_sampling_ranking_20261026/generated/dp/results.csv',
 'dp_current_status':ROOT/'experiments/qwen_sampling_ranking_20261026/generated/dp/status.json',
}
for name,path in more_sources.items():
 dest=DATA/(name+path.suffix);shutil.copy2(path,dest)
 sources[name]={'source':str(path.relative_to(ROOT)),'snapshot':str(dest.relative_to(OUT)),
                'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
follow=pd.read_csv(DATA/'followups.csv');llama=pd.read_csv(DATA/'llama1b_max_auto.csv')
mem_old=pd.DataFrame(list({r['id']:r for r in map(json.loads,(DATA/'memory_original.jsonl').read_text().splitlines())}.values()))
assert len(follow)==63 and follow.status.eq('ok').all() and not follow.id.duplicated().any()
assert follow.groupby(['model','objective','case']).size().eq(3).all()
assert follow.groupby(['model','objective','case']).selected_mesh.nunique().eq(1).all()
assert follow[follow.model.eq('qwen')].sampling_policy.eq('default').all()
assert follow[follow.model.eq('llama1b')].sampling_policy.eq('host').all()
assert json.loads((DATA/'followup_status.json').read_text())['state']=='complete'
assert len(mem_old)==126 and mem_old.status.eq('ok').all()
mem=pd.concat([mem_old,follow[follow.model.eq('llama1b')],llama[llama.objective.eq('analytical')]],ignore_index=True)
assert len(mem)==168 and mem.groupby(['model','case','objective']).size().eq(3).all()
for frame in (follow,mem):
 np.testing.assert_allclose(frame.timed_phase_proxy_ms,frame.batch*frame.ttft_ms+(frame.decode_steps-1)*frame.decode_ms)
# DP is already complete on the current source slide. Verify the data is exactly
# the previously published snapshot, rather than silently advertising a new sweep.
prior_dp=pd.read_csv(ROOT/'experiments/qwen_updates_20261028/data/dp.csv')
current_dp=pd.read_csv(DATA/'dp_current.csv')
pd.testing.assert_frame_equal(prior_dp,current_dp)
assert len(current_dp)==126 and current_dp.status.eq('ok').all()

MODELS={'llama':'Llama-3.1-8B','qwen':'Qwen2.5-7B','phi':'Phi-3.5-mini','llama1b':'Llama-3.2-1B'}
HEAT_LABELS=['128-token\nprompt','2K-token\nprompt','8K-token\nprompt','16K-token\nprompt',
             'Longer output\n128 in, 512 out','Short output\n16K in, 32 out','4 requests\n2K in, 128 out']
chart_exemplar=bytitle('Auto-Shard uses less time than max-TP')

def copy_shapes(source,target):
 # Original full-slide raster charts are replaced using the inspected native
 # max-TP chart frame: title, subtitle, picture, takeaway and source footer.
 for sh in list(target.shapes):target.shapes._spTree.remove(sh._element)
 for sh in source.shapes:
  element=deepcopy(sh._element)
  for blip in element.xpath('.//a:blip'):
   key='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed'
   rel=source.part.rels[blip.get(key)]
   blip.set(key,target.part.relate_to(rel.target_part,rel.reltype))
  target.shapes._spTree.insert_element_before(element,'p:extLst')

def populate_chart(target,title,subtitle,fig,name,takeaway,footer,notes):
 if target is None:
  target=p.slides.add_slide(chart_exemplar.slide_layout)
  method='duplicate inspected native max-TP chart exemplar; replace all picture/text content'
 else:
  modified.add(target.slide_id)
  method='replace existing full-slide raster with native chart exemplar and four-model data'
 copy_shapes(chart_exemplar,target)
 for shape,value in zip(textboxes(target),[title,subtitle,takeaway,footer]):replace(shape,value)
 swap_picture(target,savefig(fig,name),title+'; '+subtitle)
 target.notes_slide.notes_text_frame.text=notes
 plan.append(dict(slide_id=target.slide_id,role=title,exemplar_id=chart_exemplar.slide_id,method=method))
 return target

def savings_figure(values,labels,row_labels,maximum):
 fig,ax=plt.subplots(figsize=(11.9,4.6));fig.subplots_adjust(left=.17,right=.985,bottom=.29,top=.9)
 ax.imshow(values,cmap='Greens',vmin=0,vmax=maximum,aspect='auto')
 for i in range(len(row_labels)):
  for j in range(7):
   ax.text(j,i,f'{values[i,j]:.1f}%',ha='center',va='center',fontsize=15.5,fontweight='bold',
           color='white' if values[i,j]>maximum*.65 else '#202A35')
 ax.set_xticks(range(7),labels);ax.set_yticks(range(len(row_labels)),row_labels)
 ax.tick_params(length=0,pad=12)
 ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,len(row_labels),1),minor=True)
 ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
 for sp in ax.spines.values():sp.set_visible(False)
 return fig

memory_notes=('Completed memory-first comparison with four models. Forced host sampling, DP disabled, full model, performance precision, trace, '
 'the same seven S/D/B workloads and three successful repeats per model/case/selector. Original three-model 126 entries remain unchanged; '
 'add 21 fresh Llama-3.2-1B memory-first runs and 21 analytical observations from the prior matched Llama-1B max-TP comparison. '
 '168 comparison entries in total; 63 analytical observations are reused (42 original Llama8B/Qwen plus 21 Llama1B), so this is not a fresh interleaved paired experiment. '
 'The new Llama1B memory-first backend matches the frozen max-TP backend. Every memory-first choice is 1x1. '
 'AUTO uses 1x4 for the three larger models; Llama1B uses 1x1 for short, medium and short_long_output, and 1x4 otherwise. '
 'Llama1B same-mesh short cases show median AUTO cost 0.27–0.47% above memory-first; do not claim a speedup for those cases. '
 'Percentage saved = 100*(1-median(AUTO timed proxy)/median(memory-first timed proxy)); negative means AUTO is slower in the recorded medians. '
 'Timed-phase proxy = B*TTFT+(D-1)*decode_ms, excluding compilation and first decode iteration, not full request latency. '
 'Whiskers are observed min–max, not confidence intervals. Sources: '+sources['memory_original']['source']+'; '+sources['followups']['source']+'; '+sources['llama1b_max_auto']['source']+'.')
mem_stats=mem.groupby(['model','case','objective']).timed_phase_proxy_ms.median()
memory_saved=np.array([[100*(1-mem_stats.loc[m,c,'analytical']/mem_stats.loc[m,c,'memory_first']) for c in CASES] for m in MODELS])
fig=savings_figure(memory_saved,HEAT_LABELS,list(MODELS.values()),65)
populate_chart(originals[18], 'Memory-first comparison now includes Llama 1B',
 'Host sampling · 28 model/workload comparisons · cells show % less median time with AUTO',fig,'memory_all_four',
 'Llama 1B: AUTO benefits on long contexts; short cases use the same 1×1 mesh and differ by less than 0.5%.',
 'Time saved = 100 × (1 − AUTO / memory-first). Negative values mean a higher recorded AUTO median.\n'
 'Three repeats per selector/case; 63 of 168 entries reused. Timed proxy excludes compilation and first decode iteration.',
 memory_notes+'\nSavings matrix: '+json.dumps(memory_saved.tolist()))
for index,metric,title,ylabel,name,scale in [
 (19,'timed_phase_proxy_ms','Memory-first versus AUTO across prompt lengths','Timed-phase cost (s)','memory_timed',.001),
 (20,'ttft_ms','Memory-first versus AUTO: prefill','Prefill / TTFT (s)','memory_prefill',.001),
 (21,'decode_ms','Memory-first versus AUTO: steady-state decode','Decode latency per token (ms)','memory_decode',1),
]:
 fig,axes=plt.subplots(1,4,figsize=(11.9,4.6));fig.subplots_adjust(left=.07,right=.99,bottom=.23,top=.87,wspace=.34)
 for ax,(model,label) in zip(axes,MODELS.items()):
  for objective,color,marker,legend in [('memory_first','#8B95A1','s','Memory-first (1×1)'),('analytical','#238A70','o','AUTO')]:
   med=[];lo=[];hi=[]
   for case in CASES[:4]:
    vals=mem[(mem.model==model)&(mem.case==case)&(mem.objective==objective)][metric].to_numpy()*scale
    m=np.median(vals);med.append(m);lo.append(m-vals.min());hi.append(vals.max()-m)
   ax.errorbar([128,2048,8192,16384],med,yerr=[lo,hi],label=legend,color=color,marker=marker,markersize=4,linewidth=1.8,capsize=2)
  ax.set_title(label,pad=14,fontsize=13);ax.set_xticks([128,8192,16384],['128','8K','16K']);ax.set_ylim(bottom=0)
  ax.grid(axis='y',color='#E3E7EB');ax.set_axisbelow(True);ax.set_xlabel('Prompt length (tokens)',fontsize=10.5,labelpad=9)
 axes[0].set_ylabel(ylabel)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,.005),ncol=2,frameon=False)
 populate_chart(originals[index],title,'Batch 1 · 128 requested decode steps · host sampling · DP disabled · three repeats per point',fig,name,
  'Llama 1B AUTO uses 1×1 at 128 and 2K, then 1×4 at 8K and 16K. Memory-first always uses 1×1.',
  'Points: medians; whiskers: observed min–max. AUTO uses 1×4 for Llama 8B, Qwen 7B and Phi 3.5 mini.\n'
  '63 analytical entries reused across the full comparison; same prompts and sampling policy. Sources and exact data in notes.',
  memory_notes+'\n'+mem.groupby(['model','case','objective'])[metric].agg(['count','median','min','max']).to_csv())
mem_explainer=bytitle('Memory-first heuristic:')
paras=textboxes(mem_explainer)[1].text_frame.paragraphs
replace_para(paras[5],'Memory-first chooses 1 chip in all 28 cases, including the new Llama 1B tests')
replace_para(paras[6],'AUTO uses 4 chips for larger models; Llama 1B uses 1 or 4 depending on workload')
mem_explainer.notes_slide.notes_text_frame.text=memory_notes;modified.add(mem_explainer.slide_id)

# Complete the existing editable choice table, retaining the old host-policy row
# and adding separate rows for the new Qwen default-policy observations.
mesh_slide=bytitle('Which meshes do AUTO')
texts=textboxes(mesh_slide)
replace(texts[0],'Meshes chosen by AUTO and both heuristics')
replace(texts[1],'Completed Qwen and Llama 1B comparisons · sampling policies shown separately · DP disabled')
table_shape=next(sh for sh in mesh_slide.shapes if sh.has_table);t=table_shape.table
while len(t.rows)<6:t._tbl.append(deepcopy(t._tbl.tr_lst[-1]))
for col,width in zip(t.columns,[2.15,4.9,1.65,2.0,1.5]):col.width=Inches(width)
table_shape.top=Inches(1.65)
for i,row in enumerate(t.rows):row.height=Inches(.5 if i==0 else .72)
mesh_values=[['Model / sampling','Prompt → decode tokens; batch','AUTO','Memory-first','Max-TP'],
 ['Qwen 7B\nHost','All 7 workloads','1×4','1×1','2×2'],
 ['Qwen 7B\nDefault','128→128, 128→512, 2K→128, 8K→128 (B1)\n2K→128 (B4)','1×2','1×1','2×2'],
 ['Qwen 7B\nDefault','16K→128 and 16K→32 (B1)','1×4','1×1','2×2'],
 ['Llama 1B\nHost','128→128, 128→512, 2K→128 (B1)','1×1','1×1','2×2'],
 ['Llama 1B\nHost','8K→128, 16K→128, 16K→32 (B1)\n2K→128 (B4)','1×4','1×1','2×2']]
for ri,values in enumerate(mesh_values):
 for ci,value in enumerate(values):
  cell=t.cell(ri,ci);cell.text=value;cell.vertical_anchor=MSO_ANCHOR.MIDDLE
  cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string('2463A6' if ri==0 else ('EDF3F7' if ri%2 else 'FFFFFF'))
  for par in cell.text_frame.paragraphs:
   par.alignment=PP_ALIGN.CENTER;par.font.name='Arial';par.font.size=Pt(13 if ci==1 else 14)
   par.font.bold=ri==0;par.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '202A35')
replace(texts[2],'Llama 1B memory-first is now measured: it selects 1×1 in all seven workloads.')
texts[2].top=Inches(6.05);texts[2].height=Inches(.4)
replace(texts[3],'Every choice is consistent across three successful repeats. Host and default sampling are separate experiments.\n'
 'Qwen default AUTO uses the phase-calibrated backend; its heuristic results use the prior frozen backend.')
texts[3].top=Inches(6.7);texts[3].height=Inches(.55)
mesh_slide.notes_slide.notes_text_frame.text=memory_notes+'\n'+lc_notes+'\nQwen default heuristic choices: memory-first 1x1, max-TP 2x2 in all seven cases. Source: '+sources['followups']['source']
modified.add(mesh_slide.slide_id)
plan.append(dict(slide_id=mesh_slide.slide_id,role='Completed host/default mesh-selection table',method='extend existing native table; preserve sampling-policy distinctions'))

qauto=lc[lc.variant.eq('auto')].copy();qauto['objective']='analytical'
qwen=pd.concat([follow[follow.model.eq('qwen')],qauto],ignore_index=True)
assert len(qwen)==63 and qwen.groupby(['case','objective']).size().eq(3).all()
qstats=qwen.groupby(['case','objective']).timed_phase_proxy_ms.median()
qwen_saved=np.array([[100*(1-qstats.loc[c,'analytical']/qstats.loc[c,o]) for c in CASES] for o in ['memory_first','max_tp']])
qnotes=('Qwen2.5-7B, default sampling (FORCE_HOST_SAMPLING unset), DP disabled, full model, performance precision, trace, '
 'seven S/D/B workloads and three successful repeats. New follow-ups contain 21 memory-first and 21 max-TP runs. '
 'These two heuristics use the same frozen implementation, candidate legality, workload and default sampling policy. '
 'The 21 AUTO observations come from the separately completed phase-calibrated long-context sweep. '
 'AUTO uses newer prefill calibration and padding-aware ranking; heuristic backend is the prior frozen max-TP implementation. '
 'Thus AUTO-versus-heuristic timing is a versioned empirical comparison, not a controlled selector-only ablation. '
 'No forced-host result is substituted for a default-sampling observation. Memory-first chooses1x1; max-TP chooses2x2 throughout. '
 'AUTO chooses1x4 for the two16K cases,1x2 otherwise. Use actual AUTO execution medians here, not forced-mesh proxies used in the selection table. '
 'Percent less time =100*(1-median(AUTO)/median(heuristic)). Timed proxy B*TTFT+(D-1)*decode excludes compilation and first decode iteration. '
 'Whiskers are observed min–max, not confidence intervals. '
 'The interrupted disk-full attempt remains in the audit; resumption preserved40successes and finished63/63. '
 'Sources: '+sources['followups']['source']+'; '+sources['lc']['source']+'.')
fig=savings_figure(qwen_saved,HEAT_LABELS,['Memory-first\n(1×1)','Max-TP\n(2×2)'],65)
q1=populate_chart(None,'Qwen default sampling: AUTO and both heuristics',
 'All seven workloads complete · cells show % less median timed-phase cost with AUTO',fig,'qwen_default_heuristics',
 'Both heuristics are now measured under default sampling: memory-first uses 1×1; max-TP uses 2×2.',
 '42 fresh heuristic runs + 21 AUTO observations from the phase-calibrated sweep; three repeats per selector/case.\n'
 'AUTO and heuristic backend versions differ; this is not a controlled selector-only ablation. Details in notes.',
 qnotes+'\nSavings: '+json.dumps(qwen_saved.tolist()))
fig,axes=plt.subplots(1,3,figsize=(11.9,4.6));fig.subplots_adjust(left=.07,right=.99,bottom=.25,top=.86,wspace=.29)
for ax,(metric,title,ylabel,scale) in zip(axes,[('timed_phase_proxy_ms','Timed-phase cost','Seconds',.001),('ttft_ms','Prefill / TTFT','Seconds',.001),('decode_ms','Steady-state decode','Milliseconds per token',1)]):
 for objective,color,marker,label in [('analytical','#2463A6','o','AUTO'),('memory_first','#8B95A1','s','Memory-first'),('max_tp','#8E68B8','^','Max-TP')]:
  med=[];lo=[];hi=[]
  for case in CASES[:4]:
   vals=qwen[(qwen.case==case)&(qwen.objective==objective)][metric].to_numpy()*scale
   m=np.median(vals);med.append(m);lo.append(m-vals.min());hi.append(vals.max()-m)
  ax.errorbar([128,2048,8192,16384],med,yerr=[lo,hi],label=label,color=color,marker=marker,markersize=4,linewidth=1.8,capsize=2)
 ax.set_title(title,pad=14);ax.set_ylabel(ylabel);ax.set_xticks([128,2048,8192,16384],['128','2K','8K','16K'])
 ax.set_xlabel('Prompt length (tokens)',labelpad=8);ax.set_ylim(bottom=0);ax.grid(axis='y',color='#E3E7EB');ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.01),ncol=3,frameon=False,fontsize=11)
q2=populate_chart(None,'Qwen default sampling: heuristic timing comparison',
 'Batch 1 · 128 requested decode steps · default policy · medians and observed min–max of three repeats',fig,'qwen_default_heuristic_timing',
 'At 16K, AUTO selects 1×4: faster prefill offsets its slower default-policy decode.',
 'Proxy = TTFT + 127 × TPOT; compilation and first decode iteration excluded. Default policy allows host fallback.\n'
 'AUTO uses the phase-calibrated backend; both heuristics share the prior frozen backend. Versions are not pooled.',qnotes)
new_slides=[q1,q2]
entries={int(e.get('id')):e for e in p.slides._sldIdLst};order=[]
for slide in originals:
 order.append(slide.slide_id)
 if slide==phase_slide:order.extend(x.slide_id for x in new_slides)
for e in list(p.slides._sldIdLst):p.slides._sldIdLst.remove(e)
for sid in order:p.slides._sldIdLst.append(entries[sid])
assert len(order)==len(set(order))
