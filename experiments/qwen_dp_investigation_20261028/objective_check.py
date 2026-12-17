from pathlib import Path
code=Path(__file__).with_name('investigate.py').read_text()
exec(compile(code[:code.index('winners,records=evaluate()')],__file__,'exec'))
original_work=work
work=lambda b,copies:replace(original_work(b,copies),decode_steps=199,batches=(tuple(replace(s,prefill_length=0,decode_start=s.decode_start+1) for s in original_work(b,copies).batches[0]),))
winners,records=evaluate()
(OUT/'decode_only_objective.json').write_text(json.dumps(dict(winners={str(k):[list(v[0]),v[1]] for k,v in winners.items()},records=records),indent=2)+'\n')
print('DECODE ONLY WINNERS',winners)
print('G16',[r for r in records if r['global_batch']==16 and r['dp']==1 and r['shape'] in ('1x2','2x2')])
