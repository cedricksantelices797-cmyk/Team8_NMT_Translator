"""Compute the Team 8 benchmark from saved predictions; no model inference."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline', type=Path, default=ROOT/'results'/'source_evidence'/'Team8_ZeroShot_Benchmark_Evidence.zip')
p.add_argument('--complete', type=Path, default=ROOT/'results'/'source_evidence'/'Team8_Complete_Benchmark_Evidence.zip')
p.add_argument('--final', type=Path, default=ROOT/'results'/'final_evaluation'/'All_1350_Details.csv')
p.add_argument('--verify-only', action='store_true')
a = p.parse_args()

def read_csv(source):
    return list(csv.DictReader(source))

def read_zip(z, name):
    return read_csv(io.StringIO(z.read(name).decode('utf-8-sig')))

mapping = [
 ('english_to_baras', 'ZeroShot_english_to_baras.csv', None),
 ('english_to_caramoran', 'ZeroShot_english_to_caramoran.csv', None),
 ('baras_to_caramoran', 'ZeroShot_Test_Baras_to_Caramoran.csv', 'Official_V4_Epoch_13_Test_Baras_to_Caramoran.csv'),
 ('caramoran_to_baras', 'ZeroShot_Test_Caramoran_to_Baras.csv', 'V3_Test_Caramoran_to_Baras.csv'),
 ('baras_to_english', 'NLLB_ZeroShot_Baras_to_English_Test.csv', 'NLLB_V5_Baras_to_English_Test_epoch_15.csv'),
 ('caramoran_to_english', 'NLLB_ZeroShot_Caramoran_to_English_Test.csv', 'NLLB_V5_Caramoran_to_English_Test_epoch_15.csv'),
]
with a.final.open(encoding='utf-8-sig', newline='') as f:
    final = read_csv(f)
assert len(final) == 1350, 'Unexpected final dataset size'
details = []
provenance = []
with ZipFile(a.baseline) as old, ZipFile(a.complete) as new:
    for direction, baseline_name, tuned_name in mapping:
        deployed = sorted((r for r in final if r['Direction']==direction), key=lambda r:int(r['Index']))
        baseline = read_zip(new if tuned_name is None else old, baseline_name)
        tuned = read_zip(new, tuned_name) if tuned_name else deployed
        assert len(baseline)==len(tuned)==len(deployed)==225, direction
        assert len({r['Index'] for r in deployed})==225, direction
        if not tuned_name:
            assert all(r['Engine']=='PyTorch_LoRA' for r in deployed), direction
        for b,t,d in zip(baseline,tuned,deployed):
            assert (b['Source'],b['Reference'])==(t['Source'],t['Reference'])==(d['Source'],d['Reference']), f'Dataset mismatch: {direction}, {d["Index"]}'
            assert all(r['Prediction'].strip() for r in (b,t,d)), f'Blank prediction: {direction}'
            if 'Index' in b:
                assert int(b['Index'])==int(d['Index']), direction
            details.append(dict(Direction=direction, Index=d['Index'], Source=d['Source'], Reference=d['Reference'], ZeroShot=b['Prediction'], FineTuned_LoRA=t['Prediction'], Deployed_Hybrid=d['Prediction'], Deployed_Engine=d['Engine']))
        provenance.append(dict(Direction=direction, Baseline_File=baseline_name, FineTuned_File=tuned_name or 'All_1350_Details.csv (PyTorch_LoRA)', Deployed_File='All_1350_Details.csv'))
        print(f'{direction}: 225/225 aligned records', flush=True)
print('All 1350 test cases verified.', flush=True)
if a.verify_only:
    raise SystemExit(0)

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF, TER
metrics = {'BLEU': BLEU(), 'chrF++': CHRF(word_order=2), 'TER': TER()}
models = ['ZeroShot','FineTuned_LoRA','Deployed_Hybrid']
summary=[]
for direction, _, _ in mapping:
    rows=[r for r in details if r['Direction']==direction]
    references=[r['Reference'] for r in rows]
    for name in models:
        preds=[r[name] for r in rows]
        scores={k:m.corpus_score(preds,[references]).score for k,m in metrics.items()}
        summary.append(dict(Direction=direction,Model=name,Samples=len(rows),**scores))
for name in models:
    rows=[r for r in summary if r['Model']==name]
    summary.append(dict(Direction='MACRO_AVERAGE',Model=name,Samples=1350,**{k:mean(r[k] for r in rows) for k in metrics}))
comparison=[]
for direction in [m[0] for m in mapping]+['MACRO_AVERAGE']:
    b=next(r for r in summary if r['Direction']==direction and r['Model']=='ZeroShot')
    t=next(r for r in summary if r['Direction']==direction and r['Model']=='FineTuned_LoRA')
    d=next(r for r in summary if r['Direction']==direction and r['Model']=='Deployed_Hybrid')
    row={'Direction':direction,'Samples':b['Samples']}
    for k in metrics:
        row.update({f'ZeroShot_{k}':b[k],f'LoRA_{k}':t[k],f'LoRA_minus_ZeroShot_{k}':t[k]-b[k],f'Hybrid_{k}':d[k]})
    comparison.append(row)

from datetime import datetime
out=ROOT/'evaluation_results'/f'Complete_Benchmark_{datetime.now():%Y%m%d_%H%M%S}'
out.mkdir(parents=True,exist_ok=False)
def save_csv(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k:round(v,4) if isinstance(v,float) else v for k,v in r.items()} for r in rows])
save_csv('Benchmark_Details_1350.csv',details)
save_csv('Benchmark_Metrics.csv',summary)
save_csv('Benchmark_Comparison.csv',comparison)
save_csv('Benchmark_Provenance.csv',provenance)
(out/'Benchmark_Config.json').write_text(json.dumps({'sacrebleu_version':sacrebleu.__version__,'metric_signatures':{k:str(m.get_signature()) for k,m in metrics.items()},'macro_average':'Unweighted mean of six direction-level corpus scores','delta':'LoRA minus zero-shot; negative TER is improvement','scope':'Saved predictions; original archived decoding configurations require separate verification. No new inference or training.'},indent=2),encoding='utf-8')
print('\n=== BENCHMARK COMPARISON ===')
for r in comparison:
    print('\n'+r['Direction'])
    for k in metrics:
        print(f' {k}: zero-shot {r[f"ZeroShot_{k}"]:.4f} | LoRA {r[f"LoRA_{k}"]:.4f} | difference {r[f"LoRA_minus_ZeroShot_{k}"]:+.4f} | hybrid {r[f"Hybrid_{k}"]:.4f}')
print('\nSacreBLEU:',sacrebleu.__version__)
print('Output folder:',out.resolve())
print('BENCHMARK METRIC CALCULATION COMPLETED')
