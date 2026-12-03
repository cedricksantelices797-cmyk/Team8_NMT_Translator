"""Evaluate the deployed local Team 8 API, without changing models or reference data."""
import csv, json, hashlib, math, statistics, time, urllib.request, urllib.error, os
from zipfile import ZipFile
import io
from pathlib import Path
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from transformers import AutoTokenizer
from sacrebleu.metrics import BLEU, CHRF, TER

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / 'results' / 'source_evidence' / 'Team8_Complete_Benchmark_Evidence.zip'
OUT = PROJECT / 'evaluation_results' / 'Final_Hybrid_Evaluation'
URL = os.getenv('TEAM8_API_URL', 'http://127.0.0.1:8000').rstrip('/')
FILES = {
    ('baras','caramoran'): 'Official_V4_Epoch_13_Test_Baras_to_Caramoran.csv',
    ('caramoran','baras'): 'V3_Test_Caramoran_to_Baras.csv',
    ('baras','english'): 'NLLB_V5_Baras_to_English_Test_epoch_15.csv',
    ('caramoran','english'): 'NLLB_V5_Caramoran_to_English_Test_epoch_15.csv',
}
DIRECTIONS = [('english','baras'), ('english','caramoran'), *FILES]
ENGINES = {d: 'PyTorch_LoRA' if d[0]=='english' else 'CTranslate2_INT8' for d in DIRECTIONS}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, records):
    if not records: return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def request(payload=None):
    req = urllib.request.Request(URL + ('/api/v1/translate' if payload is not None else '/'),
        data=json.dumps(payload,ensure_ascii=False).encode('utf-8') if payload is not None else None,
        headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    try:
        with urllib.request.urlopen(req,timeout=300) as r:
            status=r.status; body=json.load(r)
    except urllib.error.HTTPError as e:
        status=e.code; body=json.load(e)
    return status,body,round((time.perf_counter()-start)*1000,2)

print('=== FINAL HYBRID EVALUATION ===',flush=True)
pairs={}
for d,p in FILES.items():
    with ZipFile(ARCHIVE) as archive:
        rows=list(csv.DictReader(io.StringIO(archive.read(p).decode('utf-8-sig'))))
    assert len(rows)==225, (p,len(rows))
    assert all(r.get('Source','').strip() and r.get('Reference','').strip() for r in rows),p
    pairs[d]=[(r['Source'],r['Reference']) for r in rows]
    print('TEST REFERENCES:',p, '|',len(rows),flush=True)
for lang in ['baras','caramoran']:
    pairs[('english',lang)]=[(b,a) for a,b in pairs[(lang,'english')]]
assert Counter(pairs[('baras','caramoran')])==Counter((b,a) for a,b in pairs[('caramoran','baras')]), 'Direct test pair mismatch'
for lang,other in [('baras','caramoran'),('caramoran','baras')]:
    assert Counter(a for a,b in pairs[(lang,other)])==Counter(a for a,b in pairs[(lang,'english')]), f'{lang} source multiset mismatch'
assert Counter(b for a,b in pairs[('baras','english')])==Counter(b for a,b in pairs[('caramoran','english')]), 'English reference multiset mismatch'
print('Pair and language multiset consistency: PASSED (not a fresh leakage audit).',flush=True)
status,health,_=request()
assert status==200 and health.get('inference_engines',{}).get('configured')=={'_to_'.join(d):e for d,e in ENGINES.items()}, 'Server engine configuration mismatch'
assert not health.get('model_loaded',{}).get('mt5_backup'), 'Unexpected mT5 loaded'
OUT.mkdir(parents=True,exist_ok=True)
manifest={'reference_archive_sha256':digest(ARCHIVE), 'reference_members':list(FILES.values()),'backend':{n:digest(PROJECT/n) for n in ['main.py','nllb_inference.py','hybrid_inference.py']},'engines':{'_to_'.join(d):e for d,e in ENGINES.items()},'sacrebleu':version('sacrebleu'),'transformers':version('transformers'),'warmup_per_direction_per_session':5}
mp=OUT/'manifest.json'
if mp.exists():
    assert json.loads(mp.read_text(encoding='utf-8'))==manifest, 'Existing evaluation manifest differs; preserve old run and use a new folder.'
else:
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')

tokenizers={lang:AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M',revision='f8d333a098d19b4fd9a8b18f94170487ad3f821d',src_lang=code,local_files_only=os.getenv('TEAM8_OFFLINE','0')=='1') for lang,code in [('english','eng_Latn'),('baras','tgl_Latn'),('caramoran','tgl_Latn')]}
bleu,chrf,ter=BLEU(),CHRF(word_order=2),TER()
fields=['Direction','Index','Source','Reference','Prediction','Engine','Input_Tokens','HTTP_Status','Status','Confidence','Inference_ms','Request_ms','Exact_Match','Sentence_chrF','Error','Session']
session=datetime.now().isoformat(timespec='seconds')
all_rows=[]
for d in DIRECTIONS:
    name='_to_'.join(d); p=OUT/(name+'_details.csv'); expected=pairs[d]
    records=read_csv(p) if p.exists() else []
    assert len(records)<=225
    for i,r in enumerate(records):
        assert int(r['Index'])==i+1 and (r['Source'],r['Reference'])==expected[i] and r['Direction']==name, 'Resume file mismatch'
    print('\nDIRECTION:',name,'| already saved:',len(records),flush=True)
    if len(records)<225:
        warm={'english':'I will walk.','baras':'Maglakaw ako.','caramoran':'Magpanaw ako.'}[d[0]]
        for i in range(5):
            st,b,ms=request(dict(source_text=warm,source_lang=d[0],target_lang=d[1]))
            assert st==200 and b.get('status')=='success' and b.get('inference_engine')==ENGINES[d],(st,b)
            print('Warmup',i+1,'request ms:',ms,flush=True)
        with p.open('a',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            if not records: w.writeheader()
            for i,(source,ref) in enumerate(expected[len(records):],len(records)+1):
                n=len(tokenizers[d[0]].encode(source.strip(),add_special_tokens=True,truncation=False))
                st,b,ms=request(dict(source_text=source,source_lang=d[0],target_lang=d[1]))
                if st==200:
                    assert n<=64 and b.get('status')=='success' and b.get('inference_engine')==ENGINES[d],(st,b,n)
                    pred=b['translated_text']; conf=b['confidence_score']; infer=b['inference_latency_ms']
                    assert isinstance(pred,str) and pred.strip() and isinstance(conf,(int,float)) and not isinstance(conf,bool) and math.isfinite(conf) and 0<=conf<=1 and math.isfinite(infer) and infer>=0,(st,b)
                    result='success'; error=''
                elif st in (400,422) and (n>64 or len(source)>1000):
                    pred=''; conf=''; infer=''; result='input_rejected'; error=json.dumps(b,ensure_ascii=False)
                else:
                    raise RuntimeError(f'Unexpected API failure at {name} {i}: {st} {b}. Saved rows preserved; rerun after resolving.')
                row=dict(zip(fields,[name,i,source,ref,pred,ENGINES[d],n,st,result,conf,infer,ms,pred==ref,chrf.sentence_score(pred,[ref]).score,error,session]))
                w.writerow(row); f.flush()
                if i%10==0 or i==225: print(f'{name}: {i}/225 saved',flush=True)
    all_rows.extend(read_csv(p))

assert len(all_rows)==1350

def latency(rows):
    valid=[r for r in rows if r['Status']=='success']; a=sorted(float(r['Inference_ms']) for r in valid); req=[float(r['Request_ms']) for r in valid]
    return {'Successful':len(a),'Rejected':len(rows)-len(a),'Mean_Inference_ms':round(statistics.mean(a),2) if a else '', 'Median_Inference_ms':round(statistics.median(a),2) if a else '', 'P95_Inference_ms':round(a[math.ceil(.95*len(a))-1],2) if a else '', 'Mean_Request_ms':round(statistics.mean(req),2) if req else '', 'Inference_Below_300ms':sum(x<300 for x in a),'Request_Below_300ms':sum(x<300 for x in req)}
summary=[]; buckets=[]
for d in DIRECTIONS:
    name='_to_'.join(d); rows=[r for r in all_rows if r['Direction']==name]; hyps=[r['Prediction'] for r in rows]; refs=[[r['Reference'] for r in rows]]
    s={'Direction':name,'Engine':ENGINES[d],'Test_Cases':len(rows),'BLEU':round(bleu.corpus_score(hyps,refs).score,4),'chrF++':round(chrf.corpus_score(hyps,refs).score,4),'TER':round(ter.corpus_score(hyps,refs).score,4),'Exact_Matches':sum(r['Exact_Match']=='True' for r in rows),**latency(rows)}
    summary.append(s); print(s,flush=True)
    for lo,hi in [(1,10),(11,20),(21,30),(31,40),(41,64),(65,1000000)]:
        group=[r for r in rows if lo<=int(r['Input_Tokens'])<=hi]
        if group: buckets.append({'Direction':name,'Token_Range':f'{lo}-{hi}' if hi<=64 else '65+', 'Count':len(group),**latency(group)})
write_csv(OUT/'All_1350_Details.csv',all_rows); write_csv(OUT/'Final_Direction_Summary.csv',summary); write_csv(OUT/'Latency_By_Input_Tokens.csv',buckets)
(OUT/'metric_signatures.txt').write_text('\n'.join(str(m.get_signature()) for m in [bleu,chrf,ter]),encoding='utf-8')
print('\n=== FINAL EVALUATION COMPLETED ===',flush=True)
print('Overall latency:',latency(all_rows),flush=True)
print('Saved:',OUT,flush=True)
print('Metrics include all 225 cases per direction, with empty predictions for rejected inputs. Timing summaries include successful requests only. No model or corpus modified.',flush=True)
