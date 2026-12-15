import json, re
from html import escape
from pypdf import PdfReader
from broad_method_sweep import EXCLUDED, CONTINUOUS, FOLLOWUPS, DEST
from latent_class_profiles import encode, fit
from analysis import OUT, SEED, RAW, read_data
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np

raw, labels = read_data()
split = pd.read_csv(OUT/'split.csv',index_col='row_id')
items = [f'Q{i}' for i in range(1,108) if f'Q{i}' not in EXCLUDED | CONTINUOUS | FOLLOWUPS] + ['RACEETH']
frame = raw.loc[split.index[split.partition.eq('development')]].query("Q27 == '1'")[items]
X, edges = encode(frame)
with threadpool_limits(limits=2):
    ll, post, shares, theta, converged = fit(X, edges, 5, SEED+5, starts=8)
prior = pd.read_csv(DEST/'lca_comparison.csv').query("inputs == 92 and k == 5").iloc[0]
bic = -2*ll + (4 + 5*sum(np.diff(edges)-1))*np.log(len(frame))
assert converged and abs(bic-prior.BIC)<1e-5
assigned = post.argmax(axis=1)
size = pd.Series(assigned).value_counts().sort_values(ascending=False)
assert list(size)==[1158,952,619,535,133]
pages = [p.extract_text() for p in PdfReader(RAW/'guide.pdf').pages]
description = {}
options = {}
for page in pages[21:52]:
    parts = re.split(r'(?m)^Q(\d+)[.:]\s*',page)
    for i in range(1,len(parts),2):
        q = 'Q'+parts[i]
        block = re.split(r'(?m)^\s*(?:Variable label:|Short response:|QN\d+)',parts[i+1],maxsplit=1)[0]
        codes = re.split(r'(?m)^[ \t]*([A-H])\.\s+',block)
        if len(codes)<3: continue
        description[q] = ' '.join(codes[0].split())
        options[q] = {str(ord(codes[j])-64):' '.join(codes[j+1].split()) for j in range(1,len(codes),2)}
freq = {'1':'Never','2':'Rarely','3':'Sometimes','4':'Most of the time','5':'Always'}
times = {'1':'0 times','2':'1 or 2 times','3':'3 to 9 times','4':'10 to 19 times','5':'20 to 39 times','6':'40 or more times'}
yesno = {'1':'Yes','2':'No'}
options.update({q:freq for q in ['Q89','Q90','Q91','Q99','Q104']})
options.update({q:yesno for q in ['Q88','Q100','Q101','Q102','Q105','Q106']})
options.update({'Q92':times,'Q93':times,
'Q95':dict(zip('1234567',['None','1 to 3 times in past 7 days','4 to 6 times in past 7 days','1 time per day','2 times per day','3 times per day','4 or more times per day'])),
'Q96':dict(zip('1234567',['None','1 to 3 times in past 7 days','4 to 6 times in past 7 days','1 time per day','2 times per day','3 times per day','4 or more times per day'])),
'Q97':{str(i+1):str(i)+' days' for i in range(8)},
'Q98':{**{str(i+1):str(i)+' times' for i in range(5)},'6':'5 or more times'},
'Q103':dict(zip('12345',['Strongly agree','Agree','Not sure','Disagree','Strongly disagree'])),
'Q107':dict(zip('1234',['Very well','Well','Not well','Not at all'])),
'RACEETH':dict(zip('12345678',['American Indian or Alaska Native','Asian','Black or African American','Native Hawaiian or Other Pacific Islander','White','Hispanic/Latino','Multiple, Hispanic/Latino','Multiple, non-Hispanic/Latino']))})
records=[]
for i,q in enumerate(items):
    v=frame[q]
    codes=list(pd.get_dummies(v).columns)
    assert len(codes)==edges[i+1]-edges[i]
    for display,c in enumerate(size.index,1):
        values=v[assigned==c]
        observed=int(values.notna().sum())
        for j,code in enumerate(codes+[None]):
            missing=code is None
            n=int(values.isna().sum() if missing else values.eq(code).sum())
            denom=len(values) if missing else observed
            records.append(dict(item=q,item_label=labels.get(q,q),question=description.get(q,''),
                                code='Missing' if missing else code,
                                response='Missing answer' if missing else options.get(q,{}).get(code,f'Response code {code}'),
                                class_id=display,class_n=len(values),observed_n=observed,count=n,
                                denominator=denom,proportion=n/denom if denom else np.nan,
                                fitted_probability=np.nan if missing else theta[c,edges[i]+j]))
table=pd.DataFrame(records)
assert table.item.nunique()==92
assert table.groupby(['item','class_id'])['count'].sum().eq(table.groupby(['item','class_id']).class_n.first()).all()
old=pd.read_csv(DEST/'lca_profile_rates.csv').query("k==5 and panel=='94 without sexual follow-ups'")
for group in range(1,6):
    for q,ind in [('Q24','School bullying'),('Q25','Electronic bullying'),('Q26','Persistent sadness'),('Q35','Ever used a vaping product')]:
        rec=table[(table.item==q)&(table.class_id==group)&(table.code=='1')].iloc[0]
        assert rec['count']==old[(old.group==group)&(old.indicator==ind)].iloc[0].yes
table.to_csv(DEST/'92_item_all_class_responses.csv',index=False)
head=''.join(f'<th>Class {i}<small>n={n:,}</small></th>' for i,n in enumerate(size,1))
parts=[]
for q,g in table.groupby('item',sort=False):
    label=g.item_label.iloc[0]; question=g.question.iloc[0]
    rows=[]
    for (code,response),c in g.groupby(['code','response'],sort=False):
        cells=[]
        for row in c.itertuples():
            rate=row.proportion
            alpha=0 if not np.isfinite(rate) else rate*.37
            observed='—' if not np.isfinite(rate) else f'{rate:.1%} <small>{row.count:,}/{row.denominator:,}</small>'
            fitted='—' if not np.isfinite(row.fitted_probability) else f'{row.fitted_probability:.1%}'
            cells.append(f'<td style="background:rgba(39,123,96,{alpha:.3f})"><span class="observed">{observed}</span><span class="fitted">{fitted}</span></td>')
        rows.append(f'<tr><th scope="row">{escape(str(code))} · {escape(response)}</th>'+''.join(cells)+'</tr>')
    blob=f'<details><summary>{escape(q)} · {escape(label)}</summary>'
    if question:blob+=f'<p>{escape(question)}</p>'
    blob+='<div class="scroll"><table><thead><tr><th>Response</th>'+head+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div></details>'
    parts.append(blob)
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>All 92 items across five latent classes</title><style>
body{font:16px/1.5 system-ui,sans-serif;color:#21332c;background:#faf7f1;margin:28px auto;max-width:1140px;padding:0 18px}h1{font:700 34px Georgia,serif}p{max-width:900px}details{background:white;border:1px solid #c7dacf;border-radius:6px;margin:8px 0;padding:11px 14px}summary{cursor:pointer;font-weight:650}small{display:block;font-weight:400;color:#31483d}.scroll{overflow:auto}table{border-collapse:collapse;min-width:690px;width:100%;margin-top:10px}td,th{padding:8px;border-bottom:1px solid #dce6e0;text-align:right;font-variant-numeric:tabular-nums}th:first-child{text-align:left;width:40%}thead{background:#e5eee8}input,button{font:inherit;padding:7px 10px;margin:4px}input{min-width:235px}.fitted{display:none}.model .observed{display:none}.model .fitted{display:inline}.model td{background:white!important}
</style><h1>All 92 items across five latent classes</h1><p>2023 national YRBS. The 3,397 development students all reported past-year suicidal ideation. The class sizes use each student’s most likely class. These are the same assignments as the five-class heatmap.</p><p>Observed percentages use students who answered the item in that class. The missing row uses the whole class. “Fitted” shows item response probabilities from the latent class model. Response codes follow the CDC data guide. The source label appears where question wording is unavailable.</p><label for="search">Find an item</label> <input id="search" type="search" placeholder="Search question, label, or answer"><button id="expand">Expand visible</button><button id="collapse">Collapse all</button><label><input id="mode" type="checkbox" style="min-width:0">Show fitted probabilities</label><p id="status" aria-live="polite">92 items</p>'''+''.join(parts)+'''<script>
const items=[...document.querySelectorAll('details')];const search=document.getElementById('search'),expand=document.getElementById('expand'),collapse=document.getElementById('collapse'),mode=document.getElementById('mode');search.oninput=()=>{let n=0;for(const d of items){d.hidden=!d.textContent.toLowerCase().includes(search.value.toLowerCase().trim());if(!d.hidden)n++}statusText.textContent=n+' items'};const statusText=document.getElementById('status');expand.onclick=()=>items.filter(d=>!d.hidden).forEach(d=>d.open=true);collapse.onclick=()=>items.forEach(d=>d.open=false);mode.onchange=()=>document.body.classList.toggle('model',mode.checked);
</script></html>'''
assert html.count('<details>')==92
(DEST/'92_item_full_profile_browser.html').write_text(html)
print('verified',len(table),'class-by-response rows for',len(items),'items; log likelihood',ll)
print('Unlabelled:',table.loc[table.response.str.startswith('Response code'),'item'].unique())
