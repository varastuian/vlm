"""Grounded visual QA for Garmsar V2/V3 outputs. No generated pixel coordinates."""
from __future__ import annotations
import argparse, base64, json, logging, re, time
from pathlib import Path
import numpy as np
import rasterio as rio
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from urban_detection_v3 import area_km2, grid, write, dump

LOG=logging.getLogger('visual_qa')
COLORS={1:('#e9b949','Existing built-up'),2:('#28d17c','Candidate expansion'),3:('#f04b50','Candidate loss'),4:('#bb77ff','Uncertain / disagreement'),5:('#28d17c','Persistent candidate expansion'),6:('#4bd5ef','Candidate final-year gain, unconfirmed'),7:('#e9b949','Built-up')}
INTENTS=['gain','loss','changes','urban','existing','persistent','provisional','uncertain','unsupported']
DIRECTIONS=['all','north','south','east','west','northeast','northwest','southeast','southwest']

def read(path,expected=None):
    with rio.open(path) as ds:
        g=grid(ds)
        if expected is not None and g!=expected:raise ValueError(f'Grid mismatch: {path}')
        return ds.read(1,masked=True).astype('float32').filled(np.nan),g,ds.profile.copy()

def rgb(data,year,expected):
    with rio.open(data/str(year)/'reflectance.tif') as ds:
        if grid(ds)!=expected:raise ValueError(f'RGB grid mismatch {year}')
        bands=[str(b).upper().lstrip('B').lstrip('0') for b in ds.descriptions]
        if not all(b in bands for b in ('4','3','2')):raise ValueError('Missing B4/B3/B2 band descriptions')
        a=ds.read([bands.index(b)+1 for b in ('4','3','2')],masked=True).astype('float32').filled(np.nan)
        return np.clip(np.nan_to_num(a.transpose(1,2,0))/.45,0,1)

def parse(question,years,first,last):
    q=question.lower().replace('north-east','northeast').replace('north-west','northwest').replace('south-east','southeast').replace('south-west','southwest')
    mentioned=[int(y) for y in re.findall(r'\b(?:19|20)\d{2}\b',q)]
    if any(y not in years for y in mentioned):raise ValueError(f'Available years: {years}')
    if len(mentioned)>2:raise ValueError('Please ask about one year or a pair of years.')
    if len(mentioned)==2:first,last=mentioned
    elif len(mentioned)==1:last=mentioned[0]
    # Reject questions about classes the binary segmentation did not measure.
    unsupported=r'\b(road[s]?|house[s]?|building[s]? count|number of buildings|industrial|residential|population|water|vegetation|bare soil|farmland|agriculture|airport|school|hospital|why|cause|caused|future|forecast|predict|not|except|excluding)\b'
    if re.search(unsupported,q):intent='unsupported'
    elif re.search(r'\b(persistent|permanent|sustained|confirmed)\b',q):intent='persistent'
    elif re.search(r'\b(provisional|unconfirmed)\b',q):intent='provisional'
    elif re.search(r'uncertain|uncertainty|disagree|ambiguous|low.confidence',q):intent='uncertain'
    elif re.search(r'\b(existing|stable urban|unchanged urban)\b',q):intent='existing'
    elif re.search(r'\b(loss|lost|shrink\w*|demoli\w*|disappear\w*)\b',q) and re.search(r'\b(gain|growth|expan\w*|new)\b',q):intent='changes'
    elif re.search(r'\b(loss|lost|shrink\w*|demoli\w*|disappear\w*)\b',q):intent='loss'
    elif re.search(r'\b(gain|growth|expan\w*|new|grew|grow\w*|develop\w*)\b',q):intent='gain'
    elif re.search(r'\b(chang\w*|difference\w*)\b',q):intent='changes'
    elif re.search(r'\b(urban|city|built.up|settlement\w*)\b',q):intent='urban'
    else:intent='unsupported'
    directions=re.findall(r'\b(northeast|northwest|southeast|southwest|north|south|east|west)(?:ern)?\b',q)
    if len(set(directions))>1:raise ValueError('Use one direction or ask about the whole study area.')
    return dict(intent=intent,first=first,last=last,direction=directions[0] if directions else 'all',largest=bool(re.search(r'\b(largest|biggest|main patch)\b',q)))

def local_plan(question,years,first,last,model,url):
    """Optional LLM router, restricted to available map operations; not freeform geometry."""
    import requests
    schema={'type':'object','properties':{'intent':{'type':'string','enum':INTENTS},'first':{'type':'integer','enum':years},'last':{'type':'integer','enum':years},'direction':{'type':'string','enum':DIRECTIONS},'largest':{'type':'boolean'}},'required':['intent','first','last','direction','largest'],'additionalProperties':False}
    prompt=f'Route a satellite map question to one operation. Available years {years}, defaults {first} to {last}. gain=nonurban to urban; loss=urban to nonurban; changes=both; urban=last year built-up; existing=urban both dates; persistent=onset in interval, strictly confirmed by entire available series; provisional=final year only; uncertain=last year low margin or disagreement. Directions are halves/quadrants of the study area, not city boundaries. Unsupported for objects, land cover categories, causes, forecasting, exclusions, unsupported years, or ambiguous requests. Return only schema JSON. Never guess other operations.'
    r=requests.post(url.rstrip('/')+'/api/chat',json={'model':model,'stream':False,'format':schema,'messages':[{'role':'system','content':prompt},{'role':'user','content':question}],'options':{'temperature':0}},timeout=120);r.raise_for_status()
    p=json.loads(r.json()['message']['content'])
    if set(p)!=set(schema['required']) or p['intent'] not in INTENTS or p['direction'] not in DIRECTIONS or type(p['largest']) is not bool or any(type(p[k]) is not int or p[k] not in years for k in ('first','last')):raise ValueError('Invalid VLM map query plan')
    return p

def scope(shape,transform,direction):
    if direction=='all':return np.ones(shape,bool)
    if transform.b!=0 or transform.d!=0 or transform.a<=0 or transform.e>=0:raise ValueError('Directional questions need a north-up grid')
    y,x=np.ogrid[:shape[0],:shape[1]];m=np.ones(shape,bool)
    if 'north' in direction:m &= y<shape[0]/2
    if 'south' in direction:m &= y>=shape[0]/2
    if 'west' in direction:m &= x<shape[1]/2
    if 'east' in direction:m &= x>=shape[1]/2
    return m

def answer(data,results,question,out,first=None,last=None,router_model=None,url='http://localhost:11434',explain_model=None):
    data,results,out=map(Path,(data,results,out));out.mkdir(parents=True,exist_ok=True)
    report=json.loads((results/'report.json').read_text(encoding='utf-8'));years=sorted(report['years'])
    first=years[0] if first is None else first;last=years[-1] if last is None else last
    if first not in years or last not in years:raise ValueError('Selected year missing from results')
    p=parse(question,years,first,last)
    # Optional router for paraphrases. Explicit unsupported scientific questions remain unsupported.
    if router_model and p['intent']!='unsupported':
        # Respect explicit dates and scope; do not silently change the parsed question.
        proposed=local_plan(question,years,first,last,router_model,url)
        if proposed==p:LOG.info('VLM query router confirmed the deterministic plan')
        else:LOG.warning('VLM plan disagreed; retained deterministic plan: %s',proposed)
    a,b=p['first'],p['last'];intent=p['intent'];LOG.info('QA plan %s',p)
    if intent=='unsupported':raise ValueError('This question is outside the available urban maps. Ask about built-up land, expansion, loss, persistent expansion or uncertain areas. Individual buildings, causes and other classes are not verified.')
    if intent in ('gain','loss','changes','existing','persistent','provisional') and a>=b:raise ValueError('Change questions require first year earlier than last year.')
    if intent=='provisional' and b!=years[-1]:raise ValueError(f'Provisional layer only exists for {years[-1]}.')
    u1,g,profile=read(results/str(a)/'urban.tif');u2,_,_=read(results/str(b)/'urban.tif',g)
    good=np.isin(u1,[0,1])&np.isin(u2,[0,1]);gain=good&(u1==0)&(u2==1);loss=good&(u1==1)&(u2==0);stable=good&(u1==1)&(u2==1)
    evidence={}; valid=good.copy()
    if intent=='gain':evidence[2]=gain
    elif intent=='loss':evidence[3]=loss
    elif intent=='changes':evidence={2:gain,3:loss}
    elif intent=='existing':evidence[1]=stable
    elif intent=='urban':valid=np.isin(u2,[0,1]);evidence[7]=valid&(u2==1)
    elif intent=='persistent':
        v,_,_=read(results/'persistent_gain_year.tif',g);valid=np.isfinite(v);evidence[5]=valid&(v>a)&(v<=b)
    elif intent=='provisional':
        v,_,_=read(results/'provisional_last_year.tif',g);onset,_,_=read(results/'persistent_gain_year.tif',g);valid=np.isfinite(v)&np.isfinite(onset);evidence[6]=valid&(v==1)
    elif intent=='uncertain':
        u,_,_=read(results/str(b)/'uncertain.tif',g);d,_,_=read(results/str(b)/'disagreement.tif',g);valid=np.isin(u2,[0,1])&np.isfinite(u)&np.isfinite(d);evidence[4]=valid&((u==1)|(d==1))
    region=scope(u2.shape,profile['transform'],p['direction']);valid &= region
    selected=np.zeros(u2.shape,np.uint8)
    for code,m in evidence.items():selected[m&valid]=code
    if p['largest'] and selected.any():
        # Largest 8-connected component of a single class, not merged gain and loss.
        best=None
        for code in evidence:
            labs,n=ndi.label(selected==code,structure=np.ones((3,3),int));counts=np.bincount(labs.ravel());counts[0]=0
            if n:
                k=int(counts.argmax());candidate=(int(counts[k]),code,labs==k)
                if best is None or candidate[0]>best[0]:best=candidate
        if best is not None:selected=np.where(best[2],best[1],0).astype('uint8')
    pixel_area=area_km2(profile);summary={COLORS[k][1]:float((selected==k).sum()*pixel_area) for k in evidence};total=sum(summary.values())
    observed=float(valid.sum()*pixel_area)
    selected_tif=np.where(valid,selected,255).astype('uint8');write(out/'answer_mask.tif',selected_tif,profile,'QA selection: 0 not highlighted; 1 stable; 2 gain; 3 loss; 4 uncertainty; 5 persistent; 6 provisional; 7 built-up; 255 invalid/outside scope','mask')
    before,after=rgb(data,a,g),rgb(data,b,g)
    fig,ax=plt.subplots(1,3,figsize=(14,5.4));ax[0].imshow(before);ax[0].set_title(str(a)+' | before');ax[1].imshow(after);ax[1].set_title(str(b)+' | after');ax[2].imshow(after)
    overlay=np.zeros((*selected.shape,4),np.float32)
    from matplotlib.colors import to_rgb
    for code in evidence:
        m=selected==code;overlay[m,:3]=to_rgb(COLORS[code][0]);overlay[m,3]=.62
    ax[2].imshow(overlay);ax[2].set_title(f'Answer overlay | {total:.3f} km²')
    for x in ax:
        x.axis('off')
    handles=[Patch(color=COLORS[k][0],label=f'{COLORS[k][1]}: {summary[COLORS[k][1]]:.3f} km²') for k in evidence]
    fig.legend(handles=handles,loc='lower center',ncol=min(2,len(handles)),fontsize=9)
    fig.suptitle(f'Garmsar • {intent.title()} • {a}–{b} • {p["direction"]} study area\nCandidate predictions, not independently verified ground truth',fontsize=13);fig.tight_layout(rect=(0,.10,1,.90));fig.savefig(out/'answer_overlay.png',dpi=145);plt.close(fig)
    scope_name="whole study area" if p["direction"]=="all" else p["direction"]+" sector of the study area"
    text=f'{total:.3f} km² highlighted in the {scope_name}. '+ '; '.join(f'{k}: {v:.3f} km²' for k,v in summary.items())+f'. Valid analysis footprint: {observed:.3f} km².'
    if intent=='persistent':text+=f' Persistence is defined using the full {years[0]}–{years[-1]} series; onset must fall in ({a}, {b}].'
    if intent=='provisional':text+=f' This uses the full series from {years[0]}; the last observation has no later confirmation.'
    text+=' Predictions are candidates; area is not independently validated.'
    info=dict(question=question,plan=p,model=report.get('chosen'),area_km2=total,by_class_km2=summary,valid_km2=observed,pixels=int((selected>0).sum()),answer=text,image='answer_overlay.png',mask='answer_mask.tif')
    if explain_model:
        # Optional VLM sees the computed overlay + numeric evidence. It cannot change the mask.
        try:
            import requests
            image=base64.b64encode((out/'answer_overlay.png').read_bytes()).decode()
            response=requests.post(url.rstrip('/')+'/api/chat',json={'model':explain_model,'stream':False,'messages':[{'role':'system','content':'Explain only the computed map evidence. Do not infer object types, causes or invent locations. All predictions are candidates. Keep numerical results unchanged. Be brief.'},{'role':'user','content':question+'\nComputed evidence: '+text,'images':[image]}],'options':{'temperature':0,'num_predict':250}},timeout=180);response.raise_for_status();info['vlm_commentary']=response.json()['message']['content']
        except Exception as e:LOG.warning('VLM explanation unavailable: %s',e);info['vlm_error']=str(e)
    dump(out/'answer.json',info);LOG.info('QA completed: %s | pixels=%d | area=%.4f',intent,info['pixels'],total);return info

def cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('data/garmsar/annual'));p.add_argument('--results',type=Path,default=Path('data/garmsar/urban_v3'));p.add_argument('--out',type=Path);p.add_argument('--question',required=True);p.add_argument('--first',type=int);p.add_argument('--last',type=int);p.add_argument('--router-model');p.add_argument('--explain-model');p.add_argument('--ollama-url',default='http://localhost:11434');a=p.parse_args()
    out=a.out or a.results/'qa'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',handlers=[logging.FileHandler(out/'qa.log',encoding='utf-8'),logging.StreamHandler()])
    try:result=answer(a.data,a.results,a.question,out,a.first,a.last,a.router_model,a.ollama_url,a.explain_model);print(result['answer']);print('Overlay:',out/'answer_overlay.png')
    except Exception:LOG.exception('QA failed');raise SystemExit(1)
if __name__=='__main__':cli()
