#!/usr/bin/env python3
"""Two-date Sentinel-2 built-up segmentation and expansion mapping (research prototype)."""
import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import rasterio as rio
from filelock import FileLock
from PIL import Image
from scipy.ndimage import uniform_filter, label
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

LOG = logging.getLogger('urban')
BANDS = ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12')
REQUIRED = {'B02','B03','B04','B08','B11'}

DATA = Path(__file__).resolve().parents[1] / 'data' / 'garmsar'


def add_arguments(p):
    p.add_argument('--t1', help='Before GeoTIFF when using your own pair')
    p.add_argument('--t2', help='After GeoTIFF when using your own pair')
    p.add_argument('--from-year', type=int, help='Before year from the local annual archive (default 2020)')
    p.add_argument('--to-year', type=int, help='After year from the local annual archive (default 2025)')
    p.add_argument('--annual-data', type=Path, default=DATA / 'annual')
    p.add_argument('--out', help='Output directory (default under data/garmsar/expansion)')
    p.add_argument('--bands', help='Comma-separated input band order, e.g. B01,B02,...,B12,SCL; otherwise use GeoTIFF descriptions')
    p.add_argument('--scale', type=float, default=None, help='DN divisor, e.g. 10000 or 1. Default: infer from data and log')
    p.add_argument('--offset', type=float, default=0., help='Reflectance offset added after division; use only if needed')
    for k in ('train-t1','train-t2','eval-t1','eval-t2','eval-expansion'):
        p.add_argument('--'+k, help='Aligned single-band mask: 0 negative, 1 positive, 255 unknown')
    p.add_argument('--dino', action='store_true'); p.add_argument('--sam', action='store_true')
    p.add_argument('--dino-model', default='facebook/dinov3-vitl16-pretrain-sat493m')
    p.add_argument('--sam-model', default='facebook/sam3')
    p.add_argument('--sam-prompt', default='built-up urban area')
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--min-pixels', type=int, default=4, help='Minimum connected expansion region (0 disables)')
    p.add_argument('--samples', type=int, default=12000, help='Max training pixels per class per date')
    p.add_argument('--seed', type=int, default=42)

def canonical(s):
    s = str(s or '').strip().upper()
    if s == 'SCL' or 'SCENE CLASSIFICATION' in s: return 'SCL'
    m = re.search(r'(?<![A-Z0-9])B(0?[1-9]|1[012]|8A)(?![A-Z0-9])', s)
    if not m: return s
    v = m.group(1)
    return 'B8A' if v == '8A' else f'B{int(v):02d}'

def same_grid(a, b):
    return a['crs']==b['crs'] and a['height']==b['height'] and a['width']==b['width'] and a['transform'].almost_equals(b['transform'], precision=1e-7)

def quant(x):
    return [round(float(v), 4) for v in np.percentile(x, [2,50,98])]

def read_scene(path, a):
    with rio.open(path) as ds:
        profile = ds.profile.copy()
        names = [canonical(x) for x in (a.bands.split(',') if a.bands else ds.descriptions)]
        LOG.info('%s: %s x %s, CRS=%s, resolution=%s, descriptions=%s', path, ds.width, ds.height, ds.crs, ds.res, ds.descriptions)
        if len(names)!=ds.count or not REQUIRED.issubset(names) or len(set(names))!=len(names):
            raise ValueError('Band descriptions missing/ambiguous. Provide --bands in actual file order. Required: B02,B03,B04,B08,B11.')
        if not ds.crs or not ds.crs.is_projected:
            raise ValueError('Use projected GeoTIFFs (e.g. Garmsar UTM 39N EPSG:32639).')
        used = [b for b in BANDS if b in names]
        arr = ds.read([names.index(b)+1 for b in used], masked=True).astype('float32').filled(np.nan)
        valid = np.isfinite(arr).all(axis=0)
        if 'SCL' in names:
            scl = ds.read(names.index('SCL')+1, masked=True).astype('float32').filled(np.nan)
            valid &= np.isin(scl,[2,4,5,6])
        else: LOG.warning('No SCL band: cloud/shadow screening must be done before this script.')
        if not valid.any(): raise ValueError('No valid pixels after nodata/cloud screening.')
        q = np.percentile(arr[used.index('B04')][valid],98)
        scale = a.scale if a.scale is not None else (10000. if q>2 else 1.)
        if scale<=0: raise ValueError('--scale must be positive')
        if a.scale is None: LOG.warning('Inferred reflectance divisor=%g; confirm scale and any offset with source metadata.',scale)
        arr = arr/scale + a.offset
        LOG.info('Band order=%s; scale=%g offset=%g; valid=%.2f%%',used,scale,a.offset,100*valid.mean())
        for n, b in zip(used,arr): LOG.info('%s reflectance p02/p50/p98=%s',n,quant(b[valid]))
        if np.percentile(arr[:,valid],99)>2 or np.percentile(arr[:,valid],1)<-.3: LOG.warning('Reflectance looks unusual; verify calibration.')
        arr[:,~valid]=0
        return dict(zip(used,arr)),valid,profile,scale

def ratio(x,y):
    return np.clip((x-y)/np.maximum(np.abs(x+y),1e-6),-1,1).astype('float32')

def features(b,v):
    blue,g,r,n,s = [b[k] for k in ('B02','B03','B04','B08','B11')]
    idx = {'NDBI':ratio(s,n),'NDVI':ratio(n,r),'BSI':ratio(s+r,n+blue),'MNDWI':ratio(g,s)}
    # Local reflectance variation supplies a weak texture cue, not a building label.
    w=uniform_filter(v.astype('float32'),5); m=uniform_filter(r*v,5)/np.maximum(w,1e-6)
    sd=np.sqrt(np.maximum(0,uniform_filter(r*r*v,5)/np.maximum(w,1e-6)-m*m))
    names=list(b)+list(idx)+['red_texture_5px']
    x=np.stack([*b.values(),*idx.values(),sd],axis=-1).astype('float32')
    for k,z in idx.items(): LOG.info('%s p02/p50/p98=%s',k,quant(z[v]))
    return x,names,idx

def rgb_pair(b1,b2,v1,v2):
    out=[]; lo=[]; hi=[]
    for k in ('B04','B03','B02'):
        values=np.concatenate([b1[k][v1],b2[k][v2]])
        l,h=np.percentile(values,[2,98]); lo.append(l); hi.append(max(h,l+1e-6))
    for b,v in ((b1,v1),(b2,v2)):
        rgb=np.stack([np.clip((b[k]-l)/(h-l),0,1) for k,l,h in zip(('B04','B03','B02'),lo,hi)],-1)
        rgb[~v]=0; out.append(np.uint8(rgb*255))
    LOG.info('Shared RGB stretch low=%s high=%s',lo,hi)
    return out

def starts(n,tile,stride):
    return sorted(set(list(range(0,max(1,n-tile+1),stride))+[max(0,n-tile)]))

class Foundation:
    """Frozen RGB models; no fine-tuning. All downloads occur only if requested."""
    def __init__(self,a):
        import torch
        self.t=torch; self.a=a
        self.device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
        LOG.info('Foundation device=%s',self.device)
        if self.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        if a.dino:
            from transformers import AutoImageProcessor, AutoModel
            self.dp=AutoImageProcessor.from_pretrained(a.dino_model)
            self.dm=AutoModel.from_pretrained(a.dino_model).to(self.device).eval()
            LOG.info('Loaded DINO: %s',a.dino_model)
        if a.sam:
            from transformers import Sam3Model, Sam3Processor
            self.sp=Sam3Processor.from_pretrained(a.sam_model)
            self.sm=Sam3Model.from_pretrained(a.sam_model).to(self.device).eval()
            LOG.info('Loaded SAM3: %s, prompt=%r',a.sam_model,a.sam_prompt)
        self.proj=None
    def dino_tile(self,im,h,w):
        t=self.t
        inp=self.dp(images=im,return_tensors='pt',do_resize=True,size={'height':384,'width':384},do_center_crop=False).to(self.device)
        with t.inference_mode(): z=self.dm(**inp).last_hidden_state[0]
        p=self.dm.config.patch_size
        ph,pw=(p,p) if isinstance(p,int) else p
        gh,gw=inp['pixel_values'].shape[-2]//ph,inp['pixel_values'].shape[-1]//pw
        z=t.nn.functional.normalize(z[-gh*gw:].float(),dim=-1)
        if self.proj is None:
            # Fixed projection shared by both dates; controls RAM, not learned.
            mat=np.random.default_rng(self.a.seed).normal(size=(z.shape[-1],16)).astype('float32')/4
            self.proj=t.from_numpy(mat).to(self.device)
        z=(z@self.proj).reshape(gh,gw,16).permute(2,0,1)[None]
        z=t.nn.functional.interpolate(z,size=(h,w),mode='bilinear',align_corners=False)
        return z[0].permute(1,2,0).cpu().numpy()
    def sam_tile(self,im,h,w):
        t=self.t
        inp=self.sp(images=im,text=self.a.sam_prompt,return_tensors='pt').to(self.device)
        with t.inference_mode(): out=self.sm(**inp)
        res=self.sp.post_process_instance_segmentation(out,threshold=.5,mask_threshold=.5,target_sizes=[[h,w]])[0]
        prior=np.zeros((h,w),np.float32)
        for mask,score in zip(res['masks'],res['scores']):
            m=mask.detach().cpu().numpy().reshape(h,w).astype(bool)
            prior[m]=np.maximum(prior[m],float(score))
        return prior
    def extract(self,rgb,valid):
        H,W=valid.shape; dims=16*int(self.a.dino)+int(self.a.sam)
        accum=np.zeros((H,W,dims),np.float32); count=np.zeros((H,W),np.float32)
        tiles=[(y,x) for y in starts(H,128,96) for x in starts(W,128,96)]
        for i,(y,x) in enumerate(tiles,1):
            sl=np.s_[y:y+128,x:x+128]; h,w=valid[sl].shape
            if valid[sl].any():
                im=Image.fromarray(rgb[sl]); vals=[]
                if self.a.dino: vals.append(self.dino_tile(im,h,w))
                if self.a.sam: vals.append(self.sam_tile(im,h,w)[...,None])
                accum[sl]+=np.concatenate(vals,-1); count[sl]+=1
            if i==1 or i%10==0 or i==len(tiles): LOG.info('Foundation tile %d/%d',i,len(tiles))
        accum/=np.maximum(count[...,None],1)
        return accum,([f'DINO_{i:02d}' for i in range(16)] if self.a.dino else [])+(['SAM3_prior'] if self.a.sam else [])

def read_mask(path,profile):
    with rio.open(path) as ds:
        if not same_grid(ds.profile,profile): raise ValueError(f'Mask grid mismatch: {path}')
        m=ds.read(1,masked=True).astype('float32').filled(np.nan)
    if not np.isin(m[np.isfinite(m)],[0,1,255]).all(): raise ValueError(f'{path}: expected 0/1/255 labels')
    return np.where(np.isin(m,[0,1]),m,255).astype('uint8')

def pseudo(idx,v,sam=None):
    # Deliberately conservative heuristic, NOT ground truth; arid soils can still pass.
    n,d,b,w=[idx[k] for k in ('NDBI','NDVI','BSI','MNDWI')]
    pos=(n>.03)&(d<.22)&(b<.12)&(w<0)
    neg=(d>.40)|(w>.15)|((b>.22)&(d<.18)&(w<0))
    if sam is not None:
        # SAM agreement supports positives, but no detection is NOT proof of background.
        pos |= (sam>.65)&(n>-.10)&(d<.25)&(w<0)&(b<.20)
        neg &= sam<.50
    m=np.full(v.shape,255,np.uint8); m[v&pos&~neg]=1; m[v&neg&~pos]=0
    return m

def sample_train(xs,ms,vs,a):
    rng=np.random.default_rng(a.seed); xx=[]; yy=[]
    for i,(x,m,v) in enumerate(zip(xs,ms,vs),1):
        for c in (0,1):
            ix=np.flatnonzero(v&(m==c)); LOG.info('T%d training class %d available=%d',i,c,len(ix))
            if len(ix):
                ix=rng.choice(ix,min(len(ix),a.samples),replace=False); xx.append(x.reshape(-1,x.shape[-1])[ix]); yy.append(np.full(len(ix),c))
    if not xx: raise ValueError('No training seeds. Provide a built-up reference mask.')
    y=np.concatenate(yy); x=np.concatenate(xx)
    if min(np.bincount(y,minlength=2))<20: raise ValueError('Too few training pixels in a class. Provide reference masks; do not force percentile labels.')
    LOG.info('Fitting shared RandomForest: X=%s class counts=%s',x.shape,np.bincount(y))
    rf=RandomForestClassifier(n_estimators=120,max_depth=18,min_samples_leaf=4,class_weight='balanced_subsample',n_jobs=-1,random_state=a.seed)
    return rf.fit(x,y)

def predict(rf,x,v):
    p=np.full(v.shape,np.nan,np.float32); ids=np.flatnonzero(v); flat=x.reshape(-1,x.shape[-1]); dest=p.ravel()
    for off in range(0,len(ids),50000):
        ii=ids[off:off+50000]; dest[ii]=rf.predict_proba(flat[ii])[:,1]
    return p

def save_tif(path,z,profile,nodata):
    p=profile.copy(); p.update(driver='GTiff',count=1,dtype=z.dtype.name,nodata=nodata,compress='deflate')
    for key in ('photometric','interleave','blockxsize','blockysize','tiled'):
        p.pop(key,None)
    with rio.open(path,'w',**p) as ds: ds.write(z,1)

def metrics(name,pred,ref,valid):
    k=valid&np.isin(ref,[0,1]); y=ref[k]; p=pred[k].astype('uint8')
    if not len(y): LOG.warning('%s no valid eval pixels',name); return None
    tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
    div=lambda n,d: n/d if d else None
    d={'n':len(y),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn),'iou':div(tp,tp+fp+fn),'accuracy':div(tp+tn,len(y))}
    LOG.info('%s evaluation: %s',name,d); return d

def preview(path,rgbs,urban,change,uncertain):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    fig,axes=plt.subplots(2,3,figsize=(14,9),constrained_layout=True)
    for i in range(2):
        axes[i,0].imshow(rgbs[i]); axes[i,0].set_title(f'T{i+1} RGB')
        axes[i,1].imshow(rgbs[i]); z=np.ma.masked_where(urban[i]!=1,urban[i]); axes[i,1].imshow(z,cmap=ListedColormap(['#ffb000']),alpha=.55,vmin=0,vmax=1); axes[i,1].set_title(f'T{i+1} predicted built-up (orange)')
    cmap=ListedColormap(['#eeeeee','#888888','#00a65a','#d9534f']); cmap.set_bad('#202020')
    axes[0,2].imshow(np.ma.masked_equal(change,255),cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)); axes[0,2].set_title('Transitions: gray stable urban, green gain, red loss')
    axes[1,2].imshow(uncertain,cmap='magma',vmin=0,vmax=1); axes[1,2].set_title('Low-confidence score (not calibrated)')
    for ax in axes.flat: ax.axis('off')
    fig.savefig(path,dpi=140); plt.close(fig)

def main(a):
    start=time.monotonic(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if not 0<a.threshold<1 or a.samples<20 or a.min_pixels<0: raise ValueError('Invalid threshold/samples/min-pixels')
    for e in (a.eval_t1,a.eval_t2,a.eval_expansion):
        if e and any(t and Path(t).resolve()==Path(e).resolve() for t in (a.train_t1,a.train_t2)):
            raise ValueError('Do not use training mask as evaluation mask. Export disjoint evaluation labels.')
    LOG.info('Arguments: %s',vars(a))
    b1,v1,profile,s1=read_scene(a.t1,a); b2,v2,p2,s2=read_scene(a.t2,a)
    if not same_grid(profile,p2): raise ValueError('T1/T2 grids differ. Align/reproject T2 to T1 before running; metadata alignment alone does not guarantee registration.')
    if list(b1)!=list(b2): raise ValueError('Spectral bands differ between dates')
    if s1!=s2: LOG.warning('Different inferred scales: check that both scenes are calibrated consistently.')
    joint=v1&v2; LOG.info('Joint valid: %d (%.2f%%)',joint.sum(),100*joint.mean())
    if not joint.any(): raise ValueError('No joint valid pixels')
    xs=[]; ids=[]
    for b,v in ((b1,v1),(b2,v2)):
        x,n,idx=features(b,v); xs.append(x); ids.append(idx)
    rgbs=rgb_pair(b1,b2,v1,v2); names=n; sam_priors=[None,None]
    if a.dino or a.sam:
        foundation=Foundation(a)
        for i,v in enumerate((v1,v2)):
            f,fn=foundation.extract(rgbs[i],v); xs[i]=np.concatenate([xs[i],f],-1)
            if a.sam:
                sam_priors[i]=f[...,-1]; LOG.info('T%d SAM prior coverage=%.2f%% of valid',i+1,100*(sam_priors[i][v]>.5).mean())
                save_tif(out/f'sam_prior_t{i+1}.tif',np.where(v,sam_priors[i],-9999).astype('float32'),profile,-9999.)
        names+=fn; del foundation
    supervised=bool(a.train_t1 or a.train_t2); masks=[]
    for i,(t,v,idx) in enumerate(zip((a.train_t1,a.train_t2),(v1,v2),ids),1):
        m=read_mask(t,profile) if t else (np.full(v.shape,255,np.uint8) if supervised else pseudo(idx,v,sam_priors[i-1]))
        m[~v]=255; masks.append(m); save_tif(out/f'training_seeds_t{i}.tif',m,profile,255)
    if supervised:
        # Reference evaluation must exclude labeled training locations for this local experiment.
        train_locations=(masks[0]!=255)|(masks[1]!=255)
        for path in (a.eval_t1,a.eval_t2,a.eval_expansion):
            if path and np.any(train_locations & (read_mask(path,profile)!=255)):
                raise ValueError(f'Evaluation mask overlaps training locations: {path}. Set training locations to 255 in evaluation masks (use spatially separated blocks).')
    if not supervised: LOG.warning('WEAK LABEL MODE: NDBI/BSI/etc. heuristics, not true urban labels. Arid bare soil may be confused with buildings. Do not interpret as validated map.')
    rf=sample_train(xs,masks,(v1,v2),a); joblib.dump({'model':rf,'features':names,'arguments':vars(a)},out/'urban_model.joblib')
    importance=sorted(zip(names,map(float,rf.feature_importances_)),key=lambda x:-x[1]); LOG.info('Top feature importances (not causal): %s',importance[:10])
    ps=[predict(rf,x,v) for x,v in zip(xs,(v1,v2))]; us=[]
    for i,(p,v) in enumerate(zip(ps,(v1,v2)),1):
        u=np.where(v,p>=a.threshold,255).astype('uint8'); us.append(u)
        LOG.info('T%d built-up fraction=%.2f%%; model score p02/p50/p98=%s; near threshold (+/- .10)=%.2f%%',i,100*(u[v]==1).mean(),quant(p[v]),100*(np.abs(p[v]-a.threshold)<.10).mean())
        save_tif(out/f'urban_t{i}.tif',u,profile,255); save_tif(out/f'probability_t{i}.tif',np.where(v,p,-9999).astype('float32'),profile,-9999.)
        for k,z in ids[i-1].items(): save_tif(out/f'{k.lower()}_t{i}.tif',np.where(v,z,-9999).astype('float32'),profile,-9999.)
    u1,u2=us; gain=joint&(u1==0)&(u2==1); loss=joint&(u1==1)&(u2==0)
    stable=joint&(u1==1)&(u2==1); change=np.full(joint.shape,255,np.uint8); change[joint]=0; change[stable]=1; change[gain]=2; change[loss]=3
    expansion=gain.copy()
    if a.min_pixels>1:
        components,nc=label(gain,structure=np.ones((3,3),int)); counts=np.bincount(components.ravel()); keep=counts>=a.min_pixels; keep[0]=False; expansion=keep[components]
        LOG.info('Expansion connected components=%d; removed pixels=%d',nc,int((gain&~expansion).sum()))
    unc=np.full(joint.shape,np.nan,np.float32); unc[joint]=np.maximum(1-2*np.abs(ps[0][joint]-.5),1-2*np.abs(ps[1][joint]-.5))
    save_tif(out/'transitions.tif',change,profile,255); save_tif(out/'expansion.tif',np.where(joint,expansion,255).astype('uint8'),profile,255); save_tif(out/'uncertainty.tif',np.where(joint,unc,-9999).astype('float32'),profile,-9999.)
    t=profile['transform']; factor=profile['crs'].linear_units_factor[1]; area=abs(t.a*t.e-t.b*t.d)*factor**2/1e6
    stats={'common_valid_pixels':int(joint.sum()),'pixel_km2':area,'urban_t1_km2':float((joint&(u1==1)).sum()*area),'urban_t2_km2':float((joint&(u2==1)).sum()*area),'raw_expansion_km2':float(gain.sum()*area),'filtered_expansion_km2':float(expansion.sum()*area),'raw_loss_km2':float(loss.sum()*area),'uncertain_fraction':float((unc[joint]>.8).mean())}
    if gain.any():
        stats['gain_delta_ndbi_p02_p50_p98']=quant((ids[1]['NDBI']-ids[0]['NDBI'])[gain])
        stats['gain_bsi_t2_p02_p50_p98']=quant(ids[1]['BSI'][gain])
        stats['gain_low_confidence_fraction']=float((unc[gain]>.8).mean())
    stats['net_growth_km2']=stats['urban_t2_km2']-stats['urban_t1_km2']; LOG.info('AREA SUMMARY (predicted, common coverage): %s',stats)
    ev={}; refs=[]
    for i,(path,u,v) in enumerate(zip((a.eval_t1,a.eval_t2),us,(v1,v2)),1):
        r=read_mask(path,profile) if path else None; refs.append(r)
        if r is not None: ev[f'urban_t{i}']=metrics(f'urban_t{i}',u,r,v)
    er=read_mask(a.eval_expansion,profile) if a.eval_expansion else None
    if er is None and all(r is not None for r in refs):
        r1,r2=refs; er=np.where((r1==255)|(r2==255),255,((r1==0)&(r2==1)).astype('uint8'))
    if er is not None:
        ev['expansion_raw']=metrics('expansion_raw',gain,er,joint); ev['expansion_filtered']=metrics('expansion_filtered',expansion,er,joint)
    if not ev: LOG.warning('No independent evaluation masks supplied: no F1, IoU or accuracy reported.')
    preview(out/'preview.png',rgbs,us,change,unc)
    report={'mode':'reference-trained' if supervised else 'heuristic-pseudo-labels','arguments':vars(a),'areas':stats,'evaluation':ev,'feature_importances':importance,'runtime_seconds':round(time.monotonic()-start,2),'warnings':['Predictions are not verified ground truth.','RF scores are not calibrated probabilities.','No automatic registration or atmospheric correction.','Two observations cannot establish persistence.']}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); LOG.info('Done in %.2fs; outputs=%s',report['runtime_seconds'],out.resolve())

def run(a, parser):
    if a.t1 or a.t2:
        if not (a.t1 and a.t2) or a.from_year is not None or a.to_year is not None:
            parser.error('use --t1 and --t2 together, or use annual composite years')
        label = 'custom'
    else:
        a.from_year = a.from_year if a.from_year is not None else 2020
        a.to_year = a.to_year if a.to_year is not None else 2025
        if a.from_year >= a.to_year:
            parser.error('--from-year must precede --to-year')
        label = f'{a.from_year}_{a.to_year}'
        a.t1 = str(a.annual_data / str(a.from_year) / 'reflectance.tif')
        a.t2 = str(a.annual_data / str(a.to_year) / 'reflectance.tif')
        if a.scale is None:
            a.scale = 1.0
    a.annual_data = str(a.annual_data)
    for path in (a.t1, a.t2):
        if not Path(path).is_file():
            parser.error(f'input GeoTIFF does not exist: {path}')
    a.out = a.out or str(DATA / 'expansion' / label)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / '.expansion.lock', timeout=0):
        log_file = logging.FileHandler(out / 'debug.log', mode='w', encoding='utf-8')
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                            handlers=[logging.StreamHandler(sys.stdout), log_file], force=True)
        try:
            (out / 'report.json').unlink(missing_ok=True)
            main(a)
        finally:
            logging.getLogger().removeHandler(log_file)
            log_file.close()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    sys.exit(run(parser.parse_args(), parser))
