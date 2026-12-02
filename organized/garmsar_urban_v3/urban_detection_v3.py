"""Garmsar annual urban segmentation and persistent expansion, 2017–2025."""
from __future__ import annotations
import argparse, csv, json, logging, time, hashlib, sys, zipfile
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.decomposition import PCA
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from unet_backbone import build_unet, scale_bands

LOG = logging.getLogger('urban_v3')
BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B9','B11','B12']
WORLD = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33E051_Map.tif'
SEED = 19

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def table(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def grid(ds): return ds.crs, ds.transform, ds.height, ds.width

def load_year(root, year, cfg, minimum):
    folder=root/str(year); meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
    if meta.get('year',year)!=year or meta.get('config',cfg)!=cfg:
        raise ValueError(f'{year}: metadata/config mismatch')
    with rio.open(folder/'reflectance.tif') as ds:
        prof=ds.profile.copy(); g=cfg['grid']
        expected=(rio.crs.CRS.from_epsg(g['epsg']), Affine(*g['transform']),g['height'],g['width'])
        if grid(ds)!=expected or list(ds.descriptions)!=BANDS or ds.count!=11:
            raise ValueError(f'{year}: grid/bands mismatch: {grid(ds)}, {ds.descriptions}')
        if any(s!=1 for s in ds.scales) or any(o!=0 for o in ds.offsets):
            raise ValueError('Expected unit reflectance with identity GeoTIFF scale/offset')
        x=ds.read(masked=True).astype('float32').filled(np.nan)
    with rio.open(folder/'clear_observations.tif') as ds:
        if grid(ds)!=expected or ds.count!=1: raise ValueError(f'{year}: QA grid mismatch')
        qa=ds.read(1,masked=True).astype('float32').filled(0)
    valid=np.isfinite(x).all(0)&(qa>=minimum)
    if not valid.any(): raise ValueError(f'{year}: no valid pixels')
    quant=np.percentile(x[:,valid],[1,50,99],axis=1)
    if np.max(quant[2])>3 or np.min(quant[0])<-.5:
        raise ValueError(f'{year}: expected unit reflectance; inspect quantiles {quant}')
    x[:,~valid]=np.nan
    info={'year':year,'valid_fraction':float(valid.mean()),'clear_observations_percentiles':np.percentile(qa,[0,10,50,90,100]).tolist(), 'reflectance_p01_p50_p99':quant.tolist(),'scene_count':meta.get('scene_count'),'qa_matched_scene_count':meta.get('qa_matched_scene_count')}
    LOG.info('%s coverage %.2f%%, clear counts %s, median band values %s',year,valid.mean()*100,info['clear_observations_percentiles'],np.round(quant[1],4))
    return x,valid,prof,info

def nd(a,b):
    den=a+b; return np.divide(a-b,den,out=np.zeros_like(a),where=np.abs(den)>1e-6)

def spectral(x):
    b,g,r,re1,re2,re3,n,n2,w,s1,s2=x
    indices=[nd(n,r),nd(s1,n),nd(s1+r,n+b),nd(g,s1)]
    return np.concatenate([x,np.stack(indices)]).astype('float32'),BANDS+['NDVI','NDBI','BSI','MNDWI']

def texture(x, valid):
    # Optical-only version of the archived mask-weighted edge-density idea.
    z=nd(x[1],x[9]); nir=x[6]
    weight=ndi.gaussian_filter(valid.astype('float32'),1)
    sm=ndi.gaussian_filter(np.where(valid,z,0),1)/np.maximum(weight,1e-6)
    edge=np.hypot(*np.gradient(sm)); supported=ndi.binary_erosion(valid,iterations=4)
    frac=ndi.uniform_filter(supported.astype('float32'),9)
    density=ndi.uniform_filter((supported&(edge>.025)).astype('float32'),9)/np.maximum(frac,1e-6)
    count=ndi.uniform_filter(valid.astype('float32'),9)
    avg=ndi.uniform_filter(np.where(valid,nir,0),9)/np.maximum(count,1e-6)
    var=ndi.uniform_filter(np.where(valid,nir**2,0),9)/np.maximum(count,1e-6)-avg**2
    return np.stack([density,np.sqrt(np.maximum(var,0)),frac]).astype('float32'),['optical_edge_density','nir_local_std','edge_support']

def starts(n,tile,stride):
    a=list(range(0,max(n-tile,0)+1,stride)); last=max(0,n-tile)
    if a[-1]!=last:a.append(last)
    return a

def tiles(shape,tile,stride):
    for y in starts(shape[0],tile,stride):
        for x in starts(shape[1],tile,stride):yield y,x

def padding(a,tile):
    return np.pad(a,((0,0),(0,max(0,tile-a.shape[1])),(0,max(0,tile-a.shape[2]))),mode='edge')

def unet_score(model,x,valid,device,tile=300,stride=224,normalization='tile'):
    import torch
    b,g,r,re1,_,_,n,_,_,s1,s2=x
    a=np.concatenate([x,np.stack([nd(n,r),nd(s1,s2),nd(re1,r),nd(g,s1)])])
    a[:,~valid]=np.nan
    if normalization=='scene': a=scale_bands(a)
    h,w=valid.shape;a=padding(a,tile); num=np.zeros(a.shape[1:],np.float32);den=num.copy()
    window=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),.05).astype('float32')
    positions=list(tiles((h,w),tile,stride))
    with torch.inference_mode():
        for k,(y,x0) in enumerate(positions):
            crop=a[:,y:y+tile,x0:x0+tile]; crop=scale_bands(crop) if normalization=='tile' else crop
            p=model(torch.from_numpy(np.ascontiguousarray(crop))[None].to(device)).softmax(1)[0,1:].sum(0).cpu().numpy()
            num[y:y+tile,x0:x0+tile]+=p*window;den[y:y+tile,x0:x0+tile]+=window
            if (k+1)%10==0 or k+1==len(positions):LOG.info('U-Net tiles %d/%d',k+1,len(positions))
    return np.where(valid,(num/den)[:h,:w],np.nan)

class Dino:
    """Adapted from archived oscd_dinov3.py: local weights, fixed RGB, overlap.
    PCA fitted only to 2021 training-region tokens; no backbone training.
    """
    def __init__(self,path,device,dim,rgb_max=.45):
        import torch
        from transformers import AutoModel
        for name in ('config.json','model.safetensors'):
            if not (path/name).is_file(): raise FileNotFoundError(path/name)
        self.device=device;self.rgb_max=rgb_max;self.tile=128;self.stride=96;self.size=256;self.dim=dim
        cfg=json.loads((path/'config.json').read_text())
        if cfg.get('model_type')!='dinov3_vit' or cfg.get('patch_size')!=16 or cfg.get('num_channels')!=3:raise ValueError('Expected local DINOv3 ViT/16 RGB checkpoint')
        self.model,info=AutoModel.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa',output_loading_info=True)
        bad={k:info[k] for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') if info.get(k)}
        if bad:raise ValueError(f'DINO checkpoint mismatch: {bad}')
        self.model.eval().requires_grad_(False).to(device)
        self.pca=None
        self.identity={'path':str(path.resolve()),'config':cfg,'weights_sha256':sha(path/'model.safetensors'),'normalization':f'RGB reflectance / {rgb_max}, ImageNet mean/std'}
        LOG.info('DINO local checkpoint: %s, hidden size %s',path,cfg.get('hidden_size'))
    def tokens(self,crop):
        import torch
        import torch.nn.functional as F
        a=np.clip(np.nan_to_num(crop,nan=0)/self.rgb_max,0,1)
        t=torch.from_numpy(np.ascontiguousarray(a))[None].to(self.device)
        t=F.interpolate(t,(self.size,self.size),mode='bilinear',align_corners=False)
        t=(t-t.new_tensor([.485,.456,.406])[None,:,None,None])/t.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():
            h=self.model(pixel_values=t).last_hidden_state[:,1+self.model.config.num_register_tokens:]
            if h.shape[1]!=256:raise ValueError(f'Unexpected DINO tokens {h.shape}')
            return F.normalize(h.float(),dim=-1)[0].cpu().numpy()
    def features(self,x,valid,fit_region=None):
        import torch
        import torch.nn.functional as F
        LOG.info('DINO RGB clipped fraction at %.2f: %.4f',self.rgb_max if hasattr(self,'rgb_max') else .45,float((x[[2,1,0]][:,valid]>(self.rgb_max if hasattr(self,'rgb_max') else .45)).mean()))
        tile=self.tile; h,w=valid.shape; a=padding(x[[2,1,0]],tile); pos=list(tiles((h,w),tile,self.stride))
        records=[]; sample=[]
        for k,(y,j) in enumerate(pos):
            token=self.tokens(a[:,y:y+tile,j:j+tile]);records.append(token)
            if fit_region is not None and fit_region[y:y+tile,j:j+tile].shape==(tile,tile) and fit_region[y:y+tile,j:j+tile].all() and valid[y:y+tile,j:j+tile].mean()>.95:
                sample.append(token)
            if (k+1)%20==0 or k+1==len(pos):LOG.info('DINO tiles %d/%d',k+1,len(pos))
        if fit_region is not None:
            if not sample:raise ValueError('No fully valid DINO training tiles; use larger training region or improve coverage')
            z=np.concatenate(sample); self.pca=PCA(n_components=min(self.dim,z.shape[0],z.shape[1]),random_state=SEED,svd_solver='randomized').fit(z)
            LOG.info('DINO PCA %d tokens, %d dims, explained variance %.3f',len(z),self.pca.n_components_,self.pca.explained_variance_ratio_.sum())
        if self.pca is None:raise RuntimeError('DINO PCA has not been fitted')
        num=np.zeros((self.pca.n_components_,*a.shape[1:]),np.float32);den=np.zeros(a.shape[1:],np.float32)
        win=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),.05).astype('float32')
        for (y,j),token in zip(pos,records):
            z=self.pca.transform(token).astype('float32').reshape(16,16,-1).transpose(2,0,1).copy()
            v=F.interpolate(torch.from_numpy(z)[None],(tile,tile),mode='bilinear',align_corners=False)[0].numpy()
            num[:,y:y+tile,j:j+tile]+=v*win;den[y:y+tile,j:j+tile]+=win
        out=(num/den)[:,:h,:w];out[:,~valid]=np.nan
        return out

def ref_map(source,profile,kind):
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='45',GDAL_HTTP_MAX_RETRY='2'):
        with rio.open(source) as ds:
            if ds.crs is None:raise ValueError('Reference CRS missing')
            with WarpedVRT(ds,**{k:profile[k] for k in ('crs','transform','height','width')},resampling=Resampling.nearest,nodata=255,dtype='uint8') as vrt:
                a=vrt.read(1,masked=True).filled(255)
    if kind=='worldcover': valid=np.isin(a,[10,20,30,40,50,60,70,80,90,95,100]);target=a==50
    else:valid=np.isin(a,[0,1]);target=a==1
    return target,valid,a

def write(path,a,profile,name,kind='float'):
    dtype,nodata=('float32',-9999) if kind=='float' else ('uint16',65535) if kind=='year' else ('uint8',255)
    p=profile.copy(); p.update(driver='GTiff',count=1,dtype=dtype,nodata=nodata,compress='deflate');p.pop('photometric',None);p.pop('blockxsize',None);p.pop('blockysize',None);p.update(tiled=True,blockxsize=256,blockysize=256)
    with rio.open(path,'w',**p) as ds:
        ds.write(np.where(np.isfinite(a),a,nodata).astype(dtype),1);ds.set_band_description(1,name)

def split_masks(shape, gap):
    h,w=shape; c=np.broadcast_to(np.arange(w),(h,w)); a=int(.5*w);b=int(.75*w)
    if min(a,w-b,b-a)<=2*gap:raise ValueError('Spatial split too small for gap; choose smaller --gap')
    return {'train':c<a-gap,'validation':(c>=a+gap)&(c<b-gap),'test':c>=b+gap}

def scores(y,p,th):
    z=p>=th;tp=int((z&y).sum());fp=int((z&~y).sum());fn=int((~z&y).sum());tn=int((~z&~y).sum())
    div=lambda a,b:float(a/b) if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),iou=div(tp,tp+fp+fn),ap=float(average_precision_score(y,p)) if y.any() and (~y).any() else None)

def fit_rf(feat,y,mask,max_samples,jobs,backend="rf",device="cpu"):
    rng=np.random.default_rng(SEED); labels=y.ravel(); valid=np.flatnonzero(mask.ravel());idx=[]
    for c in (False,True):
        group=valid[labels[valid]==c]; n=min(len(group),max_samples//2)
        if n<20:raise ValueError(f'Insufficient training labels for class {int(c)}: {n}')
        idx.extend(rng.choice(group,n,replace=False))
    idx=np.array(idx); rng.shuffle(idx);LOG.info('Classifier sampled labels: %s',np.bincount(labels[idx].astype(int)).tolist())
    model=RandomForestClassifier(n_estimators=120,max_depth=16,min_samples_leaf=5,n_jobs=jobs,random_state=SEED,class_weight='balanced')
    if backend=='xgb':
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=240,max_depth=6,learning_rate=.08,subsample=.85,colsample_bytree=.85,tree_method='hist',device=device,n_jobs=jobs,random_state=SEED,eval_metric='logloss')
    model.fit(feat.reshape(feat.shape[0],-1)[:,idx].T,labels[idx].astype(int))
    if backend=='xgb':
        actual=json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
        LOG.info('XGBoost actual device: %s',actual)
        if device=='cuda' and not actual.startswith('cuda'):raise RuntimeError('XGBoost silently fell back to CPU; install GPU-capable xgboost')
    return model

def predict_rf(model,feat,valid):
    flat=feat.reshape(feat.shape[0],-1); idx=np.flatnonzero(valid.ravel()); out=np.full(valid.size,np.nan,np.float32)
    for k in range(0,len(idx),50000):
        i=idx[k:k+50000]; data=np.ascontiguousarray(flat[:,i].T)
        if type(model).__module__.startswith('xgboost'):
            import xgboost as xgb
            out[i]=model.get_booster().predict(xgb.DMatrix(data))
        else:out[i]=model.predict_proba(data)[:,1]
    return out.reshape(valid.shape)

def area_km2(profile):
    if not profile['crs'].is_projected: raise ValueError('Projected meter grid required')
    t=profile['transform']; unit,factor=profile['crs'].linear_units_factor
    return abs(t.a*t.e-t.b*t.d)*factor**2/1e6

def persistent(masks,years):
    # Baseline nonurban, no missing or earlier urban observation before onset.
    # Confirm with next calendar-year observation; reject later observed reversals.
    a=np.stack(masks); baseline=a[0]==0; onset=np.zeros(a.shape[1:],np.uint16); onset[a[0]==255]=65535
    for i in range(1,len(years)-1):
        if years[i+1]!=years[i]+1:continue
        prior=(a[:i]==0).all(0); future=(a[i:]==1).all(0)
        onset[baseline&prior&future]=years[i]
    # last year has no future confirmation, even with a consistent prior history
    provisional=baseline&(a[:-1]==0).all(0)&(a[-1]==1)
    incomplete=(a==255).any(0);onset[incomplete]=65535
    return onset,provisional,incomplete

def preview(path,x,p,m,year,threshold):
    fig,ax=plt.subplots(1,3,figsize=(12,4)); rgb=np.clip(np.nan_to_num(x[[2,1,0]].transpose(1,2,0),nan=0)/.3,0,1)
    ax[0].imshow(rgb);ax[0].set_title(f'{year} RGB');ax[1].imshow(p,cmap='magma',vmin=0,vmax=1);ax[1].set_title(f'Urban score (threshold {threshold:.2f})');ax[2].imshow(np.ma.masked_equal(m,255),cmap=ListedColormap(['#e6e2d8','#bf3030']),vmin=0,vmax=1);ax[2].set_title('Built-up mask')
    for a in ax:a.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)

def main(a):
    start=time.perf_counter(); root=a.data;out=a.out;out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8-sig'))
    if cfg.get('bands')!=BANDS or cfg.get('source')!='COPERNICUS/S2_SR_HARMONIZED':raise ValueError('Expected audited annual Sentinel-2 dataset config')
    minimum=a.min_clear if a.min_clear is not None else cfg['min_observations'];years=list(range(a.first,a.last+1))
    if len(years)<2 or a.train_year not in years:raise ValueError('Select at least two consecutive years including training year')
    if minimum<1:raise ValueError('Minimum clear observations must be >=1')
    LOG.info('Data=%s years=%s min_clear=%s',root,years,minimum)
    x,v,profile,info=load_year(root,a.train_year,cfg,minimum); pixel_area=area_km2(profile)
    split=split_masks(v.shape,a.gap) if not a.unet_only else {}
    use_unet=not a.no_unet; unet=None;dino=None
    gpu_info={"requested":a.device,"classifier":a.classifier,"classifier_backend":"CPU" if a.classifier=="rf" else "XGBoost hist (requested device)"};device="cpu"
    if use_unet or a.dino or a.device!="cpu" or a.classifier=="xgb":
        import torch
        device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError(f'CUDA not available (torch={torch.__version__}, compiled CUDA={torch.version.cuda}). Install CUDA-enabled PyTorch, not the CPU wheel; use --device cpu only for explicit CPU tests.')
        gpu_info.update(torch=torch.__version__,device=device,compiled_cuda=torch.version.cuda);gpu_info['classifier_backend']='cpu' if a.classifier=='rf' else device
        if a.classifier=='rf':LOG.info('Random Forest remains CPU-based; CUDA is used only for neural models')
        if device=='cuda':
            props=torch.cuda.get_device_properties(0);gpu_info.update(name=props.name,total_gib=round(props.total_memory/2**30,2));torch.cuda.reset_peak_memory_stats();LOG.info('GPU %s',gpu_info)
        torch.manual_seed(SEED);torch.set_num_threads(max(1,min(a.jobs,8)));LOG.info('Torch %s device %s',torch.__version__,device)
        if use_unet:
            unet=build_unet();unet.load_state_dict(torch.load(a.unet,map_location='cpu',weights_only=True),strict=True);unet.eval().requires_grad_(False).to(device);unet.outc.keep_dropout=False
            LOG.info('U-Net exact checkpoint match: %s',a.unet)
        if a.dino:dino=Dino(a.dino,device,a.dino_dim,a.rgb_max)
    if a.unet_only and not use_unet:raise ValueError('--unet-only incompatible with --no-unet')
    if a.unet_only and dino:raise ValueError('--unet-only does not use DINO')
    if not a.unet_only:
        source=str(a.reference) if a.reference else WORLD
        LOG.info('Reference: %s (%s); metrics measure proxy agreement unless independent labels supplied',source,a.reference_kind)
        y,rv,raw=ref_map(source,profile,a.reference_kind)
        write(out/f'reference_{a.train_year}_grid.tif',np.where(rv,raw,np.nan),profile,'reference class','mask')
        eligible=v&rv
        for name,m in split.items():
            z=y[eligible&m]; LOG.info('%s: valid labels=%s urban=%s nonurban=%s',name,len(z),z.sum(),len(z)-z.sum())
            if len(np.unique(z))!=2:raise ValueError(f'{name} split lacks one class. Inspect reference/split; adjust --gap or use a different valid reference.')
        sm=np.full(v.shape,255,np.uint8)
        for code,m in enumerate(split.values(),1):sm[m]=code
        write(out/'spatial_split.tif',sm,profile,'1 train / 2 validation / 3 test / 255 buffer','mask')
    models={}; names={}; train_scores={}; prefix=a.classifier; texture_key=prefix+"_texture";dino_key=prefix+"_dino";spectral_key=prefix+"_spectral"
    def features(arr,valid,fit=False):
        base,bn=spectral(arr);tex,tn=texture(arr,valid); full=np.concatenate([base,tex]); f={spectral_key:base,texture_key:full}; n={spectral_key:bn,texture_key:bn+tn}
        if dino:
            df=dino.features(arr,valid,split['train'] if fit else None);f[dino_key]=np.concatenate([full,df]);n[dino_key]=bn+tn+[f'DINO_PC{i+1}' for i in range(df.shape[0])]
        return f,n
    if not a.unet_only:
        fs,names=features(x,v,True)
        for key,feat in fs.items():
            LOG.info('Training %s (%d features)',key,feat.shape[0]);models[key]=fit_rf(feat,y,eligible&split['train'],a.samples,a.jobs,a.classifier,device); train_scores[key]=predict_rf(models[key],feat,v)
            imp=sorted(zip(names[key],models[key].feature_importances_),key=lambda p:-p[1]);LOG.info('%s top importance: %s',key,[(n,round(float(z),4)) for n,z in imp[:10]])
        del fs
        joblib.dump({'models':models,'feature_names':names,'pca':dino.pca if dino else None},out/'classifiers.joblib')
    if unet:train_scores['unet']=unet_score(unet,x,v,device,normalization=a.unet_norm)
    # Select blending weight and operating threshold on validation only.
    blend_weight=None
    def best_threshold(yv,pv):
        # Average precision is threshold independent; compute once per score map.
        def fast(t):
            pred=pv>=t;tp=int((pred&yv).sum());fp=int((pred&~yv).sum());fn=int((~pred&yv).sum())
            return (2*tp/max(2*tp+fp+fn,1),-abs(t-.5))
        th=max(np.linspace(.05,.98,94),key=fast)
        return float(th),fast(th)[0]
    if texture_key in train_scores and dino_key in train_scores:
        vm=eligible&split['validation']; candidates=[]
        for w in (.25,.5,.75):
            p=(1-w)*train_scores[texture_key][vm]+w*train_scores[dino_key][vm]
            t,f=best_threshold(y[vm],p);candidates.append((f,w,t))
        _,blend_weight,_=max(candidates);LOG.info('Validation-only fusion weight (DINO): %.2f',blend_weight)
    def fuse(ps):
        if blend_weight is not None:ps['fusion_texture_dino']=(1-blend_weight)*ps[texture_key]+blend_weight*ps[dino_key]
        if 'unet' in ps and texture_key in ps:ps['fusion_texture']=(ps['unet']+ps[texture_key])/2
        if 'unet' in ps and dino_key in ps:ps['fusion_dino']=(ps['unet']+ps[dino_key])/2
        return ps
    fuse(train_scores); eval_rows=[];thresholds={}
    if a.unet_only: chosen='unet';thresholds[chosen]=a.threshold; source=None
    else:
        for name,p in train_scores.items():
            vm=eligible&split['validation'];tm=eligible&split['test']
            if not np.isfinite(p[eligible]).all():raise ValueError(f'{name}: nonfinite prediction on eligible pixels')
            th,_=best_threshold(y[vm],p[vm]);vs=scores(y[vm],p[vm],th);thresholds[name]=th
            for split_name,selection,metric in [('validation',vm,vs),('test',tm,scores(y[tm],p[tm],th))]:
                bare=selection&(raw==60) if a.reference_kind=='worldcover' else np.zeros_like(selection)
                eval_rows.append(dict(model=name,split=split_name,threshold=th,**metric,bare_pixels=int(bare.sum()),bare_false_positive_rate=float((p[bare]>=th).mean()) if bare.any() else None))
        chosen=max((r for r in eval_rows if r['split']=='validation'),key=lambda r:r['f1'] or 0)['model']
        table(out/'evaluation.csv',eval_rows)
        nr=int(np.ceil((2+len(train_scores))/4));fig,axes=plt.subplots(nr,4,figsize=(15,4*nr),squeeze=False); axes=axes.ravel()
        axes[0].imshow(np.ma.masked_where(~eligible,y),cmap='gray',vmin=0,vmax=1);axes[0].set_title('Reference built-up')
        axes[1].imshow(np.ma.masked_equal(sm,255),cmap=ListedColormap(['#3978a8','#e7aa44','#a95964']),vmin=1,vmax=3);axes[1].set_title('Train / validation / test')
        for ax,(name,p) in zip(axes[2:],train_scores.items()):
            score=next(r for r in eval_rows if r['model']==name and r['split']=='validation');ax.imshow(np.ma.masked_where(~v,p>=thresholds[name]),cmap='gray',vmin=0,vmax=1);ax.set_title(f'{name} | val F1 {score["f1"]:.3f}')
        for ax in axes:ax.axis('off')
        fig.suptitle(f'{a.train_year} model comparison — proxy labels');fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=130);plt.close(fig)
        for r in eval_rows:LOG.info('%s %s threshold %.2f F1 %.3f IoU %.3f AP %.3f',r['model'],r['split'],r['threshold'],r['f1'],r['iou'],r['ap'])
    LOG.info('Selected %s using %s; threshold %.2f',chosen,'validation F1' if not a.unet_only else 'user threshold',thresholds[chosen])
    th=thresholds[chosen]; masks=[]; annual=[];quality=[]; review_flags=[]
    for year in years:
        LOG.info('Processing %d',year)
        arr,valid,prof,info=load_year(root,year,cfg,minimum); quality.append(info)
        if year==a.train_year:ps=train_scores
        else:
            ps={}
            if models:
                fs,_=features(arr,valid)
                for name,model in models.items():ps[name]=predict_rf(model,fs[name],valid)
                del fs
            if unet:ps['unet']=unet_score(unet,arr,valid,device,normalization=a.unet_norm)
            fuse(ps)
        p=ps[chosen];mask=np.where(valid,p>=th,255).astype('uint8');masks.append(mask)
        folder=out/str(year);folder.mkdir(exist_ok=True)
        for name,z in ps.items():write(folder/f'{name}_score.tif',z,prof,f'{name} urban score')
        write(folder/'urban.tif',mask,prof,'0 nonurban, 1 built-up, 255 invalid','mask')
        write(folder/'uncertain.tif',np.where(valid,abs(p-th)<=a.margin,np.nan),prof,'1 score near decision threshold; not calibrated uncertainty','mask')
        votes=np.stack([z>=thresholds[name] for name,z in ps.items() if not name.startswith('fusion')]);disagree=votes.any(0)&~votes.all(0)
        write(folder/'disagreement.tif',np.where(valid,disagree,np.nan),prof,'1 constituent model disagreement','mask')
        review_flags.append(valid&((abs(p-th)<=a.margin)|disagree))
        preview(folder/'preview.png',arr,p,mask,year,th)
        annual.append(dict(year=year,valid_km2=float(valid.sum()*pixel_area),urban_km2=float((mask==1).sum()*pixel_area),uncertain_km2=float((valid&(abs(p-th)<=a.margin)).sum()*pixel_area),disagreement_km2=float((valid&disagree).sum()*pixel_area)))
        LOG.info('%d urban %.3f km² valid %.3f km²',year,annual[-1]['urban_km2'],annual[-1]['valid_km2'])
    common=np.logical_and.reduce([m!=255 for m in masks]);
    for row,m in zip(annual,masks):row.update(common_valid_km2=float(common.sum()*pixel_area),urban_common_km2=float(((m==1)&common).sum()*pixel_area))
    table(out/'annual_area.csv',annual); change=[];pairs=list(zip(range(len(years)-1),range(1,len(years))))
    if len(years)>2:pairs.append((0,len(years)-1))
    for i,j in pairs:
        aa,bb=masks[i],masks[j];valid=(aa!=255)&(bb!=255);gain=valid&(aa==0)&(bb==1);loss=valid&(aa==1)&(bb==0)
        transition=np.where(valid,np.where(gain,2,np.where(loss,3,np.where(aa==1,1,0))),255)
        write(out/f'change_{years[i]}_{years[j]}.tif',transition,profile,'0 stable nonurban, 1 stable urban, 2 candidate gain, 3 candidate loss, 255 invalid','mask')
        row=dict(first=years[i],last=years[j],common_valid_km2=float(valid.sum()*pixel_area),gain_km2=float(gain.sum()*pixel_area),loss_km2=float(loss.sum()*pixel_area),net_km2=float((gain.sum()-loss.sum())*pixel_area));change.append(row);LOG.info('Change %s',row)
    table(out/'change_area.csv',change)
    onset,prov,incomplete=persistent(masks,years)
    write(out/'persistent_gain_year.tif',np.where(onset==65535,np.nan,onset),profile,'First candidate year with all prior years nonurban and all later years urban, >=2 years confirmation','year')
    write(out/'provisional_last_year.tif',np.where(incomplete,np.nan,prov),profile,'1 candidate new urban in final year, unconfirmed','mask')
    persist=[dict(year=yr,persistent_gain_km2=float((onset==yr).sum()*pixel_area)) for yr in years[1:]];table(out/'persistent_area.csv',persist)
    # Review queue: large and uncertain final-date gain components with RGB context.
    candidate=(masks[0]==0)&(masks[-1]==1); labels,n=ndi.label(candidate);counts=np.bincount(labels.ravel(),minlength=n+1); flags=review_flags[0]|review_flags[-1]; uncertain_counts=np.bincount(labels.ravel(),weights=flags.ravel(),minlength=n+1); ids=sorted(range(1,n+1),key=lambda k:-(counts[k]+2*uncertain_counts[k]))[:a.review_limit]
    review=out/'review';review.mkdir(exist_ok=True);regions=[]
    before,_,_,_=load_year(root,years[0],cfg,minimum);after=arr
    objects=ndi.find_objects(labels)
    for rid,k in enumerate(ids,1):
        if counts[k]<a.review_min_pixels:continue
        yy,xx=objects[k-1];y0=max(0,yy.start-12);y1=min(labels.shape[0],yy.stop+12);x0=max(0,xx.start-12);x1=min(labels.shape[1],xx.stop+12);sub=labels[y0:y1,x0:x1]==k
        fig,axes=plt.subplots(1,2,figsize=(8,4))
        for ax,image,yr in zip(axes,[before,after],[years[0],years[-1]]):
            rgb=np.clip(np.nan_to_num(image[[2,1,0],y0:y1,x0:x1].transpose(1,2,0))/.3,0,1);ax.imshow(rgb)
            if sub.any() and (~sub).any():ax.contour(sub,levels=[.5],colors='yellow',linewidths=.7)
            ax.set_title(str(yr));ax.axis('off')
        file=f'region_{rid:03}.png';fig.tight_layout();fig.savefig(review/file,dpi=110);plt.close(fig)
        m=labels==k; regions.append(dict(id=rid,image=file,pixels=int(counts[k]),area_km2=float(counts[k]*pixel_area),bbox_pixel=[x0,y0,x1,y1],persistent_fraction=float(((onset>0)&(onset<65535)&m).sum()/counts[k]),uncertain_or_disagree_fraction=float(uncertain_counts[k]/counts[k]),status='unreviewed'))
    dump(review/'regions.json',regions)
    fig,axs=plt.subplots(2,2,figsize=(12,9));
    for ax,mask,yr in zip(axs[0],(masks[0],masks[-1]),(years[0],years[-1])):
        ax.imshow(np.ma.masked_equal(mask,255),cmap=ListedColormap(['#e6e2d8','#bf3030']),vmin=0,vmax=1);ax.set_title(f'{yr} candidate built-up');ax.axis('off')
    first,last=masks[0],masks[-1]; good=(first!=255)&(last!=255)
    trans=np.where(good,np.where((first==0)&(last==1),2,np.where((first==1)&(last==0),3,np.where(first==1,1,0))),255)
    cmap=ListedColormap(['#e6e2d8','#888888','#159a56','#bb3030']);cmap.set_bad('#222222')
    image=axs[1,0].imshow(np.ma.masked_equal(trans,255),cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4));axs[1,0].set_title('Candidate transitions');axs[1,0].axis('off')
    cb=fig.colorbar(image,ax=axs[1,0],ticks=[0,1,2,3],shrink=.8);cb.ax.set_yticklabels(['Nonurban','Existing','Gain','Loss'])
    common=np.logical_and.reduce([m!=255 for m in masks]); axs[1,1].plot(years,[float(((m==1)&common).sum()*pixel_area) for m in masks],marker='o');axs[1,1].set_title('Urban area on common valid footprint');axs[1,1].set_ylabel('km²');axs[1,1].grid(alpha=.3)
    fig.suptitle(f'{chosen} — candidate maps, not verified expansion');fig.tight_layout();fig.savefig(out/'overview.png',dpi=140);plt.close(fig)
    if device=='cuda':
        gpu_info['torch_peak_allocated_gib']=round(torch.cuda.max_memory_allocated()/2**30,3)
    report=dict(gpu=gpu_info,fusion_dino_weight=blend_weight,status='complete',years=years,config=cfg,minimum_clear=minimum,chosen=chosen,thresholds=thresholds,evaluation=eval_rows,reference=source,reference_kind=a.reference_kind,reference_year=a.train_year,metrics_caveat='WorldCover agreement, not independent urban or change accuracy; binary reference validity depends on supplied labels',selection_rule='maximum validation F1; test not used for threshold or model selection' if not a.unet_only else 'no reference; user threshold',quality=quality,annual=annual,change=change,persistent=persist,provisional_last_year_km2=float(prov.sum()*pixel_area),complete_history_km2=float((~incomplete).sum()*pixel_area),unet={'path':str(a.unet),'sha256':sha(a.unet),'normalization':a.unet_norm} if unet else None,dino=dino.identity if dino else None,feature_names=names,split_gap=a.gap,elapsed_seconds=time.perf_counter()-start,limitations=['No SAM or SAR fusion in this optical experiment','No automatic VLM labels; optional visual QA in separate app','No expansion accuracy without independent date-specific labels','Candidate persistence requires a complete sequence and excludes reversals','Built-up scores are not calibrated probabilities'])
    dump(out/'report.json',report);LOG.info('Complete. Selected %s. Report=%s',chosen,out/'report.json')
    for handler in LOG.root.handlers:handler.flush()
    with zipfile.ZipFile(out/'diagnostics.zip','w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix.lower() in ('.log','.json','.csv','.png'):
                bundle.write(f,f.relative_to(out))

def cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('data/garmsar/annual'));p.add_argument('--out',type=Path,default=Path('data/garmsar/urban_v3'));p.add_argument('--first',type=int,default=2017);p.add_argument('--last',type=int,default=2025);p.add_argument('--train-year',type=int,default=2021);p.add_argument('--reference',type=Path);p.add_argument('--reference-kind',choices=['worldcover','binary'],default='worldcover');p.add_argument('--unet',type=Path,default=Path('reference/urban_segmentation/models/final_model.pth'));p.add_argument('--no-unet',action='store_true');p.add_argument('--unet-only',action='store_true');p.add_argument('--unet-norm',choices=['tile','scene'],default='tile');p.add_argument('--dino',type=Path,help='Local DINOv3 Transformers checkpoint directory');p.add_argument('--dino-dim',type=int,default=32);p.add_argument('--min-clear',type=int);p.add_argument('--gap',type=int,default=64);p.add_argument('--samples',type=int,default=60000);p.add_argument('--jobs',type=int,default=4);p.add_argument('--device',choices=['auto','cpu','cuda'],default='cuda');p.add_argument('--threshold',type=float,default=.5,help='Only for unet-only');p.add_argument('--margin',type=float,default=.1);p.add_argument('--review-limit',type=int,default=20);p.add_argument('--review-min-pixels',type=int,default=9);p.add_argument('--classifier',choices=['rf','xgb'],default='xgb');p.add_argument('--rgb-max',type=float,default=.45);a=p.parse_args()
    if not 0<a.rgb_max<=2:p.error('--rgb-max must be in (0,2]')
    if a.out.exists() and any(a.out.iterdir()):p.error('Output directory is not empty; choose a new --out folder')
    a.out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',handlers=[logging.FileHandler(a.out/'debug.log',mode='w',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    try:
        if (a.out/'report.json').exists():raise ValueError('Output already contains a completed report; select a new --out folder')
        if a.train_year!=2021 and not a.reference and not a.unet_only:raise ValueError('Default WorldCover is 2021; supply date-matched reference for another training year')
        if a.reference_kind=='binary' and not a.reference and not a.unet_only:raise ValueError('Binary reference requires --reference')
        if a.gap<0 or a.samples<40 or a.jobs<1 or a.dino_dim<1 or not 0<a.threshold<1 or not 0<=a.margin<=1:raise ValueError('Invalid CLI parameter')
        main(a)
    except Exception as exc:
        LOG.exception('FAILED');dump(a.out/'failure.json',{'error':str(exc),'type':type(exc).__name__});raise SystemExit(1)
if __name__=='__main__':cli()
