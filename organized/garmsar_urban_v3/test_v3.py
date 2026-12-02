"""Offline tests using artificial data; does not establish Garmsar accuracy."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.transform import from_origin
from urban_detection_v3 import BANDS, persistent, split_masks, scores, Dino


def test_helpers():
    a=np.array([[[0,0,0,0,1]],[[1,0,1,255,1]],[[1,1,0,1,1]]],np.uint8)
    onset,provisional,incomplete=persistent(a,[2020,2021,2022])
    assert onset.tolist()==[[2021,0,0,65535,0]]
    assert provisional.tolist()==[[False,True,False,False,False]]
    s=split_masks((100,200),10);assert not (s['train']&s['test']).any()
    assert scores(np.array([True,False]),np.array([.9,.1]),.5)['f1']==1


def test_dino_plumbing():
    # Synthetic tokens exercise only PCA, overlap, interpolation and masks.
    obj=Dino.__new__(Dino);obj.tile=128;obj.stride=96;obj.dim=4;obj.pca=None
    rng=np.random.default_rng(9);obj.tokens=lambda crop:rng.normal(size=(256,8)).astype('float32')
    x=np.zeros((11,160,256),np.float32);v=np.ones((160,256),bool);v[-2:]=False
    region=np.zeros_like(v);region[:,:128]=True
    z=obj.features(x,v,region);assert z.shape==(4,160,256) and np.isfinite(z[:,v]).all() and np.isnan(z[:,~v]).all()
    z2=obj.features(x,v);assert z2.shape==z.shape
    print('PASS: DINO feature plumbing with synthetic tokens (not pretrained model execution)')


def run(checkpoint=None,backend="rf"):
    test_helpers()
    test_dino_plumbing()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); data=root/'annual';data.mkdir(); rng=np.random.default_rng(19);h,w=96,160;t=from_origin(616570,3905130,10,10)
        cfg={'source':'COPERNICUS/S2_SR_HARMONIZED','bands':BANDS,'min_observations':5,'grid':{'epsg':32639,'width':w,'height':h,'transform':list(t)[:6]}}
        (data/'config.json').write_text(json.dumps(cfg)); profile={'driver':'GTiff','width':w,'height':h,'crs':'EPSG:32639','transform':t}
        rows,cols=np.indices((h,w)); truth=None
        for yr in (2020,2021,2022):
            folder=data/str(yr);folder.mkdir();urban=(rows>=18)&(rows<32+8*(yr-2020));qa=np.full((h,w),10,np.uint16);qa[:3]=0
            x=(np.full((11,h,w),.16,np.float32)+rng.normal(0,.01,(11,h,w))).astype('float32');x[6,urban]=.12;x[9,urban]=.31;x[2,urban]=.2
            with rio.open(folder/'reflectance.tif','w',**profile,count=11,dtype='float32',nodata=-9999) as ds:
                ds.write(x)
                for i,b in enumerate(BANDS,1):ds.set_band_description(i,b)
            with rio.open(folder/'clear_observations.tif','w',**profile,count=1,dtype='uint16',nodata=0) as ds:ds.write(qa,1)
            (folder/'metadata.json').write_text(json.dumps({'year':yr,'config':cfg}))
            if yr==2021:truth=np.where(urban,50,60).astype('uint8')
        ref=root/'reference.tif'
        with rio.open(ref,'w',**profile,count=1,dtype='uint8',nodata=0) as ds:ds.write(truth,1)
        out=root/'output'; cmd=[sys.executable,str(Path(__file__).with_name('urban_detection_v3.py')),'--data',str(data),'--out',str(out),'--first','2020','--last','2022','--reference',str(ref),'--gap','4','--samples','3000','--jobs','2','--review-limit','2']
        if checkpoint:cmd+=['--unet',str(checkpoint),'--device','cpu']
        else:cmd+=['--no-unet']
        subprocess.run(cmd+["--device","cpu","--classifier",backend],check=True)
        report=json.loads((out/'report.json').read_text());assert report['status']=='complete' and len(report['annual'])==3
        assert all(r['f1']>.9 for r in report['evaluation'] if r['model']==backend+'_spectral')
        with rio.open(out/'2020/urban.tif') as ds:assert (ds.read(1)[:3]==255).all()
        with rio.open(out/'persistent_gain_year.tif') as ds:assert ds.nodata==65535
        from visual_qa import answer
        qa=root/'qa'; result=answer(data,out,'Where did the city expand between 2020 and 2022?',qa)
        with rio.open(out/'2020/urban.tif') as ds:u1=ds.read(1)
        with rio.open(out/'2022/urban.tif') as ds:u2=ds.read(1)
        expected=(u1==0)&(u2==1)
        assert abs(result['area_km2']-expected.sum()*.0001)<1e-8, result
        assert abs(result['area_km2']-.256)<.005
        with rio.open(qa/'answer_mask.tif') as ds:
            assert np.array_equal(ds.read(1)==2,expected) and (ds.read(1)[:3]==255).all()
        assert (qa/'answer_overlay.png').stat().st_size>1000
        result=answer(data,out,'Show persistent expansion from 2020 to 2022',root/'qa2')
        with rio.open(out/'persistent_gain_year.tif') as ds: expected_p=(ds.read(1)==2021).sum()*.0001
        assert abs(result['area_km2']-expected_p)<1e-8, result
        result=answer(data,out,'Show urban expansion in the east from 2020 to 2022',root/'qa3')
        assert abs(result['area_km2']-expected[:,w//2:].sum()*.0001)<1e-8, result
        result=answer(data,out,'Show provisional expansion from 2020 to 2022',root/'qa4')
        with rio.open(out/'provisional_last_year.tif') as ds: expected_prov=(ds.read(1)==1).sum()*.0001
        assert abs(result['area_km2']-expected_prov)<1e-8, result
        try:answer(data,out,'How many houses were built?',root/'qa5')
        except ValueError:pass
        else:raise AssertionError('Unsupported house question was accepted')
        print('PASS: visual QA PNG, exact highlighted raster area, persistent/provisional gain, east filter, unsupported question')
        print('PASS: helper tests, synthetic end-to-end, grid, QA, RF metrics, persistence and outputs'+(', archived U-Net inference' if checkpoint else ''))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--classifier',choices=['rf','xgb'],default='rf');a=p.parse_args();run(a.checkpoint,a.classifier)
