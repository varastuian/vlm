"""Create a blind, offline annotation form for the fixed RemoteCLIP pilot set."""
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/research_outputs/remoteclip_large_comparison'
OUT = ROOT / 'data/research_outputs/semantic_annotation'
FIELDS = ['id', 'city', 'split', 'context_before', 'context_after', 'region_before',
          'region_after', 'visible_change', 'notes']

HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Sentinel-2 change review</title>
<style>
body{font:16px system-ui;margin:24px auto;max-width:1250px;padding:0 18px;background:#f5f7fa;color:#172435}
header{background:white;padding:20px;border-radius:12px}button,select,input{font:inherit;padding:8px;margin:4px}
.images,.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.images img{width:100%;max-height:390px;object-fit:contain;background:#16202c}
figure{margin:0}figcaption{padding:8px}main{background:white;padding:20px;border-radius:12px;margin-top:18px}
label{display:block}select{display:block;max-width:100%}textarea{width:98%;height:70px;font:inherit}
.fields{grid-template-columns:repeat(2,1fr);margin:15px 0}.status{font-weight:600}canvas{display:none}
@media(max-width:700px){.images,.fields{grid-template-columns:1fr}}
</style>
<header><h1>Sentinel-2: review the change</h1>
<p>Annotate what you can see. Model predictions are hidden. Red marks a <b>candidate</b> change, which may be a false detection.</p>
<p><b>Context</b> means the dominant land cover across the whole crop. <b>Region</b> means only the pixels highlighted in red, at each date. Choose <b>unknown</b> when resolution or evidence is insufficient; choose <b>mixed_land_cover</b> when several covers are visible without a clear dominant class.</p>
<p>Label visible cover, not a guessed cause: exposed soil is bare_ground; construction or reclamation can be described cautiously in notes. Buildings must be visibly supported. A land-cover class can remain the same even when a real change occurs.</p>
<button id="save">Download labels (JSON)</button><button id="csv">Download labels (CSV)</button>
<label style="display:inline-block">Restore downloaded JSON: <input id="restore" type="file" accept=".json"></label>
<p id="saveStatus">Download your labels before closing. Browser autosave is only a convenience.</p></header>
<main><button id="prev">Previous</button><select id="jump" aria-label="Choose region"></select><button id="next">Next</button>
<p id="progress" class="status"></p><h2 id="title"></h2>
<div class="images"><figure><img id="before" alt="Before crop"><figcaption>Before — whole crop</figcaption></figure>
<figure><img id="after" alt="After crop"><figcaption>After — whole crop</figcaption></figure>
<figure><canvas id="canvas"></canvas><img id="overlay" alt="After crop with red region overlay"><figcaption>After — candidate region in red (same pixels apply before)</figcaption></figure></div>
<label><input type="checkbox" id="showMask" checked> Show the red overlay</label>
<div class="fields" id="fields"></div>
<label>Is there a visible real change inside the marked region?<select id="visible_change"><option value="">Not reviewed</option><option value="yes">yes</option><option value="no">no</option><option value="uncertain">uncertain</option></select></label>
<label>Notes — what changed, uncertainty, or additional reference evidence<textarea id="notes"></textarea></label>
<p>First review the six Beirut examples, download your labels, and return that JSON for checking. The other cities can follow after we agree on the labeling rules.</p></main>
<script>
const DATA=__DATA__;
const classes=['built_up','vegetation','water','bare_ground','agriculture','paved_surface','mixed_land_cover','unknown'];
const keys=['context_before','context_after','region_before','region_after'];
const required=[...keys,'visible_change'];
const storeKey='vlm-semantic-review-'+DATA.manifest_sha256;
const $=id=>document.getElementById(id);
let index=0;
let rows=DATA.regions.map(r=>({id:r.id,city:r.city,split:r.split,...Object.fromEntries([...required,'notes'].map(k=>[k,'']))}));
function validate(incoming){
 if(incoming.manifest_sha256!==DATA.manifest_sha256 || !Array.isArray(incoming.annotations) || incoming.annotations.length!==rows.length)throw Error('This file belongs to a different review set.');
 const byId=new Map(incoming.annotations.map(r=>[r.id,r]));
 if(byId.size!==rows.length)throw Error('Duplicate region IDs');
 return rows.map(base=>{
   const r=byId.get(base.id);if(!r)throw Error('Missing region '+base.id);
   for(const k of keys)if(r[k]!==''&&!classes.includes(r[k]))throw Error('Invalid label in '+base.id);
   if(!['','yes','no','uncertain'].includes(r.visible_change))throw Error('Invalid change label');
   if(typeof r.notes!=='string')throw Error('Invalid notes');
   return {...base,...Object.fromEntries([...required,'notes'].map(k=>[k,r[k]]))};
 });
}
function payload(){return {schema_version:1,manifest_sha256:DATA.manifest_sha256,annotation_source:'human review; not verified by the pipeline',exported_at:new Date().toISOString(),annotations:rows};}
try{const saved=localStorage.getItem(storeKey);if(saved)rows=validate(JSON.parse(saved));}catch(e){$('saveStatus').textContent='Autosave unavailable or invalid. Download JSON to preserve your labels.';}
function update(){
 $('progress').textContent=`${index+1}/${rows.length} | ${rows.filter(r=>required.every(k=>r[k]!=='')).length} complete | unknown and uncertain are valid answers`;
}
function edit(){
 for(const k of [...required,'notes'])rows[index][k]=$(k).value;
 try{localStorage.setItem(storeKey,JSON.stringify(payload()));$('saveStatus').textContent='Saved in this browser. Download JSON before closing or sending your review.';}catch(e){$('saveStatus').textContent='Download JSON to save your labels; browser autosave is unavailable.';}
 update();
}
for(const k of keys){
 const label=document.createElement('label');label.textContent=k.replaceAll('_',' ');
 const select=document.createElement('select');select.id=k;
 for(const value of ['',...classes]){const option=document.createElement('option');option.value=value;option.textContent=value||'Not reviewed';select.append(option);}
 label.append(select);$('fields').append(label);
}
for(const k of [...required,'notes'])$(k).addEventListener('input',edit);
for(const [i,r] of DATA.regions.entries()){const option=document.createElement('option');option.value=i;option.textContent=r.id;$('jump').append(option);}
async function image(src){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=src;});}
let generation=0;
async function draw(){
 const token=++generation, r=DATA.regions[index];
 $('before').src=r.before;$('after').src=r.after;$('overlay').src=r.after;
 if(!$('showMask').checked)return;
 const [after,mask]=await Promise.all([image(r.after),image(r.mask)]);
 if(token!==generation)return;
 const canvas=$('canvas');canvas.width=after.width;canvas.height=after.height;const ctx=canvas.getContext('2d');
 ctx.drawImage(mask,0,0);const pixels=ctx.getImageData(0,0,canvas.width,canvas.height);
 for(let p=0;p<pixels.data.length;p+=4){const active=pixels.data[p]>127;pixels.data[p]=255;pixels.data[p+1]=0;pixels.data[p+2]=0;pixels.data[p+3]=active?150:0;}
 const overlay=document.createElement('canvas');overlay.width=canvas.width;overlay.height=canvas.height;overlay.getContext('2d').putImageData(pixels,0,0);
 ctx.drawImage(after,0,0);ctx.drawImage(overlay,0,0);$('overlay').src=canvas.toDataURL();
}
function show(){
 const r=rows[index];$('title').textContent=r.id+' — '+r.split;$('jump').value=index;
 for(const k of [...required,'notes'])$(k).value=r[k];
 $('prev').disabled=index===0;$('next').disabled=index===rows.length-1;
 update();draw().catch(()=>$('saveStatus').textContent='Image display failed; reopen the HTML file.');
}
$('prev').onclick=()=>{if(index>0){index--;show();}};$('next').onclick=()=>{if(index<rows.length-1){index++;show();}};
$('jump').onchange=()=>{index=Number($('jump').value);show();};$('showMask').onchange=()=>draw();
function download(content,type,name){const url=URL.createObjectURL(new Blob([content],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('save').onclick=()=>download(JSON.stringify(payload(),null,2),'application/json','sentinel2_semantic_labels.json');
$('csv').onclick=()=>{const fields=['id','city','split',...required,'notes'];const quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';const lines=[fields,...rows.map(r=>fields.map(k=>r[k]))];download('\ufeff'+lines.map(row=>row.map(quote).join(',')).join('\r\n'),'text/csv;charset=utf-8','sentinel2_semantic_labels.csv');};
$('restore').onchange=async event=>{try{const file=event.target.files[0];if(!file)return;const candidate=validate(JSON.parse(await file.text()));if(rows.some(r=>required.some(k=>r[k]!==''))&&!confirm('Replace current labels with the selected downloaded file?'))return;rows=candidate;show();edit();}catch(e){alert(e.message);}};
show();
</script></html>'''


def main():
    manifest_path = SOURCE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    regions = []
    for r in manifest['regions']:
        item = {k: r[k] for k in ['id', 'city', 'split']}
        for key in ['before', 'after', 'mask']:
            path = SOURCE / r['files'][key]
            expected = manifest['input_sha256'][path.name]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            item[key] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
        regions.append(item)
    data = {'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(), 'regions': regions}
    assert len(regions) == len({r['id'] for r in regions}) == 24
    OUT.mkdir(parents=True, exist_ok=True)
    # A single portable file; no server, remote images, predictions, or credentials.
    page = HTML.replace('__DATA__', json.dumps(data).replace('</', '<\\/'))
    (OUT / 'review.html').write_text(page, encoding='utf-8')
    sheet = OUT / 'blank_labels.csv'
    if not sheet.exists():
        with sheet.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader()
            writer.writerows({k: r.get(k, '') for k in FIELDS} for r in regions)
    (OUT / 'README.md').write_text('''# Human review of the 24-pair pilot

Open review.html in a browser. It works offline and hides all model predictions.
Start with the six Beirut entries. For each pair label the whole crop (context)
and the red region separately, before and after. Use unknown/uncertain rather
than guessing at 10 m resolution. Use the mask checkbox to inspect the region
without the overlay. A same-class pair can still contain a visible real change.

Classes: built_up, vegetation, water, bare_ground, agriculture, paved_surface,
mixed_land_cover, unknown. Describe uncertain construction or reclamation in notes;
do not infer a detailed cause from these images alone. Record additional evidence
sources in notes if you use them. These are human review labels, not authoritative
ground truth. Independent second review is desirable for ambiguous examples.

Click Download labels (JSON) after your session. CSV export is also available.
The downloaded JSON can be restored in this form and sent back for assessment.
Autosave may depend on browser/file settings; keep the downloaded JSON.
Rebuilding the HTML does not overwrite your downloaded labels or blank CSV.

Use Beirut for annotation-rule development. The three validation locations are
already development data; this small reviewed pilot must not be reported as an
independent final test. Any final improvement claim needs separate geographic
locations and a larger verified evaluation set. OSCD binary labels do not verify
these land-cover classes or transition semantics.

After annotation we can compare context labels against RemoteCLIP context
predictions, report review coverage and confusion matrices, and inspect region
transitions separately. Unknown labels should not silently count as mistakes or
be dropped without reporting coverage. Do not compare crop predictions directly
against region-only labels as if they were the same task.
''', encoding='utf-8')
    print(OUT / 'review.html')
    print('24 pairs; no labels prefilled; source image hashes verified.')


if __name__ == '__main__':
    main()
