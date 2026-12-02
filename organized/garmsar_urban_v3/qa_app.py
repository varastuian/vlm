"""Streamlit UI for grounded visual answers; works with V2 and V3 results."""
from pathlib import Path
from datetime import datetime
import json, logging
import streamlit as st
from visual_qa import answer
st.set_page_config(page_title='Garmsar visual QA',layout='wide')
st.title('Garmsar urban expansion — visual QA')
st.caption('Ask about built-up land, gain, loss, persistent gain or uncertainty. All highlights are computed from raster masks, not drawn by the VLM.')
with st.sidebar:
    data=Path(st.text_input('Annual data folder','data/garmsar/annual'))
    results=Path(st.text_input('Results folder (V2 or V3)','data/garmsar/urban_v3'))
    explain=st.text_input('Optional installed Ollama vision model','')
    router=st.text_input('Optional Ollama query router','')
    url=st.text_input('Ollama URL','http://localhost:11434')
try:
    years=json.loads((results/'report.json').read_text(encoding='utf-8'))['years']
except Exception as e:
    st.info(f'Choose a completed V2/V3 results folder containing report.json. {e}');st.stop()
a,b=st.columns(2);first=a.selectbox('From year',years,index=0);last=b.selectbox('To year',years,index=len(years)-1)
question=st.text_input('Your question','Where did Garmsar expand between 2017 and 2025?')
st.caption('Examples: Show urban growth in the north; highlight the largest expansion patch; where are uncertain areas in 2025?')
if st.button('Answer with highlighted map',type='primary'):
    out=results/'qa'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=True)
    handler=logging.FileHandler(out/'qa.log',encoding='utf-8');logger=logging.getLogger('visual_qa');logger.setLevel(logging.INFO);logger.addHandler(handler)
    try:
        with st.spinner('Computing answer from raster masks…'):
            info=answer(data,results,question,out,first,last,router or None,url,explain or None)
        st.session_state['last_answer']=(str(out),info)
    except Exception as e:
        logger.exception('QA failed');st.error(str(e));st.session_state.pop('last_answer',None)
    finally:logger.removeHandler(handler);handler.close()
if 'last_answer' in st.session_state:
    path,info=st.session_state['last_answer'];out=Path(path)
    st.subheader(info['question']);st.metric('Highlighted area (candidate)',f"{info['area_km2']:.3f} km²")
    st.image(str(out/'answer_overlay.png'),use_container_width=True);st.write(info['answer'])
    if info.get('vlm_commentary'):st.write('VLM interpretation (unverified): '+info['vlm_commentary'])
    if info.get('vlm_error'):st.warning('VLM unavailable; map and measured answer remain valid as model-derived evidence.')
    cols=st.columns(3)
    for col,name,mime in zip(cols,['answer_overlay.png','answer_mask.tif','answer.json'],['image/png','image/tiff','application/json']):
        col.download_button('Download '+name,(out/name).read_bytes(),name,mime)
