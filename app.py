"""SENTINEL | CITIC Offline Video Intelligence Laboratory.
Start with: streamlit run app.py
"""
from __future__ import annotations
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from citic_core import (CAMERAS, Settings, inspect_dataset, read_gt, safe_video_info,
                         run_analysis, load_run, zip_run)
from video_processing import assess_health_freshness

st.set_page_config(page_title='SENTINEL V1 | CITIC',page_icon='🛡️',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container{padding-top:1.3rem;max-width:1650px}
[data-testid="stMetricValue"]{font-size:1.55rem}
.small-note{font-size:.88rem;opacity:.80}
</style>''',unsafe_allow_html=True)

PROJECT_ROOT=Path(__file__).resolve().parent
RUNS=PROJECT_ROOT/'runs';RUNS.mkdir(exist_ok=True)
DATA_DEFAULT=os.getenv('CITIC_DATASET_PATH',str(PROJECT_ROOT/'data'/'CITIC'))
CUSTOM_DATA=PROJECT_ROOT/'data'/'CUSTOM'


def dataframe(rows,empty='No records for this view.'):
    if not rows: st.info(empty)
    else: st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)


def saved_reviews(path:Path):
    if not path.exists():return {}
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def save_reviews(path:Path,data:dict):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')


def load_sample(path:str,sec:float,obs=None,source=False):
    if sec<0:return None
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): return None
    try:
        info_fps=cap.get(cv2.CAP_PROP_FPS) or 25
        cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(round(sec*info_fps))))
        ok,frame=cap.read()
        if not ok:return None
        if obs:
            for o in obs:
                x1,y1,x2,y2=o['box']
                cv2.rectangle(frame,(x1,y1),(x2,y2),(40,220,100),2)
                label=f"{o.get('global_id','?')} / L{o['local_id']}"
                cv2.putText(frame,label,(x1,max(20,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,230,255),2)
        # downscale for memory + UI
        h,w=frame.shape[:2]
        if w>1050:frame=cv2.resize(frame,(1050,round(h*1050/w)))
        return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    finally:cap.release()


st.sidebar.title('🛡️ SENTINEL CITIC')
st.sidebar.caption('Offline multi-camera analytics | Dataset edition')
if '_switch_dataset_to' in st.session_state:
    st.session_state.dataset_path=st.session_state.pop('_switch_dataset_to')
root=st.sidebar.text_input('CITIC videos dataset folder',value=st.session_state.get('dataset_root_override',DATA_DEFAULT),key='dataset_path',
           help='Paste full Windows folder path to the extracted 763 MB Zenodo dataset. Do not select the GitHub source folder.')
with st.sidebar.expander('📤 Upload your own camera MP4s (optional)'):
    st.caption('The three included CITIC recordings are already loaded. Only use upload for other authorized videos. Files selected together are assumed to share a recording time base.')
    uploads=st.file_uploader('2–5 camera recordings',type=['mp4','avi','mov','mkv'],accept_multiple_files=True)
    if st.button('Import uploaded videos',disabled=not uploads):
        import re
        target=CUSTOM_DATA/'capture_custom';target.mkdir(parents=True,exist_ok=True)
        if len(uploads)>5:st.error('Import up to five cameras at a time.')
        else:
            for f in target.iterdir():
                if f.is_file() and f.suffix.lower() in ('.mp4','.avi','.mov','.mkv'):f.unlink()
            for i,f in enumerate(uploads,1):
                name=re.sub(r'[^a-zA-Z0-9_-]','_',Path(f.name).stem)[:40] or f'Camera{i}'
                dest=target/f'{name}{Path(f.name).suffix.lower()}'
                with open(dest,'wb') as out:
                    while chunk:=f.read(4*1024*1024):out.write(chunk)
            st.session_state.dataset_root_override=str(CUSTOM_DATA)
            st.session_state._switch_dataset_to=str(CUSTOM_DATA)
            st.cache_data.clear()
            st.rerun()
    if st.button('Use bundled CITIC recordings'):
        st.session_state.dataset_root_override=DATA_DEFAULT
        st.session_state._switch_dataset_to=DATA_DEFAULT
        st.rerun()

@st.cache_data(show_spinner=False)
def dataset_catalog(path):return inspect_dataset(path)

try:
    catalog=dataset_catalog(root)
    st.sidebar.success('Dataset located')
except Exception as e:
    catalog=None
    st.sidebar.error('Dataset not ready')
    st.title('SENTINEL | Multi-Camera Intelligence')
    st.warning(str(e))
    st.markdown('''### Start here
1. Download the **763.4 MB** Zenodo release, not GitHub “Code → Download ZIP”.
2. Extract it. You must see folders such as `capture1/HallWide.mp4`, `capture1/PC.mp4`, `capture1/PF.mp4`.
3. Enter that extracted directory in the **left sidebar**.
4. Run a controlled analysis. YOLO weights must exist locally under `models/`; missing detector weights are not downloaded automatically.

[Dataset archive on Zenodo](https://zenodo.org/records/17512043) · [Official dataset information](https://github.com/GTEC-UDC/citic-mtmc-dataset)

This app **does not automatically use ground-truth IDs as AI predictions**. Dataset position ground truth is an independent reference, not camera bounding-box annotations.''')
    st.stop()

captures=list(catalog['captures'])
capture=st.sidebar.selectbox('Capture / recording session',captures)
videos=catalog['captures'][capture]['videos']
selected=st.sidebar.multiselect('Cameras to process',list(videos),
                default=[c for c in ('HallWide','PF','PC') if c in videos][:3])
if not selected:st.sidebar.warning('Select a camera.')

st.sidebar.divider()
st.sidebar.markdown('**Analysis settings**')
model_dir=Path(__file__).resolve().parent/'models'
available_models=sorted(str(p.relative_to(Path(__file__).resolve().parent)) for p in model_dir.glob('*.pt')) if model_dir.exists() else []
model=st.sidebar.selectbox('Detector model',available_models or ['models/yolo11n.pt'],index=0,
                           help='Only locally installed model weights are listed; missing weights are not downloaded automatically.')
device=st.sidebar.selectbox('Inference device',['auto','cpu','0'],index=0,
                            help="Use 0 for NVIDIA GPU if PyTorch CUDA is installed; auto lets Ultralytics choose.")
col_s,col_d=st.sidebar.columns(2)
start=float(col_s.number_input('Start (s)',min_value=0.,value=35.,step=5.))
duration=float(col_d.number_input('Length (s)',min_value=2.,max_value=3600.,value=40.,step=5.))
stride=int(st.sidebar.slider('Process every Nth frame',min_value=1,max_value=15,value=5,
                              help='Higher N means faster but lower temporal detail.'))
conf=float(st.sidebar.slider('YOLO confidence',.10,.90,.25,.05))
iou=float(st.sidebar.slider('YOLO NMS IoU',.10,.90,.70,.05))
min_sim=float(st.sidebar.slider('Minimum appearance similarity',.40,.95,.68,.01))
max_gap=float(st.sidebar.slider('Maximum cross-camera gap (s)',1,120,25))

st.sidebar.caption('Global IDs are similarity-based hypotheses, not verified personal identities. The default ResNet18 downloads ImageNet weights on first use.')

st.title('🛡️ SENTINEL Version 1 | Multi-Camera Security Intelligence')
st.info('Three original CITIC capture1 videos are bundled: HallWide (hall), PF (passage), PC (passage). No video upload is required for your first run. YOLO weights are loaded from the local models folder.')
st.caption('Controlled, offline research workflow for CITIC-MTMC. Anonymous global track hypotheses, event evidence, and reference route analysis.')
tabs=st.tabs(['📡 Dataset & Cameras','⚙️ Run AI','🎥 Video Monitor','🔗 Cross-Camera Journeys','🚨 Events & Review','🗺️ Ground Truth','📊 Reports & Evaluation','📷 Live Camera Bridge'])

run_options=sorted([p for p in RUNS.iterdir() if p.is_dir() and (p/'summary.json').exists()],reverse=True)
if 'active_run' not in st.session_state and run_options: st.session_state.active_run=str(run_options[0])
run_path=Path(st.session_state['active_run']) if st.session_state.get('active_run') else None
run=None
if run_path is not None:
    try:
        run=load_run(run_path)
        if run['summary']['capture']!=capture:run=None
    except Exception:run=None

with tabs[0]:
    st.subheader('Available recordings')
    cols=st.columns(4)
    cols[0].metric('Capture sessions',len(catalog['captures']))
    cols[1].metric('Cameras in this capture',len(videos))
    cols[2].metric('Selected for inference',len(selected))
    cols[3].metric('Has reference trajectories','Yes' if catalog['captures'][capture]['gt'] else 'No')
    rows=[]
    for name,path in videos.items():
        try:info=safe_video_info(path)
        except Exception as e:info={'duration':0,'fps':0,'width':0,'height':0}
        rows.append({'Camera':name,'Duration (s)':round(info['duration'],1),
                     'FPS':round(info['fps'],2),'Resolution':f"{info['width']}x{info['height']}",
                     'Selected':name in selected,'Source file':Path(path).name})
    dataframe(rows)
    st.markdown('**Selected source frames (before AI)**')
    if selected:
        preview_at=st.slider('Preview original recording at (seconds)',0.,
                             max(1.,max(safe_video_info(videos[c])['duration'] for c in selected)-.05),
                             min(3.,max(1.,min(safe_video_info(videos[c])['duration'] for c in selected)-.05)),step=.5)
        for block in range(0,len(selected),3):
            grid=st.columns(3)
            for slot,name in enumerate(selected[block:block+3]):
                img=load_sample(videos[name],preview_at)
                if img is not None:grid[slot].image(img,caption=name,use_container_width=True)
                else:grid[slot].warning(f'{name}: no frame at {preview_at:.1f}s')

with tabs[1]:
    st.subheader('Analyze the three included videos with YOLO + ByteTrack')
    st.write('Real inference is performed when you press **Run analysis**. Video, frame detections, tracklets, global candidate associations and events are exported locally.')
    c1,c2,c3=st.columns(3)
    crowd=int(c1.number_input('Crowd / occupancy threshold',min_value=1,max_value=50,value=5))
    min_samples=int(c2.number_input('Minimum detections per local track',min_value=2,max_value=30,value=3))
    match_score=float(c3.slider('Minimum association score',.40,.98,.67,.01))
    st.markdown('**Camera topology** (optional). Restrict plausible handoffs to explicitly allowed directional pairs.')
    topology_on=st.checkbox('Use manually approved topology edges',value=False)
    all_edges=[f'{a} → {b}' for a in selected for b in selected if a!=b]
    chosen_edges=st.multiselect('Allowed transitions',all_edges,default=[],disabled=not topology_on,
                                help='Only configure actual adjacent/authorized paths; there is no guessed site topology.')
    if topology_on and not chosen_edges:st.warning('Topology enabled but no edges chosen; select transitions before running.')
    edges=[e.split(' → ') for e in chosen_edges] if topology_on else None
    st.markdown('**Zone dwell alerts** (optional, image-normalized rectangle; coordinates from 0 to 1)')
    use_zone=st.checkbox('Enable a rectangular training zone',value=False)
    zones=[]
    if use_zone and selected:
        zcam=st.selectbox('Zone camera',selected)
        zname=st.text_input('Zone label','Training Zone')
        za,zb,zc,zd=st.columns(4)
        zx1=za.number_input('Left',0.,1.,.25,.05)
        zy1=zb.number_input('Top',0.,1.,.25,.05)
        zx2=zc.number_input('Right',0.,1.,.75,.05)
        zy2=zd.number_input('Bottom',0.,1.,.75,.05)
        dwell=st.number_input('Dwell time (s)',.5,30.,2.,.5)
        if zx1<zx2 and zy1<zy2:
            zones=[{'camera':zcam,'name':zname,'xyxy':[zx1,zy1,zx2,zy2],'dwell_sec':float(dwell)}]
        else:st.error('Zone must have left < right and top < bottom.')
    st.markdown('**Camera time alignment**')
    adjust_offsets=st.checkbox('Set verified per-camera clock offsets',value=False,
        help='Use these only after checking the dataset timesyncs.csv or known synchronization.')
    offsets={}
    if adjust_offsets:
        cols=st.columns(min(5,max(1,len(selected))))
        for i,name in enumerate(selected):
            offsets[name]=float(cols[i%len(cols)].number_input(f'{name} offset (s)',-3600.,3600.,0.,.04,key=f'off_{name}'))
    st.markdown('**Appearance extractor**')
    appearance_choice=st.radio('Appearance matching model', ['Pretrained ResNet18 (ImageNet, not person Re-ID)', 'Fast HSV clothing baseline','Trained Person Re-ID ONNX (requires weights)'],index=1, horizontal=False)
    appearance_backend='onnx' if appearance_choice.startswith('Trained') else 'hsv' if appearance_choice.startswith('Fast') else 'resnet18'
    if appearance_backend=='resnet18':st.caption('Uses pretrained deep visual features, but ImageNet training is NOT person Re-ID training. Download required on first run.')
    onnx=st.text_input('Person Re-ID ONNX model path', '', disabled=appearance_backend!='onnx',
        help='Requires compatible NCHW image-input embedding model with known preprocessing; pip install onnxruntime.')
    st.markdown('**Spatial calibration** (optional, validated homography JSON per camera)')
    cal=st.text_input('Image → world homography file (leave blank if unknown)','',
        help='The CITIC Node*.json files are not automatically presumed to be 3×3 homographies. Supply validated image-to-floor matrices only.')
    if cal:st.caption('Expected JSON: {"HallWide": [[a,b,c],[d,e,f],[g,h,i]], "PF": ...}.')
    st.markdown('**Version 1: Verified room/door rules**')
    site_file=st.text_input('Site topology JSON (optional; camera names must match)', '',
         help='Only enter a verified on-site floor layout. See configs/site_example.json for format; it uses placeholder CAM_01 names and is not CITIC topology.')
    max_idle=st.number_input('Split reused local ID after disappearance (seconds)',min_value=.5,max_value=30.,value=3.,step=.5)
    st.caption('A configured site overrides manual topology edges and enables review-only room transition alerts. Cross-camera overlap is rejected unless explicitly configured as overlapping views.')
    if st.button('🚀 Run analysis on selected cameras',type='primary',disabled=not selected or (topology_on and not edges) or (use_zone and not zones)):
        settings=Settings(model=model,conf=conf,iou=iou,imgsz=640,stride=stride,start_sec=start,
           duration_sec=duration,device=device,min_track_samples=min_samples,
           match_appearance_min=min_sim,match_score_min=match_score,max_gap_sec=max_gap,
           allowed_edges=edges,zones=zones,crowd_threshold=crowd,calibration_file=cal or None,reid_onnx=onnx or None,camera_offsets=offsets,appearance_backend=appearance_backend,
           max_track_idle_sec=max_idle,site_config_path=site_file or None)
        progress_bar=st.progress(0.,text='Preparing tracker...')
        try:
            with st.spinner('Loading local YOLO weights / analyzing recordings...'):
                output=run_analysis(catalog['root'],capture,selected,settings,RUNS,
                    progress=lambda val,msg: progress_bar.progress(min(1.,max(0.,val)),text=msg))
            st.session_state['active_run']=str(output)
            st.success(f'Analysis completed. Local results: {output}')
            st.balloons()
            st.rerun()
        except Exception as e:
            st.error(f'Analysis stopped: {e}')
            st.info('Check CUDA/Ultralytics/PyTorch installation, free space, local model weights and video paths. An interrupted run is not reported as successful.')
    if run_options:
        st.markdown('**Open a previous analysis**')
        chosen=st.selectbox('Saved run',run_options,format_func=lambda x:x.name,
           index=next((i for i,p in enumerate(run_options) if str(p)==str(st.session_state.get('active_run'))),0))
        if st.button('Open selected analysis'):
            st.session_state['active_run']=str(chosen);st.rerun()

with tabs[2]:
    st.subheader('Synchronized recorded-video inspection')
    if run:
        st.caption('Global IDs shown below are provisional hypotheses from independent AI detections; not identities verified against camera GT.')
        summary=run['summary'];cams=summary['cameras']
        max_t=max((o['time'] for o in run['observations']),default=0.)
        min_t=min((o['time'] for o in run['observations']),default=0.)
        monitor_t=st.slider('Timeline position (seconds)',min_t,max(max_t,min_t+1.),min_t,step=.2)
        st.write('**Synchronized frames with hypothesized global IDs**')
        for start_idx in range(0,len(cams),3):
            cols=st.columns(3)
            for j,camera in enumerate(cams[start_idx:start_idx+3]):
                source=videos.get(camera)
                if source is None:
                    cols[j].info(f'{camera}: unavailable in selected capture');continue
                relevant=[o for o in run['observations'] if o['camera']==camera and abs(o['time']-monitor_t)<=max(.22,summary['settings']['stride']/25.)]
                if relevant:
                    nearest=min(abs(o['time']-monitor_t) for o in relevant)
                    relevant=[o for o in relevant if abs(o['time']-monitor_t)<=nearest+0.001]
                offset=float((summary['settings'].get('camera_offsets') or {}).get(camera,0.))
                preview=load_sample(source,monitor_t-offset,relevant)
                if preview is not None:cols[j].image(preview,caption=f'{camera} | synced t={monitor_t:.1f}s',use_container_width=True)
                else:cols[j].warning(f'No frame: {camera}')
        st.divider()
        st.subheader('Three-camera synchronized output with estimated Global IDs')
        montage=run['path']/'multi_camera_monitor.mp4'
        if montage.exists():
            st.video(str(montage))
            st.caption('All camera panels use the same timestamp window. Global IDs are AI estimates, NOT confirmed identities.')
        else: st.info('Montage becomes available after analyzing 2+ cameras.')
        st.write('**Global-ID annotated camera outputs**')
        for cc in cams:
            video=run['path']/'videos_global'/f'{cc}.mp4'
            if video.exists():
                with st.expander(f'▶️ {cc} — estimated Global IDs'):
                    st.video(str(video))
        st.divider()
        st.write('**Recorded annotated outputs (local track IDs)**')
        picked=st.selectbox('Open annotated camera recording',cams)
        annotated=run['path']/'videos'/f'{picked}.mp4'
        if annotated.exists():st.video(str(annotated))
        else:st.warning('Annotated MP4 not found for this camera.')
        st.caption('The original annotated video uses local IDs; the montage and global output videos show post-hoc estimated Global IDs.')
    else:st.info('Run an analysis, or open a saved run of this capture first.')

with tabs[3]:
    st.subheader('Cross-camera anonymous track hypotheses')
    if run:
        tracks=run['tracklets'];candidates=run['candidates']
        c1,c2,c3,c4=st.columns(4)
        c1.metric('Local tracklets',len(tracks))
        c2.metric('Proposed global groups',run['summary']['statistics']['global_tracks'])
        c3.metric('Linked hypotheses',sum(c['status'] in ('linked','linked_existing') for c in candidates))
        c4.metric('Ambiguous candidate pairs',sum(c['status']=='ambiguous' for c in candidates))
        st.caption(f"Appearance backend: {run['summary'].get('appearance_backend', 'unknown')}. Score is heuristic; a global ID does **not** establish real-world identity.")
        groups=sorted({t['global_id'] for t in tracks})
        if groups:
            chosen_gid=st.selectbox('Select proposed global track',groups)
            chain=sorted([t for t in tracks if t['global_id']==chosen_gid],key=lambda v:v['start'])
            dataframe([{'Camera':t['camera'],'Local ID':t['local_id'],'Seen from (s)':t['start'],
                       'Seen until (s)':t['end'],'Samples':t['samples'],
                       'Detection mean confidence':t['mean_conf']} for t in chain])
            fig=go.Figure()
            for row in chain:
                fig.add_trace(go.Scatter(x=[row['start'],row['end']],y=[row['camera']]*2,
                    mode='lines+markers',name=row['key'],line={'width':9},
                    hovertemplate=f"{row['key']}: %{{x:.1f}} s<extra></extra>"))
            fig.update_layout(title=f'{chosen_gid} | observed time ranges',xaxis_title='Recording time (s)',
                              yaxis_title='Camera',height=340)
            st.plotly_chart(fig,use_container_width=True)
            st.write('**Video evidence (recorded camera clip)**')
            if chain:
                ct=st.selectbox('See associated camera clip',[t['key'] for t in chain])
                t=next(t for t in chain if t['key']==ct)
                vid=run['path']/'videos'/f"{t['camera']}.mp4"
                if vid.exists():st.video(str(vid))
                st.caption(f"Local sighting {t['key']} | approx original timestamp {t['start']} s. The annotated clip is downsampled, so playback time is relative to the analyzed window.")
        st.markdown('**Possible next cameras (topology suggestions, not predictions of intent)**')
        dataframe(run.get('predictions',[]), 'No verified site map supplied, so next camera suggestions are disabled.')
        st.markdown('**All candidate decisions**')
        dataframe(candidates,empty='No cross-camera candidates satisfied the evaluation window. Try a longer recording interval; do not force artificial matches.')
    else:st.info('No saved AI analysis for this capture yet.')

with tabs[4]:
    st.subheader('Event records & human review')
    if run:
        events=run['events'];reviews_path=run['path']/'reviews.json'
        reviews=saved_reviews(reviews_path)
        st.markdown('**Event rules:** observed occupancy threshold, rectangular demo-zone dwell, and review-only camera/room transitions when a verified site JSON is configured.')
        dataframe(events,empty='No events fired under the selected thresholds.')
        if events:
            event_id=st.selectbox('Event to acknowledge',list(range(len(events))),
                 format_func=lambda idx:f"{idx+1} | {events[idx]['camera']} | {events[idx]['description']}")
            current=reviews.get('events',{}).get(str(event_id),'pending')
            choice=st.radio('Operator event decision',['pending','acknowledged','false_alert'],
                            index=['pending','acknowledged','false_alert'].index(current),horizontal=True)
            if st.button('Save event review'):
                reviews.setdefault('events',{})[str(event_id)]=choice;save_reviews(reviews_path,reviews);st.success('Saved locally')
        st.divider()
        st.markdown('**Verify or reject cross-camera candidate links by reviewing the evidence.**')
        links=[c for c in run['candidates'] if c['eligible'] or c['status'] in ('linked','linked_existing','ambiguous')]
        if links:
            labels=[f"{v['source']} → {v['target']} | score {v['score']:.2f} | {v['status']}" for v in links]
            choice_idx=st.selectbox('Candidate',range(len(links)),format_func=lambda i:labels[i])
            link=links[choice_idx];link_id=f"{link['source']}|{link['target']}"
            cols=st.columns(2)
            for col,key in zip(cols,(link['source'],link['target'])):
                t=next((x for x in run['tracklets'] if x['key']==key),None)
                if t:
                    thumb=run['path']/t.get('thumbnail','')
                    if thumb.exists():col.image(str(thumb),caption=f'{key}: anonymized torso sample',width=210)
                    col.caption(f"Seen {t['start']:.1f}–{t['end']:.1f} seconds")
                    video=run['path']/'videos'/f"{t['camera']}.mp4"
                    if video.exists():col.video(str(video))
            prev=reviews.get('links',{}).get(link_id,'unreviewed')
            options=['unreviewed','same_person','different_people','uncertain']
            judgement=st.radio('Your verification',options,index=options.index(prev) if prev in options else 0,horizontal=True)
            if st.button('Save verification'):
                reviews.setdefault('links',{})[link_id]=judgement
                save_reviews(reviews_path,reviews);st.success('Verification saved locally')
            st.caption('“Same person” is a manual review label, not automatically inferred ground truth.')
        else:st.info('No cross-camera candidates to review. Increase analyzed duration or tune conservative thresholds.')
    else:st.info('Analyze recordings first.')

with tabs[5]:
    st.subheader('Independent CITIC floor-position reference')
    gt_file=catalog['captures'][capture]['gt']
    st.caption('**Important:** CITIC MOT15 files provide (frame, identity, world x/y/z); image bounding boxes are -1. The lines below are supplied reference trajectories, NOT AI predictions.')
    if gt_file:
        @st.cache_data(show_spinner=False)
        def cached_gt(path):return read_gt(path)
        gt=cached_gt(gt_file)
        if gt:
            gtdf=pd.DataFrame(gt)
            keys=sorted(gtdf['person_id'].unique().tolist())
            c1,c2,c3=st.columns(3)
            c1.metric('GT recorded positions',len(gtdf))
            c2.metric('GT person IDs',len(keys))
            c3.metric('GT frame span',f"{gtdf['frame'].min()}–{gtdf['frame'].max()}")
            chosen_ids=st.multiselect('Reference GT people',keys,default=keys[:min(len(keys),6)])
            if chosen_ids:
                chosen=gtdf[gtdf.person_id.isin(chosen_ids)].sort_values(['person_id','frame'])
                fig=px.line(chosen,x='x',y='y',color='person_id',hover_data=['frame','time'],
                            title='Reference real-world trajectories (native dataset coordinates)')
                fig.update_layout(yaxis_scaleanchor='x',height=550)
                st.plotly_chart(fig,use_container_width=True)
                st.write('Reference path records (sample)');st.dataframe(chosen.head(200),use_container_width=True)
            st.info('No automatic MTMC IDF1 can be computed from these world points alone: camera image bounding boxes and a validated association/evaluation pipeline are missing.')
        else:st.warning('GT file has no valid rows.')
    else:st.warning('No GT file was found for this capture.')
    st.divider()
    st.markdown('**Building floor plan**')
    if catalog['map']:
        st.image(catalog['map'],caption='Official floor map as a standalone reference. No unvalidated coordinate overlay.',use_container_width=False)
    else:st.info('No map PNG in selected dataset directory.')

with tabs[6]:
    st.subheader('Reproducible results and methodological limits')
    if run:
        info=run['summary'];stats=info['statistics']
        cols=st.columns(5)
        cols[0].metric('Processed frames',sum(c['frames_processed'] for c in info['camera_stats']))
        cols[1].metric('Observations',stats['observations'])
        cols[2].metric('Tracklets',stats['tracklets'])
        cols[3].metric('Linked candidates',stats['linked_pairs'])
        cols[4].metric('Events',stats['events'])
        dataframe(info['camera_stats'])
        st.markdown('**Dataset-level occupancy over recording time**')
        f=run['path']/'occupancy.csv'
        if f.exists():
            occupancy=pd.read_csv(f)
            if not occupancy.empty:
                fig=px.line(occupancy,x='time',y='count',color='camera',title='Locally tracked people, per camera')
                st.plotly_chart(fig,use_container_width=True)
        st.markdown('**Human-reviewed association accuracy, not machine ground truth accuracy**')
        reviews=saved_reviews(run['path']/'reviews.json')
        values=list(reviews.get('links',{}).values())
        accepted=sum(v=='same_person' for v in values)
        rejected=sum(v=='different_people' for v in values)
        reviewed=accepted+rejected
        if reviewed:st.metric('Positive fraction among reviewed candidate links',f'{accepted/reviewed*100:.1f}%',help='Positive fraction of reviewed candidate links, NOT comprehensive Re-ID accuracy/recall/IDF1. Reviewer selection may be biased.')
        else:st.info('Verify candidate links in Events & Review before reporting reviewer agreement.')
        st.markdown('**Scientific and operational limitations**')
        for limitation in info['limitations']:st.write('• '+limitation)
        z1,z2=st.columns(2)
        z1.download_button('⬇️ Export analytics, logs and selected evidence (ZIP)',data=zip_run(run['path'],False),
                           file_name=run['path'].name+'_evidence.zip',mime='application/zip')
        z2.download_button('⬇️ Export full run with annotated MP4s (ZIP)',data=zip_run(run['path'],True),
                           file_name=run['path'].name+'_full.zip',mime='application/zip')
        st.caption(f"Files saved locally in: {run['path']}")
    else:st.info('Run an analysis to generate a repeatable report. This panel never fabricates accuracy values.')
    st.markdown('**Project scope:** offline dataset evaluator plus a separate local RTSP bridge prototype. No certified VMS/SIEM integration, authentication, authorization enforcement, or hardened security operations.')


with tabs[7]:
    st.subheader('SENTINEL V1 | Camera connectivity (local bridge)')
    st.write('An external bridge can read live RTSP streams once you enter real camera URLs and confirm a site layout. Run it from Windows PowerShell or START_LIVE_WINDOWS.bat; this dashboard only reads local saved status.')
    st.code("""# In PowerShell, configure URLs in your local environment (never share passwords):
$env:SENTINEL_CAM_01_URL='rtsp://username:password@192.168.1.10:554/stream1'
$env:SENTINEL_CAM_02_URL='rtsp://username:password@192.168.1.11:554/stream1'
$env:SENTINEL_CAM_03_URL='rtsp://username:password@192.168.1.12:554/stream1'
python live_bridge.py --config configs/live_cameras.example.json
""",language='powershell')
    st.warning('The sample IPs and credentials above are placeholders. Keep RTSP endpoints on a trusted local network, do not expose them to the internet, and use authorized cameras only. This bridge has no built-in authentication or TLS web service.')
    st.caption('Important: example site cameras/rooms and transition times are invented solely as a format example. Replace them with a verified real floor map before enabling room alerts.')
    output=PROJECT_ROOT/'live_output'/'bridge_status.json'
    if output.exists():
        try:
            status=json.loads(output.read_text(encoding='utf-8'))
            freshness=assess_health_freshness(status)
            if freshness['stale']:
                age_text=f"{freshness['age_seconds']:.1f}s old" if freshness['age_seconds'] is not None else "timestamp unavailable"
                st.error(f"STALE camera health snapshot ({age_text}; TTL {freshness['ttl_seconds']:.1f}s). Verify that live_bridge.py is running.")
            else:
                st.success(f"Bridge health snapshot is fresh ({freshness['age_seconds']:.1f}s old; TTL {freshness['ttl_seconds']:.1f}s).")
            if status.get('run_partial'):
                st.warning('Partial run flagged: one or more cameras experienced errors, outages, or worker restarts.')
            st.metric('Processed frames',status.get('processed_frames',0))
            dataframe([{'Camera':cam,**values} for cam,values in status.get('cameras',{}).items()])
            st.caption('All global IDs are provisional within the live rolling window, not persistent verified identities.')
            dataframe(status.get('recent_events',[]),'No camera-to-room events in the latest status snapshot.')
            st.markdown('**Possible next cameras**')
            dataframe(status.get('possible_next_cameras',[]),'No site-based camera predictions available.')
            previews=PROJECT_ROOT/'live_output'/'previews'
            if previews.exists():
                for camera in status.get('cameras',{}):
                    img=previews/f'{camera}.jpg'
                    if img.exists():st.image(str(img),caption=f'{camera} - local preview (last saved)',width=360)
            if st.button('Refresh local bridge status'):st.rerun()
        except (OSError, ValueError) as e:st.error(f'Cannot read camera bridge status: {e}')
    else:
        st.info('No live status on disk yet. Once you launch the bridge it writes live_output/bridge_status.json and a local SQLite event log.')

st.divider()
st.caption('CITIC-MTMC: GTEC-UDC. Dataset licensed CC BY-NC-SA 4.0 (non-commercial, attribution, share alike). Source code from dataset separately licensed MIT. Review rights and organizational approval before any deployment.')
