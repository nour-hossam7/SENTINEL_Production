"""Optional local preflight: python validate_setup.py D:\\Dataset\\CITIC"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from citic_core import inspect_dataset, safe_video_info, read_gt

print('SENTINEL CITIC environment check')
for name in ('cv2','numpy','pandas','streamlit','ultralytics','torch','torchvision','plotly'):
    try:
        module=__import__(name)
        print(f'  [OK] {name}: {getattr(module,"__version__","installed")}')
    except Exception as e:
        print(f'  [MISSING] {name}: {e}')
try:
    import torch
    print('  GPU available (PyTorch CUDA):',torch.cuda.is_available())
except Exception:pass
if len(sys.argv)>1:
    try:
        data=inspect_dataset(sys.argv[1])
        print('Dataset:',data['root'])
        for capture,entry in data['captures'].items():
            print(capture,'cameras:',list(entry['videos']))
            print('  video seconds:',{k:round(safe_video_info(v)['duration'],1) for k,v in entry['videos'].items()})
            print('  GT positions:',len(read_gt(entry['gt'])))
    except Exception as e:print('DATASET ERROR:',e)
else:
    print('Add your extracted dataset folder as the first command-line argument to verify videos.')
