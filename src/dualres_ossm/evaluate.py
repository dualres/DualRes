import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .model import DualResOSSM
from .data import load_manifest, windows, sha256


def main():
    p=argparse.ArgumentParser()
    for name in ['manifest','data-root','output']:p.add_argument('--'+name, required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args();spec=load_manifest(a.manifest);out=Path(a.output)
    if not a.device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA evaluation required')
    torch.cuda.set_device(a.device);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for fold in spec['folds']:
        if not (out/fold/'model.pt').exists():raise FileNotFoundError('Complete all source folds before evaluation')
    results=[]
    for fold,split in spec['folds'].items():
        checkpoint=torch.load(out/fold/'model.pt',map_location=a.device,weights_only=True)
        if checkpoint['manifest_sha256']!=sha256(a.manifest):raise ValueError('Checkpoint/manifest mismatch')
        model=DualResOSSM(spec['num_classes'],seed=checkpoint['seed']).to(a.device).eval()
        model.load_state_dict(checkpoint['model']);probs=[];labels=[];ids=[]
        with torch.inference_mode():
            for item in split['evaluation']:
                x=windows(a.data_root,spec,item,a.device)
                probs.append(torch.cat([model(q).softmax(-1) for q in x.split(spec.get('evaluation_batch',4))]).mean(0).cpu().numpy())
                labels.append(spec['records'][item['record_id']]['label']);ids.append(item['record_id'])
        probs=np.stack(probs);pred=probs.argmax(1);classes=list(range(spec['num_classes']))
        row={'fold':fold,'macro_f1':f1_score(labels,pred,labels=classes,average='macro',zero_division=0),
             'accuracy':accuracy_score(labels,pred),'confusion':confusion_matrix(labels,pred,labels=classes).tolist()}
        results.append(row);np.savez_compressed(out/fold/'predictions.npz',ids=ids,labels=labels,probabilities=probs)
    report={'status':'complete','rows':results,**{m:float(np.mean([r[m] for r in results])) for m in ['macro_f1','accuracy']}}
    (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
