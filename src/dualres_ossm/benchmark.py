"""Portable benchmark runner with fixed recording roles and training recipes."""
import argparse, gc, json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .data import load_manifest, windows, sha256
from .model import DualResOSSM, seed_all

BENCHMARK_METHODS=('dualres','mambasl','patchtst','itransformer','crossformer',
                   'medformer','moderntcn','tscmamba','minirocket',
                   'mscresnet','tfn_sttf','spectral_svm')
CONTROLS=('dual_mamba','short_only','long_only','no_rotation','no_jitter')
METHODS=BENCHMARK_METHODS+CONTROLS
CLASSICAL=('minirocket','spectral_svm')

def build(method,classes,device,seed):
    if method=='dualres': return DualResOSSM(classes,seed=seed).to(device)
    if method in CONTROLS:
        from .controls import AblationOSSM, DualMamba
        model = DualMamba(classes, seed) if method=='dual_mamba' else AblationOSSM(classes,method,seed)
        return model.to(device)
    if method in ('mscresnet','tfn_sttf'):
        from .diagnosis import Classifier
        return Classifier(method,classes,device,seed)
    if method=='tscmamba':
        from .tscmamba import TSCMamba
        seed_all(seed);return TSCMamba(classes).to(device)
    from .comparators import Classifier
    return Classifier(method,classes,device,seed)

def mini_tools():
    from .upstream import root
    sys.path.insert(0,str(root()/'MiniRocket/code'))
    import minirocket
    from numba import njit,set_num_threads
    from sklearn.linear_model import RidgeClassifierCV
    @njit
    def seed_numba(s): np.random.seed(s)
    set_num_threads(4)
    return minirocket,seed_numba,RidgeClassifierCV

def write(p,o):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(o,indent=2),encoding='utf-8')
    temporary.replace(p)

def inputs(args,spec,items,device):
    x=torch.cat([windows(args.data_root,spec,q,device,
                         normalize_input=args.method!='spectral_svm') for q in items])
    y=torch.tensor([spec['records'][q['record_id']]['label'] for q in items for _ in q['starts']],device=device)
    return x,y

def fit(args,spec):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    # Preserve partial as well as completed outputs.
    if any((out/f).exists() for f in spec['folds']):raise FileExistsError('Use a fresh output directory')
    recipe=spec['training'];neural=args.method not in CLASSICAL
    device=args.device if neural else 'cpu'
    for fold,split in spec['folds'].items():
        dest=out/fold;dest.mkdir();x,y=inputs(args,spec,split['support'],device)
        meta=dict(method=args.method,seed=args.seed,manifest_sha256=sha256(args.manifest),training=recipe)
        if args.method=='spectral_svm':
            import joblib
            from .spectral_features import extract
            from sklearn.decomposition import PCA
            from sklearn.multiclass import OneVsRestClassifier
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC
            from threadpoolctl import threadpool_limits
            start=time.perf_counter()
            features=np.stack([extract(row) for row in x.numpy()])
            source_feature_seconds=time.perf_counter()-start
            model=make_pipeline(StandardScaler(),PCA(n_components=5,svd_solver='full'),
                                OneVsRestClassifier(SVC(C=100.,gamma=.5,kernel='rbf',
                                    probability=False,cache_size=64,random_state=41),n_jobs=1))
            start=time.perf_counter()
            with threadpool_limits(limits=1):
                model.fit(features,y.numpy())
            meta.update(training_seconds=time.perf_counter()-start,
                        source_feature_seconds=source_feature_seconds,
                        feature_dimensions=8,pca_dimensions=5)
            joblib.dump(model,dest/'model.joblib',compress=3)
            meta['serialized_bytes']=(dest/'model.joblib').stat().st_size
            write(dest/'training.json',meta)
            continue
        if not neural:
            rocket,seed_numba,Ridge=mini_tools();seed_numba(args.seed);np.random.seed(args.seed)
            start=time.perf_counter();features_in=x.numpy();params=rocket.fit(features_in,num_features=10000)
            features=rocket.transform(features_in,params);mean=features.mean(0,dtype=np.float64)
            scale=np.linalg.norm(features-mean,axis=0);scale[scale<1e-12]=1.
            clf=Ridge(alphas=np.logspace(-3,3,10));clf.fit((features-mean)/scale,y.numpy())
            meta.update(training_seconds=time.perf_counter()-start,features=features.shape[1],
                        learned_linear_coefficients=clf.coef_.size+clf.intercept_.size)
            with (dest/'model.pkl').open('wb') as f:pickle.dump(dict(parameters=params,mean=mean,scale=scale,classifier=clf),f)
            meta['serialized_bytes']=(dest/'model.pkl').stat().st_size
            write(dest/'training.json',meta);continue
        z=None;extra={}
        if args.method=='tscmamba':
            from .tscmamba import SourceCWT
            front=SourceCWT().fit(x.cpu().numpy())
            z=torch.as_tensor(front.transform(x.cpu().numpy()),device=device)
            extra=dict(cwt_min=front.lo,cwt_max=front.hi)
        model=build(args.method,spec['num_classes'],device,args.seed)
        opt=torch.optim.Adam(model.parameters(),lr=recipe['learning_rate'])
        schedule=torch.optim.lr_scheduler.ExponentialLR(opt,recipe['decay'])
        rng=np.random.default_rng(args.seed+1000);history=[]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        for step in range(1,recipe['updates']+1):
            model.train();order=rng.permutation(len(y));opt.zero_grad(set_to_none=True);total=[]
            for j in range(0,len(y),recipe['microbatch']):
                ix=order[j:j+recipe['microbatch']]
                logits=model(x[ix]) if z is None else model(z[ix],x[ix])
                loss=torch.nn.functional.cross_entropy(logits,y[ix])*len(ix)/len(y)
                loss.backward();total.append(loss.detach())
            value=torch.stack(total).double().sum()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not torch.isfinite(value) or not grads or not all(torch.isfinite(g).all() for g in grads):
                raise FloatingPointError('Nonfinite loss or gradients')
            opt.step();schedule.step()
            history.append(dict(step=step,loss=value.item(),lr=opt.param_groups[0]['lr']))
            if step in recipe.get('checkpoint_updates',[]):
                torch.save(dict(model=model.state_dict(),**extra),dest/f'model_{step}.pt')
            if step%25==0:print(fold,step,value.item(),flush=True)
        torch.cuda.synchronize()
        meta.update(training_seconds=time.perf_counter()-start,registered_parameters=sum(p.numel() for p in model.parameters()),
                    peak_training_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        torch.save(dict(model=model.state_dict(),**extra),dest/'model.pt')
        meta['serialized_bytes']=(dest/'model.pt').stat().st_size
        write(dest/'training.json',meta);write(dest/'history.json',history)
        del model,opt,x,y,z;gc.collect();torch.cuda.empty_cache()
    print('Training complete. Use the evaluate subcommand.')

def evaluate(args,spec,*,checkpoint_name=None,evaluation_split='evaluation',result_tag=None):
    out=Path(args.output);neural=args.method not in CLASSICAL;device=args.device if neural else 'cpu'
    extension='pt' if neural else 'joblib' if args.method=='spectral_svm' else 'pkl'
    checkpoint_name=checkpoint_name or 'model.'+extension
    result_name='results.json' if result_tag is None else f'{result_tag}.json'
    prediction_name='predictions.npz' if result_tag is None else f'predictions_{result_tag}.npz'
    for fold in spec['folds']:
        dest=out/fold;meta=json.loads((dest/'training.json').read_text())
        if meta['method']!=args.method or meta['manifest_sha256']!=sha256(args.manifest):raise ValueError('Run/manifest mismatch')
        if not (dest/checkpoint_name).exists():raise FileNotFoundError('Complete training before evaluation')
    rows=[]
    for fold,split in spec['folds'].items():
        dest=out/fold;meta=json.loads((dest/'training.json').read_text());front=None
        if neural:
            state=torch.load(dest/checkpoint_name,map_location=device,weights_only=True)
            model=build(args.method,spec['num_classes'],device,meta['seed']).eval();model.load_state_dict(state['model'])
            if args.method=='tscmamba':
                from .tscmamba import SourceCWT
                front=SourceCWT();front.lo=state['cwt_min'];front.hi=state['cwt_max']
        else:
            if args.method=='minirocket':rocket,_,_=mini_tools()
            # Load only checkpoints created by this package.
            if args.method=='spectral_svm':
                import joblib
                state=joblib.load(dest/'model.joblib')
            else:
                with (dest/'model.pkl').open('rb') as f:state=pickle.load(f)
        scores=[];labels=[];ids=[]
        with torch.inference_mode():
            for entry in split[evaluation_split]:
                x=windows(args.data_root,spec,entry,device,normalize_input=args.method!='spectral_svm')
                if neural:
                    pieces=[]
                    batch=4 if args.method in CONTROLS+('mscresnet','tfn_sttf') else spec['evaluation_batch']
                    for q in x.split(batch):
                        z=torch.as_tensor(front.transform(q.cpu().numpy()),device=device) if front else None
                        logits=model(q) if z is None else model(z,q)
                        pieces.append(logits.softmax(-1))
                    score=torch.cat(pieces).mean(0).cpu().numpy()
                elif args.method=='spectral_svm':
                    from .spectral_features import extract
                    from scipy.special import softmax
                    features=np.stack([extract(row) for row in x.numpy()])
                    score=softmax(state.decision_function(features),axis=1).mean(0)
                else:
                    features=rocket.transform(x.numpy(),state['parameters'])
                    score=state['classifier'].decision_function((features-state['mean'])/state['scale']).mean(0)
                scores.append(score);ids.append(entry['record_id']);labels.append(spec['records'][ids[-1]]['label'])
        scores=np.stack(scores);pred=scores.argmax(-1);classes=list(range(spec['num_classes']))
        row=dict(fold=fold,macro_f1=float(f1_score(labels,pred,labels=classes,average='macro',zero_division=0)),
                 accuracy=float(accuracy_score(labels,pred)),confusion=confusion_matrix(labels,pred,labels=classes).tolist())
        if neural or args.method=='spectral_svm':
            row['nll']=float(-np.log(np.maximum(scores[np.arange(len(labels)),labels],1e-12)).mean())
        rows.append(row);np.savez_compressed(dest/prediction_name,ids=ids,labels=labels,scores=scores)
        write(dest/result_name,row)
        if neural:del model;gc.collect();torch.cuda.empty_cache()
    result=dict(method=args.method,rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ('macro_f1','accuracy')})
    write(out/result_name,result);print(json.dumps(result,indent=2))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','evaluate'])
    p.add_argument('--method',required=True,choices=METHODS)
    for k in ('manifest','data-root','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,default=41);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();torch.set_num_threads(4)
    if a.method not in CLASSICAL:
        if not a.device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('Neural runs require CUDA')
        torch.cuda.set_device(a.device);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    (fit if a.stage=='train' else evaluate)(a,load_manifest(a.manifest))

if __name__=='__main__':main()
