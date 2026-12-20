"""Dataset-specific raw conversion with frozen channel maps; no split generation."""
import argparse, io, json, math, zipfile
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from .data import load_manifest, sha256
from .model import WINDOW

def load_native(dataset, path, row, record_id):
    if dataset == 'mcc5':
        import pandas as pd
        return pd.read_csv(path, usecols=['gearbox_vibration_x'], dtype=np.float32)['gearbox_vibration_x'].to_numpy()
    if dataset == 'phm2009':
        with zipfile.ZipFile(path) as z, z.open(row['member']) as f:
            return np.loadtxt(f, usecols=0, dtype=np.float32)
    if dataset == 'kaist':
        with zipfile.ZipFile(path) as z:
            payload=z.read(row['member'])
        import hashlib
        if hashlib.sha256(payload).hexdigest()!=row['member_sha256']:
            raise ValueError('Unexpected archive member: '+record_id)
        signal=loadmat(io.BytesIO(payload), simplify_cells=True)['Signal']
        if abs(1/float(signal['x_values']['increment'])-25600)>1e-6:
            raise ValueError('Unexpected KAIST sampling rate')
        return np.asarray(signal['y_values']['values'])[:,0].astype(np.float64)
    if dataset == 'paderborn':
        obj=loadmat(path, simplify_cells=True)[record_id]
        channels={str(a['Name']):a for a in obj['Y']}
        channel=channels['vibration_1']
        if str(channel['Raster'])!='HostService': raise ValueError('Unexpected Paderborn raster')
        return np.asarray(channel['Data'],dtype=np.float32).reshape(-1)[:256000]
    mat=loadmat(path)
    if dataset == 'uored': return mat[row['channel']][:,0].astype(np.float64)
    return mat[row['channel']].reshape(-1).astype(np.float64)

def convert(dataset, x, row):
    if x.ndim!=1 or not np.isfinite(x).all(): raise ValueError('Invalid native vibration')
    if dataset=='paderborn': return x.astype(np.float32,copy=True)
    if dataset in ('mcc5','phm2009'):
        return resample_poly(x,row['up'],row['down']).astype(np.float32)
    fs=int(row['native_fs']);g=math.gcd(fs,64000)
    return resample_poly(x-x.mean(),64000//g,fs//g,padtype='line').astype(np.float32)

def locate(root, filename):
    matches=[p for p in root.rglob(filename) if p.is_file()]
    if len(matches)!=1: raise ValueError(f'Expected one {filename}, found {len(matches)} under raw root')
    return matches[0]

def recording_requirements(spec):
    """Collect the longest required sample span across all supported fold roles."""
    needed = {}
    for fold in spec['folds'].values():
        for role in ('support', 'evaluation', 'validation', 'within', 'cross'):
            for entry in fold.get(role, []):
                record_id = entry['record_id']
                samples = max(entry['starts']) + WINDOW
                needed[record_id] = max(needed.get(record_id, 0), samples)
    return needed

def main():
    p=argparse.ArgumentParser()
    for a in ('manifest','raw-map','raw-root','output'): p.add_argument('--'+a,required=True)
    a=p.parse_args();spec=load_manifest(a.manifest)
    mapping=json.loads(Path(a.raw_map).read_text());ds=spec['dataset']
    if mapping['dataset']!=ds: raise ValueError('Dataset/map mismatch')
    root=Path(a.raw_root).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    logpath=out/(ds+'_preparation.json')
    report=json.loads(logpath.read_text()) if logpath.exists() else {'dataset':ds,'records':{}}
    needed=recording_requirements(spec)
    checked={}
    for rid in sorted(needed):
        rec=spec['records'][rid];row=mapping['records'][rid];dest=(out/rec['file']).resolve()
        if not dest.is_relative_to(out): raise ValueError('Output escapes data directory')
        if dest.exists():
            old=report['records'].get(rid)
            if not old or sha256(dest)!=old['prepared_sha256']: raise FileExistsError('Unverified existing output: '+str(dest))
            prepared = np.load(dest, mmap_mode='r', allow_pickle=False)
            if prepared.ndim != 1:
                raise ValueError('Invalid prepared shape: ' + rid)
            if len(prepared) < needed[rid]:
                raise ValueError('Recording too short: ' + rid)
            del prepared
            continue
        path=locate(root,row['source_file'])
        if path not in checked: checked[path]=sha256(path)
        if row.get('source_sha256') and checked[path]!=row['source_sha256']: raise ValueError('Source checksum mismatch: '+rid)
        x=load_native(ds,path,row,rid);y=convert(ds,x,row)
        if len(y)<needed[rid]: raise ValueError('Recording too short: '+rid)
        dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,y,allow_pickle=False)
        report['records'][rid]={'source_sha256':checked[path],'prepared_sha256':sha256(dest),'samples':len(y)}
        logpath.write_text(json.dumps(report,indent=2));print(rid, len(y),flush=True)

if __name__=='__main__': main()
