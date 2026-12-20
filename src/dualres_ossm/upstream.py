"""Pinned external author sources. One comparator per Python process."""
import argparse, importlib, json, os, subprocess, sys
from pathlib import Path

def root():
    if 'DUALRES_UPSTREAMS' not in os.environ:
        raise RuntimeError('Set DUALRES_UPSTREAMS to the directory created by dualres-fetch')
    return Path(os.environ['DUALRES_UPSTREAMS']).resolve()

_active=None
def author(name,module):
    global _active
    if _active is not None and _active!=name:
        raise RuntimeError('Use a fresh Python process for each upstream repository')
    if _active is None:
        path=root()/name
        if name=='ModernTCN':path=path/'ModernTCN-classification'
        if not path.is_dir():raise FileNotFoundError(path)
        for key in list(sys.modules):
            if key.split('.')[0] in ('models','Models','layers','utils'): del sys.modules[key]
        sys.path.insert(0,str(path));_active=name
    return importlib.import_module(module)

def main():
    p=argparse.ArgumentParser();p.add_argument('--pins',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    for name,row in json.loads(Path(a.pins).read_text()).items():
        dest=out/name
        if not dest.exists():
            subprocess.run(['git','clone','--no-checkout',row['url'],str(dest)],check=True)
            subprocess.run(['git','-C',str(dest),'checkout','--detach',row['commit']],check=True)
        commit=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
        if commit!=row['commit']:raise ValueError('Existing checkout has different revision: '+name)
        dirty=subprocess.check_output(['git','-C',str(dest),'diff','--name-only','HEAD'],text=True).strip()
        if dirty:raise ValueError('Modified upstream tracked files: '+name)
        print(name,commit)
    print('Set DUALRES_UPSTREAMS='+str(out))

if __name__=='__main__':main()
