import hashlib, json, time
from pathlib import Path
B = Path(__file__).resolve().parent
ROOT = B.parents[1]

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(d, indent=2))
    for attempt in range(300):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 299:
                raise
            time.sleep(0.1)

def verify():
    q = read(B / 'PLAN.json')
    for (p, h) in q['hashes'].items():
        assert digest(ROOT / p) == h, p
    assert read(B / 'CHECKS.json')['status'] == 'PASS'
    return q
