"""Sequential saved-checkpoint inference profiling; no optimizer or target data."""
import argparse, gc, json, os, pickle, subprocess, sys, threading, time
from pathlib import Path
from .prepare import B, ROOT, read, write, digest

def proc_bytes(path, key):
    for line in Path(path).read_text().splitlines():
        if line.startswith(key + ':'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Missing Linux memory counter ' + key)

def telemetry():
    return subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,utilization.gpu,memory.used,clocks.current.sm,power.draw,power.limit', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()

def worker(index):
    plan = read(B / 'PLAN.json')
    job = plan['jobs'][index]
    (ds, method) = (job['dataset'], job['method'])
    cpu = method == 'minirocket'
    import numpy as np
    import torch
    import sklearn
    from scipy.signal import resample_poly
    from research.supervised_classification import candidate as c
    from research.nonbearing_campaign import data as nd
    torch.set_num_threads(plan['cpu_threads'])
    torch.set_num_interop_threads(plan['cpu_threads'])
    device = 'cpu' if cpu else 'cuda:0'
    c.DEV = device
    if not cpu:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-') == plan['gpu_uuid'].removeprefix('GPU-')
    for (path, h) in plan['hashes'].items():
        assert digest(ROOT / path) == h, path
    cp = ROOT / job['checkpoint']
    assert digest(cp) == job['checkpoint_sha256']
    assert digest(ROOT / job['roles']) == job['roles_sha256']
    spec = read(ROOT / job['roles'])
    r = spec['records'][job['index']]
    classes = 8 if ds == 'mcc5' else c.DATASETS[ds][2]
    status_path = B / 'progress' / f'{ds}_{method}.json'

    def status(stage, **kw):
        write(status_path, dict(stage=stage, updated=time.time(), pid=os.getpid(), **kw))
    status('loading')
    if ds == 'mcc5':
        native = nd.load_native(ds, r)
        canonical = np.asarray(nd.raw(ds, job['index']), dtype=np.float32)
        count = 1 + (len(canonical) - 32768) // 16384
        end = 32768 + (count - 1) * 16384

        def convert():
            return resample_poly(native, 5, 1).astype(np.float32)
        input_meta = dict(native_fs=12800, native_samples=len(native), windows=count, record=r['id'])
    else:
        old = Path(os.environ['DUALRES_NATIVE_INPUT_ROOT'])
        meta = read(old / 'INPUTS.json')[ds]
        assert meta['source_record'] == job['record_id'] and meta['index'] == job['index']
        native_file = old / f'inputs/{ds}.npy'
        assert digest(native_file) == meta['native_cache_sha256']
        native = np.load(native_file, allow_pickle=False)
        count = c.DATASETS[ds][3]
        end = 32768 + (count - 1) * 16384
        canonical = c.data.raw_prefix(ds, job['index'], end)

        def convert():
            if ds == 'paderborn':
                return native.astype(np.float32, copy=True)
            import math
            factor = math.gcd(meta['native_fs'], 64000)
            return resample_poly(native - native.mean(), 64000 // factor, meta['native_fs'] // factor, padtype='line').astype(np.float32)
        input_meta = meta
    np.testing.assert_allclose(convert()[:end], canonical[:end], atol=1e-06, rtol=1e-06)

    def normalize_windows(a):
        w = np.lib.stride_tricks.sliding_window_view(a[:end], 32768)[::16384].copy()
        if ds == 'mcc5':
            return nd.normalize(w)
        z = torch.as_tensor(w, device=device)
        z = z - z.mean(-1, keepdim=True)
        return (z / z.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-10)).cpu().numpy()
    prepared = normalize_windows(canonical)
    assert len(prepared) == count
    front = None
    if cpu:
        sys.path.insert(0, '/home/reviewer/aeon_1_2_deps')
        os.environ['NUMBA_CACHE_DIR'] = str(B / 'numba_cache')
        sys.path.insert(0, str(ROOT / 'external/supervised_classifiers/MiniRocket/code'))
        import minirocket as rocket
        from numba import set_num_threads
        set_num_threads(plan['cpu_threads'])
        torch.set_num_threads(plan['cpu_threads'])
        with cp.open('rb') as stream:
            model = pickle.load(stream)

        def scores(x):
            f = rocket.transform(x, model['parameters'])
            return model['classifier'].decision_function((f - model['mean']) / model['scale'])
    elif method == 'tscmamba':
        from research.mcc5_all13_scaling.tscmamba_compat import SourceCWT, TSCMamba
        model = TSCMamba(classes).to(device).eval()
        state = torch.load(cp, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        front = SourceCWT()
        front.lo = float(state['cwt_min'])
        front.hi = float(state['cwt_max'])

        def scores(x):
            z = torch.as_tensor(front.transform(x), device=device)
            q = torch.as_tensor(x, device=device)
            return model(z, q).softmax(-1).cpu().numpy()
    else:
        if job['kind'] == 'mcc5':
            from research.mcc5_all13_scaling.models import build
            model = build(method, classes, device, 41).eval()
        elif method == 'dualres':
            from research.stft_dualres_ossm.model import model as build
            model = build(classes).eval()
        elif job['kind'] == 'author':
            from research.author_protocol_comparison.models import Classifier
            model = Classifier(method, classes, device, 41).eval()
        else:
            sys.path.insert(0, str(ROOT / 'research/author_protocol_comparison/mambasl_compat'))
            from research.supervised_classification.models import Classifier
            model = Classifier(method, classes, device, 41).eval()
        model.load_state_dict(torch.load(cp, map_location=device, weights_only=True))

        def scores(x):
            y = model(torch.as_tensor(x, device=device))
            return (model.scores(y) if hasattr(model, 'scores') else y.softmax(-1)).cpu().numpy()
    torch.set_num_threads(plan['cpu_threads'])

    def predict(x):
        return np.concatenate([scores(x[i:i + 4]) for i in range(0, len(x), 4)], 0).mean(0)

    def sync():
        if not cpu:
            torch.cuda.synchronize()

    def measure(fn, warm, repeats, label):
        status('measuring', workload=label)
        for _ in range(warm):
            fn()
        samples = []
        for _ in range(repeats):
            sync()
            t = time.perf_counter()
            y = fn()
            sync()
            samples.append((time.perf_counter() - t) * 1000)
        assert y.shape == (classes,) and np.isfinite(y).all()
        gc.collect()
        if not cpu:
            torch.cuda.empty_cache()
            sync()
            torch.cuda.reset_peak_memory_stats()
        before_alloc = 0 if cpu else torch.cuda.memory_allocated()
        before_reserved = 0 if cpu else torch.cuda.memory_reserved()
        rss = [proc_bytes('/proc/self/status', 'VmRSS')]
        stop = threading.Event()

        def sample_rss():
            while not stop.wait(0.01):
                rss.append(proc_bytes('/proc/self/status', 'VmRSS'))
        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
        try:
            fn()
            sync()
            rss.append(proc_bytes('/proc/self/status', 'VmRSS'))
        finally:
            stop.set()
            sampler.join()
        memory = {'host_baseline_rss_bytes': rss[0], 'host_peak_sampled_rss_bytes': max(rss), 'host_incremental_rss_bytes': max(rss) - rss[0]}
        if not cpu:
            memory.update(gpu_baseline_allocated_bytes=before_alloc, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu_incremental_allocated_bytes=torch.cuda.max_memory_allocated() - before_alloc, gpu_baseline_reserved_bytes=before_reserved, gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        return dict(median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), samples_ms=samples, warmups=warm, repetitions=repeats, **memory)
    start = time.time()
    before = telemetry()
    with torch.inference_mode():
        ref = predict(prepared)
        native_ref = predict(normalize_windows(convert()))
        np.testing.assert_allclose(ref, native_ref, atol=1e-05, rtol=0.0001)
        assert ref.argmax() == native_ref.argmax()
        result = {}
        for (label, fn, warm, reps) in [('window', lambda : predict(prepared[:1]), 20, 120), ('prepared_record', lambda : predict(prepared), 2, 10), ('native_record', lambda : predict(normalize_windows(convert())), 2, 10)]:
            result[label] = measure(fn, warm, reps, label)
        after = predict(prepared)
        np.testing.assert_allclose(ref, after, atol=1e-05, rtol=0.0001)
        assert ref.argmax() == after.argmax()
    train = read(ROOT / job['training'])
    if cpu:
        clf = model['classifier']
        numeric = [v for v in model['parameters'] if isinstance(v, np.ndarray)] + [model['mean'], model['scale'], clf.coef_, clf.intercept_]
        costs = dict(classifier_parameters=int(clf.coef_.size + clf.intercept_.size), fixed_transform_features=9996, stored_array_bytes=sum((q.nbytes for q in numeric)), array_dtypes=sorted({str(q.dtype) for q in numeric}))
    else:
        prefixes = {'dualres': ['head.', 'inner.net.head.'], 'mambasl': ['net.out_layer.', 'inner.net.out_layer.'], 'tscmamba': ['net.classifier.'], 'medformer': ['net.projection.', 'inner.net.projection.'], 'moderntcn': ['net.model.head_class.', 'inner.net.model.head_class.'], 'patchtst': ['net.projection.', 'inner.net.projection.'], 'itransformer': ['net.projection.', 'inner.net.projection.'], 'crossformer': ['net.projection.', 'inner.net.projection.']}
        names = [n for (n, p) in model.named_parameters() if any((n.startswith(q) for q in prefixes[method]))]
        head = sum((p.numel() for (n, p) in model.named_parameters() if n in names))
        total = sum((p.numel() for p in model.parameters()))
        costs = dict(registered_parameters=total, classifier_parameters=head if head else None, encoder_parameters=total - head if head else None, classifier_parameter_names=names, parameter_bytes=sum((p.numel() * p.element_size() for p in model.parameters())), buffer_bytes=sum((p.numel() * p.element_size() for p in model.buffers())), active_parameters_from_fit=train.get('active_parameters'))
    assert digest(cp) == job['checkpoint_sha256']
    result.update(status='complete', **job, **costs, serialized_checkpoint_bytes=cp.stat().st_size, source_input=input_meta, record_windows=count, record_batch_cap=4, cpu_threads=plan['cpu_threads'], device='CPU' if cpu else plan['gpu_uuid'], precision='recorded array dtypes; CPU MiniRocket' if cpu else 'FP32 TF32 off', prediction_agreement=True, prediction_max_abs_change=float(np.max(np.abs(ref - after))), native_cache_agreement=True, source_scores=ref.tolist(), training_record=train, telemetry_before=before, telemetry_after=telemetry(), wall_seconds=time.time() - start, torch_version=torch.__version__, numpy_version=np.__version__, sklearn_version=sklearn.__version__, plan_sha256=digest(B / 'PLAN.json'))
    write(B / 'results' / f'{ds}_{method}.json', result)
    status('complete')
    print('COMPLETE', ds, method, result['window']['median_ms'], result['native_record']['median_ms'], flush=True)

def queue():
    plan = read(B / 'PLAN.json')
    done = []
    failed = []
    start = time.time()
    for (i, job) in enumerate(plan['jobs']):
        dest = B / 'results' / f"{job['dataset']}_{job['method']}.json"
        if dest.exists() and read(dest).get('status') == 'complete':
            done.append(i)
            continue
        while proc_bytes('/proc/meminfo', 'MemAvailable') < 4 * 2 ** 30:
            write(B / 'STATUS.json', dict(state='waiting_for_host_memory', done=done, failed=failed, current=job))
            time.sleep(10)
        write(B / 'STATUS.json', dict(state='running', done=done, failed=failed, total=len(plan['jobs']), current=job, started=start))
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=plan['gpu_uuid'], CUDA_LAUNCH_BLOCKING='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMBA_NUM_THREADS='4')
        logs = B / 'logs'
        logs.mkdir(exist_ok=True)
        with (logs / f'{i}.stdout').open('w') as out, (logs / f'{i}.stderr').open('w') as err:
            p = subprocess.run([sys.executable, '-B', '-u', '-m', 'research.dualres_desktop_costs.run', '--job', str(i)], cwd=ROOT, env=env, stdout=out, stderr=err)
        if p.returncode:
            failed.append(dict(index=i, job=job, returncode=p.returncode))
        else:
            done.append(i)
        write(B / 'RESULTS.json', dict(status='running', rows=[read(p) for p in sorted((B / 'results').glob('*.json'))], failed=failed))
    write(B / 'STATUS.json', dict(state='complete' if not failed else 'complete_with_failures', done=done, failed=failed, total=len(plan['jobs']), seconds=time.time() - start))
    write(B / 'RESULTS.json', dict(status='complete' if not failed else 'incomplete', rows=[read(p) for p in sorted((B / 'results').glob('*.json'))], failed=failed))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=int)
    a = p.parse_args()
    if a.job is None:
        queue()
    else:
        worker(a.job)
