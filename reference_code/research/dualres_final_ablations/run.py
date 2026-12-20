import argparse, gc, os, time
import numpy as np
import torch
from research.dualres_final_ablations.common import B, ROOT, read, write, digest, verify
from research.dualres_final_ablations.model import Classifier
from research.supervised_classification import candidate as c
from research.mcc5_all13_scaling import common as mc
from research.medformer_efficient_restart.run import atomic_save, capture_rng, restore_rng

def run(ds, control, seed, gpu):
    plan = verify()
    assert dict(dataset=ds, control=control, seed=seed) in plan['jobs']
    c.DEV = f'cuda:{gpu}'
    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert os.environ.get('CUDA_LAUNCH_BLOCKING', '0') == '0'
    out = B / f'runs/{ds}/{control}/seed{seed}'
    if (out / 'RESULTS.json').exists():
        return
    spec = read(B / f'roles/{ds}.json')
    classes = 8 if ds == 'mcc5' else c.DATASETS[ds][2]
    epochs = 300 if ds == 'mcc5' else 100

    def status(**kw):
        write(out / 'STATUS.json', dict(dataset=ds, control=control, seed=seed, gpu=gpu, updated=time.time(), **kw))
    started = time.perf_counter()
    for (fold, split) in spec['splits'].items():
        dest = out / f'folds/{fold}'
        if (dest / 'TRAIN.json').exists():
            continue
        if ds == 'mcc5':
            (x, y, ids) = mc.source_tensors(spec, fold, 3, c.DEV)
        else:
            ids = c.data.supports(split)
            x = c.windows(ds, ids, 3, spec)
            y = torch.arange(classes, device=c.DEV).repeat_interleave(3)
        assert not set(ids) & set(split['evaluation'])
        write(dest / 'PROVENANCE.json', dict(dataset=ds, control=control, seed=seed, fold=fold, updates=epochs, source_ids=[spec['records'][i]['id'] for i in ids], unique_seconds_per_class=6.144 if ds == 'mcc5' else 1.024, protocol_sha256=digest(B / 'PROTOCOL.md'), math_review_sha256=digest(B / 'MATH_REVIEW.md'), plan_sha256=digest(B / 'PLAN.json'), checkpoint_selection='terminal only', source_only=True))
        model = Classifier(control, classes, c.DEV, seed)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.0005)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
        rng = np.random.default_rng(seed + 1000)
        history = []
        last = 0
        prior = 0.0
        checkpoint = dest / 'RESUME.pt'
        if checkpoint.exists():
            q = torch.load(checkpoint, map_location=c.DEV, weights_only=False)
            assert q['plan_hash'] == digest(B / 'PLAN.json')
            model.load_state_dict(q['model'])
            opt.load_state_dict(q['optimizer'])
            sched.load_state_dict(q['scheduler'])
            restore_rng(q['rng'], rng)
            history = q['history']
            last = q['epoch']
            prior = q['seconds']
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for epoch in range(last + 1, epochs + 1):
            model.train()
            order = rng.permutation(len(y))
            opt.zero_grad(set_to_none=True)
            losses = []
            for j in range(0, len(y), 4):
                ix = order[j:j + 4]
                z = model(x[ix])
                assert z.shape == (len(ix), classes)
                loss = model.loss(z, y[ix]) * len(ix) / len(y)
                loss.backward()
                losses.append(loss.detach())
            ps = [p for p in model.parameters() if p.requires_grad]
            assert all((p.grad is not None for p in ps))
            total = torch.stack(losses).double().sum()
            finite = torch.stack([torch.isfinite(p.grad).all() for p in ps] + [torch.isfinite(total)]).all()
            values = torch.stack([total, finite.to(total.dtype)]).cpu().tolist()
            assert values[1] == 1
            opt.step()
            sched.step()
            history.append(dict(epoch=epoch, loss=values[0], lr=opt.param_groups[0]['lr'], elapsed_seconds=prior + time.perf_counter() - start))
            if epoch % 25 == 0:
                torch.cuda.synchronize()
                elapsed = prior + time.perf_counter() - start
                atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=capture_rng(rng), epoch=epoch, history=history, seconds=elapsed, plan_hash=digest(B / 'PLAN.json')), checkpoint)
                status(stage='training', fold=fold, epoch=epoch, loss=values[0])
                print('EPOCH', ds, control, fold, epoch, values[0], flush=True)
        torch.cuda.synchronize()
        elapsed = prior + time.perf_counter() - start
        atomic_save(model.state_dict(), dest / 'model.pt')
        write(dest / 'history.json', history)
        write(dest / 'TRAIN.json', dict(training_seconds=elapsed, updates=epochs, registered_parameters=sum((p.numel() for p in model.parameters())), trainable_parameters=sum((p.numel() for p in model.parameters() if p.requires_grad)), serialized_bytes=(dest / 'model.pt').stat().st_size, peak_training_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, first_loss=history[0]['loss'], last_loss=history[-1]['loss']))
        del model, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()
    rows = []
    for (fold, split) in spec['splits'].items():
        dest = out / f'folds/{fold}'
        if (dest / 'RESULT.json').exists():
            rows.append(read(dest / 'RESULT.json'))
            continue
        model = Classifier(control, classes, c.DEV, seed).eval()
        model.load_state_dict(torch.load(dest / 'model.pt', map_location=c.DEV, weights_only=True))
        pth = dest / 'EVAL_PROGRESS.json'
        saved = read(pth) if pth.exists() else {}
        with torch.inference_mode():
            for (k, index) in enumerate(split['evaluation']):
                if str(index) in saved:
                    continue
                x = mc.eval_record(index, c.DEV) if ds == 'mcc5' else c.windows(ds, [index], c.DATASETS[ds][3], spec)
                p = torch.cat([model.scores(model(q)) for q in x.split(4)]).mean(0).cpu().numpy()
                assert p.shape == (classes,) and np.isfinite(p).all()
                saved[str(index)] = p.tolist()
                write(pth, saved)
                if k % 10 == 0:
                    status(stage='evaluation', fold=fold, record=k + 1, total=len(split['evaluation']))
        labels = np.array([spec['records'][i]['label'] for i in split['evaluation']])
        p = np.array([saved[str(i)] for i in split['evaluation']])
        row = dict(fold=fold, **c.data.metrics(labels, p), **read(dest / 'TRAIN.json'))
        rows.append(row)
        np.savez_compressed(dest / 'predictions.npz', labels=labels, probabilities=p, ids=[spec['records'][i]['id'] for i in split['evaluation']])
        write(dest / 'RESULT.json', row)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    verify()
    write(out / 'RESULTS.json', dict(status='complete', dataset=ds, control=control, seed=seed, rows=rows, macro_f1=float(np.mean([r['macro_f1'] for r in rows])), accuracy=float(np.mean([r['accuracy'] for r in rows])), wall_seconds=time.perf_counter() - started))
    status(stage='complete')
    print('COMPLETE', ds, control, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('control')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    try:
        run(a.dataset, a.control, a.seed, a.gpu)
    except BaseException as e:
        write(B / f'runs/{a.dataset}/{a.control}/seed{a.seed}/STATUS.json', dict(stage='failed', error=repr(e), updated=time.time()))
        raise
