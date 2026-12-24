"""Efficiency table at the paper's test size: params, GMACs (fvcore) and CUDA-graph latency (batch 1, fp32 / bf16).
Zoom models are timed on their worst-case path (zoom always on). usage: python scripts/exp/bench384.py SIZE model [model ...]"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from certipolyp.baselines.registry import build
from certipolyp.utils.misc import complexity
torch.backends.cudnn.benchmark = True
size = int(sys.argv[1])
def graph_time(m, x, dt, r, tag):
        ctx = (lambda: torch.autocast('cuda', dtype=dt)) if dt else (lambda: torch.autocast('cuda', enabled=False))
        with torch.inference_mode():
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), ctx():
                for _ in range(20): m.predict(x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), ctx():
                m.predict(x)
            for _ in range(50): g.replay()
            torch.cuda.synchronize(); res = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(300): g.replay()
                torch.cuda.synchronize(); res.append((time.perf_counter() - t) / 300 * 1e3)
        r[f'graph_ms_{tag}'] = round(float(np.median(res)), 2)

for n in sys.argv[2:]:
    m = build(n).cuda().eval()
    c = complexity(m, size=size)
    m.fov_always = True
    r = {'model': n, 'size': size, **c}
    for tag, dt in (('fp32', None), ('bf16', torch.bfloat16)):
      x = torch.randn(1, 3, size, size, device='cuda')
      try:
        if os.environ.get('EAGER'): raise RuntimeError('eager requested')
        graph_time(m, x, dt, r, tag)
      except RuntimeError:  # model not capturable (host syncs inside): eager timing, flagged in the output
        torch.cuda.synchronize(); r['eager'] = True
        ctx = torch.autocast('cuda', dtype=dt) if dt else torch.autocast('cuda', enabled=False)
        with torch.inference_mode(), ctx:
            for _ in range(30): m.predict(x)
            torch.cuda.synchronize(); res = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(100): m.predict(x)
                torch.cuda.synchronize(); res.append((time.perf_counter() - t) / 100 * 1e3)
        r[f'graph_ms_{tag}'] = round(float(np.median(res)), 2)
    print('BENCH', r, flush=True); del m; torch.cuda.empty_cache()

