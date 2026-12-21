"""Historical GPU evaluation loop for a compatible initialized upstream TrackingSim."""

import heapq
import json

import numpy as np
import torch as t
import warp as wp
from g1quant.pipeline import dev, sync
from pinned.mdp import MAX_STEP_REWARD
from refseed import keys, res


def schedule(lens, N):
    heap = [(0, k) for k in range(N)]
    events = {}
    for i in np.argsort(-lens, kind="stable"):
        start, k = heapq.heappop(heap)
        events.setdefault(start, []).append((k, int(i)))
        heapq.heappush(heap, (start + lens[i], k))
    return events, max(x[0] for x in heap)


@t.no_grad()
def run(e, m, mdp, actor, label):
    n = len(m.names)
    N = e.N
    assert e.eval_mode and not e.reset_noise and N == 4096
    assert t.allclose(e.default_q, mdp.default_q)
    lens = m.clip_len - 1
    events, horizon = schedule(lens.cpu().numpy(), N)
    print("EVAL", label, n, N, horizon, "scheduled", len(events), "start bins")
    warm = wp.to_torch(e.sim.physics_manager._solver.mjw_data.qacc_warmstart).view(
        N, -1
    )
    returns = t.zeros(n, device=dev)
    steps = t.zeros(n, device=dev, dtype=t.long)
    failed = t.zeros(n, device=dev, dtype=t.bool)
    active = t.zeros(N, device=dev, dtype=t.bool)
    assigned = t.zeros(N, device=dev, dtype=t.long)
    history = t.zeros((N, 10, 99), device=dev)
    start = sync()
    for j in range(horizon):
        if j in events:
            lanes, clips = t.as_tensor(
                events[j], device=dev, dtype=t.long
            ).T.contiguous()
            assert not active[lanes].any()
            assigned[lanes] = clips
            active[lanes] = True
            e.done_eval[lanes] = False
            e.failed_eval[lanes] = False
            warm[lanes] = 0
            e.reset(lanes, m.clip_start[clips])
            e.refresh()
            warm[lanes] = 0
        obs = mdp.obs(e.state(), e.a_prev, e.xi, e.f)
        if j in events:
            history[lanes] = obs[lanes, None, :]
        history = t.cat((history[:, 1:], obs[:, None]), 1)
        a = actor(history, m.goal(e.f, 10))
        tr = e.step(t.where(active[:, None], a, 0.0))
        returns[assigned] += t.where(active, tr["r"], 0.0)
        steps[assigned] += active.long()
        failed[assigned] |= active & tr["term"]
        active &= ~tr["done"]
        t.minimum(e.f, m.clip_end[assigned] - 1, out=e.f)
        if j % 600 == 0:
            print(
                "iter",
                j,
                "finished",
                int(((steps == lens) | failed).sum()),
                "fail",
                int(failed.sum()),
                "elapsed",
                round(sync() - start, 2),
            )
            if j > max(events) and not active.any():
                break
    elapsed = sync() - start
    assert (
        not active.any()
        and (steps > 0).all()
        and (steps <= lens).all()
        and (failed | (steps == lens)).all()
        and t.isfinite(returns).all()
    )
    norm = returns / (lens.float() * MAX_STEP_REWARD)
    data = dict(
        ids=np.array(keys(m.names)),
        steps=steps.cpu().numpy(),
        lens=lens.cpu().numpy(),
        failed=failed.cpu().numpy(),
        norm=norm.cpu().numpy(),
    )
    np.savez_compressed(res / (label + "_eval.npz"), **data)
    summary = dict(
        name=label,
        n=n,
        failed=int(failed.sum()),
        success=float((~failed).double().mean()),
        mean=float(norm.double().mean()),
        framew=float(returns.double().sum() / (lens.sum() * MAX_STEP_REWARD)),
        seconds=elapsed,
        peakMiB=t.cuda.max_memory_allocated() / 2**20,
        steps=int(steps.sum()),
    )
    print("VERIFIED", summary)
    (res / (label + "_eval.json")).write_text(json.dumps(summary, indent=2))
