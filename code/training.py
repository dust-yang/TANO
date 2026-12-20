"""Alternating knowledge learning and strategy training."""
from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from settings import DYN_REFRESH, INTERVAL, LOCAL_REFRESH, UPDATES, WARM, final_tano_run_dir, protocol
from core import Local, TanoRuntime, training_guard


def train_tano(process: str, seed: int, threads: int = 4,
               out_dir: Path | str | None = None, variant="TANO", diagnostics=False) -> Path:
    """Train TANO and save model snapshots."""
    training_guard()
    output = Path(out_dir) if out_dir is not None else final_tano_run_dir(process, seed)
    if output.exists():
        raise FileExistsError(f'{output} exists: do not overwrite')
    rt = TanoRuntime(process, seed, threads)
    output.mkdir(parents=True)
    dynamic_assistance = variant in ("TANO", "A2")
    ck = rt.FS / f'checkpoints/hyrsm_seed{seed}.pt'
    locked = protocol()
    locked.update(
        process=process, seed=seed, fewshot=str(rt.FS),
        anchors=len(rt.anchors),
        teacher_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        test_used=False, variant=variant,
    )
    (output / 'protocol.json').write_text(json.dumps(locked, indent=2), encoding='utf8')

    # Fixed initialization order.
    torch.manual_seed(seed)
    m = Local(rt.hyrsm, seed, rt.teacher)
    rt.fit_head(m)
    lo = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                           lr=.0001, weight_decay=.0001)
    ar = np.random.default_rng(seed + 101)
    dr = np.random.default_rng(seed + 104)
    torch.manual_seed(seed)
    d = rt.dyn.DynamicModel()
    do = torch.optim.AdamW(d.parameters(), lr=.0002, weight_decay=1e-5)
    cache = rt.dcache(rt.ul + list(rt.refs.values()))
    legal = [(q['id'], 0, q['tau_steps']) for q in rt.direct]
    unknown = [(r.rid, k, -1) for r in rt.ul for k in range(r.count)]
    losses = []

    def train_knowledge(u, j):
        nonlocal do
        lsteps = WARM if j == 0 else LOCAL_REFRESH
        dsteps = WARM if j == 0 else DYN_REFRESH
        localloss = rt.train_local(m, lo, lsteps, ar, dr)
        if j == 1:
            do = torch.optim.AdamW(d.parameters(), lr=.0002, weight_decay=1e-5)
        dynloss = rt.dyn.optimize(d, do, legal, cache, dsteps, seed + u, unknown)
        L = rt.lencode(m, rt.records_all)
        D = rt.dencode(d, rt.records_all, cache)
        losses.append(dict(u=u, local_steps=lsteps, dyn_steps=dsteps,
                           local=localloss, dynamic=dynloss))
        if diagnostics:
            (output / 'losses.json').write_text(json.dumps(losses, indent=2), encoding='utf8')
        print(f'{process} seed={seed} refresh={u}', flush=True)
        return rt.decision_records(L, D if dynamic_assistance else None)

    # Ablations replay the independent knowledge trajectory in memory.
    replay = None
    if variant != "TANO":
        replay = {u: train_knowledge(u, j) for j,u in enumerate(range(0, UPDATES, INTERVAL))}
    rr, cal = train_knowledge(0, 0) if replay is None else replay[0]
    torch.manual_seed(seed)
    context, f = rt.rl.state(rr[0], 0, [])
    if variant in ("A1", "A2"):
        from experiments.E2.actor import OrdinaryUniAgent
        agent = OrdinaryUniAgent(len(context), f.shape[-1], cal['temperature'], seed)
    else:
        agent = rt.rl.UniAgent(len(context), f.shape[-1], cal['temperature'])
    rt.tr.check_reward_consistency(rr, rt.rl.reward)
    rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed + 1021)
    buffer = deque(maxlen=30000)

    def snapshot(tag):
        actions, prob, _, reward = rt.rl.rollout(rr, agent)
        if tag == f'{UPDATES}_pre' or diagnostics:
            arrays = {}
            for i,r in enumerate(rr):
                values = {'actions': actions[i], 'probabilities': prob[i]}
                if diagnostics:
                    values.update(local=r['pure_score'], fusion=r['sc'])
                    if 'dynamic_score' in r:
                        values['dynamic'] = r['dynamic_score']
                arrays.update({f'{r["id"]}/{key}': v for key,v in values.items()})
            np.savez_compressed(output / f'{tag}.npz', **arrays)
        if tag == f'{UPDATES}_pre':
            torch.save(dict(actor=agent.a.state_dict(), critic=agent.q.state_dict(),
                            temperature=agent.t, cal=cal, step=agent.u), output / f'{UPDATES}_pre.pt')
            torch.save(dict(local=m.state_dict(), dynamic=d.state_dict()), output / '500_models.pt')
        if diagnostics or tag == f'{UPDATES}_pre':
            print(f'{process} seed={seed} {tag} reward={float(reward):.5f}', flush=True)
        if tag == '0_pre':
            assert all(np.array_equal(v['sc'].argmax(1), actions[i])
                       for i, v in enumerate(rr))

    snapshot('0_pre')
    for u in range(UPDATES + 1):
        if u > 0 and u % INTERVAL == 0:
            snapshot(f'{u}_pre')
            if u < UPDATES:
                rr, cal = train_knowledge(u, u // INTERVAL) if replay is None else replay[u]
                agent.t = cal['temperature']
                buffer.clear()
                agent.qt.load_state_dict(agent.q.state_dict())
                rt.tr.check_reward_consistency(rr, rt.rl.reward)
                snapshot(f'{u}_post')
        if u == UPDATES:
            break
        if u % 25 == 0 or not buffer:
            rt.rl.collect(rr, agent, rng, buffer)
        agent.update(rt.rl.sample(buffer, rng, 64),
                     rt.rl.sample(buffer, replay_rng, 12))
    (output / 'complete.json').write_text(json.dumps(dict(
        method='TANO', variant=variant,
        process=process, seed=seed, rl_updates=agent.u,
        knowledge_steps_local=WARM + max(0, UPDATES // INTERVAL - 1) * LOCAL_REFRESH,
        knowledge_steps_dyn=WARM + max(0, UPDATES // INTERVAL - 1) * DYN_REFRESH,
        test_used=False), indent=2), encoding='utf8')
    return output
