"""Search an illustrative instance for the qualitative figure: 2 agents, 2 tasks on a bottleneck map where
travel-time-only matching (SP0) and CSDT-SP choose different assignments.  CSDT-SP is the simulator-blind
version: its own noise parameter p_hat and coefficients come from results/raw/csdt_fair/mapd_config.json
(fitted on pooled validation data); it never reads the simulator's noise level.  Both choices are realised
in the simulator at independent slip p = 0.1 with 64 noise seeds.  Writes figures/example_instance.json."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.data.scenarios import map_registry
from src.environments.mapd import MAPDEnv, Scenario, DONE
from src.methods.csdt import Problem
from src.methods.csdt_sp import SPConfig, _pair_tensors, objective

P = 0.1                                     # simulator noise used only to realise the two choices
FC = json.load(open(os.path.join(ROOT, "results/raw/csdt_fair/mapd_config.json")))
B = dict(beta_v=FC["beta_v"], beta_s=FC["beta_s"])
M = map_registry()["bottleneck-16-tr0"]

def realise(pos, pk, dl, y, seeds=64):
    out = []
    for s in range(seeds):
        sc = Scenario("ex", "ex", 77_000 + s, M, 2, np.asarray(pos), np.asarray(pk), np.asarray(dl), np.zeros(2, int),
                      np.full(2, 10 ** 6), horizon=200, noise_p=P, noise_type="independent", decision_period=0)
        env = MAPDEnv(sc); first = [True]
        def pol(v):
            if first[0]:
                first[0] = False; return {0: int(y[0]), 1: int(y[1])}
            return {}
        while env.t < 200 and not all(env.task_status[t] == DONE for t in range(2)):
            env.step(pol)
        out.append(sum(env.task_done_t[t] if env.task_status[t] == DONE else 200 for t in range(2)))
    return float(np.mean(out)), float(np.std(out) / np.sqrt(len(out)))

rng = np.random.default_rng(3)
cands = []
for trial in range(400):
    pos = rng.choice(M.n_free, 2, replace=False); pk = rng.choice(M.pickup_cells, 2); dl = rng.choice(M.delivery_cells, 2)
    if len(set(pk.tolist() + dl.tolist())) < 4:
        continue
    cands.append((pos, pk, dl))
probs = [Problem(M, 0.0, c[0], c[1], c[2], np.full(2, 1e6), p=FC["p_hat"], noise_type="model") for c in cands]
pts = _pair_tensors(probs, SPConfig(kernel=FC["kernel"]))
best = []
for c, pt in zip(cands, pts):
    yA, yB = np.array([0, 1]), np.array([1, 0])
    T = [objective(pt, y, 0, 0) for y in (yA, yB)]
    J = [objective(pt, y, B["beta_v"], B["beta_s"]) for y in (yA, yB)]
    i0, i1 = int(np.argmin(T)), int(np.argmin(J))
    if i0 != i1:
        best.append((J[i0] - J[i1], c, (yA, yB)[i0], (yA, yB)[i1], T, J))
best.sort(key=lambda b: -b[0])
print("disagreeing instances:", len(best), "of", len(cands))
res = []
for gap, c, y0, y1, T, J in best[:8]:
    r0, r1 = realise(*c, y0), realise(*c, y1)
    res.append(dict(pos=c[0].tolist(), pk=c[1].tolist(), dl=c[2].tolist(), y_sp0=y0.tolist(), y_sp=y1.tolist(),
                    T=T, J=J, real_sp0=r0, real_sp=r1, pred_gap=gap))
    print(f"pred gap {gap:.1f} | real SP0 {r0[0]:.1f}±{r0[1]:.1f}  SP {r1[0]:.1f}±{r1[1]:.1f}")
# figure instance, fixed rule (independent of the realised outcome): among the 8 largest-disagreement
# instances, the one where expected travel time most strongly prefers the other (SP0) assignment
tgap = [r["T"][[[0, 1], [1, 0]].index(r["y_sp"])] - min(r["T"]) for r in res]
fig_idx = int(np.argmax(tgap))
print("figure instance", fig_idx, "travel-time gap", round(tgap[fig_idx], 2),
      "| CSDT-SP realised faster in", sum(r["real_sp"][0] < r["real_sp0"][0] for r in res), "of", len(res))
json.dump(dict(p=P, p_hat=FC["p_hat"], kernel=FC["kernel"], beta=B, map="bottleneck-16-tr0", fig_idx=fig_idx, candidates=res), open(os.path.join(ROOT, "reports/icml/figures/example_instance.json"), "w"), indent=1)
