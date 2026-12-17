from gurobipy import Model, GRB, quicksum
import gurobipy as gb
import random as r
import numpy as np
import time
from contextlib import contextmanager
import pandas as pd
import matplotlib.pyplot as plt
import statistics
import json
from problem_classes import StochasticFacilityLocationProblem, FacilitySizingProblem, MasterProblem, FSP, OSP, MWCut, CGLP, FSPAll, OSPAll, MWCutAll, MultiCutMasterProblem, CGLPMW




def initial_x0(data, demand, S):
    """
    Starting Magnanti-Wong point: strictly inside the box 0 <= x <= M and
    with enough total capacity to serve every scenario (so the independent
    MW problem is bounded).
    """
    D_max = max(sum(demand[j, s] for j in range(data.n_customers)) for s in range(S))
    M_tot = sum(data.M.values())
    assert D_max < M_tot, "Even full capacity cannot serve the demand."
    t = (1 + D_max / M_tot) / 2            # between "just enough" and "everything"
    return {i: t * data.M[i] for i in range(data.n_facilities)}




@contextmanager
def timer(stats, key):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        stats[key] += time.perf_counter() - t0




def _vec(x):
    """Accept a dict {i: value} or any sequence; return a float array."""
    if isinstance(x, dict):
        return np.array([x[i] for i in range(len(x))], dtype=float)
    return np.asarray(x, dtype=float)




def true_Q(data, demand, S, x):
    """True recourse cost Q(x) = (1/S) * sum_s OSP_s(x)."""
    x = _vec(x)
    X = {i: float(x[i]) for i in range(len(x))}
    tot = 0.0
    for s in range(S):
        osp = OSP(data, demand, s, X)
        osp.solve()
        tot += osp.get_objective()
    return tot / S




def cut_value(cut, x):
    return cut["const"] + float(cut["coef"] @ np.asarray(x, dtype=float))





def random_feasible_points(data, demand, S, n, seed=0):
    """Random x in the box with enough total capacity for every scenario."""
    rng = np.random.default_rng(seed)
    M = np.array([data.M[i] for i in range(data.n_facilities)])
    D_max = max(sum(demand[j, s] for j in range(data.n_customers)) for s in range(S))
    pts = []
    for _ in range(n):
        x = M * rng.random(len(M))
        if x.sum() < D_max:                         # push toward M until feasible
            lam = (D_max - x.sum()) / (M.sum() - x.sum())
            x = x + lam * (M - x)
        pts.append(x)
    return pts





def cut_table(data, demand, S, mp, n_samples=200, seed=0):
    """
    One row per optimality cut:
      cut_at_point / Q_at_point : cut and true Q where the cut was generated
      tightness_gap             : Q - cut there (about 0 for classic and mw cuts)
      max_violation             : max over random feasible x of (cut - Q); must be <= ~0
                                  for a valid cut (> 0 means the cut is invalid)
    """
    pts = random_feasible_points(data, demand, S, n_samples, seed)
    Qs = np.array([true_Q(data, demand, S, x) for x in pts])
    rows = []
    for k, c in enumerate(mp.cuts):
        v_pt = cut_value(c, c["point"])
        q_pt = true_Q(data, demand, S, c["point"])
        viol = max(cut_value(c, x) - q for x, q in zip(pts, Qs))
        rows.append({"cut": k, "it": c["it"], "kind": c["kind"], "const": c["const"],
                     "cut_at_point": v_pt, "Q_at_point": q_pt,
                     "tightness_gap": q_pt - v_pt, "max_violation": viol})
    return pd.DataFrame(rows)







def log_cut(mp, it, kind, alpha_list, beta_list, point):
    S, I, J = mp.S, mp.I, mp.J
    const = sum(alpha_list[s][j] * mp.demand[j, s] for s in range(S) for j in range(J)) / S
    coef = np.array([sum(beta_list[s][i] for s in range(S)) / S for i in range(I)])
    mp.cuts.append({"it": it, "kind": kind, "const": const, "coef": coef,
                    "point": np.array([point[i] for i in range(I)], dtype=float)})





def _true_cost(data, demand, S, X):
    """c^T X + Q(X), or None if X cannot serve every scenario (only used for tracking)."""
    I, J = data.n_facilities, data.n_customers
    if any(sum(X[i] for i in range(I)) < sum(demand[j, s] for j in range(J)) - 1e-9 for s in range(S)):
        return None
    tot = 0.0
    for s in range(S):
        osp = OSP(data, demand, s, X)
        osp.solve()
        tot += osp.get_objective()
    return sum(data.C[i] * X[i] for i in range(I)) + tot / S






def benders_mw(data, demand, S, mode="BD", max_iter=500, tol=1e-6,
               mix=0.5, verbose=True):

    if mode == "CGLP":                        
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, verbose=verbose)
    if mode == "CGLP_S":
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, wa=1, verbose=verbose)
    if mode == "CGLP_BD":
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, wa=0, wb=0, verbose=verbose)
    
    
    if mode == "CGLP_MW":                        
        return benders_cglp_mw(data, demand, S, max_iter=max_iter, tol=tol, verbose=verbose)
    if mode == "CGLP_S_MW":
        return benders_cglp_mw(data, demand, S, max_iter=max_iter, tol=tol, wa=1, verbose=verbose)
    if mode == "CGLP_BD_MW":
        return benders_cglp_mw(data, demand, S, max_iter=max_iter, tol=tol, wa=0, wb=0, verbose=verbose)
    
    mp = MasterProblem(data, demand, S)
    history = {"it": [], "lb": [], "ub": []}
    mp.history = history
    mp.cuts = []                              
    mp.n_feas, mp.n_opt = 0, 0                
    stats = {"master": 0.0, "fsp": 0.0, "osp": 0.0, "mw": 0.0}
    mp.stats = stats                          
    t_start = time.perf_counter()
    I, J = data.n_facilities, data.n_customers
    x0 = initial_x0(data, demand, S)
    ub, lb = float("inf"), -float("inf")
    seen = []

    for it in range(1, max_iter + 1):
        if mode == "IMW":
            cuts = []
            with timer(stats, "mw"):
                for s in range(S):
                    g = MWCut(data, demand, s, x0)
                    if not g.solve():
                        raise RuntimeError("Independent MW problem unbounded/infeasible: "
                                           "x0 must have enough total capacity.")
                    cuts.append(g.get_dual())
            mp.add_oc([c[0] for c in cuts], [c[1] for c in cuts])
            mp.n_opt += 1
            log_cut(mp, it, "independent", [c[0] for c in cuts], [c[1] for c in cuts], x0)

        with timer(stats, "master"):
            mp.solve()
        X = mp.get_X()
        lb = mp.get_objective()

        feasible = True
        with timer(stats, "fsp"):
            for s in range(S):
                fsp = FSP(data, demand, s, X)
                fsp.solve()
                if fsp.get_objective() > 1e-9:
                    feasible = False
                    sigma, pi = fsp.get_dual()
                    mp.add_fc(s, sigma, pi)          
                    mp.n_feas += 1                  
        if not feasible:
            history["it"].append(it); history["lb"].append(lb); history["ub"].append(float("nan"))
            if verbose: print(f"it {it}: feasibility cut(s)   LB={lb:.4f}")
            continue

        sol = []
        with timer(stats, "osp"):
            for s in range(S):
                osp = OSP(data, demand, s, X)
                osp.solve()
                a, b = osp.get_dual()
                sol.append((osp.get_objective(), a, b))
        dist = sum(o for o, _, _ in sol) / S
        ub = min(ub, sum(data.C[i] * X[i] for i in range(I)) + dist)

        history["it"].append(it); history["lb"].append(lb); history["ub"].append(ub)

        if abs(ub - lb) <= tol * (1 + abs(ub)):
            if verbose: print(f"it {it}: converged  LB={lb:.4f}  UB={ub:.4f}")
            stats["total"] = time.perf_counter() - t_start
            return X, ub, it, mp

        key = tuple(round(X[i], 6) for i in range(I))
        if mode == "MW":
            cuts = []
            with timer(stats, "mw"):
                for s, (z, _, _) in enumerate(sol):
                    g = MWCut(data, demand, s, x0, X_bar=X, z_bar=z)
                    g.solve()
                    cuts.append(g.get_dual())
            mp.add_oc([c[0] for c in cuts], [c[1] for c in cuts])
            mp.n_opt += 1
            log_cut(mp, it, "mw", [c[0] for c in cuts], [c[1] for c in cuts], X)
        elif mode == "BD" or key in seen:
            mp.add_oc([a for _, a, _ in sol], [b for _, _, b in sol])
            mp.n_opt += 1
            log_cut(mp, it, "BD" if mode == "BD" else "BD (safeguard)",
                    [a for _, a, _ in sol], [b for _, _, b in sol], X)
        seen.append(key)

        x0 = {i: mix * x0[i] + (1 - mix) * X[i] for i in range(I)}
        if verbose: print(f"it {it}: LB={lb:.4f}  UB={ub:.4f}")

    stats["total"] = time.perf_counter() - t_start
    return X, ub, max_iter, mp









def benders_cglp(data, demand, S, max_iter=500, tol=1e-6, wa=0.0, wb=1.0, w0=1.0,
                 track_ub=True, verbose=True):

    t_start = time.perf_counter()
    stats = {"master": 0.0, "cglp": 0.0, "tracking": 0.0}
    mp = MasterProblem(data, demand, S)
    history = {"it": [], "lb": [], "ub": [], "v": []}
    mp.history, mp.cuts = history, []
    mp.n_feas, mp.n_opt = 0, 0
    cglp = CGLP(data, demand, S, wa, wb, w0)
    ub = float("inf")

    def finish(X, it):
        t0 = time.perf_counter()
        cost = _true_cost(data, demand, S, X)
        stats["tracking"] += time.perf_counter() - t0
        stats["wall"] = time.perf_counter() - t_start
        stats["total"] = stats["wall"] - stats["tracking"]   
        mp.stats = stats
        return X, (cost if cost is not None else float("nan")), it, mp

    for it in range(1, max_iter + 1):
        t0 = time.perf_counter()
        mp.solve()
        stats["master"] += time.perf_counter() - t0
        X, eta = mp.get_X(), mp.eta.X
        lb = mp.get_objective()

        t0 = time.perf_counter()
        v = cglp.solve(X, eta)
        stats["cglp"] += time.perf_counter() - t0

        if track_ub:
            t0 = time.perf_counter()
            cost = _true_cost(data, demand, S, X)
            stats["tracking"] += time.perf_counter() - t0
            if cost is not None:
                ub = min(ub, cost)
        history["it"].append(it); history["lb"].append(lb)
        history["ub"].append(ub if ub < float("inf") else float("nan")); history["v"].append(v)
        if verbose:
            print(f"it {it}: v*={v:.4g}  LB={lb:.4f}  UB={ub:.4f}")

        const, coef, pi0 = cglp.get_cut()
        viol = v / pi0 if pi0 > 1e-9 else (v if v > 1e-9 else 0.0)
        if viol <= tol * (1 + abs(eta)) and (pi0 > 1e-9 or v <= 1e-9):
            return finish(X, it)                  

        mp.m.addConstr(const + quicksum(coef[i] * mp.x[i] for i in range(mp.I)) - pi0 * mp.eta <= 0)
        
        if pi0 > 1e-9: mp.n_opt += 1
        else:          mp.n_feas += 1
        if pi0 > 1e-9:                            
            mp.cuts.append({"it": it, "kind": "cglp", "const": const / pi0, "coef": coef / pi0,
                            "point": np.array([X[i] for i in range(mp.I)], dtype=float)})
    return finish(X, max_iter)



def benders_cglp_mw(data, demand, S, max_iter=500, tol=1e-6, wb=1.0, w0=1.0, wa=0.0,
                    mix=0.5, track_ub=True, verbose=True):

    t_start = time.perf_counter()
    stats = {"master": 0.0, "cglp": 0.0, "mw": 0.0, "tracking": 0.0}
    mp = MasterProblem(data, demand, S)
    history = {"it": [], "lb": [], "ub": [], "v": []}
    mp.history, mp.cuts, mp.x0_history = history, [], []
    mp.n_feas, mp.n_opt = 0, 0
    cglp = CGLPMW(data, demand, S, wb, w0, wa)
    I, J = data.n_facilities, data.n_customers
    D_max = max(sum(demand[j, s] for j in range(J)) for s in range(S))
    x0 = initial_x0(data, demand, S)
    ub = float("inf")

    def finish(X, it):
        t0 = time.perf_counter()
        cost = _true_cost(data, demand, S, X)
        stats["tracking"] += time.perf_counter() - t0
        stats["wall"] = time.perf_counter() - t_start
        stats["total"] = stats["wall"] - stats["tracking"]
        mp.stats = stats
        return X, (cost if cost is not None else float("nan")), it, mp

    for it in range(1, max_iter + 1):
        t0 = time.perf_counter(); mp.solve(); stats["master"] += time.perf_counter() - t0
        X, eta = mp.get_X(), mp.eta.X
        lb = mp.get_objective()

        t0 = time.perf_counter(); v = cglp.solve(X, eta); stats["cglp"] += time.perf_counter() - t0

        if track_ub:
            t0 = time.perf_counter()
            cost = _true_cost(data, demand, S, X)
            stats["tracking"] += time.perf_counter() - t0
            if cost is not None:
                ub = min(ub, cost)
        history["it"].append(it); history["lb"].append(lb)
        history["ub"].append(ub if ub < float("inf") else float("nan")); history["v"].append(v)

        _, _, pi0_1 = cglp.get_cut()                      # stage-1 cut decides whether we stop
        viol = v / pi0_1 if pi0_1 > 1e-9 else (v if v > 1e-9 else 0.0)
        if viol <= tol * (1 + abs(eta)) and (pi0_1 > 1e-9 or v <= 1e-9):
            return finish(X, it)

        if pi0_1 > 1e-9:                                  # optimality cut: choose among the optimal ones
            eta0 = max([0.0] + [cut_value(c, [x0[i] for i in range(I)]) for c in mp.cuts])
            t0 = time.perf_counter()
            cglp.refine(X, eta, v, x0, eta0)
            stats["mw"] += time.perf_counter() - t0
        const, coef, pi0 = cglp.get_cut()
        mp.m.addConstr(const + quicksum(coef[i] * mp.x[i] for i in range(mp.I)) - pi0 * mp.eta <= 0)
        mp.x0_history.append(dict(x0))
        if pi0 > 1e-9:
            mp.n_opt += 1
            mp.cuts.append({"it": it, "kind": "cglp+mw", "const": const / pi0, "coef": coef / pi0,
                            "point": np.array([X[i] for i in range(I)], dtype=float)})
        else:
            mp.n_feas += 1

        if sum(X.values()) >= D_max - 1e-9:               # X* feasible: averaging keeps x0 feasible
            x0 = {i: mix * x0[i] + (1 - mix) * X[i] for i in range(I)}
        if verbose:
            print(f"it {it}: v*={v:.4g}  LB={lb:.4f}  UB={ub:.4f}")
    return finish(X, max_iter)


def benders_mw_joint(data, demand, S, mode="IMW", max_iter=500, tol=1e-6,
                     mix=0.5, verbose=True):

    if mode == "CGLP":
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, verbose=verbose)
    if mode == "CGLP_S":
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, wa=1, verbose=verbose)
    if mode == "CGLP_BD":
        return benders_cglp(data, demand, S, max_iter=max_iter, tol=tol, wa=0, wb=0, verbose=verbose)

    mp = MasterProblem(data, demand, S)
    history = {"it": [], "lb": [], "ub": []}
    mp.history = history
    mp.cuts = []
    mp.n_feas, mp.n_opt = 0, 0
    stats = {"master": 0.0, "fsp": 0.0, "osp": 0.0, "mw": 0.0}
    mp.stats = stats
    t_start = time.perf_counter()
    I, J = data.n_facilities, data.n_customers
    x0 = initial_x0(data, demand, S)
    ub, lb = float("inf"), -float("inf")
    seen = []

    for it in range(1, max_iter + 1):
        if mode == "IMW":
            with timer(stats, "mw"):
                g = MWCutAll(data, demand, S, x0)
                if not g.solve():
                    raise RuntimeError("Independent MW problem unbounded/infeasible: "
                                       "x0 must have enough total capacity.")
                alphas, betas = g.get_duals()
            mp.add_oc(alphas, betas)
            mp.n_opt += 1
            log_cut(mp, it, "independent", alphas, betas, x0)

        with timer(stats, "master"):
            mp.solve()
        X = mp.get_X()
        lb = mp.get_objective()

        with timer(stats, "fsp"):
            fsp = FSPAll(data, demand, S, X)
            fsp.solve()
            viol = fsp.violations()
            sigmas, pis = fsp.get_duals()
        feasible = all(v <= 1e-9 for v in viol)

        if not feasible:
            mp.add_fc(sigmas, pis)
            mp.n_feas += 1
            history["it"].append(it); history["lb"].append(lb); history["ub"].append(float("nan"))
            if verbose: print(f"it {it}: feasibility cut(s)   LB={lb:.4f}")
            continue

        with timer(stats, "osp"):
            osp = OSPAll(data, demand, S, X)
            osp.solve()
            z_list = osp.objectives()
            a_list, b_list = osp.get_duals()
        dist = sum(z_list) / S
        ub = min(ub, sum(data.C[i] * X[i] for i in range(I)) + dist)

        history["it"].append(it); history["lb"].append(lb); history["ub"].append(ub)

        if abs(ub - lb) <= tol * (1 + abs(ub)):
            if verbose: print(f"it {it}: converged  LB={lb:.4f}  UB={ub:.4f}")
            stats["total"] = time.perf_counter() - t_start
            return X, ub, it, mp

        key = tuple(round(X[i], 6) for i in range(I))
        if mode == "MW":
            with timer(stats, "mw"):
                g = MWCutAll(data, demand, S, x0, X_bar=X, z_list=z_list)
                g.solve()
                alphas, betas = g.get_duals()
            mp.add_oc(alphas, betas)
            mp.n_opt += 1
            log_cut(mp, it, "mw", alphas, betas, X)
        elif mode == "BD" or key in seen:
            mp.add_oc(a_list, b_list)
            mp.n_opt += 1
            log_cut(mp, it, "BD" if mode == "BD" else "BD (safeguard)",
                    a_list, b_list, X)
        seen.append(key)

        x0 = {i: mix * x0[i] + (1 - mix) * X[i] for i in range(I)}
        if verbose: print(f"it {it}: LB={lb:.4f}  UB={ub:.4f}")

    stats["total"] = time.perf_counter() - t_start
    return X, ub, max_iter, mp





def benders_multicut(data, demand, S, mode="BD", max_iter=500, tol=1e-6, mix=0.5,
                     only_violated=True, verbose=True):

    mp = MultiCutMasterProblem(data, demand, S)
    history = {"it": [], "lb": [], "ub": []}
    mp.history = history
    mp.n_feas, mp.n_opt, mp.n_feas_it = 0, 0, 0
    stats = {"master": 0.0, "fsp": 0.0, "osp": 0.0, "mw": 0.0}
    mp.stats = stats
    t_start = time.perf_counter()
    I = data.n_facilities
    x0 = initial_x0(data, demand, S)
    ub, lb = float("inf"), -float("inf")
    seen = []
 
    for it in range(1, max_iter + 1):
        if mode == "IMW":                       # cut at x0, before the master is solved
            with timer(stats, "mw"):
                g = MWCutAll(data, demand, S, x0)
                if not g.solve():
                    raise RuntimeError("Independent MW problem unbounded/infeasible: "
                                       "x0 must have enough total capacity.")
                alphas, betas = g.get_duals()
            for s in range(S):
                mp.add_oc_scenario(s, alphas[s], betas[s]); mp.n_opt += 1
 
        with timer(stats, "master"):
            mp.solve()
        X = mp.get_X(); etas = mp.get_etas(); lb = mp.get_objective()
 
        with timer(stats, "fsp"):
            fsp = FSPAll(data, demand, S, X); fsp.solve()
            viol = fsp.violations(); sigmas, pis = fsp.get_duals()
        failing = [s for s in range(S) if viol[s] > 1e-9]
        if failing:
            for s in failing:
                mp.add_fc_scenario(s, sigmas[s], pis[s]); mp.n_feas += 1
            mp.n_feas_it += 1
            history["it"].append(it); history["lb"].append(lb); history["ub"].append(float("nan"))
            if verbose: print(f"it {it}: feasibility cut(s) for {len(failing)} scenarios   LB={lb:.4f}")
            continue
 
        with timer(stats, "osp"):
            osp = OSPAll(data, demand, S, X); osp.solve()
            z_list = osp.objectives(); a_list, b_list = osp.get_duals()
        ub = min(ub, sum(data.C[i] * X[i] for i in range(I)) + sum(z_list) / S)
        history["it"].append(it); history["lb"].append(lb); history["ub"].append(ub)
 
        if abs(ub - lb) <= tol * (1 + abs(ub)):
            if verbose: print(f"it {it}: converged  LB={lb:.4f}  UB={ub:.4f}")
            stats["total"] = time.perf_counter() - t_start
            return X, ub, it, mp
 
        key = tuple(round(X[i], 6) for i in range(I))
        todo = [s for s in range(S) if (not only_violated) or etas[s] < z_list[s] - 1e-9 * (1 + abs(z_list[s]))]
        if mode == "MW":
            with timer(stats, "mw"):
                g = MWCutAll(data, demand, S, x0, X_bar=X, z_list=z_list); g.solve()
                alphas, betas = g.get_duals()
            for s in todo:
                mp.add_oc_scenario(s, alphas[s], betas[s]); mp.n_opt += 1
        elif mode == "BD" or key in seen:          # classic cuts; safeguard for "independent"
            for s in todo:
                mp.add_oc_scenario(s, a_list[s], b_list[s]); mp.n_opt += 1
        seen.append(key)
 
        x0 = {i: mix * x0[i] + (1 - mix) * X[i] for i in range(I)}
        if verbose: print(f"it {it}: LB={lb:.4f}  UB={ub:.4f}")
 
    stats["total"] = time.perf_counter() - t_start
    return X, ub, max_iter, mp






def compare_algorithms(n_instances=1000, n_customers=10, n_facilities=5, scenarios=1,
                       modes=("BD", "MW", "IMW", "CGLP_BD", "CGLP_S", "CGLP"),
                       max_iter=200, rel_tol=1e-4):
    rows = []
    for seed in range(1, n_instances + 1):
        data = StochasticFacilityLocationProblem(n_customers, n_facilities, instance_no=seed)
        demand = data.generate_sample(scenarios, sample_no=seed)

        # reference: the original (deterministic equivalent) problem
        t0 = time.perf_counter()
        ref = FacilitySizingProblem(data, demand, scenarios)
        ref.solve()
        row = {"seed": seed, "ref_obj": ref.get_objective(),
               "ref_time": time.perf_counter() - t0}

        for mode in modes:
            try:
                t0 = time.perf_counter()
                X, ub, it, _ = benders_mw(data, demand, scenarios, mode,
                                          max_iter=max_iter, verbose=False)
                row[f"{mode}_obj"]    = ub
                row[f"{mode}_iters"]  = it
                row[f"{mode}_time"]   = time.perf_counter() - t0
                row[f"{mode}_relgap"] = abs(ub - row["ref_obj"]) / (1 + abs(row["ref_obj"]))
                row[f"{mode}_ok"]     = (row[f"{mode}_relgap"] <= rel_tol) and (it < max_iter)
            except Exception as e:             # e.g. unbounded MW LP, infeasible instance
                row[f"{mode}_obj"]   = None
                row[f"{mode}_ok"]    = False
                row[f"{mode}_error"] = repr(e)
        rows.append(row)
    return pd.DataFrame(rows)





TIME_METHODS = {"BD": "BD", "MW": "MW", "IMW": "IMW"}     
PARTS = ["master", "fsp", "osp", "mw"]                                 
 
def _agg(values, how):
    a = np.array([v for v in values if v is not None], dtype=float)
    if len(a) == 0:
        return None
    return float(a.mean()) if how == "mean" else _geomean(a)
 
def run_time_class(n_customers, n_facilities, S, n_instances=5, max_iter=300, first_seed=1,
                   joint=False, mix=0.5, how="mean", check_tol=1e-4, verbose=True):
    """
    Runs BD, MW and IMW on n_instances instances of ONE class and returns a plain dict (json-able).
    For every method: seconds in master / fsp / osp / mw, "other" (= total - those four: model
    building, bookkeeping), total, and iterations.  how = "mean" (arithmetic, the parts then add up
    to the total) or "geomean".  Instance k uses seed first_seed + k.
    """
    mk = lambda seed: StochasticFacilityLocationProblem(n_customers, n_facilities, seed)
    d0 = mk(first_seed); dem0 = d0.generate_sample(S, first_seed)
    for mode in TIME_METHODS.values():                                  # warm-up (Gurobi start-up)
        try: benders_mw(d0, dem0, S, mode, max_iter=max_iter, verbose=False, mix=mix)
        except Exception: pass
    runs = {m: [] for m in TIME_METHODS}
    warnings = []
    for k in range(n_instances):
        seed = first_seed + k
        data = mk(seed); demand = data.generate_sample(S, seed)
        ubs = {}
        for m, mode in TIME_METHODS.items():
            try:
                X, ub, it, mp = benders_mw(data, demand, S, mode, max_iter=max_iter, verbose=False,
                                            mix=mix)
                st = mp.stats
                r = {p: float(st.get(p, 0.0)) for p in PARTS}
                r["total"] = float(st["total"])
                r["other"] = max(r["total"] - sum(r[p] for p in PARTS), 0.0)
                r["iters"] = it; r["converged"] = bool(it < max_iter)
                runs[m].append(r); ubs[m] = ub
            except Exception as e:
                warnings.append(f"seed {seed}, {m}: {e!r}")
        if len(ubs) > 1:
            ref = min(ubs.values())
            for m, u in ubs.items():
                if abs(u - ref) > check_tol * (1 + abs(ref)):
                    warnings.append(f"seed {seed}: {m} objective {u:.4f} differs from best {ref:.4f}")
        if verbose:
            print(f"seed {seed} done: " + ", ".join(
                f"{m} {r[-1]['total']:.2f}s/{r[-1]['iters']}it" for m, r in runs.items() if r))
    summary = {}
    for m, rs in runs.items():
        if not rs:
            continue
        summary[m] = {key: _agg([r[key] for r in rs], how) for key in PARTS + ["other", "total", "iters"]}
        summary[m]["n_unconv"] = sum(not r["converged"] for r in rs)
        summary[m]["n"] = len(rs)
    res = {"n_customers": n_customers, "n_facilities": n_facilities, "S": S,
           "n_instances": n_instances, "joint": joint, "how": how,
           "methods": summary, "warnings": warnings}
    for w in warnings:
        print("WARNING:", w)
    return res
 
 
def time_table_df(results):
    """Quick look in a notebook: one row per (class, method), times in seconds + % of total."""
    import pandas as pd
    rows = []
    for res in results if isinstance(results, list) else [results]:
        for m, v in res["methods"].items():
            row = {"J": res["n_customers"], "I": res["n_facilities"], "S": res["S"], "method": m,
                   "iters": v["iters"]}
            for p in PARTS + ["other", "total"]:
                row[p] = v[p]
            row["% problems"] = 100 * (v["fsp"] + v["osp"] + v["mw"]) / v["total"] if v["total"] else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
 
 
def _fmt(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"
 
def latex_time_table(results, percent=False, digits=2, caption=None, label="tab:time_breakdown"):
    """
    results : list of run_time_class results (one per class).
    One block per class (multirow), one line per method. Columns: Iter, master, FSP, OSP, MW,
    other, total (seconds). percent=True prints each part as % of the method's total instead.
    Needs \\usepackage{booktabs, multirow}.
    """
    results = results if isinstance(results, list) else [results]
    cols = ["master", "fsp", "osp", "mw", "other"]
    head = ["Master", "FSP", "OSP", "MW", "Other"]
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             r"\begin{tabular}{llr" + "r" * len(cols) + "r}", r"\toprule",
             r"Class $(I,J,S)$ & Method & iter.s & " + " & ".join(head) + r" & Total \\", r"\midrule"]
    for ri, res in enumerate(results):
        ms = res["methods"]
        for k, (m, v) in enumerate(ms.items()):
            cls = (rf"\multirow{{{len(ms)}}}{{*}}{{$({res['n_facilities']},{res['n_customers']},{res['S']})$}}"
                   if k == 0 else "")
            if percent:
                cells = [_fmt(100 * v[c] / v["total"], 1) if v["total"] else "--" for c in cols]
            else:
                cells = [_fmt(v[c], digits) for c in cols]
            it = f"{v['iters']:.0f}" if res["how"] == "geomean" else f"{v['iters']:.0f}"
            if v.get("n_unconv"):
                it += rf"\textsuperscript{{{v['n_unconv']}}}"
            lines.append(f"{cls} & {m} & {it} & " + " & ".join(cells) + f" & {_fmt(v['total'], digits)} \\\\")
        if ri < len(results) - 1:
            lines.append(r"\midrule")
    unit = "share of the total time in \\%" if percent else "seconds"
    how = "arithmetic" if results[0]["how"] == "mean" else "geometric"
    n = results[0]["n_instances"]
    sub = "joint" if results[0]["joint"] else "per-scenario"
    cap = caption or (f"Time in each problem ({unit}); {how} mean over {n} instances per class, "
                      f"$I$ facilities, $J$ customers, $S$ scenarios, {sub} subproblems. "
                      "Other is model building and bookkeeping; a superscript counts instances that hit the iteration limit.")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)









########################################################################################
##################################      PLOTS      #####################################
########################################################################################


def plot_convergence(runs, kind="both", log=None, title=None, zoom=0.05,
                     start_iter=1, end_iter=None):
    """
    runs : dict {label: mp}, where mp is the 4th value returned by benders_mw
    kind : "lb" | "ub" | "both" | "gap"
    log  : True / False = log y-axis. None (default) = log for "gap", linear otherwise.
    start_iter, end_iter : first / last iteration to show (end_iter=None: until the end).
           The y-axis is fitted to the visible iterations only.
    zoom : linear bound plots only: never show more than this fraction below the best bound.
           zoom=None shows everything.
    """
    if kind not in ("lb", "ub", "both", "gap"):
        raise ValueError('kind must be "lb", "ub", "both" or "gap"')
    if log is None:
        log = (kind == "gap")
    names = {"lb": "Lower bound", "ub": "Upper bound", "both": "Lower and upper bound",
             "gap": "Relative gap"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ubs, lbs = [], []
    for k, (label, mp) in enumerate(runs.items()):
        h = mp.history
        it, lb, ub = np.array(h["it"]), np.array(h["lb"], dtype=float), np.array(h["ub"], dtype=float)
        vis = it >= start_iter                     
        if end_iter is not None:
            vis &= it <= end_iter
        it, lb, ub = it[vis], lb[vis], ub[vis]
        c = f"C{k}"
        ok = np.isfinite(ub)                      
        ubs.append(ub[ok]); lbs.append(lb)

        def draw(x, y, style, lab):
            y = np.array(y, dtype=float)
            if log:
                y = np.where(y > 0, y, np.nan)     
            good = np.isfinite(y)
            ax.plot(x[good], y[good], style, ms=3, color=c, label=lab)

        if kind in ("ub", "both"):
            draw(it[ok], ub[ok], "-o", f"{label} UB" if kind == "both" else label)
        if kind in ("lb", "both"):
            draw(it, lb, "--s" if kind == "both" else "-s", f"{label} LB" if kind == "both" else label)
        if kind == "gap":
            gap = np.abs(ub - lb) / (1 + np.abs(ub))
            gap = np.maximum(gap[ok], 1e-10)       
            draw(it[ok], gap, "-o", label)

    if log:
        ax.set_yscale("log")
    elif zoom and kind != "gap":
        shown = {"ub": ubs, "lb": lbs, "both": ubs + lbs}[kind]
        shown = np.concatenate([v[np.isfinite(v)] for v in shown]) if shown else np.array([])
        if len(shown) > 0:
            best = np.concatenate(ubs).min() if kind != "lb" and sum(len(u) for u in ubs) > 0 \
                else np.concatenate(lbs).max()
            lo = max(best * (1 - zoom), shown.min())   
            hi = shown.max()                           
            pad = 0.03 * (hi - lo) if hi > lo else 0.01 * abs(hi) + 1
            ax.set_ylim(lo - pad, hi + pad)
    ylabels = {"lb": "lower bound", "ub": "upper bound", "both": "objective",
               "gap": "|UB - LB| / (1 + |UB|)  (floored at 1e-10)"}
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabels[kind] + (" (log scale)" if log else ""))
    ax.set_title(title or names[kind])
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def plot_cuts_on_slice(data, demand, S, mp, a, b, n_points=60,
                       title="Cuts vs. true recourse cost"):
    """
    Draws everything along the segment x(t) = a + t (b - a), t in [0, 1]:
    true Q (thick black), every cut (thin, coloured by kind), and the master's
    approximation max(cuts, 0) (dashed). a and b must both be feasible, e.g.
    a = initial x0 and b = the final X returned by benders_mw.
    """
    a, b = _vec(a), _vec(b)
    t = np.linspace(0, 1, n_points)
    xs = [a + ti * (b - a) for ti in t]
    Q = np.array([true_Q(data, demand, S, x) for x in xs])
    colors = {"classic": "C0", "classic (safeguard)": "C3", "mw": "C1", "independent": "C2"}
    fig, ax = plt.subplots(figsize=(8, 5))
    seen, vals = set(), []
    for c in mp.cuts:
        g = np.array([cut_value(c, x) for x in xs])
        vals.append(g)
        lab = c["kind"] if c["kind"] not in seen else None
        seen.add(c["kind"])
        ax.plot(t, g, color=colors.get(c["kind"], "gray"), lw=0.8, alpha=0.6, label=lab)
    ax.plot(t, np.maximum(np.max(vals, axis=0), 0), "k--", lw=1.5,
            label="max over cuts (master model)")
    ax.plot(t, Q, "k-", lw=2.5, label="true Q(x)")
    pad = 0.15 * (Q.max() - Q.min() + 1)
    ax.set_ylim(Q.min() - pad, Q.max() + pad)
    ax.set_xlabel("t  (x = a + t (b - a))"); ax.set_ylabel("recourse cost")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig




def default_methods():
    """label -> function(data, demand, S, max_iter) returning (X, ub, iters, mp). Edit freely."""
    return {
        "BD":     lambda d, dem, S, mi: benders_mw(d, dem, S, "BD",     max_iter=mi, verbose=False),
        "MW":          lambda d, dem, S, mi: benders_mw(d, dem, S, "MW",          max_iter=mi, verbose=False),
        "IMW": lambda d, dem, S, mi: benders_mw(d, dem, S, "IMW", max_iter=mi, verbose=False),
        "CGLP_BD":        lambda d, dem, S, mi: benders_cglp(d, dem, S, max_iter=mi, wa=0, wb=0.0, w0=1.0,
                                                          track_ub=False, verbose=False),
        "CGLP_S": lambda d, dem, S, mi: benders_cglp(d, dem, S, max_iter=mi, wa=1.0, wb=1.0, w0=1.0,
                                                          track_ub=False, verbose=False),
        "CGLP":     lambda d, dem, S, mi: benders_cglp(d, dem, S, max_iter=mi, wa=0, wb=1.0, w0=1.0,
                                                          track_ub=False, verbose=False),
    }


def _geomean(values):
    """Geometric mean. If some (but not all) values are 0 a shifted geometric mean (shift 1) is used."""
    a = np.array([v for v in values if v is not None], dtype=float)
    if len(a) == 0:
        return None
    if (a > 0).all():
        return float(np.exp(np.log(a).mean()))
    if (a == 0).all():
        return 0.0
    return float(np.exp(np.log(a + 1).mean()) - 1)
 
def _sep_time(stats):
    """Time spent generating cuts: the subproblems (fsp, osp, mw) or the CGLP."""
    return sum(stats.get(k, 0.0) for k in ("fsp", "osp", "mw", "cglp"))
 
def run_class(n_customers, n_facilities, S, n_instances=5, methods=None, max_iter=300,
              first_seed=1, check_tol=1e-6, verbose=True):
    """
    Runs every method on n_instances random instances of ONE class and returns a summary dict
    (plain numbers/strings, so json.dump(res, f) works).
      time   : geometric mean of the run time in seconds (stats["total"]: master + cut generation)
      sep    : geometric mean of the % of that time spent generating cuts
      iters, feas, opt : geometric means of iterations / feasibility cuts / optimality cuts
      n_unconv : instances that stopped at max_iter (shown in parentheses after the time)
    Instance k uses instance_no = sample_no = first_seed + k.
    """
    methods = methods or default_methods()
    mk = lambda seed: StochasticFacilityLocationProblem(n_customers, n_facilities, seed)
    d0 = mk(first_seed); dem0 = d0.generate_sample(S, first_seed)
    for f in methods.values():                                  
        try: f(d0, dem0, S, max_iter)
        except Exception: pass
    runs = {m: [] for m in methods}
    warnings = []
    for k in range(n_instances):
        seed = first_seed + k
        data = mk(seed); demand = data.generate_sample(S, seed)
        ubs = {}
        for m, f in methods.items():
            try:
                X, ub, it, mp = f(data, demand, S, max_iter)
                st = mp.stats
                runs[m].append({"seed": seed, "time": st["total"],
                                "sep": 100.0 * _sep_time(st) / st["total"], "iters": it,
                                "feas": getattr(mp, "n_feas", None), "opt": getattr(mp, "n_opt", None),
                                "converged": bool(it < max_iter), "ub": ub})
                ubs[m] = ub
            except Exception as e:
                runs[m].append({"seed": seed, "error": repr(e)})
                warnings.append(f"seed {seed}, {m}: {e!r}")
        if len(ubs) > 1:                                         
            ref = min(ubs.values())
            for m, u in ubs.items():
                if abs(u - ref) > check_tol * (1 + abs(ref)):
                    warnings.append(f"seed {seed}: {m} objective {u:.4f} differs from best {ref:.4f}")
        if verbose:
            print(f"seed {seed} done: " + ", ".join(
                f"{m} {r[-1]['time']:.2f}s/{r[-1]['iters']}it" for m, r in runs.items() if "time" in r[-1]))
    summary = {}
    for m, rs in runs.items():
        ok = [r for r in rs if "time" in r]
        summary[m] = {"n_ok": len(ok), "n_failed": len(rs) - len(ok),
                      "n_unconv": sum(not r["converged"] for r in ok),
                      **{key: _geomean([r[key] for r in ok]) for key in ("time", "sep", "iters", "feas", "opt")}}
    res = {"n_customers": n_customers, "n_facilities": n_facilities, "S": S, "n_instances": n_instances,
           "max_iter": max_iter, "summary": summary, "runs": runs, "warnings": warnings}
    if verbose:
        for w in warnings: print("WARNING:", w)
    return res
 
def _tex(text):
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
 
def _num(x, decimals=0):
    """3213.481 -> 3{,}213.48 (decimals=2); None -> --"""
    if x is None:
        return "--"
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "{,}")
 
def class_latex_rows(res, class_label=None):
    """The rows of one class: class name in a \\multirow cell, then one row per method."""
    label = class_label or rf"$I{res['n_facilities']} \times J{res['n_customers']} \times S{res['S']}$"
    items = list(res["summary"].items())
    lines = []
    for i, (m, s) in enumerate(items):
        first = rf"\multirow{{{len(items)}}}{{*}}{{{label}}}" if i == 0 else ""
        if s["time"] is None:                                    
            cells = ["--"] * 5
        else:
            t = _num(s["time"], 2) + (rf"\,({s['n_unconv']})" if s["n_unconv"] else "")
            cells = [t, _num(s["sep"], 1), _num(s["iters"]), _num(s["feas"]), _num(s["opt"])]
        lines.append(" & ".join([first, _tex(m)] + cells) + r" \\")
    for w in res["warnings"]:
        lines.append("% WARNING: " + w.replace("\n", " "))
    return "\n".join(lines)
 
def latex_table(results, caption=None, label="tab:results", class_labels=None):
    """Complete table from one result or a list of results (one per class)."""
    if isinstance(results, dict):
        results = [results]
    blocks = [class_latex_rows(r, class_labels[k] if class_labels else None) for k, r in enumerate(results)]
    ns = sorted({r["n_instances"] for r in results})
    n = str(ns[0]) if len(ns) == 1 else f"{ns[0]}--{ns[-1]}"
    caption = caption or (rf"Results (geometric means over {n} instances per class). Class: customers $\times$ "
                          rf"facilities, {results[0]['S']} scenarios. Time in seconds; sep: percentage of the time "
                          rf"spent generating cuts; iter.s: main iterations; \# feas/\# opt: feasibility/optimality "
                          rf"cuts generated. In parentheses: instances that reached the iteration limit.")
    return "\n".join([
        r"% requires \usepackage{booktabs} and \usepackage{multirow}",
        r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"Class & Method & Time (s) & sep (\%) & iter.s & \# feas & \# opt \\", r"\midrule",
        ("\n" + r"\midrule" + "\n").join(blocks),
        r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    
    
    
    



METHOD_COLORS = {
    "BD":      "#0072B2",   # blue
    "MW":      "#D55E00",   # vermillion
    "IMW":     "#009E73",   # green
    "CGLP_BD": "#CC79A7",   # pink
    "CGLP_S":  "#E69F00",   # orange
    "CGLP":    "#000000",   # black
}
_EXTRA = ["#56B4E9", "#F0E442", "#8C564B", "#7F7F7F"]   

def method_color(label):
    """Fixed colour per label; an unknown label gets the next spare colour and keeps it."""
    if label not in METHOD_COLORS:
        METHOD_COLORS[label] = _EXTRA[len(METHOD_COLORS) % len(_EXTRA)]
    return METHOD_COLORS[label]


def plot_convergence_color(runs, kind="both", log=None, title=None, zoom=0.05,
                     start_iter=1, end_iter=None):
    """
    runs : dict {label: mp}, where mp is the 4th value returned by benders_mw
    kind : "lb" | "ub" | "both" | "gap"
    log  : True / False = log y-axis. None (default) = log for "gap", linear otherwise.
    start_iter, end_iter : first / last iteration to show (end_iter=None: until the end).
           The y-axis is fitted to the visible iterations only.
    zoom : linear bound plots only: never show more than this fraction below the best bound.
           zoom=None shows everything.
    Each label always gets the same colour (see METHOD_COLORS).
    """
    if kind not in ("lb", "ub", "both", "gap"):
        raise ValueError('kind must be "lb", "ub", "both" or "gap"')
    if log is None:
        log = (kind == "gap")
    names = {"lb": "Lower bound", "ub": "Upper bound", "both": "Lower and upper bound",
             "gap": "Relative gap"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ubs, lbs = [], []
    for label, mp in runs.items():
        h = mp.history
        it, lb, ub = np.array(h["it"]), np.array(h["lb"], dtype=float), np.array(h["ub"], dtype=float)
        vis = it >= start_iter                     
        if end_iter is not None:
            vis &= it <= end_iter
        it, lb, ub = it[vis], lb[vis], ub[vis]
        c = method_color(label)                    
        ok = np.isfinite(ub)                       
        ubs.append(ub[ok]); lbs.append(lb)

        def draw(x, y, style, lab):
            y = np.array(y, dtype=float)
            if log:
                y = np.where(y > 0, y, np.nan)     
            good = np.isfinite(y)
            ax.plot(x[good], y[good], style, ms=3, color=c, label=lab)

        if kind in ("ub", "both"):
            draw(it[ok], ub[ok], "-o", f"{label} UB" if kind == "both" else label)
        if kind in ("lb", "both"):
            draw(it, lb, "--s" if kind == "both" else "-s", f"{label} LB" if kind == "both" else label)
        if kind == "gap":
            gap = np.abs(ub - lb) / (1 + np.abs(ub))
            gap = np.maximum(gap[ok], 1e-10)       
            draw(it[ok], gap, "-o", label)

    if log:
        ax.set_yscale("log")
    elif zoom and kind != "gap":
        shown = {"ub": ubs, "lb": lbs, "both": ubs + lbs}[kind]
        shown = np.concatenate([v[np.isfinite(v)] for v in shown]) if shown else np.array([])
        if len(shown) > 0:
            best = np.concatenate(ubs).min() if kind != "lb" and sum(len(u) for u in ubs) > 0 \
                   else np.concatenate(lbs).max()
            lo = max(best * (1 - zoom), shown.min())   
            hi = shown.max()                           
            pad = 0.03 * (hi - lo) if hi > lo else 0.01 * abs(hi) + 1
            ax.set_ylim(lo - pad, hi + pad)
    ylabels = {"lb": "lower bound", "ub": "upper bound", "both": "objective",
               "gap": "|UB - LB| / (1 + |UB|)  (floored at 1e-10)"}
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabels[kind] + (" (log scale)" if log else ""))
    ax.set_title(title or names[kind])
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig




CGLP_WEIGHTS = {"CGLP":    (0.0, 1.0, 1.0),     
                "CGLP_S":  (1.0, 1.0, 1.0),     
                "CGLP_BD": (0.0, 0.0, 1.0)}     
CUT_COLORS = {"BD": "#0072B2", "MW": "#D55E00", "IMW": "#009E73",
              "CGLP_BD": "#CC79A7", "CGLP_S": "#E69F00", "CGLP": "#000000"}


def _aggregate_cut(alphas, betas, demand, S, kind, point):
    I, J = len(betas[0]), len(alphas[0])
    const = sum(alphas[s][j] * demand[j, s] for s in range(S) for j in range(J)) / S
    coef = np.array([sum(betas[s][i] for s in range(S)) / S for i in range(I)])
    return {"kind": kind, "const": const, "coef": coef, "point": _vec(point)}


def master_point_from_run(mp, k):
    """
    A realistic master solution from a finished CLASSIC run (benders_mw(..., mode="classic")):
    the point the master returned when it produced cut number k, and the eta it had there
    (eta = max(0, largest earlier cut at that point), since eta is as small as it is allowed to be).
    Returns (X_bar as dict, eta_bar).
    """
    cuts = mp.cuts
    x = cuts[k]["point"]
    eta = max([0.0] + [cut_value(c, x) for c in cuts[:k]])
    return {i: float(x[i]) for i in range(len(x))}, eta


def cuts_at_point(data, demand, S, X_bar, eta_bar=0.0, x0=None, methods=("BD", "MW", "IMW", "CGLP", "CGLP_S", "CGLP_BD")):
    """
    The optimality cut each method generates from the SAME master solution (X_bar, eta_bar).
      BD       classic cut: the dual of the OSP at X_bar (what the solver returns)
      MW       Magnanti-Wong: among the optimal duals at X_bar, best at x0
      IMW      independent MW: best at x0, with no tightness requirement (cut is at x0, not X_bar)
      CGLP...  the CGLP cut at (X_bar, eta_bar), divided by pi0 so it reads eta >= const + coef.x
    eta_bar only matters for the CGLP cuts; with eta_bar = 0 you get the cut of the first iteration.
    x0 defaults to initial_x0(...). X_bar must have enough total capacity for every scenario.
    """
    I, J = data.n_facilities, data.n_customers
    X = {i: float(X_bar[i]) for i in range(I)}
    D_max = max(sum(demand[j, s] for j in range(J)) for s in range(S))
    if sum(X.values()) < D_max - 1e-9:
        raise ValueError("X_bar cannot serve every scenario: use a feasible master solution.")
    x0 = x0 if x0 is not None else initial_x0(data, demand, S)
    cuts = {}
    osp = OSPAll(data, demand, S, X); osp.solve()
    z = osp.objectives(); a, b = osp.get_duals()
    if "BD" in methods:
        cuts["BD"] = _aggregate_cut(a, b, demand, S, "classic", X)
    if "MW" in methods:
        g = MWCutAll(data, demand, S, x0, X_bar=X, z_list=z); g.solve()
        cuts["MW"] = _aggregate_cut(*g.get_duals(), demand, S, "mw", X)
    if "IMW" in methods:
        g = MWCutAll(data, demand, S, x0); g.solve()
        cuts["IMW"] = _aggregate_cut(*g.get_duals(), demand, S, "independent", x0)
    for name in methods:
        if name in CGLP_WEIGHTS:
            wa, wb, w0 = CGLP_WEIGHTS[name]
            cg = CGLP(data, demand, S, wb=wb, w0=w0, wa=wa)
            cg.solve(X, eta_bar)
            const, coef, pi0 = cg.get_cut()
            if pi0 > 1e-9:
                cuts[name] = {"kind": "cglp", "const": const / pi0, "coef": coef / pi0, "point": _vec(X)}
            else:
                print(f"{name}: no optimality cut at this point (pi0 = 0, feasibility cut) - skipped")
    return cuts


def compare_cuts(data, demand, S, cuts, X_bar, x0=None, n_samples=100, seed=0, ref="BD", tol=1e-6,
                 future=None):
    """
    One row per method. Q is the true recourse cost; 'gap' = 100 (Q - cut) / Q, so 0 = touching Q.
      gap_Xbar    gap at the master solution the cuts were made for (0 for BD, MW, CGLP_BD)
      gap_x0      gap at the core point x0 (what MW and IMW try to make small)
      gap_mean    mean gap over random feasible points (how good the cut is elsewhere)
      max_viol    max over those points of (cut - Q): must be <= 0 for a valid cut
      mean_diff_vs_ref : mean of 100 (cut - ref cut) / Q over the points (positive = higher than ref)
      better/worse: % of the points where the cut is higher / lower than the `ref` cut (by more than tol*Q)
      same_as_ref : the cut equals the reference cut at every point tested
    future: list of points the algorithm visits later (future_points_from_run). If given, three
    columns are added:  gap_future_%  = mean gap over those points,
                        gap_last_%    = gap at the last of them (the final solution if you passed it),
                        diff_future_vs_ref_% = mean of 100 (cut - ref cut) / Q there.
    These matter more late in a run than the random-point columns.
    """
    x0 = _vec(x0 if x0 is not None else initial_x0(data, demand, S))
    xb = _vec(X_bar)
    pts = [xb, x0] + random_feasible_points(data, demand, S, n_samples, seed)
    Q = np.array([true_Q(data, demand, S, x) for x in pts])
    V = {m: np.array([cut_value(c, x) for x in pts]) for m, c in cuts.items()}
    base = V[ref] if ref in V else None
    if future:
        Qf = np.array([true_Q(data, demand, S, x) for x in future])
        Vf = {m: np.array([cut_value(c, x) for x in future]) for m, c in cuts.items()}
    rows = []
    for m, v in V.items():
        gap = 100 * (Q - v) / np.abs(Q)
        row = {"method": m, "gap_Xbar_%": gap[0], "gap_x0_%": gap[1], "gap_mean_%": gap[2:].mean(),
               "max_viol": (v - Q).max()}
        if base is not None:
            d = (v - base)[2:] / np.abs(Q[2:])
            row.update({"mean_diff_vs_" + ref + "_%": 100 * d.mean(),
                        "better_than_" + ref + "_%": 100 * (d > tol).mean(),
                        "worse_than_" + ref + "_%": 100 * (d < -tol).mean(),
                        "same_as_" + ref: bool(np.all(np.abs(v - base) <= tol * np.abs(Q)))})
        if future:
            gf = 100 * (Qf - Vf[m]) / np.abs(Qf)
            row["gap_future_%"] = gf.mean(); row["gap_last_%"] = gf[-1]
            if ref in Vf:
                row["diff_future_vs_" + ref + "_%"] = 100 * ((Vf[m] - Vf[ref]) / np.abs(Qf)).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def core_point_from_run(data, demand, S, mp, k, mix=0.5):
    """
    The MW point x0 that benders_mw would be using at the master point of cut number k, if the
    master had followed the classic run `mp`: start at initial_x0 and, for every optimality
    iteration before k, update  x0 <- mix * x0 + (1 - mix) * X   (eq. 28, as in benders_mw).
    This is a replay along the classic run's points; a real IMW run has its own path of master
    points, so its x0 would differ a little, but it moves the same way.
    Use the same mix as in benders_mw.
    """
    x0 = _vec(initial_x0(data, demand, S))
    for c in mp.cuts[:k]:
        x0 = mix * x0 + (1 - mix) * c["point"]
    return {i: float(x0[i]) for i in range(len(x0))}


def future_points_from_run(mp, k, n=5, X_final=None):
    """
    The next n master points of the classic run after the one of cut k (these are where the
    algorithm goes next, so this is where the cut has to be useful), plus the final solution
    X_final (the X returned by benders_mw) if given. Returns a list of arrays.
    """
    pts = [c["point"] for c in mp.cuts[k + 1:k + 1 + n]]
    if X_final is not None:
        pts.append(_vec(X_final))
    return pts


def plot_cut_comparison(data, demand, S, cuts, X_bar, x0=None, n_points=60, title=None):
    """
    The true Q(x) and every method's cut along the segment x(t) = x0 + t (X_bar - x0):
    t = 0 is the core point x0, t = 1 the master solution the cuts were generated at.
    """
    xb = _vec(X_bar); x0 = _vec(x0 if x0 is not None else initial_x0(data, demand, S))
    t = np.linspace(0, 1, n_points)
    xs = [x0 + ti * (xb - x0) for ti in t]
    Q = np.array([true_Q(data, demand, S, x) for x in xs])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(t, Q, "k-", lw=2.5, label=r"$Q^P(x)$")
    for k, (m, c) in enumerate(cuts.items()):
        ax.plot(t, [cut_value(c, x) for x in xs], lw=1.4, ls=["-", "--", "-.", ":"][k % 4],
                color=CUT_COLORS.get(m, "gray"), label=m)
    ax.axvline(0, color="gray", lw=0.6); ax.axvline(1, color="gray", lw=0.6)
    ax.set_xlabel(r"$t$   ($x = x^0 + t(\bar x - x^0)$)"); ax.set_ylabel("recourse cost")
    ax.set_title(title or "Cuts from the same master solution"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig






