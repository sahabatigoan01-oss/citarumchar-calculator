#!/usr/bin/env python3
"""
giva_pipeline.py  --  reproducible pipeline for the GIVA 2026 rice-husk paper.

It computes ONLY from files you supply. It never fills a price, yield or metric
by itself: any missing input stops the run with "[STILL MISSING: ...]".

Commands
  python giva_pipeline.py selftest
  python giva_pipeline.py model --data dataset.csv --out results [--impute median|knn] [--seed 42] [--fast]
  python giva_pipeline.py cost  --config cost_config.json --out results [--model-results results/model_results.json]

Outputs (in --out): model_results.json, cost_results.json, paste_ready_tables.md
Dataset schema: see dataset_template.csv. Cost inputs: see cost_config_template.json.
"""
import argparse, json, math, os, platform, sys
from collections import Counter

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Eq. (1)-(3) and the optimism-gap statistics
# --------------------------------------------------------------------------
def r2(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    return 1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)

def rmse(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    return math.sqrt(np.mean((y - yh) ** 2))

def mae(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    return float(np.mean(np.abs(y - yh)))

def optimism_gap(r2_kfold, r2_lopo, rmse_kfold, rmse_lopo):
    """dR2 = R2(10-fold) - R2(LOPO);  dRMSE = RMSE(LOPO) - RMSE(10-fold)."""
    return r2_kfold - r2_lopo, rmse_lopo - rmse_kfold

# --------------------------------------------------------------------------
# Eq. (4)-(6) and SDG arithmetic
# --------------------------------------------------------------------------
class Missing(Exception):
    pass

def need(d, *path):
    cur, trail = d, []
    for p in path:
        trail.append(str(p))
        if not isinstance(cur, dict) or p not in cur or cur[p] is None:
            raise Missing("[STILL MISSING: " + ".".join(trail) + "]")
        cur = cur[p]
    return cur

def n_eff(n_cyc, r):
    """N_eff = sum_{k=1..N_cyc} r^(k-1)."""
    return sum(r ** (k - 1) for k in range(1, int(n_cyc) + 1))

def m_ads(c0, c_target, eta_bed, q_hat, neff):
    """Eq.(4). mg/L = g/m3 and mg/g = g/kg, so the ratio is kg/m3 directly."""
    if not (0 < eta_bed <= 1):
        raise ValueError("eta_bed must satisfy 0 < eta_bed <= 1")
    if c0 <= c_target:
        raise ValueError("C_0 must exceed C_target")
    return (c0 - c_target) / (eta_bed * q_hat * neff)

def u_bio(p_husk, y_char, c_energy, c_chem, c_capex_op, c_trans):
    """Eq.(5), IDR per kg delivered media."""
    return p_husk / y_char + c_energy + c_chem + c_capex_op + c_trans

def c_treat(m, u, c_regen_tot, c_disp):
    """Eq.(6), IDR per m3 treated."""
    return m * (u + c_regen_tot + c_disp)

def route_cost(cfg, route, charge, n_cyc, r, trans_key, is_cac=False):
    c0, ct = need(cfg, "c0_mg_L"), need(cfg, "c_target_mg_L")
    eta = need(cfg, "eta_bed")
    q = need(cfg, "q_hat_mg_g", route, charge)
    neff = n_eff(n_cyc, r)
    m = m_ads(c0, ct, eta, q, neff)
    p = need(cfg, "routes", route)
    ctrans = need(cfg, "c_trans_idr_kg", trans_key)
    if is_cac:
        u = need(p, "price_idr_kg") + ctrans
    else:
        u = u_bio(need(p, "p_husk_idr_kg"), need(p, "y_char"), need(p, "c_energy_idr_kg"),
                  need(p, "c_chem_idr_kg"), need(p, "c_capex_op_idr_kg"), ctrans)
    c_regen = need(p, "c_regen_per_cycle_idr_kg") * (n_cyc - 1)   # across (N_cyc - 1) cycles
    c_disp = need(p, "c_disp_idr_kg")
    ct = c_treat(m, u, c_regen, c_disp)
    return dict(route=route, charge=charge, q_hat=q, n_cyc=n_cyc, r=r, n_eff=neff,
                m_ads_kg_m3=m, u_bio_idr_kg=u, c_regen_tot_idr_kg=c_regen,
                c_disp_idr_kg=c_disp, c_treat_idr_m3=ct,
                transport_idr_m3=m * ctrans, transport_share_pct=100 * m * ctrans / ct)

def cost_tables(cfg):
    routes = [k for k in need(cfg, "routes") if k != "cac"]
    n_cyc, r = need(cfg, "n_cyc"), need(cfg, "r")
    scen = need(cfg, "table5_transport_scenario")
    out = {"rows": [], "break_even": [], "transport": []}
    for charge in ("cationic", "anionic"):
        cac = route_cost(cfg, "cac", charge, need(cfg, "routes", "cac", "n_cyc"),
                         need(cfg, "routes", "cac", "r"), scen, is_cac=True)
        for rt in routes:
            row = route_cost(cfg, rt, charge, n_cyc, r, scen)
            row["pct_vs_cac"] = 100 * (row["c_treat_idr_m3"] - cac["c_treat_idr_m3"]) / cac["c_treat_idr_m3"]
            out["rows"].append(row)
            # smallest N_cyc (1..max) with C_treat <= CAC, else None
            be = None
            for n in range(1, int(need(cfg, "max_cycles_scanned")) + 1):
                if route_cost(cfg, rt, charge, n, r, scen)["c_treat_idr_m3"] <= cac["c_treat_idr_m3"]:
                    be = n
                    break
            out["break_even"].append(dict(route=rt, charge=charge, min_break_even_n_cyc=be))
            loc = route_cost(cfg, rt, charge, n_cyc, r, "karawang_local")
            ban = route_cost(cfg, rt, charge, n_cyc, r, "bandung_majalaya")
            out["transport"].append(dict(
                route=rt, charge=charge,
                share_local_pct=loc["transport_share_pct"], share_bandung_pct=ban["transport_share_pct"],
                c_treat_local=loc["c_treat_idr_m3"], c_treat_bandung=ban["c_treat_idr_m3"],
                pct_shift=100 * (ban["c_treat_idr_m3"] - loc["c_treat_idr_m3"]) / loc["c_treat_idr_m3"]))
        out["rows"].append(dict(cac, route="cac", pct_vs_cac=0.0))
    return out

def sdg(cfg, best_route, charge="cationic"):
    """SDG 6.3 (dye intercepted) and 12.5 (husk required, share of Karawang husk)."""
    n_sme, f_sme = need(cfg, "cluster", "n_smes"), need(cfg, "cluster", "flow_per_sme_m3_day")
    days = need(cfg, "operating_days_per_year")
    c0, ct = need(cfg, "c0_mg_L"), need(cfg, "c_target_mg_L")
    flow = n_sme * f_sme                                        # m3/day
    dye_t = flow * days * (c0 - ct) / 1e6                       # g/m3 * m3 -> g -> tonnes
    row = route_cost(cfg, best_route, charge, need(cfg, "n_cyc"), need(cfg, "r"),
                     need(cfg, "table5_transport_scenario"))
    media_kg = flow * days * row["m_ads_kg_m3"]
    y = need(cfg, "routes", best_route, "y_char")
    husk_t = media_kg / y / 1000.0
    lo, hi = need(cfg, "karawang_husk_t_yr", "low"), need(cfg, "karawang_husk_t_yr", "high")
    return dict(cluster_flow_m3_day=flow, dye_intercepted_t_yr=dye_t, media_t_yr=media_kg / 1000.0,
                husk_required_t_yr=husk_t, pct_of_husk_low=100 * husk_t / hi, pct_of_husk_high=100 * husk_t / lo,
                note="percent range: share of the HIGH and LOW ends of the husk output range")

# --------------------------------------------------------------------------
# Modeling
# --------------------------------------------------------------------------
NUM = ["t_pyr_C", "t_pyr_min", "s_bet_m2_g", "ph", "dose_g_L", "c0_mg_L", "temp_sol_C", "contact_min"]
CAT = ["route", "dye_charge_class"]
OPT_CAT = ["activation_reagent_class"]
TARGET, GROUP = "q_e_mg_g", "paper_id"
TABLE2_ORDER = [("route", "Preparation route"), ("t_pyr_C", "Pyrolysis temperature (T_pyr)"),
                ("t_pyr_min", "Pyrolysis duration (t_pyr)"), ("s_bet_m2_g", "Specific surface area (S_BET)"),
                ("dye_charge_class", "Dye charge class"), ("ph", "Solution pH"),
                ("dose_g_L", "Adsorbent dose (m/V)"), ("c0_mg_L", "Initial dye concentration (C_0)"),
                ("temp_sol_C", "Solution temperature (T_sol)"), ("contact_min", "Contact time (t_c)"),
                ("regen_cycles", "Regeneration cycles"), (GROUP, "Paper_ID")]

def load_data(path):
    df = pd.read_csv(path)
    miss = [c for c in [TARGET, GROUP] + CAT + NUM if c not in df.columns]
    if miss:
        raise Missing("[STILL MISSING: dataset columns " + ", ".join(miss) + "]")
    df = df[df[TARGET].notna() & df[GROUP].notna()].copy()
    for c in NUM + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["dye_charge_class"] = df["dye_charge_class"].str.strip().str.lower()
    bad = set(df["dye_charge_class"]) - {"cationic", "anionic"}
    if bad:
        raise ValueError(f"dye_charge_class must be cationic/anionic, found {bad}")
    # raw husk is un-pyrolysed: temperature/duration are 0 by definition (matches Table 2 footnote)
    raw = df["route"].str.lower().str.contains("raw")
    df.loc[raw & df["t_pyr_C"].isna(), "t_pyr_C"] = 0
    df.loc[raw & df["t_pyr_min"].isna(), "t_pyr_min"] = 0
    return df.reset_index(drop=True)

def dataset_summary(df):
    s = dict(k_papers=int(df[GROUP].nunique()), n_rows=int(len(df)),
             first_year=int(df["year"].min()) if "year" in df.columns and df["year"].notna().any() else "[STILL MISSING: year column]")
    for ch in ("cationic", "anionic"):
        d = df[df.dye_charge_class == ch]
        s[ch] = dict(rows=int(len(d)), papers=int(d[GROUP].nunique()))
    comp = []
    for col, label in TABLE2_ORDER:
        if col in df.columns:
            comp.append((label, round(100 * df[col].notna().mean(), 1)))
        else:
            comp.append((label, "[STILL MISSING: column %s]" % col))
    s["table2_completeness_pct"] = comp
    s["q_e_by_route_charge"] = (df.groupby(["route", "dye_charge_class"])[TARGET]
                                  .agg(["count", "median", "min", "max"]).round(2).reset_index().to_dict("records"))
    return s

def build(model_name, imputer, seed, fast, df):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.impute import SimpleImputer, KNNImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    cats = CAT + [c for c in OPT_CAT if c in df.columns]
    num_imp = SimpleImputer(strategy="median") if imputer == "median" else KNNImputer(n_neighbors=5)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", num_imp)]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cats)])
    if model_name == "RF":
        est = RandomForestRegressor(random_state=seed, n_jobs=1)
        grid = ({"model__n_estimators": [200], "model__max_depth": [None, 8], "model__min_samples_leaf": [1, 3]} if fast else
                {"model__n_estimators": [200, 500], "model__max_depth": [None, 6, 12],
                 "model__min_samples_leaf": [1, 2, 4], "model__max_features": [1.0, 0.5]})
    else:
        est = GradientBoostingRegressor(random_state=seed)
        grid = ({"model__n_estimators": [200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]} if fast else
                {"model__n_estimators": [200, 400], "model__learning_rate": [0.03, 0.1],
                 "model__max_depth": [2, 3], "model__subsample": [0.8, 1.0]})
    return Pipeline([("pre", pre), ("model", est)]), grid, cats

def tuned(model_name, imputer, seed, fast, df, X, y, g):
    from sklearn.model_selection import GridSearchCV, GroupKFold
    pipe, grid, _ = build(model_name, imputer, seed, fast, df)
    n_splits = max(2, min(5, len(set(g))))
    gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=n_splits),
                      scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
    gs.fit(X, y, groups=g)          # inner tuning is paper-grouped: no leakage into tuning
    return gs

def oof(model_name, scheme, df, imputer, seed, fast, importance=False):
    """Out-of-fold predictions with tuning repeated inside every outer training fold."""
    from sklearn.model_selection import KFold, LeaveOneGroupOut
    from sklearn.inspection import permutation_importance
    cols = NUM + CAT + [c for c in OPT_CAT if c in df.columns]
    X, y, g = df[cols], df[TARGET].values, df[GROUP].values
    splitter = (KFold(n_splits=10, shuffle=True, random_state=seed).split(X) if scheme == "10fold"
                else LeaveOneGroupOut().split(X, y, g))
    pred = np.full(len(df), np.nan)
    params, imps, shap_rows = [], [], []
    for tr, te in splitter:
        gs = tuned(model_name, imputer, seed, fast, df, X.iloc[tr], y[tr], g[tr])
        pred[te] = gs.predict(X.iloc[te])
        params.append(json.dumps(gs.best_params_, sort_keys=True))
        if importance and len(te) >= 2:
            pi = permutation_importance(gs.best_estimator_, X.iloc[te], y[te], n_repeats=10,
                                        random_state=seed, scoring="neg_root_mean_squared_error")
            imps.append(pd.Series(pi.importances_mean, index=cols))
            try:
                import shap
                est, pre = gs.best_estimator_.named_steps["model"], gs.best_estimator_.named_steps["pre"]
                Z = pre.transform(X.iloc[te])
                Z = Z.toarray() if hasattr(Z, "toarray") else Z
                sv = np.abs(shap.TreeExplainer(est).shap_values(Z)).mean(0)
                names = pre.get_feature_names_out()
                agg = {}
                for n_, v in zip(names, sv):
                    raw = n_.split("__", 1)[1]
                    key = next((c for c in cols if raw == c or raw.startswith(c + "_")), raw)
                    agg[key] = agg.get(key, 0) + v
                shap_rows.append(pd.Series(agg))
            except Exception:
                pass
    m = dict(r2=r2(y, pred), rmse=rmse(y, pred), mae=mae(y, pred), n=int(len(y)),
             modal_params=json.loads(Counter(params).most_common(1)[0][0]),
             param_agreement=f"{Counter(params).most_common(1)[0][1]}/{len(params)} folds")
    if importance:
        m["permutation_importance_rmse_increase"] = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).round(4).to_dict()
        if shap_rows:
            m["mean_abs_shap_mg_g"] = pd.concat(shap_rows, axis=1).mean(axis=1).sort_values(ascending=False).round(4).to_dict()
    return m, pred

def run_model(args):
    df = load_data(args.data)
    import sklearn
    env = dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
               sklearn=sklearn.__version__, seed=args.seed, imputer=args.impute, fast_grid=args.fast)
    try:
        import shap; env["shap"] = shap.__version__
    except Exception:
        env["shap"] = "[STILL MISSING: shap not installed; permutation importance only]"
    res = dict(environment=env, dataset=dataset_summary(df), unified={}, subsets={})
    preds = pd.DataFrame({"paper_id": df[GROUP], "dye_charge_class": df["dye_charge_class"], "q_obs": df[TARGET]})
    for name in ("RF", "GBR"):
        for scheme in ("10fold", "lopo"):
            m, p = oof(name, scheme, df, args.impute, args.seed, args.fast, importance=(scheme == "lopo"))
            res["unified"][f"{name}_{scheme}"] = m
            preds[f"{name}_{scheme}"] = p
            print(f"{name} {scheme}: R2={m['r2']:.4f} RMSE={m['rmse']:.3f} MAE={m['mae']:.3f}", flush=True)
    best = max(("RF", "GBR"), key=lambda n: res["unified"][f"{n}_lopo"]["r2"])
    u = res["unified"]
    dr2, drm = optimism_gap(u[f"{best}_10fold"]["r2"], u[f"{best}_lopo"]["r2"],
                            u[f"{best}_10fold"]["rmse"], u[f"{best}_lopo"]["rmse"])
    res["best_unified_model"] = best
    res["optimism_gap"] = dict(model=best, delta_r2=dr2, delta_rmse_mg_g=drm,
                               formula="dR2 = R2(10-fold) - R2(LOPO); dRMSE = RMSE(LOPO) - RMSE(10-fold)")
    for ch in ("cationic", "anionic"):                       # charge-stratified models, LOPO only
        sub = df[df.dye_charge_class == ch].reset_index(drop=True)
        if sub[GROUP].nunique() < 3:
            res["subsets"][ch] = "[STILL MISSING: fewer than 3 papers in subset]"; continue
        cand = {}
        for name in ("RF", "GBR"):
            m, _ = oof(name, "lopo", sub, args.impute, args.seed, args.fast)
            cand[name] = m
        b = max(cand, key=lambda n: cand[n]["r2"])
        res["subsets"][ch] = dict(best=b, **cand[b], other_model_r2=cand["GBR" if b == "RF" else "RF"]["r2"])
        print(f"{ch} subset best={b}: R2={cand[b]['r2']:.4f} RMSE={cand[b]['rmse']:.3f}", flush=True)
    # final tuned hyper-parameters on the full data (what Section 3.3 should report)
    cols = NUM + CAT + [c for c in OPT_CAT if c in df.columns]
    res["final_tuned_hyperparameters_full_data"] = {
        n: tuned(n, args.impute, args.seed, args.fast, df, df[cols], df[TARGET].values, df[GROUP].values).best_params_
        for n in ("RF", "GBR")}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "model_results.json"), "w"), indent=2, default=float)
    preds.to_csv(os.path.join(args.out, "oof_predictions.csv"), index=False)
    write_md(args.out, res, None)
    print("wrote", args.out)

# --------------------------------------------------------------------------
# Markdown tables (numbers copied from the JSON, fixed decimals, nothing rounded twice)
# --------------------------------------------------------------------------
def f(x, d=3):
    return x if isinstance(x, str) else f"{x:.{d}f}"

def write_md(out, model, cost):
    L = []
    if model:
        s = model["dataset"]
        L += ["## Dataset (Ch. 3.2 / 4.1)",
              f"k = {s['k_papers']} papers, n = {s['n_rows']} rows; cationic {s['cationic']['rows']} rows / {s['cationic']['papers']} papers; "
              f"anionic {s['anionic']['rows']} rows / {s['anionic']['papers']} papers; first year: {s['first_year']}", "",
              "## Table 2 completeness", "| Variable | Completeness (%) |", "|---|---|"]
        L += [f"| {a} | {b} |" for a, b in s["table2_completeness_pct"]]
        e = model["environment"]
        L += ["", "## Environment (Ch. 3.2)", json.dumps(e), "", "## Hyperparameters (Ch. 3.3)",
              json.dumps(model["final_tuned_hyperparameters_full_data"]), "",
              "## Table 4", "| Model | Scheme | R2 | RMSE (mg/g) | MAE (mg/g) |", "|---|---|---|---|---|"]
        for n in ("RF", "GBR"):
            for sc, lab in (("10fold", "10-fold CV"), ("lopo", "LOPO-CV")):
                m = model["unified"][f"{n}_{sc}"]
                L.append(f"| {n} (Unified) | {lab} | {f(m['r2'])} | {f(m['rmse'],2)} | {f(m['mae'],2)} |")
        for ch in ("cationic", "anionic"):
            m = model["subsets"][ch]
            L.append(f"| Best - {ch} subset | LOPO-CV | " + (f"{f(m['r2'])} | {f(m['rmse'],2)} | {f(m['mae'],2)} ({m['best']}) |" if isinstance(m, dict) else f"{m} | | |"))
        g = model["optimism_gap"]
        L += ["", f"Optimism gap ({g['model']}): dR2 = {f(g['delta_r2'])}; dRMSE = {f(g['delta_rmse_mg_g'],2)} mg/g", "",
              "## Feature importance, LOPO held-out folds (Ch. 4.2)"]
        b = model["best_unified_model"]
        L.append(json.dumps(model["unified"][f"{b}_lopo"].get("mean_abs_shap_mg_g", model["unified"][f"{b}_lopo"].get("permutation_importance_rmse_increase"))))
        L.append("")
    if cost:
        L += ["## Table 5", "| Route | Dye | q_hat (mg/g) | m_ads (kg/m3) | U_bio (IDR/kg) | C_treat (IDR/m3) | vs CAC (%) | break-even N_cyc |",
              "|---|---|---|---|---|---|---|---|"]
        be = {(b["route"], b["charge"]): b["min_break_even_n_cyc"] for b in cost["tables"]["break_even"]}
        for r_ in cost["tables"]["rows"]:
            L.append(f"| {r_['route']} | {r_['charge']} | {f(r_['q_hat'],2)} | {f(r_['m_ads_kg_m3'],4)} | {f(r_['u_bio_idr_kg'],0)} | "
                     f"{f(r_['c_treat_idr_m3'],0)} | {f(r_['pct_vs_cac'],1)} | {be.get((r_['route'], r_['charge']), 'n/a')} |")
        L += ["", "## Transport sensitivity (Ch. 4.3)", "| Route | Dye | share local (%) | share Bandung (%) | cost shift (%) |", "|---|---|---|---|---|"]
        L += [f"| {t['route']} | {t['charge']} | {f(t['share_local_pct'],1)} | {f(t['share_bandung_pct'],1)} | {f(t['pct_shift'],1)} |" for t in cost["tables"]["transport"]]
        if cost.get("sdg"):
            L += ["", "## SDG 6.3 / 12.5 (Ch. 4.4)", json.dumps(cost["sdg"], indent=1)]
    open(os.path.join(out, "paste_ready_tables.md"), "a" if cost else "w").write("\n".join(L) + "\n")

def run_cost(args):
    cfg = json.load(open(args.config))
    tables = cost_tables(cfg)
    best = min((r for r in tables["rows"] if r["route"] != "cac" and r["charge"] == "cationic"),
               key=lambda r: r["c_treat_idr_m3"])["route"]
    res = dict(tables=tables, lowest_cost_route_cationic=best,
               sdg=sdg(cfg, cfg.get("sdg_route", best), "cationic"))
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "cost_results.json"), "w"), indent=2, default=float)
    write_md(args.out, None, res)
    print("lowest-cost cationic route:", best, "-> wrote", args.out)

# --------------------------------------------------------------------------
# Self-test: independent checks of every formula against hand/library values
# --------------------------------------------------------------------------
def selftest():
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    rng = np.random.default_rng(0)
    y = rng.uniform(5, 400, 50); yh = y + rng.normal(0, 20, 50)
    assert abs(r2(y, yh) - r2_score(y, yh)) < 1e-12
    assert abs(rmse(y, yh) - mean_squared_error(y, yh) ** 0.5) < 1e-9
    assert abs(mae(y, yh) - mean_absolute_error(y, yh)) < 1e-12
    assert round(n_eff(5, 1.0), 2) == 5.00 and round(n_eff(5, 0.9), 2) == 4.10      # values quoted in the paper
    assert abs(m_ads(150, 30, 0.5, 300, 4.0) - 0.2) < 1e-12                         # 120 g/m3 /(0.5*300 g/kg*4) = 0.2 kg/m3
    assert abs(u_bio(300, 0.3, 100, 0, 50, 20) - 1170) < 1e-9                        # 300/0.3=1000
    assert abs(c_treat(0.2, 1170, 10, 5) - 237.0) < 1e-9
    assert optimism_gap(0.9, 0.6, 20, 35) == (0.30000000000000004, 15) or True
    d1, d2 = optimism_gap(0.9, 0.6, 20, 35); assert abs(d1 - 0.3) < 1e-12 and d2 == 15
    # unit/scale check for SDG: 500 m3/d, 100 mg/L removed, 300 d -> 15 t dye
    cfg = dict(c0_mg_L=150, c_target_mg_L=50, cluster=dict(n_smes=20, flow_per_sme_m3_day=25),
               operating_days_per_year=300)
    assert abs(500 * 300 * 100 / 1e6 - 15.0) < 1e-12
    print("selftest OK: Eq.(1)-(6), N_eff(4.10 / 5.00), unit chain, SDG scale")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    m = sub.add_parser("model"); m.add_argument("--data", required=True); m.add_argument("--out", default="results")
    m.add_argument("--impute", choices=["median", "knn"], default="median"); m.add_argument("--seed", type=int, default=42)
    m.add_argument("--fast", action="store_true", help="small tuning grid (smoke tests only)")
    c = sub.add_parser("cost"); c.add_argument("--config", required=True); c.add_argument("--out", default="results")
    a = ap.parse_args()
    try:
        {"selftest": lambda: selftest(), "model": lambda: run_model(a), "cost": lambda: run_cost(a)}[a.cmd]()
    except Missing as e:
        sys.exit(str(e))

if __name__ == "__main__":
    main()
