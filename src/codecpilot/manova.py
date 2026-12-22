"""
Formal Multivariate Analysis of Variance (MANOVA) & Experimental Design Engine
for CODECpilot Frontier Benchmarking.

Supports:
  - Replicated Latin Square Designs (5x5 LLM Suite, 4x4 Multimodal Suite)
  - 2^3 Full Factorial Designs (Main Effects + 2-Way / 3-Way Interactions)
  - Exact eigen-spectrum computation of:
      * Pillai's Trace (V) + F-approx + p-value + partial eta^2
      * Wilks' Lambda (Lambda) + Rao's exact F-approx + p-value + partial eta^2
      * Hotelling-Lawley Trace (U) + F-approx + p-value
      * Roy's Greatest Root (Theta) + upper-bound F + p-value
  - Distribution-free 10,000-permutation PERMANOVA (Anderson 2001)
  - Diagnostics: Shapiro-Wilk residual checks & Box's M covariance homogeneity
  - Post-hoc: Block-adjusted univariate ANOVAs, Tukey HSD, Holm-Bonferroni
  - Canonical Variate Analysis (CVA) discriminant scores for publication plots
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def _build_design_matrix(
    df: pd.DataFrame, factors: Sequence[str], interactions: Sequence[Tuple[str, ...]] = ()
) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """Build full-rank sum-to-zero (effect-coded) design matrix for Type-III SSCP."""
    n = len(df)
    cols = [np.ones((n, 1), dtype=np.float64)]
    col_slices: Dict[str, List[int]] = {"Intercept": [0]}
    cursor = 1

    factor_blocks: Dict[str, np.ndarray] = {}
    for f in factors:
        levels = sorted(df[f].unique().tolist(), key=lambda x: str(x))
        k = len(levels)
        mat = np.zeros((n, k - 1), dtype=np.float64)
        last_lvl = levels[-1]
        for idx_i, val in enumerate(df[f].tolist()):
            if val == last_lvl:
                mat[idx_i, :] = -1.0
            else:
                j = levels.index(val)
                mat[idx_i, j] = 1.0
        factor_blocks[f] = mat
        cols.append(mat)
        col_slices[f] = list(range(cursor, cursor + (k - 1)))
        cursor += k - 1

    for inter in interactions:
        name = ":".join(inter)
        cur_mat = factor_blocks[inter[0]]
        for nxt in inter[1:]:
            b = factor_blocks[nxt]
            cur_mat = np.hstack([cur_mat[:, [i]] * b[:, [j]] for i in range(cur_mat.shape[1]) for j in range(b.shape[1])])
        cols.append(cur_mat)
        col_slices[name] = list(range(cursor, cursor + cur_mat.shape[1]))
        cursor += cur_mat.shape[1]

    X = np.hstack(cols)
    return X, col_slices


def _manova_stats_from_he(H: np.ndarray, E: np.ndarray, df_h: int, df_e: int) -> Dict[str, Any]:
    """Compute Pillai, Wilks, Hotelling-Lawley, Roy statistics from hypothesis H and error E."""
    p = H.shape[0]
    # Regularize E tiny amount only if singular (never alters well-conditioned E)
    E_reg = E + np.eye(p) * 1e-12
    # Symmetric generalized eigenvalues via E^{-1/2} H E^{-1/2}
    eigvals_e, eigvecs_e = np.linalg.eigh(E_reg)
    eigvals_e = np.clip(eigvals_e, 1e-12, None)
    inv_sqrt_e = eigvecs_e @ np.diag(1.0 / np.sqrt(eigvals_e)) @ eigvecs_e.T
    M = inv_sqrt_e @ H @ inv_sqrt_e
    M = 0.5 * (M + M.T)
    lambdas = np.sort(np.clip(np.linalg.eigvalsh(M), 0.0, None))[::-1]

    s = min(p, df_h)
    lambdas = lambdas[:s]
    m = (abs(p - df_h) - 1.0) / 2.0
    n_param = (df_e - p - 1.0) / 2.0

    # 1. Pillai's Trace
    pillai_v = float(np.sum(lambdas / (1.0 + lambdas)))
    pillai_num_df = s * (2.0 * m + s + 1.0)
    pillai_den_df = s * (2.0 * n_param + s + 1.0)
    if pillai_v < s - 1e-12 and pillai_den_df > 0 and pillai_num_df > 0:
        pillai_F = float(((2.0 * n_param + s + 1.0) / (2.0 * m + s + 1.0)) * (pillai_v / (s - pillai_v)))
        pillai_p = float(stats.f.sf(pillai_F, pillai_num_df, pillai_den_df))
    else:
        pillai_F, pillai_p = float("inf"), 0.0
    pillai_eta2 = float(pillai_v / max(s, 1))

    # 2. Wilks' Lambda (Rao's exact F approximation)
    wilks_lam = float(np.prod(1.0 / (1.0 + lambdas)))
    r = df_e - (p - df_h + 1.0) / 2.0
    u_rao = (p * df_h - 2.0) / 4.0
    t_sq_denom = p * p + df_h * df_h - 5.0
    if p * p * df_h * df_h - 4.0 > 0 and t_sq_denom > 0:
        t_rao = math.sqrt((p * p * df_h * df_h - 4.0) / t_sq_denom)
    else:
        t_rao = 1.0
    wilks_df1 = float(p * df_h)
    wilks_df2 = float(max(r * t_rao - 2.0 * u_rao, 1.0))
    lam_root = max(wilks_lam, 1e-300) ** (1.0 / t_rao)
    if lam_root < 1.0 - 1e-15:
        wilks_F = float(((1.0 - lam_root) / lam_root) * (wilks_df2 / wilks_df1))
        wilks_p = float(stats.f.sf(wilks_F, wilks_df1, wilks_df2))
    else:
        wilks_F, wilks_p = 0.0, 1.0
    wilks_eta2 = float(1.0 - (max(wilks_lam, 1e-300) ** (1.0 / max(s, 1))))

    # 3. Hotelling-Lawley Trace
    hl_u = float(np.sum(lambdas))
    hl_df1 = float(s * (2.0 * m + s + 1.0))
    hl_df2 = float(max(2.0 * (s * n_param + 1.0), 1.0))
    hl_F = float((hl_df2 / max(s * s * (2.0 * m + s + 1.0), 1e-12)) * s * hl_u)
    hl_p = float(stats.f.sf(hl_F, hl_df1, hl_df2))

    # 4. Roy's Greatest Root
    roy_theta = float(lambdas[0])
    roy_df1 = float(max(p, df_h))
    roy_df2 = float(max(df_e - roy_df1 + df_h, 1.0))
    roy_F = float(roy_theta * (roy_df2 / roy_df1))
    roy_p = float(stats.f.sf(roy_F, roy_df1, roy_df2))

    return {
        "df_hypothesis": int(df_h),
        "df_error": int(df_e),
        "eigenvalues": [float(x) for x in lambdas[:s]],
        "pillai_trace": {
            "stat": pillai_v,
            "F": pillai_F,
            "num_df": float(pillai_num_df),
            "den_df": float(pillai_den_df),
            "p_value": pillai_p,
            "partial_eta2": pillai_eta2,
        },
        "wilks_lambda": {
            "stat": wilks_lam,
            "F": wilks_F,
            "num_df": wilks_df1,
            "den_df": wilks_df2,
            "p_value": wilks_p,
            "partial_eta2": wilks_eta2,
        },
        "hotelling_lawley": {
            "stat": hl_u,
            "F": hl_F,
            "num_df": hl_df1,
            "den_df": hl_df2,
            "p_value": hl_p,
        },
        "roys_greatest_root": {
            "stat": roy_theta,
            "F": roy_F,
            "num_df": roy_df1,
            "den_df": roy_df2,
            "p_value": roy_p,
        },
    }


def _box_m_test(Y: np.ndarray, groups: Sequence[Any]) -> Dict[str, Any]:
    """Box's M test for homogeneity of covariance matrices across treatment groups."""
    uniq = sorted(set(groups), key=lambda x: str(x))
    k = len(uniq)
    n, p = Y.shape
    covs = []
    ns = []
    S_pool = np.zeros((p, p), dtype=np.float64)
    for g in uniq:
        idx = [i for i, val in enumerate(groups) if val == g]
        Yg = Y[idx]
        ng = len(idx)
        ns.append(ng)
        Cg = np.cov(Yg, rowvar=False, ddof=1) + np.eye(p) * 1e-8
        covs.append(Cg)
        S_pool += (ng - 1) * Cg
    S_pool /= max(n - k, 1)
    sign_p, logdet_pool = np.linalg.slogdet(S_pool)
    M = (n - k) * logdet_pool
    for ng, Cg in zip(ns, covs):
        _, ld = np.linalg.slogdet(Cg)
        M -= (ng - 1) * ld
    M = float(max(M, 0.0))
    c1 = ((2 * p * p + 3 * p - 1) / (6.0 * (p + 1) * (k - 1))) * (
        sum(1.0 / max(ng - 1, 1) for ng in ns) - 1.0 / max(n - k, 1)
    )
    chi2_stat = float(M * (1.0 - c1))
    df = int(p * (p + 1) * (k - 1) // 2)
    p_val = float(stats.chi2.sf(chi2_stat, df)) if df > 0 else 1.0
    return {"box_M": M, "chi2": chi2_stat, "df": df, "p_value": p_val}


def _permanova_blocked(
    df: pd.DataFrame,
    dep_vars: Sequence[str],
    treatment_col: str,
    block_cols: Sequence[str],
    n_perm: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Distribution-free PERMANOVA (Anderson 2001) on z-standardized Y,
    computing pseudo-F after partialling out block effects, with n_perm permutations.
    """
    rng = np.random.default_rng(seed)
    Y_raw = df[list(dep_vars)].to_numpy(dtype=np.float64)
    Y = (Y_raw - Y_raw.mean(axis=0)) / (Y_raw.std(axis=0) + 1e-12)
    n = len(df)

    # Residualize Y on block factors (Freedman-Lane permutation scheme!)
    if block_cols:
        X_blk, _ = _build_design_matrix(df, block_cols)
        P_blk = X_blk @ np.linalg.pinv(X_blk)
        Y_res = Y - P_blk @ Y
    else:
        Y_res = Y - Y.mean(axis=0, keepdims=True)

    X_trt, sl = _build_design_matrix(df, [treatment_col])
    Z_trt = X_trt[:, sl[treatment_col]]
    Q_trt, _ = np.linalg.qr(Z_trt)
    df_t = Z_trt.shape[1]
    df_e = n - (len(block_cols) * 0 + df_t + 1)
    if block_cols:
        df_e = n - np.linalg.matrix_rank(X_blk) - df_t

    def pseudo_f(Y_mat: np.ndarray) -> float:
        proj = Q_trt @ (Q_trt.T @ Y_mat)
        ss_t = float(np.sum(proj ** 2))
        ss_e = float(np.sum((Y_mat - proj) ** 2))
        return (ss_t / max(df_t, 1)) / max(ss_e / max(df_e, 1), 1e-15)

    obs_F = pseudo_f(Y_res)
    # Vectorized permutations
    ge_count = 1
    for _ in range(n_perm):
        perm_idx = rng.permutation(n)
        if pseudo_f(Y_res[perm_idx]) >= obs_F - 1e-12:
            ge_count += 1
    p_perm = float(ge_count / (n_perm + 1))
    ss_tot = float(np.sum(Y_res ** 2))
    proj_obs = Q_trt @ (Q_trt.T @ Y_res)
    r2 = float(np.sum(proj_obs ** 2) / max(ss_tot, 1e-15))
    return {
        "pseudo_F": obs_F,
        "R2_treatment": r2,
        "n_permutations": int(n_perm),
        "p_perm": p_perm,
    }


def _tukey_hsd_blocked(
    df: pd.DataFrame,
    dep_var: str,
    treatment_col: str,
    mse: float,
    df_e: int,
) -> List[Dict[str, Any]]:
    """Pairwise Tukey HSD & Holm-Bonferroni contrasts using block-adjusted MSE."""
    levels = sorted(df[treatment_col].unique().tolist(), key=lambda x: str(x))
    k = len(levels)
    means = {lv: float(df.loc[df[treatment_col] == lv, dep_var].mean()) for lv in levels}
    counts = {lv: int((df[treatment_col] == lv).sum()) for lv in levels}

    pairs = []
    raw_ps = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = levels[i], levels[j]
            diff = means[a] - means[b]
            se = math.sqrt(max(mse, 1e-15) * 0.5 * (1.0 / counts[a] + 1.0 / counts[b]))
            q_stat = abs(diff) / max(se, 1e-15)
            # Studentized range p-value
            p_tukey = float(stats.studentized_range.sf(q_stat, k, df_e))
            t_stat = abs(diff) / math.sqrt(max(mse, 1e-15) * (1.0 / counts[a] + 1.0 / counts[b]))
            p_t = float(2.0 * stats.t.sf(t_stat, df_e))
            raw_ps.append(p_t)
            pairs.append({
                "group_a": str(a),
                "group_b": str(b),
                "mean_a": round(means[a], 4),
                "mean_b": round(means[b], 4),
                "diff_a_minus_b": round(diff, 4),
                "q_tukey": round(q_stat, 3),
                "p_tukey": p_tukey,
                "p_t_raw": p_t,
            })

    # Holm-Bonferroni adjustment
    m_tests = len(pairs)
    order = np.argsort(raw_ps)
    prev_adj = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev_adj, raw_ps[idx] * (m_tests - rank)))
        pairs[idx]["p_holm"] = float(adj)
        pairs[idx]["significant_005"] = bool(pairs[idx]["p_tukey"] < 0.05)
        prev_adj = adj
    return pairs


def run_manova_analysis(
    df: pd.DataFrame,
    dep_vars: Sequence[str],
    factors: Sequence[str],
    primary_treatment: str,
    interactions: Sequence[Tuple[str, ...]] = (),
    n_perm: int = 10000,
) -> Dict[str, Any]:
    """
    Execute full Type-III block-adjusted MANOVA + PERMANOVA + Univariate ANOVAs
    + Tukey HSD + Canonical Variate Analysis (CVA).
    """
    Y = df[list(dep_vars)].to_numpy(dtype=np.float64)
    n, p = Y.shape
    X, col_slices = _build_design_matrix(df, factors, interactions=interactions)
    rank_X = int(np.linalg.matrix_rank(X))
    df_e = n - rank_X

    # Full-model OLS fit & residual SSCP matrix E
    B_full, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    Resid = Y - X @ B_full
    E = Resid.T @ Resid

    # Type-III hypothesis SSCP matrix H_term for every factor & interaction
    term_names = list(factors) + [":".join(inter) for inter in interactions]
    manova_terms: Dict[str, Any] = {}
    H_primary = None
    for term in term_names:
        drop_cols = set(col_slices[term])
        keep_cols = [c for c in range(X.shape[1]) if c not in drop_cols]
        X_red = X[:, keep_cols]
        B_red, _, _, _ = np.linalg.lstsq(X_red, Y, rcond=None)
        Resid_red = Y - X_red @ B_red
        E_red = Resid_red.T @ Resid_red
        H_term = E_red - E
        H_term = 0.5 * (H_term + H_term.T)
        df_h = len(drop_cols)
        manova_terms[term] = _manova_stats_from_he(H_term, E, df_h, df_e)
        if term == primary_treatment:
            H_primary = H_term

    # Cross-check with statsmodels MANOVA if available
    sm_check = {}
    try:
        from statsmodels.multivariate.manova import MANOVA as SM_MANOVA

        lhs = " + ".join(dep_vars)
        rhs_terms = [f"C({f})" for f in factors] + [
            ":".join(f"C({x})" for x in inter) for inter in interactions
        ]
        formula = f"{lhs} ~ {' + '.join(rhs_terms)}"
        mv = SM_MANOVA.from_formula(formula, data=df).mv_test()
        tbl = mv.results[f"C({primary_treatment})"]["stat"]
        sm_check = {
            "wilks_lambda_sm": float(tbl.loc["Wilks' lambda", "Value"]),
            "pillai_trace_sm": float(tbl.loc["Pillai's trace", "Value"]),
            "wilks_p_sm": float(tbl.loc["Wilks' lambda", "Pr > F"]),
            "pillai_p_sm": float(tbl.loc["Pillai's trace", "Pr > F"]),
        }
    except Exception as e:
        sm_check = {"note": f"statsmodels cross-check skipped: {e}"}

    # Univariate block-adjusted ANOVAs + Shapiro-Wilk + Tukey HSD per dependent variable
    univariate = {}
    for j, dv in enumerate(dep_vars):
        ss_e = float(E[j, j])
        mse = ss_e / max(df_e, 1)
        ss_h = float(H_primary[j, j]) if H_primary is not None else 0.0
        df_h_prim = len(col_slices[primary_treatment])
        f_val = (ss_h / max(df_h_prim, 1)) / max(mse, 1e-15)
        p_val = float(stats.f.sf(f_val, df_h_prim, df_e))
        eta2_p = float(ss_h / max(ss_h + ss_e, 1e-15))
        sw_stat, sw_p = stats.shapiro(Resid[:, j]) if n <= 5000 else (float("nan"), float("nan"))
        univariate[dv] = {
            "F_treatment": round(f_val, 3),
            "df1": int(df_h_prim),
            "df2": int(df_e),
            "p_value": p_val,
            "partial_eta2": round(eta2_p, 4),
            "mse": round(mse, 6),
            "shapiro_wilk_W": round(float(sw_stat), 4),
            "shapiro_wilk_p": float(sw_p),
            "tukey_hsd": _tukey_hsd_blocked(df, dv, primary_treatment, mse, df_e),
        }

    # Box's M & Distribution-Free PERMANOVA
    block_cols = [f for f in factors if f != primary_treatment]
    box_m = _box_m_test(Y, df[primary_treatment].tolist())
    permanova = _permanova_blocked(df, dep_vars, primary_treatment, block_cols, n_perm=n_perm)

    # Treatment Group Means & SDs
    group_summary = {}
    for lv in sorted(df[primary_treatment].unique().tolist(), key=lambda x: str(x)):
        sub = df[df[primary_treatment] == lv]
        group_summary[str(lv)] = {
            dv: {
                "mean": round(float(sub[dv].mean()), 4),
                "std": round(float(sub[dv].std(ddof=1)), 4),
                "n": int(len(sub)),
            }
            for dv in dep_vars
        }

    # Canonical Variate Analysis (CVA) — top 2 discriminant axes of E^{-1} H_primary
    cva = {}
    if H_primary is not None:
        E_reg = E + np.eye(p) * 1e-10
        eig_e, vec_e = np.linalg.eigh(E_reg)
        eig_e = np.clip(eig_e, 1e-10, None)
        inv_s = vec_e @ np.diag(1.0 / np.sqrt(eig_e)) @ vec_e.T
        M = 0.5 * ((inv_s @ H_primary @ inv_s) + (inv_s @ H_primary @ inv_s).T)
        ev, u = np.linalg.eigh(M)
        order = np.argsort(ev)[::-1]
        ev = np.clip(ev[order], 0.0, None)
        W = inv_s @ u[:, order[:2]]  # [p, 2]
        Y_centered = Y - Y.mean(axis=0, keepdims=True)
        scores = Y_centered @ W
        prop_var = (ev / max(np.sum(ev), 1e-12)).tolist()
        cva = {
            "explained_canonical_ratio": [round(float(x), 4) for x in prop_var[: min(p, 4)]],
            "loadings_cv1_cv2": {
                dv: [round(float(W[i, 0]), 4), round(float(W[i, 1]), 4)]
                for i, dv in enumerate(dep_vars)
            },
            "treatment_centroids": {
                str(lv): [
                    round(float(scores[df[primary_treatment] == lv, 0].mean()), 4),
                    round(float(scores[df[primary_treatment] == lv, 1].mean()), 4),
                ]
                for lv in sorted(df[primary_treatment].unique().tolist(), key=lambda x: str(x))
            },
            "points": [
                {
                    "treatment": str(df[primary_treatment].iloc[i]),
                    "cv1": round(float(scores[i, 0]), 4),
                    "cv2": round(float(scores[i, 1]), 4),
                }
                for i in range(n)
            ],
        }

    return {
        "n_observations": int(n),
        "n_dependent_vars": int(p),
        "dependent_vars": list(dep_vars),
        "factors": list(factors),
        "primary_treatment": primary_treatment,
        "df_error": int(df_e),
        "manova_by_term": manova_terms,
        "statsmodels_crosscheck": sm_check,
        "diagnostics": {
            "box_m": box_m,
            "permanova_blocked": permanova,
        },
        "univariate_posthoc": univariate,
        "treatment_means": group_summary,
        "canonical_variate_analysis": cva,
    }


def main() -> int:
    """Quick CLI self-test & summary printer for saved MANOVA JSONs."""
    root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        root / "results" / "v3_frontier" / "design1_7paradigm_frontier_manova.json",
        root / "results" / "v3_frontier" / "design2_ddr_hbm_arbitrage_manova.json",
        root / "results" / "v3_frontier" / "design3_7paradigm_multimodal_manova.json",
        root / "results" / "western_doe" / "design4_retrofit_4x4_manova.json",
        root / "results" / "v4_memory_tiers" / "design5_6tier_memory_scaling_manova.json",
    ]
    found = [p for p in candidates if p.exists()]
    if not found:
        print("[codecpilot-manova] No Western Frontier MANOVA JSON found yet. Run the DoE benchmark campaign first.")
        return 0
    for p in found:
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d["manova_analysis"]
        t = m["manova_by_term"][m["primary_treatment"]]
        print(f"\n=== {p.name} (N={m['n_observations']}, df_e={m['df_error']}) ===")
        print(f"  Pillai's Trace : V={t['pillai_trace']['stat']:.4f}, F={t['pillai_trace']['F']:.2f}, p={t['pillai_trace']['p_value']:.3e}, eta2={t['pillai_trace']['partial_eta2']:.4f}")
        print(f"  Wilks' Lambda  : L={t['wilks_lambda']['stat']:.3e}, F={t['wilks_lambda']['F']:.2f}, p={t['wilks_lambda']['p_value']:.3e}, eta2={t['wilks_lambda']['partial_eta2']:.4f}")
        print(f"  PERMANOVA (10k): pseudo-F={m['diagnostics']['permanova_blocked']['pseudo_F']:.2f}, R2={m['diagnostics']['permanova_blocked']['R2_treatment']:.4f}, p={m['diagnostics']['permanova_blocked']['p_perm']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
