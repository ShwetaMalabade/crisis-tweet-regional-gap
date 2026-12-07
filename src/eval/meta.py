"""Random-effects meta-regression with a Hartung-Knapp CI.

Each event is one "study": y_i = its transfer drop, v_i = its sampling variance (from the
paired bootstrap). Model: y_i = x_i' beta + u_i + e_i, u_i ~ N(0, tau^2), e_i ~ N(0, v_i).
tau^2 is estimated by REML; the CI for beta uses the Hartung-Knapp(-Sidik-Jonkman)
adjustment with a t distribution on k - p degrees of freedom. This mirrors
metafor::rma(yi, vi, mods = ..., method = "REML", test = "knha"); see
analysis/rq1_meta_regression.R to cross-check the numbers in R.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class MetaResult:
    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    ci_lo: np.ndarray
    ci_hi: np.ndarray
    tau2: float
    df: int
    k: int

    def get(self, name: str) -> dict:
        i = self.names.index(name)
        return {"estimate": float(self.coef[i]), "se": float(self.se[i]),
                "ci_lo": float(self.ci_lo[i]), "ci_hi": float(self.ci_hi[i]),
                "tau2": self.tau2, "df": self.df, "k": self.k}


def reml_tau2(y: np.ndarray, v: np.ndarray, X: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> float:
    """REML estimate of the between-study variance by Fisher scoring (as in metafor)."""
    tau2 = max(0.0, float(np.var(y, ddof=X.shape[1]) - np.mean(v)))   # simple start
    for _ in range(max_iter):
        W = np.diag(1.0 / (v + tau2))
        XtWX_inv = np.linalg.inv(X.T @ W @ X)
        P = W - W @ X @ XtWX_inv @ X.T @ W
        Py = P @ y
        step = (Py @ Py - np.trace(P)) / np.trace(P @ P)
        new = max(0.0, tau2 + step)
        if abs(new - tau2) < tol:
            return new
        tau2 = new
    return tau2


def rma_hk(y, v, X, names: list[str], level: float = 0.95) -> MetaResult:
    y, v, X = np.asarray(y, float), np.asarray(v, float), np.asarray(X, float)
    k, p = X.shape
    if k - p < 1:
        raise ValueError(f"Need more events than coefficients (k={k}, p={p}).")
    tau2 = reml_tau2(y, v, X)
    w = 1.0 / (v + tau2)
    W = np.diag(w)
    XtWX_inv = np.linalg.inv(X.T @ W @ X)
    beta = XtWX_inv @ X.T @ W @ y
    resid = y - X @ beta
    s2 = float((w * resid ** 2).sum() / (k - p))      # Hartung-Knapp scale factor
    se = np.sqrt(np.diag(s2 * XtWX_inv))
    t = stats.t.ppf(0.5 + level / 2, df=k - p)
    return MetaResult(names, beta, se, beta - t * se, beta + t * se, tau2, k - p, k)


def design(rows, group_col: str = "income", type_col: str = "type", positive: str = "LMIC",
           covariates: tuple[str, ...] = ()):
    """Intercept + LMIC indicator + disaster-type dummies (types with one level dropped), plus any
    numeric `covariates` columns (centred, so the intercept stays the reference-group mean)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    X = [np.ones(len(df)), (df[group_col] == positive).astype(float).values]
    names = ["intercept", "lmic"]
    types = sorted(df[type_col].unique())
    for t in types[1:]:
        X.append((df[type_col] == t).astype(float).values)
        names.append(f"type_{t}")
    for c in covariates:
        x = df[c].astype(float).values
        X.append(x - x.mean())
        names.append(c)
    return np.column_stack(X), names


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj
