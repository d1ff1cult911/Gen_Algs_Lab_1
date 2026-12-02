"""Вещественный генетический алгоритм (ЛР №1, вариант V=2: функция Розенброка, d=7).

Все эволюционные операторы (селекция, кроссовер, мутация, обработка границ,
элитизм, адаптация масштаба мутации) реализованы вручную; numpy используется
только для векторных вычислений и генерации случайных чисел.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

# ---------------------------------------------------------------- задача ----
V = 2
D = 7                      # d = 5 + (V mod 6)
LOW, HIGH = -5.0, 10.0     # область поиска [-5, 10]^d
F_OPT = 0.0                # f(1,...,1) = 0


def rosenbrock(X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(X)
    a = X[:, 1:] - X[:, :-1] ** 2
    b = X[:, :-1] - 1.0
    return np.sum(100.0 * a * a + b * b, axis=1)

# -------------------------------------------------------------- параметры ---
@dataclass
class GAConfig:
    pop_size: int = 100
    max_evals: int = 100_000      # критерий остановки: бюджет вычислений f
    p_c: float = 0.9              # вероятность кроссовера для пары
    p_m: float = 1.0 / D          # вероятность мутации одного гена
    sigma_rel: float = 0.05       # std гауссовой мутации = sigma_rel * (HIGH-LOW)
    adaptive_sigma: bool = True  # правило 1/5 успехов для sigma
    crossover: str = "blx"        # "blx" | "sbx" | "arith"
    blx_alpha: float = 0.5
    sbx_eta: float = 15.0
    selection: str = "tournament"  # "tournament" | "rank"
    tournament_k: int = 3
    n_elite: int = 2
    bounds: str = "reflect"        # "reflect" | "clip"

    def to_dict(self):
        return asdict(self)

# ------------------------------------------------------------- операторы ----
def select_tournament(fit, n, k, rng):
    cand = rng.integers(0, len(fit), size=(n, k))
    winners = cand[np.arange(n), np.argmin(fit[cand], axis=1)]
    return winners


def select_rank(fit, n, rng, s=1.7):
    N = len(fit)
    order = np.argsort(-fit)
    ranks = np.empty(N)
    ranks[order] = np.arange(N)
    p = (2 - s) / N + 2 * ranks * (s - 1) / (N * (N - 1))
    return rng.choice(N, size=n, p=p / p.sum())


def reflect(X, lo, hi):
    span = hi - lo
    Y = np.mod(X - lo, 2 * span)
    Y = np.where(Y > span, 2 * span - Y, Y)
    return Y + lo


def crossover_blx(p1, p2, alpha, rng):
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    d = hi - lo
    a = lo - alpha * d
    b = hi + alpha * d
    return a + rng.random(p1.shape) * (b - a), a + rng.random(p1.shape) * (b - a)

def crossover_sbx(p1, p2, eta, rng):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u) + 1e-300)) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return c1, c2

def crossover_arith(p1, p2, rng):
    lam = rng.random((p1.shape[0], 1))
    return lam * p1 + (1 - lam) * p2, (1 - lam) * p1 + lam * p2

# ---------------------------------------------------------------- ядро GA ---
def run_ga(cfg: GAConfig, seed: int, lo=LOW, hi=HIGH, d=D, f=rosenbrock):
    rng = np.random.default_rng(seed)
    N = cfg.pop_size
    pop = rng.uniform(lo, hi, size=(N, d))
    fit = f(pop)
    evals = N
    sigma = cfg.sigma_rel * (hi - lo)
    hist = [(evals, fit.min(), fit.mean(), fit.max())]
    while evals + (N - cfg.n_elite) <= cfg.max_evals:
        order = np.argsort(fit)
        elite = pop[order[:cfg.n_elite]].copy()
        elite_f = fit[order[:cfg.n_elite]].copy()
        n_child = N - cfg.n_elite
        n_pairs = (n_child + 1) // 2
        if cfg.selection == "tournament":
            i1 = select_tournament(fit, n_pairs, cfg.tournament_k, rng)
            i2 = select_tournament(fit, n_pairs, cfg.tournament_k, rng)
        else:
            i1 = select_rank(fit, n_pairs, rng)
            i2 = select_rank(fit, n_pairs, rng)
        p1, p2 = pop[i1], pop[i2]
        if cfg.crossover == "blx":
            c1, c2 = crossover_blx(p1, p2, cfg.blx_alpha, rng)
        elif cfg.crossover == "sbx":
            c1, c2 = crossover_sbx(p1, p2, cfg.sbx_eta, rng)
        else:
            c1, c2 = crossover_arith(p1, p2, rng)
        do_x = (rng.random(n_pairs) < cfg.p_c)[:, None]
        c1 = np.where(do_x, c1, p1)
        c2 = np.where(do_x, c2, p2)
        children = np.vstack([c1, c2])[:n_child]
        parent_best = np.minimum(fit[i1], fit[i2])
        parent_best = np.concatenate([parent_best, parent_best])[:n_child]
        mask = rng.random(children.shape) < cfg.p_m
        children = children + mask * rng.normal(0.0, 1.0, children.shape) * sigma
        children = reflect(children, lo, hi) if cfg.bounds == "reflect" else np.clip(children, lo, hi)
        cf = f(children)
        evals += n_child
        if cfg.adaptive_sigma:
            succ = np.mean(cf < parent_best)
            sigma *= 1.22 if succ > 0.2 else 0.82
            sigma = float(np.clip(sigma, 1e-9 * (hi - lo), 0.5 * (hi - lo)))

        pop = np.vstack([elite, children])
        fit = np.concatenate([elite_f, cf])
        hist.append((evals, fit.min(), fit.mean(), fit.max()))

    ib = int(np.argmin(fit))
    return pop[ib].copy(), float(fit[ib]), np.array(hist)

def run_random_search(max_evals: int, seed: int, lo=LOW, hi=HIGH, d=D, f=rosenbrock, batch=100):
    rng = np.random.default_rng(seed)
    best, xbest, hist, evals = np.inf, None, [], 0
    while evals < max_evals:
        n = min(batch, max_evals - evals)
        X = rng.uniform(lo, hi, size=(n, d))
        v = f(X)
        evals += n
        j = int(np.argmin(v))
        if v[j] < best:
            best, xbest = float(v[j]), X[j].copy()
        hist.append((evals, best))
    return xbest, best, np.array(hist)
