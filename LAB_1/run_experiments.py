"""Запуск серии экспериментов ЛР №1. Пример:
    python run_experiments.py --runs 30 --evals 100000 --seed0 0
Результаты: results/runs.csv, results/summary.csv, results/config.json, results/*.png
"""
import argparse, csv, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ga import GAConfig, run_ga, run_random_search, D, LOW, HIGH, F_OPT, V

EXPERIMENTS = [
    ("baseline", "baseline", {}),
    ("pop_size", "pop=50", {"pop_size": 50}),
    ("pop_size", "pop=200", {"pop_size": 200}),
    ("p_m", "p_m=0.05", {"p_m": 0.05}),
    ("p_m", "p_m=0.30", {"p_m": 0.30}),
    ("sigma", "sigma=0.01", {"sigma_rel": 0.01}),
    ("sigma", "sigma=0.20", {"sigma_rel": 0.20}),
    ("crossover", "SBX", {"crossover": "sbx"}),
    ("crossover", "arith", {"crossover": "arith"}),
    ("selection", "rank", {"selection": "rank"}),
    ("bounds", "clip", {"bounds": "clip"}),
    ("extra", "adaptive_sigma", {"adaptive_sigma": True}),
]


def stats(x):
    x = np.asarray(x)
    return dict(best=x.min(), mean=x.mean(), median=np.median(x), std=x.std(ddof=1), worst=x.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--evals", type=int, default=100_000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [a.seed0 + i for i in range(a.runs)]

    all_cfg, rows, hists, finals, summary = {}, [], {}, {}, []
    for group, name, kw in EXPERIMENTS:
        cfg = GAConfig(max_evals=a.evals, **kw)
        all_cfg[name] = dict(group=group, **cfg.to_dict())
        H, F = [], []
        for s in seeds:
            t = time.perf_counter()
            x, fb, h = run_ga(cfg, s)
            dt = time.perf_counter() - t
            H.append(h); F.append(fb)
            rows.append(dict(algo=name, group=group, seed=s, best_f=fb, evals=int(h[-1, 0]),
                             time_s=round(dt, 4), x_best=" ".join(f"{v:.6f}" for v in x)))
        hists[name] = np.stack(H); finals[name] = np.array(F)

    H, F = [], []
    for s in seeds:
        t = time.perf_counter()
        x, fb, h = run_random_search(a.evals, s)
        dt = time.perf_counter() - t
        H.append(h); F.append(fb)
        rows.append(dict(algo="random_search", group="baseline_rs", seed=s, best_f=fb, evals=a.evals,
                         time_s=round(dt, 4), x_best=" ".join(f"{v:.6f}" for v in x)))
    hists["random_search"] = np.stack(H); finals["random_search"] = np.array(F)
    all_cfg["random_search"] = dict(group="baseline_rs", max_evals=a.evals, sampling="uniform", batch=100)

    with open(f"{a.out}/runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    try:
        from scipy.stats import mannwhitneyu
    except Exception:
        mannwhitneyu = None
    for name, F in finals.items():
        st = stats(F)
        st.update(name=name,
                  hit_opt=float(np.mean(F < 1e-2)),      # доля запусков, нашедших глобальный минимум
                  below_4=float(np.mean(F < 4.0)),       # доля запусков в «хороших» долинах (f<4)
                  time_mean=float(np.mean([r["time_s"] for r in rows if r["algo"] == name])))
        if mannwhitneyu and name not in ("baseline",):
            st["p_vs_baseline"] = float(mannwhitneyu(F, finals["baseline"]).pvalue)
        summary.append(st)
    keys = ["name", "best", "mean", "median", "std", "worst", "hit_opt", "below_4", "time_mean", "p_vs_baseline"]
    with open(f"{a.out}/summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(summary)

    meta = dict(variant=V, function="Rosenbrock", d=D, bounds=[LOW, HIGH], f_opt=F_OPT, runs=a.runs,
                seeds=seeds, max_evals=a.evals, configs=all_cfg)
    json.dump(meta, open(f"{a.out}/config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    def curve(name):
        H = hists[name]
        return H[0, :, 0], H[:, :, 1]

    fig, ax = plt.subplots(figsize=(8, 5))
    ev, B = curve("baseline")
    ax.fill_between(ev, B.min(0), B.max(0), alpha=0.15, label="GA: min–max")
    ax.fill_between(ev, np.percentile(B, 25, 0), np.percentile(B, 75, 0), alpha=0.35, label="GA: Q1–Q3")
    ax.plot(ev, np.median(B, 0), lw=2, label="GA: медиана")
    ax.plot(ev, B.mean(0), "--", lw=1.5, label="GA: среднее")
    ev_r, R = curve("random_search")
    ax.plot(ev_r, np.median(R, 0), color="gray", lw=2, label="Случайная выборка: медиана")
    ax.set_yscale("log"); ax.set_xlabel("Число вычислений f"); ax.set_ylabel("Лучшее f (лог. шкала)")
    ax.set_title(f"Розенброк, d={D}: сходимость ГА ({a.runs} запусков)"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/convergence_baseline.png", dpi=150); plt.close(fig)


    fig, ax = plt.subplots(figsize=(8, 5))
    H = hists["baseline"]
    for j, lab in [(1, "лучшая особь"), (2, "среднее по популяции"), (3, "худшая особь")]:
        ax.plot(H[0, :, 0] / 100, np.median(H[:, :, j], 0), label=lab + " (медиана по запускам)")
    ax.set_yscale("log"); ax.set_xlabel("Поколение"); ax.set_ylabel("f (лог. шкала)")
    ax.set_title("Динамика популяции (baseline)"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/population_dynamics.png", dpi=150); plt.close(fig)

    groups = {}
    for g, n, _ in EXPERIMENTS:
        groups.setdefault(g, []).append(n)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, g in zip(axes.ravel(), [g for g in groups if g not in ("baseline",)]):
        for n in ["baseline"] + groups[g]:
            ev, Hh = curve(n)
            ax.plot(ev, np.median(Hh, 0), label=n)
        ax.set_yscale("log"); ax.set_title(f"Фактор: {g}"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
        ax.set_xlabel("Вычислений f"); ax.set_ylabel("Медиана лучшего f")
    for ax in axes.ravel()[len(groups) - 1:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(f"{a.out}/factor_comparison.png", dpi=150); plt.close(fig)

    names = [n for _, n, _ in EXPERIMENTS] + ["random_search"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot([finals[n] for n in names], tick_labels=names, showmeans=True)
    ax.set_yscale("log"); ax.set_ylabel("Итоговое лучшее f (лог. шкала)")
    ax.set_title("Итоги серии запусков по конфигурациям"); ax.grid(alpha=0.3, which="both")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout(); fig.savefig(f"{a.out}/boxplot_finals.png", dpi=150); plt.close(fig)

    print(f"{'config':16s} {'best':>10s} {'mean':>10s} {'median':>10s} {'std':>10s} {'worst':>10s} hit<1e-2  f<4")
    for s in summary:
        print(f"{s['name']:16s} {s['best']:10.4g} {s['mean']:10.4g} {s['median']:10.4g} {s['std']:10.4g} "
              f"{s['worst']:10.4g} {s['hit_opt']:7.2f} {s['below_4']:6.2f}  p={s.get('p_vs_baseline', float('nan')):.3g}")


if __name__ == "__main__":
    main()
