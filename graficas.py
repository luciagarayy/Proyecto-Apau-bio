from __future__ import annotations

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import ttest_ind


LOG_DIR = Path("pruebas")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load(pattern: str) -> pd.DataFrame:
    files = sorted(LOG_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No hay archivos para {pattern}. Ejecuta pruebas.py primero.")
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def smooth(values: pd.Series, window: int = 20) -> pd.Series:
    return values.rolling(window=window, min_periods=1).mean()


def grouped_curve(df: pd.DataFrame) -> pd.DataFrame:
    curves = []
    for (mode, seed), part in df.groupby(["mode", "seed"]):
        part = part.sort_values("episode").copy()
        part["smooth_return"] = smooth(part["return"])
        curves.append(part)
    curves = pd.concat(curves)
    return curves.groupby(["mode", "episode"])["smooth_return"].agg(["mean", "std"]).reset_index()


def plot_learning_curve() -> None:
    df = pd.concat([load("hibrido_seed*.csv"), load("base_seed*.csv")], ignore_index=True)
    curve = grouped_curve(df)
    plt.figure(figsize=(7, 4))
    for mode, color in [("hybrid", "#0b7285"), ("baseline", "#c92a2a")]:
        part = curve[curve["mode"] == mode]
        x = part["episode"].to_numpy()
        y = part["mean"].to_numpy()
        sd = part["std"].fillna(0).to_numpy()
        plt.plot(x, y, label=mode, color=color)
        plt.fill_between(x, y - sd, y + sd, color=color, alpha=0.18)
    plt.xlabel("Episodio")
    plt.ylabel("Retorno suavizado")
    plt.title("Curva de aprendizaje: DQN+NSA frente a DQN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "learning_curve.png", dpi=200)
    plt.close()


def convergence_score(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, seed), part in df.groupby(["mode", "seed"]):
        tail = part.sort_values("episode").tail(max(1, len(part) // 10))
        rows.append({"mode": mode, "seed": seed, "score": tail["return"].mean()})
    return pd.DataFrame(rows)


def sample_efficiency(df: pd.DataFrame, target: float = -150.0) -> pd.DataFrame:
    rows = []
    for (mode, seed), part in df.groupby(["mode", "seed"]):
        part = part.sort_values("episode").copy()
        part["smooth_return"] = smooth(part["return"])
        reached = part[part["smooth_return"] >= target]
        steps = np.nan if reached.empty else reached.iloc[0]["total_steps"]
        rows.append({"mode": mode, "seed": seed, "target_return": target, "steps_to_target": steps})
    return pd.DataFrame(rows)


def plot_nsa_diagnostics() -> None:
    df = load("hibrido_seed*.csv")
    summary = df.groupby("episode")[["novelty_count", "nsa_self_size", "nsa_time"]].mean()
    axes = summary.plot(subplots=True, figsize=(7, 5), color=["#1864ab", "#e67700", "#5f3dc4"])
    axes[-1].set_xlabel("Episodio")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "nsa_diagnostics.png", dpi=200)
    plt.close()


def plot_sweep(prefix: str, column: str, output: str) -> pd.DataFrame:
    scores = []
    for path in sorted(LOG_DIR.glob(f"sweep_{prefix}_*.csv")):
        run_df = pd.read_csv(path)
        tail = run_df.tail(max(1, len(run_df) // 10))
        value_text = path.stem.split("_")[2]
        scores.append({"value": float(value_text), "seed": int(run_df["seed"].iloc[0]), "score": tail["return"].mean()})

    if not scores:
        raise FileNotFoundError(f"No hay archivos sweep_{prefix}_*.csv en pruebas/.")

    scores = pd.DataFrame(scores)
    stats = scores.groupby("value")["score"].agg(["mean", "std"]).reset_index()
    plt.figure(figsize=(5, 3.5))
    plt.errorbar(stats["value"], stats["mean"], yerr=stats["std"], marker="o", capsize=4, color="#0b7285")
    plt.xlabel(column)
    plt.ylabel("Retorno final medio")
    plt.title(f"Barrido de {column}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / output, dpi=200)
    plt.close()
    return stats


def plot_sensitivity_table() -> None:
    plot_sweep("radius", "radio de novedad NSA", "sweep_radius.png")
    plot_sweep("self", "tamano maximo self", "sweep_self_size.png")
    plot_sweep("lr", "learning rate DQN", "sweep_learning_rate.png")



def write_summary() -> None:
    df = pd.concat([load("hibrido_seed*.csv"), load("base_seed*.csv")], ignore_index=True)
    conv = convergence_score(df)
    eff = sample_efficiency(df)
    hybrid = conv[conv["mode"] == "hybrid"]["score"]
    base = conv[conv["mode"] == "baseline"]["score"]
    p_value = ttest_ind(hybrid, base, equal_var=False).pvalue
    rel = (hybrid.mean() - base.mean()) / abs(base.mean())
    summary = conv.groupby("mode")["score"].agg(["mean", "std"])
    summary["relative_improvement_vs_baseline"] = [rel if idx == "hybrid" else 0.0 for idx in summary.index]
    summary["welch_p_value"] = p_value
    summary.to_csv(FIG_DIR / "summary_metrics.csv")
    eff.to_csv(FIG_DIR / "sample_efficiency.csv", index=False)


def main() -> None:
    plot_learning_curve()
    plot_nsa_diagnostics()
    plot_sensitivity_table()
    write_summary()
    print(f"Figuras y tablas guardadas en {FIG_DIR}")


if __name__ == "__main__":
    main()

