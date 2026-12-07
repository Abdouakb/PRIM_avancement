import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulateurdonnéesélèves import StudentSimulator
from policies import (
    BasePolicy,
    RandomPolicy,
    RuleBasedExpertPolicy,
    LinUCBPolicy,
    LinearThompsonSamplingPolicy,
)


def evaluate_policy(
    policy: BasePolicy,
    students: list,
    lambda_penalty: float = 1.0,
    eval_seed: int = 123,
) -> pd.DataFrame:
    """
    Exécute une politique en ligne sur une séquence fixe d'élèves
    et enregistre l'historique complet des décisions et récompenses.
    """
    sim = StudentSimulator(lambda_penalty=lambda_penalty, seed=eval_seed)
    logs = []

    for step, ctx in enumerate(students, start=1):
        action, conf, _ = policy.select_action(ctx)
        outcome = sim.evaluate_intervention(ctx, action)

        # Apprentissage en ligne (uniquement actif pour les bandits)
        policy.update(ctx, action, outcome.reward)

        logs.append(
            {
                "step": step,
                "archetype": ctx.archetype,
                "action": action.value,
                "confidence": conf,
                "reussite_sans_aide": outcome.reussite_ulterieure_sans_aide,
                "cout_assistance": outcome.cout_assistance,
                "reward": outcome.reward,
            }
        )

    return pd.DataFrame(logs)


def summarize_results(name: str, df: pd.DataFrame, tail_n: int = 1000) -> dict:
    """Calcule les métriques clés PRIM (global et après convergence)."""
    tail = df.tail(tail_n)
    return {
        "Politique": name,
        "Reward moyen (global)": round(df["reward"].mean(), 4),
        f"Reward moyen (derniers {tail_n})": round(tail["reward"].mean(), 4),
        "Réussite sans aide (%)": round(df["reussite_sans_aide"].mean() * 100, 2),
        "Coût d'aide moyen": round(df["cout_assistance"].mean(), 4),
    }


def plot_convergence(histories: dict, window: int = 250, output_path: str = "convergence_prim.png") -> None:
    """Trace une moyenne mobile du reward pour comparer les politiques."""
    plt.figure(figsize=(10, 5.5))
    for pol_name, df_res in histories.items():
        rolling_reward = df_res["reward"].rolling(window=window, min_periods=1).mean()
        plt.plot(df_res["step"], rolling_reward, label=pol_name, linewidth=2)

    plt.title(f"Évolution du reward moyen (fenêtre glissante de {window} interactions)")
    plt.xlabel("Interaction (step)")
    plt.ylabel("Reward moyen")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nGraphique sauvegardé : {output_path}")


if __name__ == "__main__":
    N_INTERACTIONS = 5000
    LAMBDA_PENALTY = 1.0
    STUDENT_SEED = 42

    # 1. Génération d'une cohorte commune d'élèves pour une comparaison équitable
    cohort_gen = StudentSimulator(lambda_penalty=LAMBDA_PENALTY, seed=STUDENT_SEED)
    students = [cohort_gen.sample_student() for _ in range(N_INTERACTIONS)]

    # 2. Calibration de l'hyperparamètre alpha pour LinUCB
    print("=== 1. CALIBRATION DE LINUCB (RECHERCHE D'ALPHA) ===")
    alphas = [0.05, 0.1, 0.25, 0.5, 1.0]
    best_alpha = None
    best_ucb_score = -np.inf
    ucb_rows = []

    for alpha in alphas:
        bandit_ucb = LinUCBPolicy(alpha=alpha)
        df_b = evaluate_policy(bandit_ucb, students, lambda_penalty=LAMBDA_PENALTY)
        metrics = summarize_results(bandit_ucb.name, df_b)
        ucb_rows.append(metrics)

        if metrics["Reward moyen (global)"] > best_ucb_score:
            best_ucb_score = metrics["Reward moyen (global)"]
            best_alpha = alpha

    print(pd.DataFrame(ucb_rows).to_string(index=False))
    print(f"\n-> Meilleur alpha retenu : {best_alpha}\n")

    # 3. Calibration de l'hyperparamètre v pour Linear Thompson Sampling
    print("=== 2. CALIBRATION DE THOMPSON SAMPLING (RECHERCHE DE V) ===")
    v_values = [0.05, 0.1, 0.25, 0.5, 1.0]
    best_v = None
    best_ts_score = -np.inf
    ts_rows = []

    for v in v_values:
        bandit_ts = LinearThompsonSamplingPolicy(v=v, seed=42)
        df_ts = evaluate_policy(bandit_ts, students, lambda_penalty=LAMBDA_PENALTY)
        metrics = summarize_results(bandit_ts.name, df_ts)
        ts_rows.append(metrics)

        if metrics["Reward moyen (global)"] > best_ts_score:
            best_ts_score = metrics["Reward moyen (global)"]
            best_v = v

    print(pd.DataFrame(ts_rows).to_string(index=False))
    print(f"\n-> Meilleur v retenu : {best_v}\n")

    # 4. Comparaison finale : Random vs Expert vs LinUCB vs Thompson Sampling
    print("=== 3. COMPARAISON OBJECTIVE DES POLITIQUES ===")
    policies = [
        RandomPolicy(seed=42),
        RuleBasedExpertPolicy(),
        LinUCBPolicy(alpha=best_alpha),
        LinearThompsonSamplingPolicy(v=best_v, seed=42),
    ]

    summary_rows = []
    histories = {}

    for pol in policies:
        df_res = evaluate_policy(pol, students, lambda_penalty=LAMBDA_PENALTY)
        histories[pol.name] = df_res
        summary_rows.append(summarize_results(pol.name, df_res))

    print(pd.DataFrame(summary_rows).to_string(index=False))

    # 5. Suivi de la convergence par tranches de 1000 interactions
    print("\n=== 4. COURBE DE CONVERGENCE (REWARD MOYEN PAR TRANCHE DE 1000) ===")
    conv_data = {}
    for pol_name, df_res in histories.items():
        df_res["tranche"] = pd.cut(
            df_res["step"], bins=[0, 1000, 2000, 3000, 4000, 5000]
        )
        conv_data[pol_name] = (
            df_res.groupby("tranche", observed=False)["reward"].mean().round(4)
        )

    print(pd.DataFrame(conv_data))

    # 6. Export du graphique de convergence
    plot_convergence(histories, window=250, output_path="convergence_prim.png")