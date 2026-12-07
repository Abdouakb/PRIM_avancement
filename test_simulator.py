import pandas as pd
from simulateurdonnéesélèves import StudentSimulator, RemediationStrategy, StudentArchetype

# 1. Initialisation du simulateur
sim = StudentSimulator(lambda_penalty=1.0, seed=42)

# 2. Génération d'une cohorte de 10 000 interactions
df = sim.generate_dataset(n_samples=10000, policy="random")

print("=== 1. RÉPARTITION DES PROFILS D'ÉLÈVES GÉNÉRÉS ===")
print(df["archetype"].value_counts(normalize=True).mul(100).round(1).astype(str) + " %")

print("\n=== 2. STATISTIQUES MOYENNES PAR ARCHÉTYPE ===")
stats_profils = df.groupby("archetype")[
    ["maitrise_prerequis", "historique_reussite", "nb_tentatives", "temps_reponse_s"]
].mean().round(2)
print(stats_profils)

print("\n=== 3. REWARD MOYEN PAR PROFIL ET PAR STRATÉGIE (VÉRITÉ TERRAIN) ===")
# Ce tableau montre quelle stratégie est mathématiquement optimale pour chaque type d'élève
pivot_reward = df.pivot_table(
    index="archetype",
    columns="action_appliquee",
    values="reward",
    aggfunc="mean"
).round(3)
print(pivot_reward)

print("\n=== 4. MEILLEURE STRATÉGIE THÉORIQUE PAR ARCHÉTYPE ===")
best_actions = pivot_reward.idxmax(axis=1)
for archetype, best_strat in best_actions.items():
    print(f"- {archetype:<25} -> {best_strat} (reward moyen: {pivot_reward.loc[archetype, best_strat]:+.3f})")