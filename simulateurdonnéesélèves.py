import json
import uuid
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class RemediationStrategy(str, Enum):
    """Taxonomie officielle des 8 stratégies de remédiation Stewdy."""
    EXERCICE_AUTONOME = "exercice_autonome"
    INDICE_CONCEPTUEL = "indice_conceptuel"
    INDICE_PROCEDURAL = "indice_procedural"
    QUESTION_SOCRATIQUE = "question_socratique"
    EXEMPLE_TRAVAILLE = "exemple_travaille"
    EXEMPLE_ANALOGUE = "exemple_analogue"
    SIMPLIFICATION = "simplification"
    RAPPEL_PREREQUIS = "rappel_prerequis"


class ErrorType(str, Enum):
    """Typologie des erreurs diagnostiquées."""
    CONCEPTUELLE = "conceptuelle"
    DEMARCHE = "demarche"
    INATTENTION = "inattention"
    CALCUL = "calcul"
    PREREQUIS_MANQUANT = "prerequis_manquant"


class StudentArchetype(str, Enum):
    """Archétypes cognitifs utilisés pour générer des populations réalistes."""
    NOVICE_EN_DIFFICULTE = "novice_en_difficulte"
    AUTONOME_INATTENTIF = "autonome_inattentif"
    BLOQUE_DEMARCHE = "bloque_demarche"
    LACUNE_PREREQUIS = "lacune_prerequis"
    INTERMEDIAIRE_STANDARD = "intermediaire_standard"


@dataclass
class StudentContext:
    """Vecteur d'état contextuel de l'élève (X_t) au moment de la décision."""
    interaction_id: str
    student_id: str
    archetype: str
    niveau: str
    matiere: str
    notion: str
    maitrise_prerequis: float       # [0.0, 1.0]
    historique_reussite: float      # [0.0, 1.0]
    nb_tentatives: int              # >= 1
    temps_reponse_s: float          # secondes avant échec/demande d'aide
    type_erreur: str                # ErrorType
    assistance_deja_recue: int      # nombre d'aides déjà reçues dans la session


@dataclass
class SimulationOutcome:
    """Résultat de l'interaction après application d'une stratégie."""
    action_appliquee: str
    probabilite_succes_theorique: float
    reussite_ulterieure_sans_aide: int  # 0 ou 1 (vérité terrain stochastique)
    cout_assistance: float
    reward: float


class StudentSimulator:
    """
    Simulateur d'élèves pour le Projet PRIM (Stewdy).
    Modélise la réponse cognitive stochastique d'élèves face aux 8 stratégies.
    """

    # Coût cognitif et d'assistance de chaque stratégie (entre 0.0 et 0.5)
    STRATEGY_COSTS: Dict[RemediationStrategy, float] = {
        RemediationStrategy.EXERCICE_AUTONOME: 0.00,
        RemediationStrategy.INDICE_CONCEPTUEL: 0.10,
        RemediationStrategy.INDICE_PROCEDURAL: 0.15,
        RemediationStrategy.QUESTION_SOCRATIQUE: 0.20,
        RemediationStrategy.EXEMPLE_ANALOGUE: 0.25,
        RemediationStrategy.SIMPLIFICATION: 0.25,
        RemediationStrategy.RAPPEL_PREREQUIS: 0.30,
        RemediationStrategy.EXEMPLE_TRAVAILLE: 0.35,
    }

    NIVEAUX = ["2nde", "1ère Générale", "Terminale"]
    NOTIONS_MATHS = [
        "suites_arithmetiques",
        "suites_geometriques",
        "derivation_locale",
        "fonctions_second_degre",
        "probabilites_conditionnelles",
    ]

    def __init__(self, lambda_penalty: float = 1.0, seed: Optional[int] = 42):
        """
        Args:
            lambda_penalty: Pondération du coût d'assistance dans la récompense.
            seed: Graine aléatoire pour assurer la reproductibilité des expériences.
        """
        self.lambda_penalty = lambda_penalty
        self.rng = np.random.default_rng(seed)

    def sample_student(self) -> StudentContext:
        """Génère un élève virtuel et son contexte d'interaction."""
        archetypes = list(StudentArchetype)
        # Distribution réaliste des profils en situation de blocage
        probs = [0.25, 0.20, 0.25, 0.15, 0.15]
        archetype = archetypes[int(self.rng.choice(len(archetypes), p=probs))]
        if archetype == StudentArchetype.NOVICE_EN_DIFFICULTE:
            maitrise_prereq = float(self.rng.uniform(0.15, 0.45))
            hist_reussite = float(self.rng.uniform(0.15, 0.45))
            nb_tentatives = int(self.rng.integers(2, 5))
            temps_s = float(self.rng.uniform(60.0, 150.0))
            type_err = ErrorType.CONCEPTUELLE
            assist_recue = int(self.rng.integers(0, 3))

        elif archetype == StudentArchetype.AUTONOME_INATTENTIF:
            maitrise_prereq = float(self.rng.uniform(0.75, 0.98))
            hist_reussite = float(self.rng.uniform(0.75, 0.95))
            nb_tentatives = 1
            temps_s = float(self.rng.uniform(5.0, 20.0))  # Réponse impulsive/rapide
            type_err = ErrorType.INATTENTION
            assist_recue = 0

        elif archetype == StudentArchetype.BLOQUE_DEMARCHE:
            maitrise_prereq = float(self.rng.uniform(0.55, 0.80))
            hist_reussite = float(self.rng.uniform(0.50, 0.75))
            nb_tentatives = int(self.rng.integers(1, 4))
            temps_s = float(self.rng.uniform(40.0, 110.0))
            erreurs = [ErrorType.DEMARCHE, ErrorType.CALCUL]
            type_err = erreurs[int(self.rng.choice(len(erreurs)))]
            assist_recue = int(self.rng.integers(0, 2))

        elif archetype == StudentArchetype.LACUNE_PREREQUIS:
            maitrise_prereq = float(self.rng.uniform(0.05, 0.30))
            hist_reussite = float(self.rng.uniform(0.30, 0.60))
            nb_tentatives = int(self.rng.integers(1, 4))
            temps_s = float(self.rng.uniform(35.0, 95.0))
            type_err = ErrorType.PREREQUIS_MANQUANT
            assist_recue = int(self.rng.integers(0, 2))

        else:  # INTERMEDIAIRE_STANDARD
            maitrise_prereq = float(self.rng.uniform(0.45, 0.75))
            hist_reussite = float(self.rng.uniform(0.45, 0.75))
            nb_tentatives = int(self.rng.integers(1, 3))
            temps_s = float(self.rng.uniform(25.0, 75.0))
            erreurs = [ErrorType.CONCEPTUELLE, ErrorType.DEMARCHE]
            type_err = erreurs[int(self.rng.choice(len(erreurs)))]
            assist_recue = int(self.rng.integers(0, 2))

        return StudentContext(
            interaction_id=f"sim-{uuid.uuid4().hex[:8]}",
            student_id=f"stu-{uuid.uuid4().hex[:6]}",
            archetype=archetype.value,
            niveau=str(self.rng.choice(self.NIVEAUX)),
            matiere="Spé Maths",
            notion=str(self.rng.choice(self.NOTIONS_MATHS)),
            maitrise_prerequis=round(maitrise_prereq, 3),
            historique_reussite=round(hist_reussite, 3),
            nb_tentatives=nb_tentatives,
            temps_reponse_s=round(temps_s, 1),
            type_erreur=type_err.value,
            assistance_deja_recue=assist_recue,
        )

    def _compute_success_probability(
        self, context: StudentContext, strategy: RemediationStrategy
    ) -> float:
        """
        Modèle cognitif interne : calcule P(réussite_ultérieure_sans_aide | contexte, stratégie).
        Intègre la charge cognitive (Sweller), l'effet d'inversion de l'expertise
        et l'adéquation erreur <-> remédiation.
        """
        # Base de réussite intrinsèque de l'élève
        base_prob = 0.45 * context.maitrise_prerequis + 0.35 * context.historique_reussite
        bonus = 0.0

        # 1. Effets selon le type d'erreur et la stratégie
        if context.type_erreur == ErrorType.PREREQUIS_MANQUANT.value:
            if strategy == RemediationStrategy.RAPPEL_PREREQUIS:
                bonus += 0.45
            elif strategy == RemediationStrategy.EXEMPLE_TRAVAILLE:
                bonus += 0.25
            elif strategy in [RemediationStrategy.EXERCICE_AUTONOME, RemediationStrategy.QUESTION_SOCRATIQUE]:
                bonus -= 0.20

        elif context.type_erreur == ErrorType.INATTENTION.value:
            # Un élève solide qui fait une faute d'inattention n'a pas besoin d'aide lourde
            if strategy in [RemediationStrategy.EXERCICE_AUTONOME, RemediationStrategy.QUESTION_SOCRATIQUE]:
                bonus += 0.30
            elif strategy == RemediationStrategy.EXEMPLE_TRAVAILLE:
                # Effet d'inversion de l'expertise (expertise reversal effect) : démobilisation
                bonus -= 0.15

        elif context.type_erreur == ErrorType.CONCEPTUELLE.value:
            if context.maitrise_prerequis < 0.45:
                # Novice : besoin d'étayage fort ou d'analogie concrète
                if strategy in [RemediationStrategy.EXEMPLE_TRAVAILLE, RemediationStrategy.EXEMPLE_ANALOGUE]:
                    bonus += 0.40
                elif strategy == RemediationStrategy.SIMPLIFICATION:
                    bonus += 0.30
                elif strategy == RemediationStrategy.QUESTION_SOCRATIQUE:
                    bonus -= 0.25  # Surcharge cognitive
            else:
                # Intermédiaire/avancé : l'effet de génération (indice conceptuel) est optimal
                if strategy == RemediationStrategy.INDICE_CONCEPTUEL:
                    bonus += 0.38
                elif strategy == RemediationStrategy.QUESTION_SOCRATIQUE:
                    bonus += 0.30

        elif context.type_erreur in [ErrorType.DEMARCHE.value, ErrorType.CALCUL.value]:
            if strategy == RemediationStrategy.INDICE_PROCEDURAL:
                bonus += 0.40
            elif strategy == RemediationStrategy.EXEMPLE_TRAVAILLE and context.maitrise_prerequis < 0.5:
                bonus += 0.35
            elif strategy == RemediationStrategy.INDICE_CONCEPTUEL:
                bonus += 0.15

        # 2. Pénalité de fatigue cognitive si déjà beaucoup d'aides reçues ou trop de tentatives
        if context.nb_tentatives >= 3 and strategy == RemediationStrategy.SIMPLIFICATION:
            bonus += 0.20
        if context.assistance_deja_recue >= 2 and strategy == RemediationStrategy.EXERCICE_AUTONOME:
            bonus -= 0.15

        # Bruit léger sur la probabilité latente et bornage dans [0.05, 0.96]
        noise = float(self.rng.normal(0.0, 0.03))
        prob = np.clip(base_prob + bonus + noise, 0.05, 0.96)
        return float(round(prob, 4))

    def evaluate_intervention(
        self, context: StudentContext, strategy: RemediationStrategy
    ) -> SimulationOutcome:
        """
        Simule l'application d'une stratégie sur un élève donné et retourne
        le résultat de réussite ultérieure ainsi que la récompense calculée.
        """
        prob_succes = self._compute_success_probability(context, strategy)
        # Tirage stochastique de la réussite au test ultérieur sans assistance
        reussite = int(self.rng.random() < prob_succes)
        cout = self.STRATEGY_COSTS[strategy]
        reward = round(reussite - self.lambda_penalty * cout, 4)

        return SimulationOutcome(
            action_appliquee=strategy.value,
            probabilite_succes_theorique=prob_succes,
            reussite_ulterieure_sans_aide=reussite,
            cout_assistance=cout,
            reward=reward,
        )

    def generate_dataset(
        self, n_samples: int = 1000, policy: str = "random"
    ) -> pd.DataFrame:
        """
        Génère un jeu de données complet d'interactions simulées.

        Args:
            n_samples: Nombre d'interactions à générer.
            policy: 'random' (exploration uniforme) ou 'oracle_noisy' (pour tester les profils).
        """
        records = []
        strategies = list(RemediationStrategy)

        for _ in range(n_samples):
            ctx = self.sample_student()

            if policy == "random":
                chosen_strategy = strategies[int(self.rng.choice(len(strategies)))]
            else:
                # Sélection heuristique bruitée (utile pour vérifier la cohérence du simulateur)
                chosen_strategy = self._heuristic_policy(ctx)

            outcome = self.evaluate_intervention(ctx, chosen_strategy)

            row = {**asdict(ctx), **asdict(outcome)}
            records.append(row)

        return pd.DataFrame(records)

    def _heuristic_policy(self, ctx: StudentContext) -> RemediationStrategy:
        """Politique heuristique simple (baseline de règles) pour tester le simulateur."""
        if ctx.type_erreur == ErrorType.PREREQUIS_MANQUANT.value:
            return RemediationStrategy.RAPPEL_PREREQUIS
        if ctx.type_erreur == ErrorType.INATTENTION.value:
            return RemediationStrategy.EXERCICE_AUTONOME
        if ctx.maitrise_prerequis < 0.45:
            return RemediationStrategy.EXEMPLE_TRAVAILLE
        if ctx.type_erreur == ErrorType.DEMARCHE.value:
            return RemediationStrategy.INDICE_PROCEDURAL
        return RemediationStrategy.INDICE_CONCEPTUEL


# --- Exemple d'utilisation autonome ---
if __name__ == "__main__":
    sim = StudentSimulator(lambda_penalty=1.0, seed=42)

    # 1. Tester une interaction unitaire sur un élève généré
    eleve = sim.sample_student()
    print("=== Profil élève généré ===")
    print(json.dumps(asdict(eleve), indent=2, ensure_ascii=False))

    print("\n=== Comparaison des réactions de cet élève selon la stratégie ===")
    for strat in RemediationStrategy:
        res = sim.evaluate_intervention(eleve, strat)
        print(
            f"- {strat.value:<22} | P(succès)={res.probabilite_succes_theorique:.2f} "
            f"| Coût={res.cout_assistance:.2f} | Réussite={res.reussite_ulterieure_sans_aide} "
            f"| Reward={res.reward:+.2f}"
        )

    # 2. Générer et sauvegarder un dataset de 5000 interactions exploratoires
    df = sim.generate_dataset(n_samples=5000, policy="random")
    df.to_csv("simulated_students_dataset.csv", index=False)
    print(f"\nDataset généré : {len(df)} lignes sauvegardées dans 'simulated_students_dataset.csv'.")
    print(df.head(5))