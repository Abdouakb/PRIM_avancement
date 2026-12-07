from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np

# Ajuste le nom du module si tu as renommé ton fichier simulateur
from simulateurdonnéesélèves import (
    StudentContext,
    RemediationStrategy,
    ErrorType,
)


def encode_context(ctx: StudentContext) -> np.ndarray:
    """
    Transforme un StudentContext en vecteur numérique normalisé X_t (dim = 11)
    pour les algorithmes de bandits linéaires.
    """
    # 1. Variables numériques normalisées dans [0, 1] + biais (1.0)
    num_features = [
        1.0,  # Terme de biais (intercept)
        ctx.maitrise_prerequis,
        ctx.historique_reussite,
        min(ctx.nb_tentatives / 5.0, 1.0),
        min(ctx.temps_reponse_s / 150.0, 1.0),
        min(ctx.assistance_deja_recue / 3.0, 1.0),
    ]

    # 2. Encodage One-Hot du type d'erreur (5 catégories)
    error_types = [e.value for e in ErrorType]
    one_hot_error = [1.0 if ctx.type_erreur == et else 0.0 for et in error_types]

    return np.array(num_features + one_hot_error, dtype=float)


class BasePolicy(ABC):
    """Interface commune à toutes les politiques (Baseline, Bandit, etc.)."""

    def __init__(self, name: str):
        self.name = name
        self.strategies: List[RemediationStrategy] = list(RemediationStrategy)

    @abstractmethod
    def select_action(
        self, context: StudentContext
    ) -> Tuple[RemediationStrategy, float, Optional[RemediationStrategy]]:
        """
        Retourne : (stratégie_recommandée, score_de_confiance, stratégie_alternative)
        """
        pass

    def update(
        self, context: StudentContext, action: RemediationStrategy, reward: float
    ) -> None:
        """Met à jour la politique après observation de la récompense (no-op pour les règles fixes)."""
        pass


class RandomPolicy(BasePolicy):
    """Borne inférieure : choisit une stratégie au hasard."""

    def __init__(self, seed: int = 42):
        super().__init__(name="Random")
        self.rng = np.random.default_rng(seed)

    def select_action(self, context: StudentContext):
        idx = int(self.rng.integers(0, len(self.strategies)))
        alt_idx = (idx + 1) % len(self.strategies)
        return self.strategies[idx], 1.0 / len(self.strategies), self.strategies[alt_idx]


class RuleBasedExpertPolicy(BasePolicy):
    """
    Système expert à règles métier déterministes (Baseline PRIM).
    Basé sur les déclencheurs cognitifs issus de l'état de l'art Stewdy.
    """

    def __init__(self):
        super().__init__(name="ExpertRules_Baseline")

    def select_action(self, context: StudentContext):
        # Règle 1 : Verrou de maîtrise (prérequis manquant)
        if context.type_erreur == ErrorType.PREREQUIS_MANQUANT.value or context.maitrise_prerequis < 0.25:
            return (
                RemediationStrategy.RAPPEL_PREREQUIS,
                0.90,
                RemediationStrategy.EXEMPLE_TRAVAILLE,
            )

        # Règle 2 : Élève solide ayant fait une erreur d'inattention / réponse impulsive
        if context.type_erreur == ErrorType.INATTENTION.value and context.maitrise_prerequis >= 0.70:
            return (
                RemediationStrategy.EXERCICE_AUTONOME,
                0.90,
                RemediationStrategy.QUESTION_SOCRATIQUE,
            )

        # Règle 3 : Blocage persistant (surcharge cognitive -> Double codage / Simplification)
        if context.nb_tentatives >= 3 and context.assistance_deja_recue >= 2:
            return (
                RemediationStrategy.SIMPLIFICATION,
                0.85,
                RemediationStrategy.EXEMPLE_ANALOGUE,
            )

        # Règle 4 : Erreur de démarche ou de calcul -> Auto-explication / Indice procédural
        if context.type_erreur in [ErrorType.DEMARCHE.value, ErrorType.CALCUL.value]:
            if context.maitrise_prerequis < 0.45:
                return (
                    RemediationStrategy.EXEMPLE_TRAVAILLE,
                    0.80,
                    RemediationStrategy.INDICE_PROCEDURAL,
                )
            return (
                RemediationStrategy.INDICE_PROCEDURAL,
                0.85,
                RemediationStrategy.INDICE_CONCEPTUEL,
            )

        # Règle 5 : Erreur conceptuelle -> Différenciation novice vs intermédiaire
        if context.type_erreur == ErrorType.CONCEPTUELLE.value:
            if context.maitrise_prerequis < 0.45:
                return (
                    RemediationStrategy.EXEMPLE_TRAVAILLE,
                    0.85,
                    RemediationStrategy.EXEMPLE_ANALOGUE,
                )
            return (
                RemediationStrategy.INDICE_CONCEPTUEL,
                0.85,
                RemediationStrategy.QUESTION_SOCRATIQUE,
            )

        # Règle par défaut (fallback)
        return (
            RemediationStrategy.INDICE_CONCEPTUEL,
            0.60,
            RemediationStrategy.EXERCICE_AUTONOME,
        )


class LinUCBPolicy(BasePolicy):
    """
    Bandit contextuel linéaire disjoint (LinUCB - Li et al., 2010).
    Maintient une matrice A_a et un vecteur b_a par stratégie pédagogique.
    """

    def __init__(self, alpha: float = 0.25, n_features: int = 11):
        super().__init__(name=f"LinUCB(alpha={alpha})")
        self.alpha = alpha
        self.d = n_features

        # Initialisation : A_a = I_d, b_a = 0 pour chaque bras
        self.A: Dict[RemediationStrategy, np.ndarray] = {
            strat: np.eye(self.d) for strat in self.strategies
        }
        self.b: Dict[RemediationStrategy, np.ndarray] = {
            strat: np.zeros((self.d, 1)) for strat in self.strategies
        }

    def select_action(self, context: StudentContext):
        x = encode_context(context).reshape(-1, 1)  # Vecteur colonne (d, 1)
        ucb_scores: Dict[RemediationStrategy, float] = {}
        expected_rewards: Dict[RemediationStrategy, float] = {}

        for strat in self.strategies:
            A_inv = np.linalg.inv(self.A[strat])
            theta = A_inv @ self.b[strat]

            # Espérance estimée + bonus d'incertitude (exploration)
            mean_est = float((theta.T @ x)[0, 0])
            uncertainty = float(np.sqrt((x.T @ A_inv @ x)[0, 0]))
            ucb_scores[strat] = mean_est + self.alpha * uncertainty
            expected_rewards[strat] = mean_est

        # Classement des stratégies par score UCB décroissant
        ranked = sorted(ucb_scores.items(), key=lambda item: item[1], reverse=True)
        best_strat = ranked[0][0]
        alt_strat = ranked[1][0]

        # Score de confiance normalisé (softmax sur les scores UCB)
        scores_arr = np.array([s for _, s in ranked])
        exp_scores = np.exp(scores_arr - np.max(scores_arr))
        confidence = float(exp_scores[0] / np.sum(exp_scores))

        return best_strat, round(confidence, 4), alt_strat

    def update(
        self, context: StudentContext, action: RemediationStrategy, reward: float
    ) -> None:
        x = encode_context(context).reshape(-1, 1)
        self.A[action] += x @ x.T
        self.b[action] += reward * x




class LinearThompsonSamplingPolicy(BasePolicy):
    """
    Bandit contextuel linéaire bayésien (Linear Thompson Sampling - Agrawal & Goyal, 2013).
    Échantillonne un vecteur de paramètres theta_tilde ~ N(theta_hat, v^2 * A_a^{-1})
    pour chaque stratégie à chaque étape.
    """

    def __init__(self, v: float = 0.25, n_features: int = 11, seed: int = 42):
        super().__init__(name=f"LinTS(v={v})")
        self.v = v
        self.d = n_features
        self.rng = np.random.default_rng(seed)

        self.A: Dict[RemediationStrategy, np.ndarray] = {
            strat: np.eye(self.d) for strat in self.strategies
        }
        self.b: Dict[RemediationStrategy, np.ndarray] = {
            strat: np.zeros((self.d, 1)) for strat in self.strategies
        }

    def select_action(self, context: StudentContext):
        x = encode_context(context).reshape(-1, 1)
        sampled_scores: Dict[RemediationStrategy, float] = {}
        mean_scores: Dict[RemediationStrategy, float] = {}

        for strat in self.strategies:
            A_inv = np.linalg.inv(self.A[strat])
            theta_mean = (A_inv @ self.b[strat]).ravel()  # (d,)
            cov = ((self.v ** 2) * A_inv)
            # Symétrisation + léger jitter pour garantir la définie positivité numérique
            cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(self.d)

            theta_sample = self.rng.multivariate_normal(mean=theta_mean, cov=cov)
            sampled_scores[strat] = float(theta_sample @ x.ravel())
            mean_scores[strat] = float(theta_mean @ x.ravel())

        ranked = sorted(sampled_scores.items(), key=lambda item: item[1], reverse=True)
        best_strat = ranked[0][0]
        alt_strat = ranked[1][0]

        # Score de confiance calculé à partir des moyennes estimées (softmax)
        means_arr = np.array([mean_scores[s] for s, _ in ranked])
        exp_means = np.exp(means_arr - np.max(means_arr))
        confidence = float(exp_means[0] / np.sum(exp_means))

        return best_strat, round(confidence, 4), alt_strat

    def update(
        self, context: StudentContext, action: RemediationStrategy, reward: float
    ) -> None:
        x = encode_context(context).reshape(-1, 1)
        self.A[action] += x @ x.T
        self.b[action] += reward * x