"""Turns reliability values into the tiers that the prompt uses.

The reliability itself, coverage x confidence of the call, is computed in r3/verify.py.
Tiers: reliable (r >= rho), uncertain (rho/2 <= r < rho), unreliable (r < rho/2).
"""

from typing import Dict, Tuple


class ConceptReliabilityEstimator:
    """Withdraws unreliable present calls; min_concepts > 0 restores the fallback of the ablation."""

    def __init__(self, tau: float = 0.5, rho: float = 0.3, min_concepts: int = 3):
        """
        Args:
            tau: Binarization threshold for grounding heatmaps.
            rho: Reliability threshold. r >= rho → reliable.
            min_concepts: Minimum number of predicted-present concepts to pass
                          to the LLM (promoted to UNCERTAIN if needed).
        """
        self.tau = tau
        self.rho = rho
        self.min_concepts = min_concepts

    def filter_concepts(
        self,
        concept_predictions: Dict[str, bool],
        reliability_results: Dict[str, Tuple[float, str]],
    ) -> Dict[str, Tuple[bool, str, float]]:
        """Filter concept predictions based on reliability.

        Ensures at least min_concepts predicted-present concepts reach the LLM.
        If fewer than min_concepts are reliable/uncertain, the top-scoring
        unreliable concepts are promoted to 'uncertain'.

        Args:
            concept_predictions: Dict mapping concept → True/False (predicted presence).
            reliability_results: Output of compute_reliability().

        Returns:
            Dict mapping concept → (final_prediction, category, reliability_score).
        """
        filtered = {}
        for concept in concept_predictions:
            pred = concept_predictions[concept]
            if concept in reliability_results:
                r_score, category = reliability_results[concept]
            else:
                r_score, category = 0.0, "unreliable"

            # Only suppress positive predictions that are unreliable
            if pred and category == "unreliable":
                final_pred = False
            else:
                final_pred = pred

            filtered[concept] = (final_pred, category, r_score)

        # Guarantee minimum concepts reach the LLM
        passed = [c for c, (pred, cat, _) in filtered.items() if pred]
        if len(passed) < self.min_concepts:
            # Collect suppressed concepts (predicted present but unreliable)
            suppressed = [
                (c, r_score)
                for c, (pred, cat, r_score) in filtered.items()
                if not pred and concept_predictions.get(c, False)
            ]
            # Sort by reliability score descending — promote the best ones
            suppressed.sort(key=lambda x: x[1], reverse=True)

            needed = self.min_concepts - len(passed)
            for c, r_score in suppressed[:needed]:
                filtered[c] = (True, "uncertain", r_score)

        return filtered
