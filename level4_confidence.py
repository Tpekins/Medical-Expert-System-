"""
Level 4: Confidence Factors
Rules carry base confidence scores. Partial symptom overlap reduces
confidence proportionally, modelling real-world diagnostic uncertainty.

Concepts covered:
    - Uncertainty management
    - Confidence-based reasoning
    - Decision support under uncertainty
    - Result ranking by confidence
"""

from dataclasses import dataclass


# --- Data Structures ---

@dataclass
class ConfidenceResult:
    """Diagnosis with an associated confidence score (0–100)."""
    diagnosis: str
    confidence: float        # 0–100
    matched_facts: frozenset[str]
    required_conditions: frozenset[str]

    def __str__(self) -> str:
        matched_str = ", ".join(sorted(self.matched_facts))
        return (
            f"Diagnosis   : {self.diagnosis.capitalize()}\n"
            f"Confidence  : {self.confidence:.1f}%\n"
            f"Based on    : {matched_str}"
        )


# --- Knowledge Representation ---
# Each rule: (required_conditions, conclusion, base_confidence)

facts: set[str] = set()

rules: list[tuple[frozenset[str], str, float]] = [
    (frozenset({"fever", "cough"}),                              "flu",       0.80),
    (frozenset({"fever", "headache", "chills"}),                 "malaria",   0.85),
    (frozenset({"cough", "chest_pain", "fever"}),                "pneumonia", 0.75),
    (frozenset({"fever", "abdominal_pain", "weakness"}),         "typhoid",   0.80),
    (frozenset({"fever", "cough", "loss_of_taste", "loss_of_smell"}), "covid19", 0.90),
]


# --- Inference Engine ---

def add_fact(fact: str) -> None:
    """Add a fact to working memory."""
    facts.add(fact)


def infer_with_confidence() -> list[ConfidenceResult]:
    """
    Fire rules whose conditions are fully met and compute an adjusted
    confidence score:

        adjusted = base_confidence × (matched / required)

    Rules with full match retain their base confidence; partial matches
    (triggered by a superset of symptoms from the working memory that
    happen to satisfy all conditions) keep their base score at 100%.
    Results are sorted highest-confidence first.
    """
    results = []
    for conditions, conclusion, base_confidence in rules:
        matched = conditions & facts
        if conditions.issubset(facts):
            # All required conditions met; scale by symptom specificity
            score = base_confidence * (len(matched) / len(conditions))
            results.append(ConfidenceResult(
                diagnosis=conclusion,
                confidence=round(score * 100, 1),
                matched_facts=frozenset(matched),
                required_conditions=conditions,
            ))

    results.sort(key=lambda r: r.confidence, reverse=True)
    return results


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 4: Confidence Factors ===\n")

    add_fact("fever")
    add_fact("cough")
    add_fact("headache")

    print(f"Patient symptoms: {sorted(facts)}\n")

    results = infer_with_confidence()
    if results:
        for r in results:
            print(r)
            print()
    else:
        print("No diagnosis found.")
