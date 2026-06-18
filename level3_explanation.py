"""
Level 3: Explanation Facility
Adds traceability to the inference engine so the system can answer
"Why did you conclude X?" — a key requirement for Explainable AI (XAI).

Concepts covered:
    - Traceability: recording which facts triggered which rule
    - Explainable AI: surfacing reasoning in human-readable form
    - Decision transparency
"""

from dataclasses import dataclass, field


# --- Data Structures ---

@dataclass
class DiagnosisResult:
    """Holds a single diagnosis together with its justification."""
    diagnosis: str
    matched_facts: frozenset[str]
    required_conditions: frozenset[str]

    @property
    def missing_facts(self) -> frozenset[str]:
        return self.required_conditions - self.matched_facts


# --- Knowledge Representation ---

facts: set[str] = set()

rules: list[tuple[frozenset[str], str]] = [
    (frozenset({"fever", "cough"}),              "flu"),
    (frozenset({"fever", "headache"}),           "malaria"),
    (frozenset({"cough", "chest_pain"}),         "pneumonia"),
    (frozenset({"fever", "abdominal_pain", "weakness"}), "typhoid"),
    (frozenset({"fever", "cough", "loss_of_taste", "loss_of_smell"}), "covid19"),
]


# --- Inference Engine with Explanation ---

def add_fact(fact: str) -> None:
    """Add a fact to working memory."""
    facts.add(fact)


def infer_with_explanation() -> list[DiagnosisResult]:
    """
    Fire all matching rules and return DiagnosisResult objects that
    include the matched facts for later explanation.
    """
    results = []
    for conditions, conclusion in rules:
        matched = conditions & facts
        if conditions.issubset(facts):
            results.append(DiagnosisResult(
                diagnosis=conclusion,
                matched_facts=frozenset(matched),
                required_conditions=conditions,
            ))
    return results


def explain(results: list[DiagnosisResult]) -> None:
    """Print a human-readable explanation for each diagnosis."""
    if not results:
        print("No diagnosis found. Insufficient symptoms.")
        return

    for r in results:
        print(f"\nDiagnosis : {r.diagnosis.upper()}")
        print("Reason    :")
        for fact in sorted(r.matched_facts):
            print(f"  [+] {fact.replace('_', ' ').capitalize()} detected")
        if r.missing_facts:
            print("  (Note: all required symptoms were present for this rule)")


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 3: Explanation Facility ===\n")

    add_fact("fever")
    add_fact("cough")
    add_fact("headache")

    print(f"Patient symptoms: {sorted(facts)}")

    results = infer_with_explanation()
    explain(results)
