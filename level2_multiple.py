"""
Level 2: Multiple Diagnoses
Extends Level 1 to handle multiple rules and return all matching diagnoses.

Concepts covered:
    - Multiple rules with overlapping conditions
    - Rule conflict handling (all matching rules fire)
    - Producing multiple possible conclusions
"""


# --- Knowledge Representation ---

facts: set[str] = set()

# Each rule: (required_conditions, conclusion)
rules: list[tuple[frozenset[str], str]] = [
    (frozenset({"fever", "cough"}),        "flu"),
    (frozenset({"fever", "headache"}),     "malaria"),
    (frozenset({"cough", "chest_pain"}),   "pneumonia"),
    (frozenset({"fever", "weakness"}),     "typhoid"),
    (frozenset({"cough", "loss_of_taste"}),"covid19"),
]


# --- Inference Engine ---

def add_fact(fact: str) -> None:
    """Add a fact to working memory."""
    facts.add(fact)


def infer() -> list[str]:
    """
    Fire all rules whose conditions are fully satisfied.

    Returns a list of all matching conclusions (may be empty).
    Handles rule conflicts by returning all matches rather than
    stopping at the first.
    """
    diagnoses = []
    for conditions, conclusion in rules:
        if conditions.issubset(facts):
            diagnoses.append(conclusion)
    return diagnoses


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 2: Multiple Diagnoses ===\n")

    add_fact("fever")
    add_fact("cough")
    add_fact("headache")

    print(f"Known facts: {sorted(facts)}\n")

    diagnoses = infer()
    if diagnoses:
        print(f"Possible diagnoses ({len(diagnoses)} found):")
        for d in diagnoses:
            print(f"  - {d.capitalize()}")
    else:
        print("No diagnosis found for the given symptoms.")
