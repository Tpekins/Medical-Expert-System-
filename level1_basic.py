"""
Level 1: Basic Expert System
Demonstrates the simplest possible rule-based inference:
    IF fever AND cough THEN flu

Concepts covered:
    - Facts: known truths about the patient
    - Rules: condition → conclusion pairs
    - Inference engine: matches facts against rule conditions
"""


# --- Knowledge Representation ---

facts: set[str] = set()

rules: list[tuple[frozenset[str], str]] = [
    (frozenset({"fever", "cough"}), "flu"),
]


# --- Inference Engine ---

def add_fact(fact: str) -> None:
    """Add a fact to the working memory."""
    facts.add(fact)


def infer() -> str | None:
    """
    Run the inference engine over the current facts.

    Returns the first conclusion whose conditions are fully satisfied,
    or None if no rule fires.
    """
    for conditions, conclusion in rules:
        if conditions.issubset(facts):
            return conclusion
    return None


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 1: Basic Expert System ===\n")

    # Assert patient facts
    add_fact("fever")
    add_fact("cough")

    print(f"Known facts : {sorted(facts)}")
    print(f"Rules       : IF fever AND cough THEN flu\n")

    diagnosis = infer()
    if diagnosis:
        print(f"Diagnosis   : {diagnosis.upper()}")
    else:
        print("Diagnosis   : No matching diagnosis found.")
