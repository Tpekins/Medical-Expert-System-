"""
Level 8: Backward Chaining Engine
Goal-driven reasoning: given a diagnostic goal (e.g. "flu"),
the engine works backward to determine whether supporting evidence
exists, asking the user for any unknown base facts.

Example:
    Goal: flu
        ├── fever?  → ask user
        └── cough?  → ask user

Concepts covered:
    - Goal-driven (top-down) reasoning
    - Recursive proof search
    - Decision trees
    - Diagnostic problem solving
"""

from __future__ import annotations
import json
import os


# --- Knowledge Loading ---

def _kb_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json")


def load_rules() -> dict[str, list[frozenset[str]]]:
    """
    Build a mapping from each disease conclusion to the list of
    condition sets that can prove it.
    """
    with open(_kb_path()) as f:
        kb = json.load(f)

    rules: dict[str, list[frozenset[str]]] = {}
    for disease in kb["diseases"]:
        conclusion = disease["conclusion"]
        rules.setdefault(conclusion, []).append(frozenset(disease["conditions"]))
    return rules


# --- Backward Chaining Engine ---

class BackwardChainingEngine:
    """
    Backward chaining inference engine.

    Attempts to prove a goal by recursively proving its sub-goals.
    Base-level facts (symptoms) are confirmed by asking the user.
    Each symptom is asked only once; answers are cached in known_facts.
    """

    def __init__(self, rules: dict[str, list[frozenset[str]]]) -> None:
        self.rules       = rules
        self.known_facts: dict[str, bool] = {}   # cached user answers
        self.trace:       list[str]        = []

    # --- User interaction ---

    def _ask(self, symptom: str) -> bool:
        """Ask the user once and cache the answer."""
        if symptom in self.known_facts:
            return self.known_facts[symptom]
        answer = input(f"  Do you have {symptom.replace('_', ' ')}? (Y/N): ").strip().lower()
        result = answer == "y"
        self.known_facts[symptom] = result
        return result

    # --- Recursive proof ---

    def prove(self, goal: str, depth: int = 0) -> bool:
        """
        Try to prove *goal*.

        1. If goal is a known base fact, return it.
        2. If goal has inference rules, try to prove each condition set.
        3. Otherwise, ask the user (it's a leaf/symptom node).
        """
        indent = "  " * depth
        self.trace.append(f"{indent}? {goal}")

        # Already resolved
        if goal in self.known_facts:
            status = "[Y]" if self.known_facts[goal] else "[N]"
            self.trace.append(f"{indent}{status} {goal} (cached)")
            return self.known_facts[goal]

        # Has rules -- try to prove via conditions
        if goal in self.rules:
            for condition_set in self.rules[goal]:
                self.trace.append(
                    f"{indent}  Trying: {' AND '.join(sorted(condition_set))} -> {goal}"
                )
                if all(self.prove(cond, depth + 2) for cond in condition_set):
                    self.known_facts[goal] = True
                    self.trace.append(f"{indent}[Y] {goal}  <- PROVED")
                    return True

            self.known_facts[goal] = False
            self.trace.append(f"{indent}[N] {goal}  <- NOT proved")
            return False

        # Leaf node: ask the user
        result = self._ask(goal)
        label = "[Y]" if result else "[N]"
        self.trace.append(f"{indent}{label} {goal} (user: {'yes' if result else 'no'})")
        return result

    def diagnose(self, goal: str) -> bool:
        """Run the backward chain for *goal* and print the conclusion."""
        print(f"\n--- Backward Chaining: Does the patient have '{goal}'? ---\n")
        result = self.prove(goal)
        verdict = "YES — patient likely has" if result else "NO  — patient does not have"
        print(f"\nConclusion: {verdict} {goal.upper()}")
        return result

    def print_trace(self) -> None:
        """Display the full reasoning trace."""
        print("\n--- Reasoning Trace ---")
        for line in self.trace:
            print(line)


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 8: Backward Chaining ===\n")

    available = ["flu", "malaria", "pneumonia", "typhoid", "covid19"]
    print(f"Available goals: {', '.join(available)}")
    goal = input("Enter the diagnosis to verify: ").strip().lower()

    if goal not in available:
        print(f"Unknown goal '{goal}'. Choose from: {', '.join(available)}")
    else:
        rules = load_rules()
        engine = BackwardChainingEngine(rules)
        engine.diagnose(goal)
        engine.print_trace()
