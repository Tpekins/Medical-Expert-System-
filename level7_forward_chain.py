"""
Level 7: Full Forward Chaining Engine
Implements data-driven (forward) chaining: new facts derived from rules
are added to working memory and can trigger further rules automatically.

Example chain:
    fever + cough → flu → rest → stay_home → monitor_temperature

Concepts covered:
    - Automatic reasoning via the Rete-like match-resolve-act cycle
    - Knowledge propagation across rule layers
    - Rule execution sequencing
    - Complete reasoning trace
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field


# --- Data Structures ---

@dataclass
class DiseaseRule:
    conditions: frozenset[str]
    conclusion: str
    confidence: float


@dataclass
class ChainRule:
    antecedent: str
    consequent: str


# --- Knowledge Loading ---

def _kb_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json")


def load_knowledge_base() -> tuple[list[DiseaseRule], list[ChainRule]]:
    """Load disease rules and chain rules from knowledge_base.json."""
    with open(_kb_path()) as f:
        kb = json.load(f)

    disease_rules = [
        DiseaseRule(
            conditions=frozenset(d["conditions"]),
            conclusion=d["conclusion"],
            confidence=d["confidence"],
        )
        for d in kb["diseases"]
    ]
    chain_rules = [
        ChainRule(antecedent=r["if"], consequent=r["then"])
        for r in kb["chain_rules"]
    ]
    return disease_rules, chain_rules


# --- Forward Chaining Engine ---

class ForwardChainingEngine:
    """
    Forward chaining inference engine.

    Repeatedly applies disease rules and chain rules until no new
    facts can be derived (fixed-point iteration).
    """

    def __init__(self, disease_rules: list[DiseaseRule], chain_rules: list[ChainRule]) -> None:
        self.disease_rules = disease_rules
        self.chain_rules   = chain_rules
        self.facts: set[str] = set()
        self.trace: list[str] = []

    def assert_fact(self, fact: str) -> None:
        """Add a fact to working memory."""
        if fact not in self.facts:
            self.facts.add(fact)
            self.trace.append(f"[ASSERT]  {fact}")

    def run(self) -> set[str]:
        """
        Run the forward chaining loop until no new facts are derived.

        Returns the final set of all known facts.
        """
        iteration = 0
        changed = True

        while changed:
            changed = False
            iteration += 1

            # Phase 1: fire disease rules
            for rule in self.disease_rules:
                if rule.conditions.issubset(self.facts) and rule.conclusion not in self.facts:
                    self.facts.add(rule.conclusion)
                    cond_str = " AND ".join(sorted(rule.conditions))
                    self.trace.append(
                        f"[RULE {iteration}]  {cond_str}  ->  {rule.conclusion} "
                        f"(confidence: {int(rule.confidence * 100)}%)"
                    )
                    changed = True

            # Phase 2: fire chain rules
            for rule in self.chain_rules:
                if rule.antecedent in self.facts and rule.consequent not in self.facts:
                    self.facts.add(rule.consequent)
                    self.trace.append(
                        f"[CHAIN {iteration}]  {rule.antecedent}  ->  {rule.consequent}"
                    )
                    changed = True

        return self.facts

    def print_trace(self) -> None:
        """Print the complete reasoning trace followed by the final fact set."""
        print("\n" + "=" * 55)
        print("  Forward Chaining - Reasoning Trace")
        print("=" * 55)
        for step in self.trace:
            print(f"  {step}")
        print("-" * 55)
        print(f"  Final working memory ({len(self.facts)} facts):")
        for fact in sorted(self.facts):
            print(f"    * {fact}")
        print("=" * 55)


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 7: Full Forward Chaining ===\n")

    disease_rules, chain_rules = load_knowledge_base()
    engine = ForwardChainingEngine(disease_rules, chain_rules)

    # Seed working memory with initial patient facts
    initial_facts = ["fever", "cough"]
    print(f"Initial facts: {initial_facts}\n")
    for fact in initial_facts:
        engine.assert_fact(fact)

    engine.run()
    engine.print_trace()
