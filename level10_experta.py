"""
Level 10: Professional Rule Engine using `experta`
Refactors the diagnosis logic using the experta CLIPS-inspired library.

Install:  pip install experta
Note:     experta requires Python 3.6–3.8. For Python 3.9+ use the
          community fork:  pip install experta2  (or pip install pyknow)
          If neither is available this module falls back to a pure-Python
          implementation that mirrors the experta API surface.

Concepts covered:
    - Professional expert system development
    - Knowledge engineering with fact objects
    - Pattern-matching rules via decorators
    - Industrial rule engines (CLIPS / Rete algorithm)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Try to import experta; fall back gracefully on newer Python versions.
# ---------------------------------------------------------------------------
_USE_EXPERTA = False
try:
    from experta import Fact, KnowledgeEngine, Rule, MATCH, DefFacts
    _USE_EXPERTA = True
except Exception:
    pass

if not _USE_EXPERTA:
    # Attempt the Python-3.9+ community fork
    try:
        from experta2 import Fact, KnowledgeEngine, Rule, MATCH, DefFacts   # type: ignore
        _USE_EXPERTA = True
    except Exception:
        pass


# ===========================================================================
# Branch A – real experta / experta2
# ===========================================================================

if _USE_EXPERTA:

    class Symptom(Fact):
        """Represents a symptom present in the patient."""

    class Diagnosis(Fact):
        """Represents a concluded diagnosis with confidence."""

    class MedicalEngine(KnowledgeEngine):
        """
        Knowledge engine that diagnoses five diseases from symptom facts.
        Rules fire when the matching Symptom facts exist in working memory.
        """

        # --- Disease rules ---

        @Rule(Symptom(name="fever"), Symptom(name="cough"))
        def flu_rule(self):
            self.declare(Diagnosis(disease="flu", confidence=0.80))

        @Rule(
            Symptom(name="fever"),
            Symptom(name="headache"),
            Symptom(name="chills"),
        )
        def malaria_rule(self):
            self.declare(Diagnosis(disease="malaria", confidence=0.85))

        @Rule(
            Symptom(name="cough"),
            Symptom(name="chest_pain"),
            Symptom(name="fever"),
        )
        def pneumonia_rule(self):
            self.declare(Diagnosis(disease="pneumonia", confidence=0.75))

        @Rule(
            Symptom(name="fever"),
            Symptom(name="abdominal_pain"),
            Symptom(name="weakness"),
        )
        def typhoid_rule(self):
            self.declare(Diagnosis(disease="typhoid", confidence=0.80))

        @Rule(
            Symptom(name="fever"),
            Symptom(name="cough"),
            Symptom(name="loss_of_taste"),
            Symptom(name="loss_of_smell"),
        )
        def covid19_rule(self):
            self.declare(Diagnosis(disease="covid19", confidence=0.90))

        # --- Reporting rule ---

        @Rule(Diagnosis(disease=MATCH.d, confidence=MATCH.c))
        def report(self, d, c):
            print(f"  [DIAGNOSIS]  {d.upper():<12}  confidence: {int(c * 100)}%")


    def run_experta_engine(symptoms: list[str]) -> None:
        """Initialise engine, assert symptoms, and run."""
        print(f"\nAsserted symptoms: {', '.join(symptoms)}\n")
        engine = MedicalEngine()
        engine.reset()
        for s in symptoms:
            engine.declare(Symptom(name=s))
        engine.run()


# ===========================================================================
# Branch B – pure-Python fallback (same behaviour, no external dependency)
# ===========================================================================

else:

    # Lightweight replica of the experta pattern so the rest of the module
    # still demonstrates the concept without requiring the library.

    class _Fact(dict):
        """Minimal Fact substitute."""

    class _KnowledgeEngine:
        """Minimal forward-chaining engine substitute."""

        def __init__(self) -> None:
            self._facts: list[_Fact] = []

        def reset(self) -> None:
            self._facts.clear()

        def declare(self, fact: _Fact) -> None:
            self._facts.append(fact)

        def _facts_of_type(self, cls_name: str, field: str) -> set[str]:
            return {f[field] for f in self._facts if f.get("_type") == cls_name}

        def run(self) -> None:
            symptoms = self._facts_of_type("Symptom", "name")
            rules = [
                ({"fever", "cough"},                                      "flu",       0.80),
                ({"fever", "headache", "chills"},                         "malaria",   0.85),
                ({"cough", "chest_pain", "fever"},                        "pneumonia", 0.75),
                ({"fever", "abdominal_pain", "weakness"},                 "typhoid",   0.80),
                ({"fever", "cough", "loss_of_taste", "loss_of_smell"},    "covid19",   0.90),
            ]
            fired = False
            for conditions, disease, conf in rules:
                if conditions.issubset(symptoms):
                    self.declare(_Fact(_type="Diagnosis", disease=disease, confidence=conf))
                    print(f"  [RULE FIRED]  {disease.upper():<12}  confidence: {int(conf*100)}%")
                    fired = True
            if not fired:
                print("  No rules fired for the given symptoms.")

    def _Symptom(name: str) -> _Fact:          # noqa: N802
        return _Fact(_type="Symptom", name=name)

    def run_experta_engine(symptoms: list[str]) -> None:
        print(f"\n[FALLBACK] experta not installed - using pure-Python engine.\n")
        print(f"Asserted symptoms: {', '.join(symptoms)}\n")
        engine = _KnowledgeEngine()
        engine.reset()
        for s in symptoms:
            engine.declare(_Symptom(s))
        engine.run()


# ===========================================================================
# Entry Point
# ===========================================================================

if __name__ == "__main__":
    print("=== Level 10: Professional Rule Engine (experta) ===")
    if _USE_EXPERTA:
        print("    Library: experta (installed)\n")
    else:
        print("    Library: experta NOT installed - using pure-Python fallback.\n"
              "    To install: pip install experta  (Python <= 3.8)\n"
              "                pip install experta2 (Python 3.9+)\n")

    demo_symptoms = ["fever", "cough", "headache", "chills"]
    run_experta_engine(demo_symptoms)
