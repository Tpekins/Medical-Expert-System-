"""
Level 9: Complete Medical Expert System
A fully interactive consultation system covering five diseases.
The system automatically asks Y/N questions, computes confidence
for each possible diagnosis, and reports the most likely outcome
with supporting evidence and recommended actions.

After diagnosis, the user is offered the option to save the patient
record to patients.json via the PatientDatabase.

Diseases covered:
    Flu, Malaria, Typhoid Fever, Pneumonia, COVID-19

Concepts covered:
    - Interactive consultation systems
    - Medical decision support
    - Real-world expert system design
    - Confidence-weighted diagnosis ranking
    - Patient record persistence
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass

from patient_manager import (
    PatientDatabase,
    collect_patient_info,
    save_diagnosis_result,
)


# --- Knowledge Loading ---

def _kb_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json")


def load_kb() -> dict:
    with open(_kb_path()) as f:
        return json.load(f)


# --- Data Structure ---

@dataclass
class DiagnosisResult:
    disease:    str
    confidence: float          # 0–100
    matched:    list[str]
    missing:    list[str]
    actions:    list[str]

    def __str__(self) -> str:
        lines = [
            f"  Disease    : {self.disease.upper()}",
            f"  Confidence : {self.confidence}%",
            f"  Supporting : {', '.join(self.matched)}",
        ]
        if self.missing:
            lines.append(f"  Absent     : {', '.join(self.missing)}")
        return "\n".join(lines)


# --- Inference Engine ---

class MedicalExpertSystem:
    """
    Complete medical expert system with interactive symptom elicitation
    and confidence-weighted diagnosis.
    """

    def __init__(self, kb: dict) -> None:
        self.diseases = kb["diseases"]
        self.symptoms = kb["symptoms"]
        self.patient_facts: dict[str, bool] = {}

    # --- Consultation ---

    def run_consultation(self) -> None:
        """Ask the patient about each known symptom and record answers."""
        print("\n" + "=" * 55)
        print("   Medical Expert System - Patient Consultation")
        print("=" * 55)
        print("\nPlease answer each question with Y (yes) or N (no).\n")

        for symptom in self.symptoms:
            raw = input(f"  Do you have {symptom.replace('_', ' ')}? (Y/N): ").strip().lower()
            self.patient_facts[symptom] = (raw == "y")

    # --- Diagnosis ---

    def diagnose(self) -> list[DiagnosisResult]:
        """
        Compare patient facts against all disease rules.

        Confidence = base_confidence × (matched_symptoms / required_symptoms).
        Only diseases with at least one symptom match are included.
        Results are sorted highest-confidence first.
        """
        present = {s for s, v in self.patient_facts.items() if v}
        results: list[DiagnosisResult] = []

        for disease in self.diseases:
            required = set(disease["conditions"])
            matched  = sorted(required & present)
            missing  = sorted(required - present)

            if not matched:
                continue

            score = disease["confidence"] * (len(matched) / len(required)) * 100

            results.append(DiagnosisResult(
                disease=disease["conclusion"],
                confidence=round(score, 1),
                matched=matched,
                missing=missing,
                actions=[a.replace("_", " ").capitalize()
                         for a in disease.get("actions", [])],
            ))

        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    # --- Report ---

    def report(self, results: list[DiagnosisResult]) -> None:
        """Print the diagnosis report to the console."""
        print("\n" + "=" * 55)
        print("   Diagnosis Report")
        print("=" * 55)

        if not results:
            print("\n  No matching diagnosis found.")
            print("  Please consult a qualified healthcare professional.\n")
            return

        top = results[0]
        print(f"\n  Most likely diagnosis : {top.disease.upper()}")
        print(f"  Confidence            : {top.confidence}%")
        print(f"  Supporting symptoms   : {', '.join(top.matched)}")

        if top.missing:
            print(f"  Absent symptoms       : {', '.join(top.missing)}")

        if top.actions:
            print("\n  Recommended actions:")
            for action in top.actions:
                print(f"    * {action}")

        if len(results) > 1:
            print("\n  Other possible diagnoses:")
            for r in results[1:]:
                print(f"    - {r.disease.capitalize():<12} {r.confidence}%")

        print("\n  DISCLAIMER: This system is for educational purposes only.")
        print("  Always seek professional medical advice.\n")
        print("=" * 55)

    def present_symptoms(self) -> list[str]:
        """Return list of symptoms the patient confirmed."""
        return [s for s, v in self.patient_facts.items() if v]


# --- Entry Point ---

if __name__ == "__main__":
    print("=== Level 9: Complete Medical Expert System ===")

    kb = load_kb()
    system = MedicalExpertSystem(kb)
    system.run_consultation()
    results = system.diagnose()
    system.report(results)

    # Offer to save the patient record
    save = input("\n  Save this patient record? (Y/N): ").strip().lower()
    if save == "y":
        name, age, gender, contact = collect_patient_info()
        notes = input("  Any additional notes: ").strip()

        db = PatientDatabase()
        rec = save_diagnosis_result(
            db       = db,
            name     = name,
            age      = age,
            gender   = gender,
            contact  = contact,
            symptoms = system.present_symptoms(),
            diagnoses= [{"disease": r.disease, "confidence": r.confidence}
                        for r in results],
            notes    = notes,
        )
        print(f"\n  Patient saved. ID: {rec.id}")
    else:
        print("  Record not saved.")
