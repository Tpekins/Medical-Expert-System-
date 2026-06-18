"""
Level 11: Hybrid AI System — Machine Learning + Expert System
A two-layer architecture combining:
    1. sklearn RandomForestClassifier — predicts the most probable disease
       from raw symptom vectors (statistical pattern recognition).
    2. Expert System layer — translates the ML prediction into a
       human-readable explanation and domain-specific action plan (XAI).

Architecture:
    Patient symptoms
         │
         ▼
    ML Model (RandomForest)  →  disease + probability distribution
         │
         ▼
    Expert System            →  explanation + recommended actions
         │
         ▼
    Clinical Report

Concepts covered:
    - Hybrid AI systems
    - Explainable AI (XAI): bridging black-box ML with symbolic reasoning
    - Intelligent decision support
    - Feature importance for symptom weighting
"""

from __future__ import annotations
import os
import json

try:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
except ImportError as exc:
    raise SystemExit(
        "scikit-learn and numpy are required for Level 11.\n"
        "Install with:  pip install scikit-learn numpy"
    ) from exc


# ===========================================================================
# Symptom / Disease vocabulary
# ===========================================================================

SYMPTOMS: list[str] = [
    "fever", "cough", "headache", "chills", "chest_pain",
    "abdominal_pain", "weakness", "loss_of_taste", "loss_of_smell",
]

DISEASES: list[str] = ["flu", "malaria", "pneumonia", "typhoid", "covid19"]

# ---------------------------------------------------------------------------
# Synthetic training dataset
# Each row: [symptom vector], "disease_label"
# Vectors correspond to SYMPTOMS list above (1 = present, 0 = absent)
# ---------------------------------------------------------------------------
_RAW_DATA: list[tuple[list[int], str]] = [
    # --- flu: fever + cough ---
    ([1, 1, 0, 0, 0, 0, 0, 0, 0], "flu"),
    ([1, 1, 0, 0, 0, 0, 1, 0, 0], "flu"),
    ([1, 1, 1, 0, 0, 0, 0, 0, 0], "flu"),
    ([0, 1, 0, 0, 0, 0, 0, 0, 0], "flu"),
    ([1, 1, 0, 0, 0, 0, 0, 0, 0], "flu"),

    # --- malaria: fever + headache + chills ---
    ([1, 0, 1, 1, 0, 0, 0, 0, 0], "malaria"),
    ([1, 0, 1, 1, 0, 0, 1, 0, 0], "malaria"),
    ([1, 0, 0, 1, 0, 0, 0, 0, 0], "malaria"),
    ([1, 0, 1, 0, 0, 0, 1, 0, 0], "malaria"),
    ([1, 0, 1, 1, 0, 0, 0, 0, 0], "malaria"),

    # --- pneumonia: cough + chest_pain + fever ---
    ([1, 1, 0, 0, 1, 0, 0, 0, 0], "pneumonia"),
    ([1, 1, 0, 0, 1, 0, 1, 0, 0], "pneumonia"),
    ([0, 1, 0, 0, 1, 0, 0, 0, 0], "pneumonia"),
    ([1, 0, 0, 0, 1, 0, 0, 0, 0], "pneumonia"),
    ([1, 1, 0, 0, 1, 0, 0, 0, 0], "pneumonia"),

    # --- typhoid: fever + abdominal_pain + weakness ---
    ([1, 0, 0, 0, 0, 1, 1, 0, 0], "typhoid"),
    ([1, 0, 1, 0, 0, 1, 1, 0, 0], "typhoid"),
    ([1, 0, 0, 0, 0, 0, 1, 0, 0], "typhoid"),
    ([1, 0, 0, 0, 0, 1, 0, 0, 0], "typhoid"),
    ([1, 0, 0, 0, 0, 1, 1, 0, 0], "typhoid"),

    # --- covid19: fever + cough + loss_of_taste + loss_of_smell ---
    ([1, 1, 0, 0, 0, 0, 0, 1, 1], "covid19"),
    ([1, 1, 0, 0, 0, 0, 1, 1, 1], "covid19"),
    ([1, 1, 1, 0, 0, 0, 0, 1, 1], "covid19"),
    ([1, 0, 0, 0, 0, 0, 0, 1, 1], "covid19"),
    ([1, 1, 0, 0, 0, 0, 0, 1, 1], "covid19"),
]

X_TRAIN = np.array([row[0] for row in _RAW_DATA])
Y_TRAIN = np.array([row[1] for row in _RAW_DATA])


# ===========================================================================
# Expert System Knowledge Base
# ===========================================================================

EXPERT_KB: dict[str, dict] = {
    "flu": {
        "explanation": (
            "Influenza (flu) is a viral respiratory illness. "
            "The presence of fever and cough are the primary indicators."
        ),
        "actions": [
            "Rest for 5–7 days",
            "Stay home to avoid spreading infection",
            "Drink plenty of fluids",
            "Take paracetamol or ibuprofen to reduce fever",
        ],
        "warning": None,
    },
    "malaria": {
        "explanation": (
            "Malaria is a parasitic disease transmitted by mosquitoes. "
            "Cyclic fever, headache, and chills are hallmark symptoms."
        ),
        "actions": [
            "See a doctor immediately",
            "Take prescribed antimalarial medication",
            "Use insect repellent and sleep under a net",
            "Stay hydrated",
        ],
        "warning": "Malaria can be life-threatening if not treated promptly.",
    },
    "pneumonia": {
        "explanation": (
            "Pneumonia is a lung infection causing fluid build-up in air sacs. "
            "Chest pain, persistent cough, and fever are key indicators."
        ),
        "actions": [
            "Seek medical attention immediately",
            "Take prescribed antibiotics for bacterial pneumonia",
            "Rest and avoid strenuous activity",
            "Monitor breathing rate and oxygen saturation",
        ],
        "warning": "Pneumonia requires medical diagnosis and prescription treatment.",
    },
    "typhoid": {
        "explanation": (
            "Typhoid fever is a bacterial infection caused by Salmonella Typhi. "
            "Sustained fever, abdominal pain, and weakness are characteristic."
        ),
        "actions": [
            "See a doctor for antibiotic prescription",
            "Maintain fluid and electrolyte balance",
            "Isolate to prevent spreading via contaminated food/water",
            "Avoid raw or uncooked food",
        ],
        "warning": "Typhoid is highly contagious. Isolate if infection is confirmed.",
    },
    "covid19": {
        "explanation": (
            "COVID-19 is caused by SARS-CoV-2. Loss of taste/smell combined "
            "with fever and cough are strongly indicative of COVID-19."
        ),
        "actions": [
            "Self-isolate for at least 10 days from symptom onset",
            "Monitor oxygen saturation (below 94% → seek emergency care)",
            "Contact your healthcare provider for testing",
            "Inform close contacts so they can get tested",
        ],
        "warning": "COVID-19: Follow current local health authority guidelines.",
    },
}


# ===========================================================================
# ML Layer
# ===========================================================================

def train_model() -> RandomForestClassifier:
    """Train and return a RandomForestClassifier on the synthetic dataset."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_TRAIN, Y_TRAIN)
    return model


def ml_predict(model: RandomForestClassifier, vector: list[int]) -> tuple[str, float, dict[str, float]]:
    """
    Predict the most likely disease for a symptom vector.

    Returns:
        top_disease  — name of the highest-probability disease
        top_prob     — probability 0–100
        all_probs    — dict mapping each disease to its probability (0–100)
    """
    proba = model.predict_proba([vector])[0]
    classes = model.classes_

    all_probs = {cls: round(p * 100, 1) for cls, p in zip(classes, proba)}
    top_disease = max(all_probs, key=lambda k: all_probs[k])
    top_prob = all_probs[top_disease]

    return top_disease, top_prob, all_probs


# ===========================================================================
# Expert System Layer (XAI)
# ===========================================================================

def expert_explain(
    disease: str,
    ml_confidence: float,
    symptoms_present: list[str],
    all_probs: dict[str, float],
    feature_importances: dict[str, float],
) -> None:
    """
    Use domain knowledge to explain the ML prediction and recommend actions.

    This is the XAI bridge: the ML model provides the "what" (disease
    label + probability); the expert system provides the "why" (domain
    explanation) and "what next" (clinical guidance).
    """
    rule = EXPERT_KB.get(disease, {})

    print("\n" + "=" * 60)
    print("   HYBRID AI MEDICAL REPORT")
    print("=" * 60)

    print(f"\n  ML Prediction   : {disease.upper()}")
    print(f"  ML Confidence   : {ml_confidence:.1f}%")
    print(f"  Detected symptoms: {', '.join(symptoms_present) or 'none'}")

    # XAI — top contributing features
    relevant = {s: feature_importances.get(s, 0) for s in symptoms_present}
    if relevant:
        top_features = sorted(relevant.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"\n  Key symptoms driving this prediction:")
        for sym, imp in top_features:
            bar = "#" * max(1, int(imp * 40))
            print(f"    {sym:<18} {imp*100:4.1f}%  {bar}")

    # Expert explanation
    print(f"\n  Expert Explanation:")
    print(f"    {rule.get('explanation', 'No explanation available.')}")

    if rule.get("warning"):
        print(f"\n  [!] WARNING: {rule['warning']}")

    print(f"\n  Recommended Actions:")
    for action in rule.get("actions", []):
        print(f"    * {action}")

    # Probability distribution
    print(f"\n  ML Probability Distribution:")
    for d, p in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
        bar = "#" * max(0, int(p / 5))
        print(f"    {d:<12} {p:5.1f}%  {bar}")

    print("\n  DISCLAIMER: For educational purposes only.")
    print("  Always consult a qualified healthcare professional.")
    print("=" * 60)


# ===========================================================================
# Entry Point
# ===========================================================================

if __name__ == "__main__":
    print("=== Level 11: Hybrid AI System (ML + Expert System) ===\n")

    # Train model
    model = train_model()
    feature_importances = dict(zip(SYMPTOMS, model.feature_importances_))

    # Collect symptoms interactively
    print("Enter patient symptoms (Y/N for each):\n")
    vector: list[int] = []
    symptoms_present: list[str] = []

    for symptom in SYMPTOMS:
        raw = input(f"  {symptom.replace('_', ' ').capitalize():<22} (Y/N): ").strip().lower()
        val = 1 if raw == "y" else 0
        vector.append(val)
        if val:
            symptoms_present.append(symptom)

    # ML prediction
    top_disease, top_prob, all_probs = ml_predict(model, vector)

    # Expert system explanation (XAI layer)
    expert_explain(top_disease, top_prob, symptoms_present, all_probs, feature_importances)
