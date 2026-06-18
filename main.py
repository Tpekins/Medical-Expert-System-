"""
Medical Diagnosis Expert System - Main Entry Point

Provides an interactive menu to launch individual levels, manage
patient records, or run a non-interactive demo of levels 1-4, 7, 10.

Usage:
    python main.py            # interactive menu
    python main.py <level>    # run a specific level directly
    python main.py patients   # open patient records directly
"""

from __future__ import annotations
import sys
import subprocess
import os

from patient_manager import PatientDatabase, run_patient_menu

# ---------------------------------------------------------------------------
# Level registry
# ---------------------------------------------------------------------------

LEVELS: dict[str, tuple[str, str, bool]] = {
    # key: (filename, description, requires_input)
    "1":  ("level1_basic.py",         "Basic Rules - IF fever AND cough THEN flu",    False),
    "2":  ("level2_multiple.py",      "Multiple Diagnoses",                            False),
    "3":  ("level3_explanation.py",   "Explanation Facility (XAI)",                   False),
    "4":  ("level4_confidence.py",    "Confidence Factors",                            False),
    "5":  ("level5_gui.py",           "Graphical User Interface (Tkinter)",            False),
    "7":  ("level7_forward_chain.py", "Full Forward Chaining",                         False),
    "8":  ("level8_backward_chain.py","Backward Chaining (goal-driven)",               True),
    "9":  ("level9_complete.py",      "Complete Medical Expert System (interactive)",  True),
    "10": ("level10_experta.py",      "Professional Rule Engine - experta",            False),
    "11": ("level11_ml_hybrid.py",    "ML + Expert System Hybrid (XAI)",               True),
}

_DEMO_LEVELS = ["1", "2", "3", "4", "7", "10"]   # levels runnable without user input


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _level_path(filename: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)


def print_menu(db: PatientDatabase) -> None:
    print("\n" + "=" * 60)
    print("   MEDICAL DIAGNOSIS EXPERT SYSTEM")
    print("   Progressive Python Implementation (11 Levels)")
    print("=" * 60)
    print(f"  {'Key':<5} {'Description'}")
    print("  " + "-" * 55)
    for key in sorted(LEVELS, key=lambda k: int(k)):
        filename, desc, interactive = LEVELS[key]
        tag = " [interactive]" if interactive else ""
        print(f"  [{key:>2}]  {desc}{tag}")
    print("  " + "-" * 55)
    print(f"  [ p]  Patient Records  ({db.count()} saved)")
    print("  [ d]  Run demo (levels 1-4, 7, 10 automatically)")
    print("  [ q]  Quit")
    print("=" * 60)


def run_level(key: str) -> None:
    """Launch a level as a subprocess."""
    filename, desc, _ = LEVELS[key]
    path = _level_path(filename)

    if not os.path.isfile(path):
        print(f"  ERROR: {filename} not found.")
        return

    print(f"\n{'-' * 60}")
    print(f"  Running Level {key}: {desc}")
    print(f"{'-' * 60}\n")

    result = subprocess.run([sys.executable, path])
    if result.returncode != 0:
        print(f"\n  Level {key} exited with code {result.returncode}.")


def run_demo() -> None:
    """Run all non-interactive levels sequentially for a quick demonstration."""
    print("\n  Running automated demo (non-interactive levels only).\n")
    for key in _DEMO_LEVELS:
        run_level(key)
        input("\n  [Press Enter to continue to the next level]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    db = PatientDatabase()

    # Direct launch shortcuts: python main.py <level|patients>
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg == "patients":
            run_patient_menu(db)
        elif arg in LEVELS:
            run_level(arg)
        else:
            print(f"Unknown argument '{arg}'. Valid: {', '.join(sorted(LEVELS))}, patients")
        sys.exit(0)

    # Interactive menu
    while True:
        print_menu(db)
        choice = input("\n  Select an option: ").strip().lower()

        if choice == "q":
            print("\n  Goodbye!\n")
            break
        elif choice == "p":
            run_patient_menu(db)
        elif choice == "d":
            run_demo()
        elif choice in LEVELS:
            run_level(choice)
        else:
            print(f"  Invalid choice '{choice}'.")
