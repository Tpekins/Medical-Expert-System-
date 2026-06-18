"""
Patient Manager
Handles persistent storage and retrieval of patient records.

Each record stores: name, age, gender, contact, date of visit,
presenting symptoms, diagnosis results, and free-text notes.

Storage: patients.json (created automatically on first use)

Concepts covered:
    - Data persistence with JSON
    - CRUD operations (Create, Read, Update, Delete)
    - Patient list management
    - Integration with the inference engine
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Storage path
# ---------------------------------------------------------------------------

_DIR = os.path.dirname(os.path.abspath(__file__))
PATIENTS_FILE = os.path.join(_DIR, "patients.json")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DiagnosisRecord:
    disease:    str
    confidence: float   # 0–100

    @classmethod
    def from_dict(cls, d: dict) -> "DiagnosisRecord":
        return cls(disease=d["disease"], confidence=d["confidence"])


@dataclass
class PatientRecord:
    id:        str
    name:      str
    age:       int
    gender:    str              # M / F / Other
    contact:   str
    date:      str              # ISO-8601 date string
    symptoms:  list[str]
    diagnoses: list[DiagnosisRecord]
    notes:     str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "PatientRecord":
        return cls(
            id        = d["id"],
            name      = d["name"],
            age       = d["age"],
            gender    = d["gender"],
            contact   = d.get("contact", ""),
            date      = d["date"],
            symptoms  = d.get("symptoms", []),
            diagnoses = [DiagnosisRecord.from_dict(r) for r in d.get("diagnoses", [])],
            notes     = d.get("notes", ""),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def top_diagnosis(self) -> str:
        if not self.diagnoses:
            return "None"
        best = max(self.diagnoses, key=lambda r: r.confidence)
        return f"{best.disease.capitalize()} ({best.confidence:.1f}%)"


# ---------------------------------------------------------------------------
# Database (thin JSON wrapper)
# ---------------------------------------------------------------------------

class PatientDatabase:
    """
    Loads and saves patient records to patients.json.
    All mutating methods call _save() immediately so the file is always
    up to date even if the process exits unexpectedly.
    """

    def __init__(self, path: str = PATIENTS_FILE) -> None:
        self._path = path
        self._records: list[PatientRecord] = []
        self._load()

    # --- Persistence ---

    def _load(self) -> None:
        if not os.path.exists(self._path):
            self._records = []
            return
        with open(self._path, encoding="utf-8") as f:
            data = json.load(f)
        self._records = [PatientRecord.from_dict(r) for r in data.get("patients", [])]

    def _save(self) -> None:
        payload = {"patients": [r.to_dict() for r in self._records]}
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # --- CRUD ---

    def add(self, record: PatientRecord) -> None:
        """Insert a new patient record and persist."""
        self._records.append(record)
        self._save()

    def get_all(self) -> list[PatientRecord]:
        """Return all records (newest first)."""
        return list(reversed(self._records))

    def get_by_id(self, patient_id: str) -> Optional[PatientRecord]:
        for r in self._records:
            if r.id == patient_id:
                return r
        return None

    def search(self, query: str) -> list[PatientRecord]:
        """Case-insensitive name search."""
        q = query.lower()
        return [r for r in self._records if q in r.name.lower()]

    def update_notes(self, patient_id: str, notes: str) -> bool:
        """Append or overwrite notes for a patient. Returns True if found."""
        for r in self._records:
            if r.id == patient_id:
                r.notes = notes
                self._save()
                return True
        return False

    def delete(self, patient_id: str) -> bool:
        """Remove a patient by ID. Returns True if found and deleted."""
        before = len(self._records)
        self._records = [r for r in self._records if r.id != patient_id]
        if len(self._records) < before:
            self._save()
            return True
        return False

    def count(self) -> int:
        return len(self._records)


# ---------------------------------------------------------------------------
# Helpers for building records
# ---------------------------------------------------------------------------

def new_patient_id() -> str:
    return str(uuid.uuid4())[:8].upper()


def today_str() -> str:
    return date.today().isoformat()


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_SEP = "-" * 62

def print_patient_table(records: list[PatientRecord]) -> None:
    """Print a compact table of patients."""
    if not records:
        print("  No patient records found.")
        return

    print(f"\n  {'ID':<10} {'Name':<22} {'Age':>4}  {'Date':<12} {'Top Diagnosis'}")
    print("  " + _SEP)
    for r in records:
        print(f"  {r.id:<10} {r.name:<22} {r.age:>4}  {r.date:<12} {r.top_diagnosis()}")
    print(f"  {len(records)} record(s) total.")


def print_patient_detail(r: PatientRecord) -> None:
    """Print full details for one patient."""
    print(f"\n  {_SEP}")
    print(f"  Patient ID   : {r.id}")
    print(f"  Name         : {r.name}")
    print(f"  Age          : {r.age}")
    print(f"  Gender       : {r.gender}")
    print(f"  Contact      : {r.contact or 'N/A'}")
    print(f"  Date of visit: {r.date}")
    print(f"  Symptoms     : {', '.join(r.symptoms) if r.symptoms else 'None recorded'}")

    if r.diagnoses:
        print(f"  Diagnoses    :")
        for d in sorted(r.diagnoses, key=lambda x: x.confidence, reverse=True):
            print(f"    * {d.disease.capitalize():<14} {d.confidence:.1f}%")
    else:
        print(f"  Diagnoses    : None")

    if r.notes:
        print(f"  Notes        : {r.notes}")
    print(f"  {_SEP}")


# ---------------------------------------------------------------------------
# Interactive patient intake (standalone CLI)
# ---------------------------------------------------------------------------

def collect_patient_info() -> tuple[str, int, str, str]:
    """Prompt for basic patient demographics. Returns (name, age, gender, contact)."""
    print("\n  -- Patient Registration --")
    name    = input("  Full name    : ").strip() or "Unknown"
    age_str = input("  Age          : ").strip()
    age     = int(age_str) if age_str.isdigit() else 0
    gender  = input("  Gender (M/F/Other): ").strip().capitalize() or "Other"
    contact = input("  Contact/phone (optional): ").strip()
    return name, age, gender, contact


def run_patient_menu(db: PatientDatabase) -> None:
    """
    Standalone patient management menu.
    Integrate with the diagnosis engine by importing and calling
    save_diagnosis_result() after a diagnosis session.
    """
    while True:
        print(f"\n  === Patient Records ({db.count()} total) ===")
        print("  [1] List all patients")
        print("  [2] View patient details")
        print("  [3] Search by name")
        print("  [4] Add patient (manual entry, no diagnosis)")
        print("  [5] Edit notes")
        print("  [6] Delete patient")
        print("  [b] Back")

        choice = input("\n  Choice: ").strip().lower()

        if choice == "b":
            break

        elif choice == "1":
            print_patient_table(db.get_all())

        elif choice == "2":
            pid = input("  Enter Patient ID: ").strip().upper()
            rec = db.get_by_id(pid)
            if rec:
                print_patient_detail(rec)
            else:
                print(f"  No patient with ID '{pid}' found.")

        elif choice == "3":
            query = input("  Search name: ").strip()
            results = db.search(query)
            print_patient_table(results)

        elif choice == "4":
            name, age, gender, contact = collect_patient_info()
            rec = PatientRecord(
                id=new_patient_id(),
                name=name,
                age=age,
                gender=gender,
                contact=contact,
                date=today_str(),
                symptoms=[],
                diagnoses=[],
            )
            db.add(rec)
            print(f"\n  Patient '{name}' saved with ID: {rec.id}")

        elif choice == "5":
            pid = input("  Enter Patient ID: ").strip().upper()
            rec = db.get_by_id(pid)
            if rec:
                print(f"  Current notes: {rec.notes or '(empty)'}")
                notes = input("  New notes: ").strip()
                db.update_notes(pid, notes)
                print("  Notes updated.")
            else:
                print(f"  No patient with ID '{pid}' found.")

        elif choice == "6":
            pid = input("  Enter Patient ID to delete: ").strip().upper()
            rec = db.get_by_id(pid)
            if rec:
                confirm = input(f"  Delete '{rec.name}' ({pid})? (yes/no): ").strip().lower()
                if confirm == "yes":
                    db.delete(pid)
                    print("  Patient deleted.")
                else:
                    print("  Cancelled.")
            else:
                print(f"  No patient with ID '{pid}' found.")

        else:
            print("  Invalid choice.")


# ---------------------------------------------------------------------------
# Convenience function called from level9_complete.py
# ---------------------------------------------------------------------------

def save_diagnosis_result(
    db: PatientDatabase,
    name: str,
    age: int,
    gender: str,
    contact: str,
    symptoms: list[str],
    diagnoses: list[dict],   # list of {"disease": str, "confidence": float}
    notes: str = "",
) -> PatientRecord:
    """
    Create and persist a PatientRecord from a completed diagnosis session.
    Returns the saved record so the caller can display the assigned ID.
    """
    rec = PatientRecord(
        id        = new_patient_id(),
        name      = name,
        age       = age,
        gender    = gender,
        contact   = contact,
        date      = today_str(),
        symptoms  = symptoms,
        diagnoses = [DiagnosisRecord(**d) for d in diagnoses],
        notes     = notes,
    )
    db.add(rec)
    return rec


# ---------------------------------------------------------------------------
# Entry point (standalone)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Patient Manager ===")
    db = PatientDatabase()
    run_patient_menu(db)
