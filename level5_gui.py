"""
Level 5: Graphical User Interface (Tkinter)
Two-tab desktop application:

  Tab 1 - Diagnosis
    * Patient information fields (name, age, gender, contact)
    * Symptom checkboxes
    * Diagnose button -> colour-coded results
    * Save Patient Record button (enabled after a diagnosis is run)

  Tab 2 - Patient Records
    * Live-search bar
    * Sortable Treeview listing all saved patients
    * Click any row to see full details in the panel below
    * Delete selected patient with confirmation

Concepts covered:
    - GUI development with Tkinter / ttk
    - ttk.Notebook (tabbed layout)
    - ttk.Treeview (tabular patient list)
    - Integration with PatientDatabase for persistent records

Run:
    python level5_gui.py
"""

from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import messagebox, ttk

from patient_manager import (
    PatientDatabase,
    print_patient_detail,
    save_diagnosis_result,
)


# ---------------------------------------------------------------------------
# Colours / theme constants
# ---------------------------------------------------------------------------

BG       = "#f0f2f5"
HDR_BG   = "#2c7be5"
HDR_FG   = "white"
DARK_BG  = "#1e1e2e"
DARK_FG  = "#cdd6f4"
BTN_BG   = "#2c7be5"
BTN_FG   = "white"
BTN_DEL  = "#e53935"
FONT_UI  = ("Segoe UI", 10)
FONT_HDR = ("Segoe UI", 13, "bold")
FONT_MON = ("Consolas", 10)


# ---------------------------------------------------------------------------
# Knowledge helpers
# ---------------------------------------------------------------------------

def _kb_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.json")


def load_rules() -> list[tuple[frozenset[str], str, float]]:
    """Load disease rules from knowledge_base.json."""
    with open(_kb_path()) as f:
        data = json.load(f)
    return [(frozenset(d["conditions"]), d["conclusion"], d["confidence"])
            for d in data["diseases"]]


def load_symptoms() -> list[str]:
    with open(_kb_path()) as f:
        return json.load(f)["symptoms"]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(selected: set[str]) -> list[dict]:
    """Return ranked diagnosis dicts (disease, confidence, matched)."""
    results = []
    for conditions, conclusion, base_conf in load_rules():
        matched = conditions & selected
        if not matched:
            continue
        score = base_conf * (len(matched) / len(conditions)) * 100
        results.append({
            "disease":    conclusion,
            "confidence": round(score, 1),
            "matched":    sorted(matched),
        })
    results.sort(key=lambda r: r["confidence"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class MedicalApp:
    """
    Root Tkinter application.  All state lives here so both tabs can
    share the PatientDatabase and the last diagnosis result.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root    = root
        self.db      = PatientDatabase()
        self._last_results: list[dict] = []
        self._last_symptoms: list[str] = []

        root.title("Medical Diagnosis Expert System")
        root.geometry("720x800")
        root.minsize(680, 700)
        root.configure(bg=BG)

        self._build_header()
        self._build_notebook()

    # ------------------------------------------------------------------ header

    def _build_header(self) -> None:
        tk.Label(
            self.root,
            text="  Medical Diagnosis Expert System",
            font=FONT_HDR, bg=HDR_BG, fg=HDR_FG,
            anchor="w", pady=10,
        ).pack(fill="x")

    # --------------------------------------------------------------- notebook

    def _build_notebook(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",       background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",   font=FONT_UI, padding=[14, 6])
        style.configure("Treeview",        font=FONT_UI, rowheight=24)
        style.configure("Treeview.Heading",font=("Segoe UI", 10, "bold"))
        style.map("Treeview", background=[("selected", "#2c7be5")],
                  foreground=[("selected", "white")])

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=8)

        # --- tab frames ---
        self.diag_frame    = ttk.Frame(nb)
        self.records_frame = ttk.Frame(nb)

        nb.add(self.diag_frame,    text="  Diagnosis  ")
        nb.add(self.records_frame, text="  Patient Records  ")

        # refresh records tab whenever it is selected
        nb.bind("<<NotebookTabChanged>>",
                lambda _: self._refresh_patient_table())

        self._build_diagnosis_tab()
        self._build_records_tab()

    # --------------------------------------------------------- diagnosis tab

    def _build_diagnosis_tab(self) -> None:
        tab = self.diag_frame
        tab.configure(style="TFrame")

        # ---- patient info ----
        info_frame = ttk.LabelFrame(tab, text="Patient Information", padding=10)
        info_frame.pack(fill="x", padx=14, pady=(10, 4))

        # row 0: name + age
        ttk.Label(info_frame, text="Full name:").grid(
            row=0, column=0, sticky="w", padx=(0, 4))
        self.var_name = tk.StringVar()
        ttk.Entry(info_frame, textvariable=self.var_name, width=28).grid(
            row=0, column=1, sticky="w", padx=(0, 16))

        ttk.Label(info_frame, text="Age:").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self.var_age = tk.StringVar()
        ttk.Entry(info_frame, textvariable=self.var_age, width=6).grid(
            row=0, column=3, sticky="w", padx=(0, 16))

        ttk.Label(info_frame, text="Gender:").grid(row=0, column=4, sticky="w", padx=(0, 4))
        self.var_gender = tk.StringVar(value="M")
        ttk.Combobox(
            info_frame, textvariable=self.var_gender,
            values=["M", "F", "Other"], width=7, state="readonly",
        ).grid(row=0, column=5, sticky="w")

        # row 1: contact
        ttk.Label(info_frame, text="Contact:").grid(
            row=1, column=0, sticky="w", padx=(0, 4), pady=(6, 0))
        self.var_contact = tk.StringVar()
        ttk.Entry(info_frame, textvariable=self.var_contact, width=36).grid(
            row=1, column=1, columnspan=3, sticky="w", pady=(6, 0))

        # ---- symptoms ----
        sym_frame = ttk.LabelFrame(tab, text="Symptoms", padding=10)
        sym_frame.pack(fill="x", padx=14, pady=4)

        symptoms = load_symptoms()
        self.symptom_vars: dict[str, tk.BooleanVar] = {}
        for i, sym in enumerate(symptoms):
            var = tk.BooleanVar()
            self.symptom_vars[sym] = var
            row, col = divmod(i, 3)
            ttk.Checkbutton(
                sym_frame,
                text=sym.replace("_", " ").capitalize(),
                variable=var,
            ).grid(row=row, column=col, sticky="w", padx=12, pady=2)

        # ---- button row ----
        btn_row = ttk.Frame(tab)
        btn_row.pack(fill="x", padx=14, pady=6)

        tk.Button(
            btn_row, text="  Diagnose  ",
            command=self._run_diagnosis,
            bg=BTN_BG, fg=BTN_FG,
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=16, pady=5, cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btn_row, text="  Clear  ",
            command=self._clear_diagnosis,
            bg="#6c757d", fg=BTN_FG,
            font=FONT_UI,
            relief="flat", padx=12, pady=5, cursor="hand2",
        ).pack(side="left", padx=8)

        # ---- results ----
        res_frame = ttk.LabelFrame(tab, text="Diagnosis Results", padding=8)
        res_frame.pack(fill="both", expand=True, padx=14, pady=4)

        self.result_text = tk.Text(
            res_frame, state="disabled",
            font=FONT_MON, wrap="word",
            bg=DARK_BG, fg=DARK_FG, relief="flat",
            insertbackground=DARK_FG,
        )
        sb = ttk.Scrollbar(res_frame, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.result_text.pack(fill="both", expand=True)

        self.result_text.tag_config("label",  foreground="#cba6f7",
                                    font=(FONT_MON[0], FONT_MON[1], "bold"))
        self.result_text.tag_config("high",   foreground="#a6e3a1")
        self.result_text.tag_config("medium", foreground="#fab387")
        self.result_text.tag_config("low",    foreground="#f38ba8")
        self.result_text.tag_config("head",   foreground="#89b4fa",
                                    font=(FONT_MON[0], FONT_MON[1], "bold"))

        # ---- save button ----
        self.save_btn = tk.Button(
            tab, text="  Save Patient Record  ",
            command=self._save_patient,
            bg="#28a745", fg=BTN_FG,
            font=("Segoe UI", 10, "bold"),
            relief="flat", padx=14, pady=5, cursor="hand2",
            state="disabled",
        )
        self.save_btn.pack(pady=(4, 10))

    # --------------------------------------------------------- records tab

    def _build_records_tab(self) -> None:
        tab = self.records_frame

        # ---- search bar ----
        search_row = ttk.Frame(tab)
        search_row.pack(fill="x", padx=14, pady=(10, 4))

        ttk.Label(search_row, text="Search name:").pack(side="left")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self._refresh_patient_table())
        ttk.Entry(search_row, textvariable=self.search_var, width=26).pack(
            side="left", padx=6)

        tk.Button(
            search_row, text=" Refresh ",
            command=self._refresh_patient_table,
            bg=BTN_BG, fg=BTN_FG, font=FONT_UI,
            relief="flat", padx=8, pady=3, cursor="hand2",
        ).pack(side="left")

        self._record_count_label = ttk.Label(search_row, text="")
        self._record_count_label.pack(side="right", padx=8)

        # ---- treeview ----
        tree_frame = ttk.Frame(tab)
        tree_frame.pack(fill="both", expand=True, padx=14, pady=4)

        cols = ("id", "name", "age", "gender", "date", "diagnosis")
        self.tree = ttk.Treeview(
            tree_frame, columns=cols, show="headings",
            selectmode="browse", height=10,
        )

        col_cfg = [
            ("id",        "ID",            80,  "center"),
            ("name",      "Name",          180, "w"),
            ("age",       "Age",            50, "center"),
            ("gender",    "Gender",         60, "center"),
            ("date",      "Date",          100, "center"),
            ("diagnosis", "Top Diagnosis", 190, "w"),
        ]
        for cid, heading, width, anchor in col_cfg:
            self.tree.heading(cid, text=heading,
                              command=lambda c=cid: self._sort_tree(c))
            self.tree.column(cid, width=width, anchor=anchor, stretch=(cid == "name"))

        vsb = ttk.Scrollbar(tree_frame, orient="vertical",   command=self.tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewSelect>>", self._on_patient_select)

        # ---- detail panel ----
        detail_frame = ttk.LabelFrame(tab, text="Patient Details", padding=8)
        detail_frame.pack(fill="both", expand=True, padx=14, pady=4)

        self.detail_text = tk.Text(
            detail_frame, state="disabled",
            font=FONT_MON, wrap="word", height=9,
            bg=DARK_BG, fg=DARK_FG, relief="flat",
        )
        dsb = ttk.Scrollbar(detail_frame, command=self.detail_text.yview)
        self.detail_text.configure(yscrollcommand=dsb.set)
        dsb.pack(side="right", fill="y")
        self.detail_text.pack(fill="both", expand=True)

        self.detail_text.tag_config("key",   foreground="#89dceb",
                                    font=(FONT_MON[0], FONT_MON[1], "bold"))
        self.detail_text.tag_config("val",   foreground=DARK_FG)
        self.detail_text.tag_config("diag",  foreground="#a6e3a1")
        self.detail_text.tag_config("notes", foreground="#f9e2af")

        # ---- delete button ----
        tk.Button(
            tab, text="  Delete Selected Patient  ",
            command=self._delete_selected,
            bg=BTN_DEL, fg=BTN_FG,
            font=FONT_UI,
            relief="flat", padx=12, pady=5, cursor="hand2",
        ).pack(pady=(2, 10))

        self._refresh_patient_table()

    # ---------------------------------------------------------------- actions

    def _run_diagnosis(self) -> None:
        selected = {s for s, v in self.symptom_vars.items() if v.get()}

        if not selected:
            messagebox.showwarning("No Symptoms",
                                   "Please tick at least one symptom.")
            return

        results = run_inference(selected)
        self._last_results  = results
        self._last_symptoms = sorted(selected)

        t = self.result_text
        t.config(state="normal")
        t.delete("1.0", tk.END)

        if results:
            t.insert(tk.END, f"Symptoms: {', '.join(sorted(selected))}\n\n", "label")
            for rank, r in enumerate(results[:5], 1):
                conf = r["confidence"]
                tag  = "high" if conf >= 70 else ("medium" if conf >= 40 else "low")
                t.insert(tk.END,
                    f"  #{rank}  {r['disease'].upper()}  ({conf}%)\n", "head")
                t.insert(tk.END,
                    f"      Matched: {', '.join(r['matched'])}\n\n", tag)
        else:
            t.insert(tk.END,
                "No matching diagnosis found.\n"
                "Please consult a healthcare professional.", "low")

        t.config(state="disabled")
        self.save_btn.config(state="normal")

    def _clear_diagnosis(self) -> None:
        for var in self.symptom_vars.values():
            var.set(False)
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.config(state="disabled")
        self.save_btn.config(state="disabled")
        self._last_results  = []
        self._last_symptoms = []

    def _save_patient(self) -> None:
        name    = self.var_name.get().strip()
        age_str = self.var_age.get().strip()
        gender  = self.var_gender.get().strip() or "Other"
        contact = self.var_contact.get().strip()

        if not name:
            messagebox.showwarning("Missing Name",
                                   "Please enter the patient's full name.")
            return
        if not age_str.isdigit():
            messagebox.showwarning("Invalid Age",
                                   "Please enter a valid numeric age.")
            return

        rec = save_diagnosis_result(
            db       = self.db,
            name     = name,
            age      = int(age_str),
            gender   = gender,
            contact  = contact,
            symptoms = self._last_symptoms,
            diagnoses= [{"disease": r["disease"], "confidence": r["confidence"]}
                        for r in self._last_results],
        )

        messagebox.showinfo(
            "Patient Saved",
            f"Record saved successfully.\nPatient ID: {rec.id}",
        )
        self.save_btn.config(state="disabled")
        # clear patient fields ready for the next patient
        self.var_name.set("")
        self.var_age.set("")
        self.var_contact.set("")
        self._refresh_patient_table()

    # ---- records tab helpers ----

    def _refresh_patient_table(self) -> None:
        query   = self.search_var.get().strip()
        records = self.db.search(query) if query else self.db.get_all()

        self.tree.delete(*self.tree.get_children())
        for r in records:
            self.tree.insert("", tk.END, iid=r.id, values=(
                r.id,
                r.name,
                r.age,
                r.gender,
                r.date,
                r.top_diagnosis(),
            ))

        count = len(records)
        total = self.db.count()
        self._record_count_label.config(
            text=f"{count} shown / {total} total"
        )

        # clear detail panel when list changes
        self._show_detail(None)

    def _on_patient_select(self, _event: tk.Event) -> None:
        sel = self.tree.selection()
        pid = sel[0] if sel else None
        rec = self.db.get_by_id(pid) if pid else None
        self._show_detail(rec)

    def _show_detail(self, rec) -> None:
        t = self.detail_text
        t.config(state="normal")
        t.delete("1.0", tk.END)

        if rec is None:
            t.insert(tk.END, "Select a patient row above to view details.")
            t.config(state="disabled")
            return

        def row(label: str, value: str, vtag: str = "val") -> None:
            t.insert(tk.END, f"  {label:<18}", "key")
            t.insert(tk.END, f"{value}\n", vtag)

        t.insert(tk.END, "\n")
        row("Patient ID:",   rec.id)
        row("Name:",         rec.name)
        row("Age:",          str(rec.age))
        row("Gender:",       rec.gender)
        row("Contact:",      rec.contact or "N/A")
        row("Date of visit:", rec.date)
        row("Symptoms:",     ", ".join(rec.symptoms) if rec.symptoms else "None recorded")

        if rec.diagnoses:
            t.insert(tk.END, f"\n  {'Diagnoses:':<18}", "key")
            for i, d in enumerate(sorted(rec.diagnoses,
                                         key=lambda x: x.confidence, reverse=True)):
                prefix = "" if i == 0 else " " * 20
                t.insert(tk.END,
                    f"{prefix}{d.disease.capitalize():<14} {d.confidence:.1f}%\n", "diag")
        else:
            row("Diagnoses:", "None")

        if rec.notes:
            t.insert(tk.END, f"\n  {'Notes:':<18}", "key")
            t.insert(tk.END, rec.notes + "\n", "notes")

        t.config(state="disabled")

    def _delete_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showwarning("Nothing Selected",
                                   "Please click a patient row to select it first.")
            return

        pid = sel[0]
        rec = self.db.get_by_id(pid)
        if rec is None:
            return

        confirm = messagebox.askyesno(
            "Confirm Delete",
            f"Permanently delete record for\n'{rec.name}' (ID: {pid})?\n\nThis cannot be undone.",
        )
        if confirm:
            self.db.delete(pid)
            self._refresh_patient_table()

    def _sort_tree(self, col: str) -> None:
        """Sort Treeview rows by the clicked column (toggle asc/desc)."""
        rows = [(self.tree.set(iid, col), iid)
                for iid in self.tree.get_children("")]
        # detect current sort direction via a hidden attribute
        attr = f"_sort_asc_{col}"
        asc  = getattr(self, attr, True)
        rows.sort(key=lambda x: x[0].lower(), reverse=not asc)
        setattr(self, attr, not asc)
        for i, (_, iid) in enumerate(rows):
            self.tree.move(iid, "", i)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_gui() -> None:
    """Construct and launch the application."""
    root = tk.Tk()
    MedicalApp(root)
    root.mainloop()


if __name__ == "__main__":
    build_gui()
