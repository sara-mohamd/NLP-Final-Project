import json
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
SCRIPTS_DIR = ROOT_DIR / "scripts"

DEFAULT_DATASET = DATA_DIR / "processed" / "amazon_reviews_preprocessed.csv"

SCRIPT_MAP = {
    "Audit + Clean": SCRIPTS_DIR / "audit_and_clean_reviews.py",
    "Preprocess Text": SCRIPTS_DIR / "preprocess_text.py",
    "Feature Engineering": SCRIPTS_DIR / "feature_engineering.py",
    "Model + Evaluate": SCRIPTS_DIR / "model_and_evaluate.py",
}


class ReviewApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Amazon Reviews NLP Console")
        self.geometry("1100x720")
        self.minsize(980, 640)
        self.configure(bg="#f4f1ea")

        self.data_path = DEFAULT_DATASET

        self._configure_styles()
        self._build_layout()
        self._load_summary()
        self._load_reports()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(
            "TFrame",
            background="#f4f1ea",
        )
        style.configure(
            "Header.TLabel",
            font=("Georgia", 20, "bold"),
            foreground="#2d2a24",
            background="#f4f1ea",
        )
        style.configure(
            "SubHeader.TLabel",
            font=("Georgia", 12, "bold"),
            foreground="#5f5647",
            background="#f4f1ea",
        )
        style.configure(
            "Card.TFrame",
            background="#fff8ee",
            borderwidth=1,
            relief="solid",
        )
        style.configure(
            "CardTitle.TLabel",
            font=("Georgia", 11, "bold"),
            background="#fff8ee",
            foreground="#3d3527",
        )
        style.configure(
            "CardValue.TLabel",
            font=("Georgia", 18, "bold"),
            background="#fff8ee",
            foreground="#ba4f2f",
        )
        style.configure(
            "Accent.TButton",
            font=("Georgia", 11, "bold"),
            background="#ba4f2f",
            foreground="#ffffff",
            padding=8,
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#a94428")],
        )

    def _build_layout(self) -> None:
        header = ttk.Frame(self)
        header.pack(fill="x", padx=24, pady=16)

        title = ttk.Label(header, text="Amazon Reviews NLP", style="Header.TLabel")
        title.pack(side="left")

        controls = ttk.Frame(header)
        controls.pack(side="right")

        ttk.Button(
            controls,
            text="Load CSV",
            command=self._select_file,
            style="Accent.TButton",
        ).pack(side="left", padx=6)

        ttk.Button(
            controls,
            text="Refresh",
            command=self._refresh_all,
            style="Accent.TButton",
        ).pack(side="left", padx=6)

        ttk.Button(
            controls,
            text="Run Pipeline",
            command=self._run_pipeline,
            style="Accent.TButton",
        ).pack(side="left", padx=6)

        self.path_label = ttk.Label(
            self,
            text=f"Dataset: {self.data_path}",
            style="SubHeader.TLabel",
        )
        self.path_label.pack(fill="x", padx=24)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=24, pady=16)

        self.summary_tab = ttk.Frame(self.notebook)
        self.audit_tab = ttk.Frame(self.notebook)
        self.preprocess_tab = ttk.Frame(self.notebook)
        self.model_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.summary_tab, text="Overview")
        self.notebook.add(self.audit_tab, text="Quality")
        self.notebook.add(self.preprocess_tab, text="Preprocess + Features")
        self.notebook.add(self.model_tab, text="Model + Benefits")

        self._build_summary_tab()
        self._build_text_tab(self.audit_tab, "quality_report.json")
        self._build_text_tab(self.preprocess_tab, "text_preprocessing_report.md")
        self._build_text_tab(self.model_tab, "modeling_and_evaluation_report.md")

    def _build_summary_tab(self) -> None:
        grid = ttk.Frame(self.summary_tab)
        grid.pack(fill="x", padx=12, pady=12)

        self.cards = {}
        card_specs = [
            ("Total Reviews", "rows"),
            ("Columns", "columns"),
            ("Missing Ratings", "missing_ratings"),
            ("Avg Rating", "avg_rating"),
        ]

        for idx, (label, key) in enumerate(card_specs):
            card = ttk.Frame(grid, style="Card.TFrame")
            card.grid(row=0, column=idx, padx=8, pady=8, sticky="nsew")
            grid.columnconfigure(idx, weight=1)

            ttk.Label(card, text=label, style="CardTitle.TLabel").pack(padx=12, pady=(12, 4))
            value_label = ttk.Label(card, text="-", style="CardValue.TLabel")
            value_label.pack(padx=12, pady=(0, 12))
            self.cards[key] = value_label

        section = ttk.Frame(self.summary_tab)
        section.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(section, text="Recent Outputs", style="SubHeader.TLabel").pack(anchor="w")

        self.output_list = tk.Listbox(
            section,
            height=8,
            background="#fff8ee",
            foreground="#2d2a24",
            borderwidth=1,
            relief="solid",
        )
        self.output_list.pack(fill="both", expand=True, pady=8)

    def _build_text_tab(self, parent: ttk.Frame, report_name: str) -> None:
        wrapper = ttk.Frame(parent)
        wrapper.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(wrapper, text=f"Report: {report_name}", style="SubHeader.TLabel").pack(anchor="w")

        text = tk.Text(
            wrapper,
            wrap="word",
            background="#fffdf8",
            foreground="#2d2a24",
            borderwidth=1,
            relief="solid",
        )
        text.pack(fill="both", expand=True, pady=8)
        text.configure(state="disabled")

        setattr(self, f"report_{report_name}", text)

    def _select_file(self) -> None:
        filename = filedialog.askopenfilename(
            title="Select review CSV",
            initialdir=str(DATA_DIR),
            filetypes=[("CSV Files", "*.csv")],
        )
        if filename:
            self.data_path = Path(filename)
            self.path_label.configure(text=f"Dataset: {self.data_path}")
            self._refresh_all()

    def _refresh_all(self) -> None:
        self._load_summary()
        self._load_reports()

    def _load_summary(self) -> None:
        if not self.data_path.exists():
            messagebox.showwarning("Missing data", "Selected dataset does not exist.")
            return

        try:
            df = pd.read_csv(self.data_path, low_memory=False)
        except Exception as exc:
            messagebox.showerror("Load error", f"Failed to load data: {exc}")
            return

        rows = len(df)
        columns = len(df.columns)
        missing_ratings = df.get("reviews.rating").isna().sum() if "reviews.rating" in df.columns else 0
        avg_rating = pd.to_numeric(df.get("reviews.rating"), errors="coerce").mean()

        self.cards["rows"].configure(text=str(rows))
        self.cards["columns"].configure(text=str(columns))
        self.cards["missing_ratings"].configure(text=str(missing_ratings))
        self.cards["avg_rating"].configure(text=f"{avg_rating:.2f}" if not np.isnan(avg_rating) else "-")

        self.output_list.delete(0, tk.END)
        for path in sorted(REPORTS_DIR.glob("*.md")):
            self.output_list.insert(tk.END, path.name)
        for path in sorted((DATA_DIR / "processed").glob("*.csv")):
            self.output_list.insert(tk.END, path.name)

    def _load_reports(self) -> None:
        report_files = {
            "quality_report.json": self._format_quality_report,
            "text_preprocessing_report.md": self._load_markdown_report,
            "modeling_and_evaluation_report.md": self._load_markdown_report,
        }

        for report_name, loader in report_files.items():
            widget = getattr(self, f"report_{report_name}", None)
            if widget is None:
                continue
            loader(report_name, widget)

    def _load_markdown_report(self, report_name: str, widget: tk.Text) -> None:
        report_path = REPORTS_DIR / report_name
        content = report_path.read_text(encoding="utf-8") if report_path.exists() else "Report missing."
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state="disabled")

    def _format_quality_report(self, report_name: str, widget: tk.Text) -> None:
        report_path = REPORTS_DIR / report_name
        if not report_path.exists():
            content = "Report missing."
        else:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            content_lines = [
                "Quality Report (Phase 1)",
                "",
                f"Rows: {payload.get('rows', 0)}",
                f"Columns: {payload.get('columns', 0)}",
                f"Duplicate rows: {payload.get('duplicate_rows', 0)}",
                f"Invalid ratings: {payload.get('rating_invalid_or_missing', 0)}",
                "",
                "Missing values (top 8):",
            ]
            missing = payload.get("missing_by_column", {})
            for key, value in sorted(missing.items(), key=lambda item: item[1], reverse=True)[:8]:
                content_lines.append(f"- {key}: {value}")
            content = "\n".join(content_lines)

        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state="disabled")

    def _run_pipeline(self) -> None:
        results = []
        for label, script in SCRIPT_MAP.items():
            if not script.exists():
                results.append(f"{label}: missing script")
                continue
            try:
                subprocess.run(
                    [str(ROOT_DIR / ".venv" / "bin" / "python"), str(script)],
                    check=True,
                )
                results.append(f"{label}: ok")
            except subprocess.CalledProcessError as exc:
                results.append(f"{label}: failed ({exc})")

        messagebox.showinfo("Pipeline run", "\n".join(results))
        self._refresh_all()


def main() -> None:
    app = ReviewApp()
    app.mainloop()


if __name__ == "__main__":
    main()
