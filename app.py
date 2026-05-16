import json
import re
import subprocess
import sys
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

METRICS_FILE = REPORTS_DIR / "modeling_metrics.json"


class MarkdownView(ttk.Frame):
    def __init__(self, parent: tk.Widget, *, bg: str) -> None:
        super().__init__(parent)
        self._bg = bg
        self._embedded_widgets: list[tk.Widget] = []

        self._text = tk.Text(
            self,
            wrap="word",
            background=bg,
            foreground="#1f2d3d",
            borderwidth=1,
            relief="solid",
            padx=12,
            pady=10,
        )
        self._scroll = ttk.Scrollbar(self, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=self._scroll.set)

        self._text.pack(side="left", fill="both", expand=True)
        self._scroll.pack(side="right", fill="y")

        self._configure_tags()
        self._text.configure(state="disabled")

    def render_markdown(self, content: str) -> None:
        self._text.configure(state="normal")
        self._text.delete("1.0", tk.END)
        self._embedded_widgets.clear()

        lines = content.splitlines()
        idx = 0
        while idx < len(lines):
            line = lines[idx].rstrip()
            stripped = line.strip()

            if not stripped:
                self._text.insert(tk.END, "\n")
                idx += 1
                continue

            if self._is_table_header(lines, idx):
                headers = [cell.strip() for cell in lines[idx].strip("|").split("|")]
                idx += 2
                rows: list[list[str]] = []
                while idx < len(lines) and "|" in lines[idx]:
                    row_cells = [cell.strip() for cell in lines[idx].strip("|").split("|")]
                    if len(row_cells) < len(headers):
                        row_cells.extend([""] * (len(headers) - len(row_cells)))
                    rows.append(row_cells[: len(headers)])
                    idx += 1
                self._insert_table(headers, rows)
                self._text.insert(tk.END, "\n")
                continue

            if stripped.startswith("### "):
                self._insert_line(stripped[4:], ("h3",))
            elif stripped.startswith("## "):
                self._insert_line(stripped[3:], ("h2",))
            elif stripped.startswith("# "):
                self._insert_line(stripped[2:], ("h1",))
            elif stripped.startswith("- "):
                self._insert_line("• " + stripped[2:], ("bullet",))
            else:
                self._insert_inline(stripped)
            idx += 1

        self._text.configure(state="disabled")

    def _configure_tags(self) -> None:
        self._text.tag_configure("h1", font=("Segoe UI Semibold", 16), spacing1=6, spacing3=6)
        self._text.tag_configure("h2", font=("Segoe UI Semibold", 13), spacing1=6, spacing3=4)
        self._text.tag_configure("h3", font=("Segoe UI Semibold", 12), spacing1=4, spacing3=2)
        self._text.tag_configure("bullet", lmargin1=18, lmargin2=36)
        self._text.tag_configure("bold", font=("Segoe UI Semibold", 10))
        self._text.tag_configure("mono", font=("Consolas", 10), background="#e6f2ff")

    def _insert_line(self, text: str, tags: tuple[str, ...]) -> None:
        self._text.insert(tk.END, text + "\n", tags)

    def _insert_inline(self, text: str) -> None:
        cursor = 0
        pattern = re.compile(r"(\*\*.+?\*\*|`.+?`)")
        for match in pattern.finditer(text):
            start, end = match.span()
            if start > cursor:
                self._text.insert(tk.END, text[cursor:start])
            token = match.group(0)
            if token.startswith("**"):
                self._text.insert(tk.END, token[2:-2], ("bold",))
            elif token.startswith("`"):
                self._text.insert(tk.END, token[1:-1], ("mono",))
            cursor = end
        if cursor < len(text):
            self._text.insert(tk.END, text[cursor:])
        self._text.insert(tk.END, "\n")

    def _insert_table(self, headers: list[str], rows: list[list[str]]) -> None:
        table = ttk.Treeview(
            self._text,
            columns=[f"col_{idx}" for idx in range(len(headers))],
            show="headings",
            height=min(8, max(len(rows), 1)),
            style="Table.Treeview",
        )
        for idx, header in enumerate(headers):
            column_id = f"col_{idx}"
            table.heading(column_id, text=header)
            table.column(column_id, anchor="w", width=160, stretch=True)

        for row in rows:
            table.insert("", "end", values=row)

        self._embedded_widgets.append(table)
        self._text.window_create(tk.END, window=table)

    def _is_table_header(self, lines: list[str], idx: int) -> bool:
        if idx + 1 >= len(lines):
            return False
        header = lines[idx].strip()
        separator = lines[idx + 1].strip()
        if "|" not in header:
            return False
        return bool(re.match(r"\|?\s*[-:]+\s*(\|\s*[-:]+\s*)+\|?", separator))


class ReviewApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Amazon Reviews NLP Console")
        self.geometry("1180x760")
        self.minsize(1024, 700)
        self.configure(bg="#eaf3fb")

        self.data_path = DEFAULT_DATASET
        self._metrics_attempted = False

        self._configure_styles()
        self._build_layout()
        self._load_summary()
        self._load_reports()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TFrame", background="#eaf3fb")
        style.configure(
            "Header.TLabel",
            font=("Segoe UI Semibold", 22),
            foreground="#18324a",
            background="#eaf3fb",
        )
        style.configure(
            "SubHeader.TLabel",
            font=("Segoe UI Semibold", 11),
            foreground="#375a7f",
            background="#eaf3fb",
        )
        style.configure(
            "Card.TFrame",
            background="#ffffff",
            borderwidth=1,
            relief="solid",
        )
        style.configure(
            "CardTitle.TLabel",
            font=("Segoe UI Semibold", 10),
            background="#ffffff",
            foreground="#4b6b8a",
        )
        style.configure(
            "CardValue.TLabel",
            font=("Segoe UI Semibold", 18),
            background="#ffffff",
            foreground="#1b6cb1",
        )
        style.configure(
            "Accent.TButton",
            font=("Segoe UI Semibold", 11),
            background="#1b6cb1",
            foreground="#ffffff",
            padding=8,
        )
        style.map("Accent.TButton", background=[("active", "#155c97")])
        style.configure(
            "Muted.TLabel",
            font=("Segoe UI", 10),
            foreground="#4b6b8a",
            background="#eaf3fb",
        )
        style.configure("Content.TFrame", background="#f6fbff")
        style.configure(
            "Body.TLabel",
            background="#f6fbff",
            foreground="#1f2d3d",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Header.H1.TLabel",
            background="#f6fbff",
            foreground="#18324a",
            font=("Segoe UI Semibold", 16),
        )
        style.configure(
            "Header.H2.TLabel",
            background="#f6fbff",
            foreground="#1b4f82",
            font=("Segoe UI Semibold", 13),
        )
        style.configure(
            "Header.H3.TLabel",
            background="#f6fbff",
            foreground="#1b4f82",
            font=("Segoe UI Semibold", 12),
        )
        style.configure(
            "Table.Treeview",
            font=("Segoe UI", 10),
            rowheight=24,
            background="#ffffff",
            fieldbackground="#ffffff",
        )
        style.configure("Table.Treeview.Heading", font=("Segoe UI Semibold", 10))
        style.configure("TNotebook", background="#eaf3fb", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            padding=(14, 6),
            background="#d9e9f7",
            foreground="#24527a",
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#ffffff")],
            foreground=[("selected", "#1b4f82")],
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
            style="Muted.TLabel",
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
        self._build_model_tab()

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
            background="#ffffff",
            foreground="#1f2d3d",
            borderwidth=1,
            relief="solid",
        )
        self.output_list.pack(fill="both", expand=True, pady=8)

    def _build_text_tab(self, parent: ttk.Frame, report_name: str) -> None:
        wrapper = ttk.Frame(parent)
        wrapper.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(wrapper, text=f"Report: {report_name}", style="SubHeader.TLabel").pack(anchor="w")

        text = MarkdownView(wrapper, bg="#f6fbff")
        text.pack(fill="both", expand=True, pady=8)

        setattr(self, f"report_{report_name}", text)

    def _build_model_tab(self) -> None:
        container = ttk.Frame(self.model_tab)
        container.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(container, text="Model Comparison", style="SubHeader.TLabel").pack(anchor="w")

        metrics_grid = ttk.Frame(container)
        metrics_grid.pack(fill="x", pady=12)

        self.model_cards: dict[str, tk.Label] = {}
        card_specs = [
            ("Logistic Regression", "logistic_regression"),
            ("Linear SVC", "linear_svc"),
        ]

        for idx, (label, key) in enumerate(card_specs):
            card = ttk.Frame(metrics_grid, style="Card.TFrame")
            card.grid(row=0, column=idx, padx=8, pady=8, sticky="nsew")
            metrics_grid.columnconfigure(idx, weight=1)

            ttk.Label(card, text=label, style="CardTitle.TLabel").pack(padx=12, pady=(12, 4))
            value_label = ttk.Label(card, text="Accuracy: -\nF1 (macro): -", style="CardValue.TLabel")
            value_label.configure(font=("Segoe UI Semibold", 12))
            value_label.pack(padx=12, pady=(0, 12))
            self.model_cards[key] = value_label

        ttk.Label(container, text="Modeling Report", style="SubHeader.TLabel").pack(anchor="w")

        report_view = MarkdownView(container, bg="#f6fbff")
        report_view.pack(fill="both", expand=True, pady=8)
        setattr(self, "report_modeling_and_evaluation_report.md", report_view)

        ttk.Label(container, text="Benefit Highlights", style="SubHeader.TLabel").pack(anchor="w")
        benefit_view = MarkdownView(container, bg="#f6fbff")
        benefit_view.pack(fill="both", expand=True, pady=8)
        self.benefit_view = benefit_view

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

        self._load_model_metrics()
        self._load_benefit_highlights()

    def _load_markdown_report(self, report_name: str, widget: MarkdownView) -> None:
        report_path = REPORTS_DIR / report_name
        content = report_path.read_text(encoding="utf-8") if report_path.exists() else "Report missing."
        widget.render_markdown(content)

    def _format_quality_report(self, report_name: str, widget: MarkdownView) -> None:
        report_path = REPORTS_DIR / report_name
        if not report_path.exists():
            content = "Report missing."
        else:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            content_lines = [
                "# Quality Report (Phase 1)",
                "",
                "## Summary",
                f"- Rows: {payload.get('rows', 0)}",
                f"- Columns: {payload.get('columns', 0)}",
                f"- Duplicate rows: {payload.get('duplicate_rows', 0)}",
                f"- Invalid ratings: {payload.get('rating_invalid_or_missing', 0)}",
                "",
                "## Missing values (top 8)",
            ]
            missing = payload.get("missing_by_column", {})
            for key, value in sorted(missing.items(), key=lambda item: item[1], reverse=True)[:8]:
                content_lines.append(f"- {key}: {value}")
            content = "\n".join(content_lines)

        widget.render_markdown(content)

        self._load_model_metrics()

    def _load_model_metrics(self) -> None:
        models = self._read_model_metrics()
        needs_secondary = "linear_svc" not in models
        if (not models or needs_secondary) and not self._metrics_attempted:
            self._metrics_attempted = True
            if not self._run_model_refresh():
                return
            models = self._read_model_metrics()

        if not models:
            return

        for label in ("logistic_regression", "linear_svc"):
            metrics = models.get(label)
            widget = self.model_cards.get(label)
            if not metrics or widget is None:
                continue
            widget.configure(
                text=(
                    f"Accuracy: {metrics.get('accuracy', 0):.3f}\n"
                    f"F1 (macro): {metrics.get('f1_macro', 0):.3f}"
                )
            )

    def _read_model_metrics(self) -> dict[str, dict[str, float]]:
        if not METRICS_FILE.exists():
            return {}

        payload = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        models = payload.get("models", {})
        if not models and "metrics" in payload:
            models = {"logistic_regression": payload.get("metrics", {})}
        return models

    def _run_model_refresh(self) -> bool:
        script_path = SCRIPT_MAP.get("Model + Evaluate")
        if not script_path or not script_path.exists():
            messagebox.showwarning("Missing script", "Modeling script not found.")
            return False

        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                check=True,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            details = exc.stderr.strip() if exc.stderr else str(exc)
            messagebox.showerror("Model run failed", f"Model evaluation failed:\n{details}")
            return False

        if result.stderr:
            messagebox.showwarning("Model warnings", result.stderr.strip())
            return False

        return True

    def _load_benefit_highlights(self) -> None:
        if not hasattr(self, "benefit_view"):
            return

        brand_path = DATA_DIR / "processed" / "benefits" / "benefit_by_brand.csv"
        asin_path = DATA_DIR / "processed" / "benefits" / "benefit_by_asin.csv"

        if not brand_path.exists() and not asin_path.exists():
            self.benefit_view.render_markdown("Benefits not available yet.")
            return

        sections = ["# Benefit Highlights", ""]

        if brand_path.exists():
            brand_df = pd.read_csv(brand_path).head(5)
            sections.append("## Top brands by net sentiment")
            sections.append("| Brand | Reviews | Net sentiment | Avg rating |")
            sections.append("| --- | --- | --- | --- |")
            for _, row in brand_df.iterrows():
                sections.append(
                    f"| {row.get('brand', '-') } | {int(row.get('reviews', 0))} | "
                    f"{row.get('net_sentiment_score', 0):.2f} | {row.get('avg_rating', 0):.2f} |"
                )
            sections.append("")

        if asin_path.exists():
            asin_df = pd.read_csv(asin_path).head(5)
            sections.append("## Top ASINs by net sentiment")
            sections.append("| ASIN | Reviews | Net sentiment | Avg rating |")
            sections.append("| --- | --- | --- | --- |")
            for _, row in asin_df.iterrows():
                sections.append(
                    f"| {row.get('asins', '-') } | {int(row.get('reviews', 0))} | "
                    f"{row.get('net_sentiment_score', 0):.2f} | {row.get('avg_rating', 0):.2f} |"
                )

        self.benefit_view.render_markdown("\n".join(sections))

    def _run_pipeline(self) -> None:
        results = []
        for label, script in SCRIPT_MAP.items():
            if not script.exists():
                results.append(f"{label}: missing script")
                continue
            try:
                result = subprocess.run(
                    [sys.executable, str(script)],
                    check=True,
                    cwd=str(ROOT_DIR),
                    capture_output=True,
                    text=True,
                )
                results.append(f"{label}: ok")
                if result.stderr:
                    results.append(f"{label}: warnings (see details)")
            except subprocess.CalledProcessError as exc:
                details = exc.stderr.strip() if exc.stderr else str(exc)
                results.append(f"{label}: failed ({details})")

        messagebox.showinfo("Pipeline run", "\n".join(results))
        self._refresh_all()


def main() -> None:
    app = ReviewApp()
    app.mainloop()


if __name__ == "__main__":
    main()
