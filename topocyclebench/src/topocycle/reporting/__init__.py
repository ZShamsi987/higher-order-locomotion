"""Automatic Markdown, HTML, CSV, and LaTeX reporting."""

from topocycle.reporting.latex import write_latex_table
from topocycle.reporting.report import generate_report

__all__ = ["generate_report", "write_latex_table"]
