"""
Structured output (Level 2): the gap report as DATA, not free text.

KEY IDEA: two layers of checking before anything is saved.
  1. SHAPE  - Pydantic: types, ranges, list lengths       (fit_score=15 is rejected)
  2. FACTS  - our code: quotes must really be in the resume (invented evidence is rejected)
Both failures go back to the model as a short error, so it can fix its next call.

The model fills in the fields; OUR code writes the markdown. Same layout every time.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .job_tools import ROOT, WRITE_DIR
from .tools import tool

RESUME = ROOT / "data" / "resume.md"


class Requirement(BaseModel):
    requirement: str = Field(description="One requirement or responsibility from the job description")
    status: Literal["match", "partial", "gap"]
    evidence: str = Field("", description="Exact quote copied from the resume. Required for match/partial, empty for gap")

    @model_validator(mode="after")
    def evidence_fits_status(self):
        if self.status != "gap" and not self.evidence.strip():
            raise ValueError("match/partial needs an exact resume quote in 'evidence'; otherwise use status 'gap'")
        return self


class LearningDay(BaseModel):
    goal: str
    activity: str = Field(description="Concrete thing to build or read that day")


class BulletRewrite(BaseModel):
    original: str = Field(description="Exact bullet copied from the resume")
    rewrite: str = Field(description="Tailored version. Add no skill or number that the original does not support")


class GapReport(BaseModel):
    fit_score: int = Field(ge=0, le=10)
    fit_reason: str = Field(description="One line")
    requirements: list[Requirement] = Field(
        min_length=1, description="EVERY item in the job description, most important first. Do not skip any")
    learning_plan: list[LearningDay] = Field(min_length=7, max_length=7, description="Day 1 to day 7, for the top 3 gaps")
    bullet_rewrites: list[BulletRewrite] = Field(min_length=3, max_length=3)


def _normalize(s: str) -> str:
    """Ignore differences that don't change meaning: case, spacing, markdown marks, fancy dashes/quotes."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = s.translate(str.maketrans("\u2018\u2019\u201c\u201d", "''\"\""))
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s).strip(" -.\"'")


def _check_quotes(report: GapReport, resume: str) -> None:
    source = _normalize(resume)
    quotes = [r.evidence for r in report.requirements if r.status != "gap"]
    quotes += [b.original for b in report.bullet_rewrites]
    bad = [q for q in quotes if not _normalize(q) or _normalize(q) not in source]
    if bad:
        raise ValueError(f"not found in the resume: {bad}. Copy one continuous quote exactly, or mark it as a gap.")


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _to_markdown(r: GapReport) -> str:
    lines = ["# Job-Fit Gap Analysis", "", f"**Fit score: {r.fit_score}/10** - {r.fit_reason}", "",
             "## Requirements I match", "", "| Requirement | Status | Evidence from resume |", "|---|---|---|"]
    lines += [f"| {_cell(q.requirement)} | {q.status} | {_cell(q.evidence)} |" for q in r.requirements if q.status != "gap"]
    lines += ["", "## Gaps, most important first", ""]
    lines += [f"{i}. {q.requirement}" for i, q in enumerate((q for q in r.requirements if q.status == "gap"), 1)]
    lines += ["", "## 7-day learning plan", ""]
    lines += [f"- **Day {i}: {d.goal}** - {d.activity}" for i, d in enumerate(r.learning_plan, 1)]
    lines += ["", "## Resume bullet rewrites", ""]
    for b in r.bullet_rewrites:
        lines += [f"- **Original:** {b.original}", f"  **Rewrite:** {b.rewrite}", ""]
    return "\n".join(lines)


@tool
def save_gap_report(report: GapReport) -> str:
    """Validate and save the job-fit gap report to output/gap_report.md.
    Use this, not write_file, for gap analysis. Read the resume and job description first.
    Safe to call again: it overwrites the previous report."""
    _check_quotes(report, RESUME.read_text(encoding="utf-8"))
    (WRITE_DIR / "gap_report.md").write_text(_to_markdown(report), encoding="utf-8")
    gaps = sum(q.status == "gap" for q in report.requirements)
    return f"Saved output/gap_report.md ({len(report.requirements)} requirements, {gaps} gaps)"
