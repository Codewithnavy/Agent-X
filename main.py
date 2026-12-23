"""
Job Copilot — Level 1 CLI.

Examples:
    python main.py                                   # gap analysis: data/resume.md vs data/sample_jd.md
    python main.py --jd https://company.com/jobs/123 # fetch a real job posting
    python main.py --task "Read my resume and list my 5 strongest AI skills"
"""
import argparse

from dotenv import load_dotenv

from agent.job_tools import ALL_TOOLS
from agent.llm import get_llm
from agent.loop import run_agent
from agent.notes_tools import search_notes
from agent.report_tools import save_gap_report
from agent.tracker_tools import TRACKER_TOOLS
from agent.tools import ToolRegistry

DEFAULT_TASK = """Do a job-fit gap analysis for me.
- My resume: data/resume.md
- Job description: {jd}
Compare them and save the report with save_gap_report. It needs:
1) Fit score out of 10 with a one-line reason
2) EVERY requirement and responsibility in the JD, marked match / partial / gap, with an exact resume quote as evidence
3) Most important items first
4) A 7-day learning plan to close the top 3 gaps
5) 3 resume bullet rewrites tailored to this JD"""


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--jd", default="data/sample_jd.md", help="path in data/ or a URL")
    ap.add_argument("--task", help="custom task (overrides the default gap analysis)")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-context-chars", type=int, default=16000, help="compact history above this; 0 = never")
    ap.add_argument("--summarize", action="store_true", help="compact with an LLM summary instead of masking")
    args = ap.parse_args()

    jd = f"fetch it from {args.jd}" if args.jd.startswith("http") else args.jd
    task = args.task or DEFAULT_TASK.format(jd=jd)

    result = run_agent(task, get_llm(), ToolRegistry([*ALL_TOOLS, save_gap_report, *TRACKER_TOOLS, search_notes]), max_steps=args.max_steps,
                       max_context_chars=args.max_context_chars or None, summarize=args.summarize)
    print("\n" + "=" * 60)
    print(result.answer)
    print(f"\n[{result.steps} steps · tokens in {result.usage['in']} / out {result.usage['out']} · {result.stopped_reason}]")


if __name__ == "__main__":
    main()
