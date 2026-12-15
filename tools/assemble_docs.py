"""Assemble report/report.md and viva/viva_guide.md from their section drafts.

    python tools/assemble_docs.py && bash tools/build_report_pdf.sh
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = ["report_title", "report_intro", "report_background", "report_paper", "report_setup",
          "report_results", "report_analysis", "report_refs"]
VIVA_HEADER = """# Viva guide: MeZO reproduction (RoBERTa-large, SST-2)

How to use this guide. §1 is the opening statement, to be spoken. §2 explains every concept, first in one
sentence and then in depth. §3 holds the examiner questions, grouped as theory, design choices, "why not X",
more compute, code and figures, and results. §4 walks through the notebook cell by cell. §5 is the live-demo
script, §6 your individual contribution, and §7 the weak points with how to defend them. All numbers are from
`results/` and match the report.

"""


def read(path):
    with open(path) as f:
        return f.read().strip() + "\n"


def main():
    rep = "\n\n".join(read(os.path.join(ROOT, "report", "drafts", f"{n}.md")) for n in REPORT)
    with open(os.path.join(ROOT, "report", "report.md"), "w") as f:
        f.write(rep)
    s = read(os.path.join(ROOT, "viva", "drafts", "viva_summary.md"))
    summary, rest = s.split("## 5. Live demo script", 1)
    qa = read(os.path.join(ROOT, "viva", "drafts", "viva_qa.md")).replace(
        "## Examiner questions and answers", "## 3. Examiner questions and answers")
    viva = (VIVA_HEADER + summary.strip() + "\n\n" + read(os.path.join(ROOT, "viva", "drafts", "viva_concepts.md"))
            + "\n" + qa + "\n" + read(os.path.join(ROOT, "viva", "drafts", "viva_walkthrough.md"))
            + "\n## 5. Live demo script" + rest)
    with open(os.path.join(ROOT, "viva", "viva_guide.md"), "w") as f:
        f.write(viva)
    for p in ("report/report.md", "viva/viva_guide.md"):
        n = len(open(os.path.join(ROOT, p)).read().split())
        print(f"wrote {p}: {n:,} words")


if __name__ == "__main__":
    main()
