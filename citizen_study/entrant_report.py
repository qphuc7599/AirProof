"""Use the registered world summaries in a separate process and directory."""

import followup_audit as audit
import followup_report as report
from common import check
from entrant_run import MATRIX, NAMES, base, fresh, out, seal

if __name__ == "__main__":
    check(report.MATRIX == MATRIX and out == base / "results" and base.name == "entrant", "scope")
    report.base, report.out, report.seal = base, out, seal
    report.fresh, report.NAMES = fresh, NAMES
    report.report()
    audit.BASE = base
    audit.audit()
