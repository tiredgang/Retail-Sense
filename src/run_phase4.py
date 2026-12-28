"""End-to-end reproducible runner for RetailSense Phase 4 (Core ML Pipeline).

Usage (Windows PowerShell from RetailSense root):
    .\\.venv\\Scripts\\python.exe -m src.run_phase4
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from config.settings import RANDOM_STATE, REPORTS_DIR, ensure_output_dirs
from src.association import mine_rules
from src.classification import train_domain
from src.preprocessing import clean_tokped
from src.regression import train_price


def main() -> None:
    ensure_output_dirs()
    print("=" * 72)
    print("RetailSense — Phase 4 Reproducible Core ML Pipeline")
    print("=" * 72)

    clean_tokped.run()
    print("-" * 72)
    assoc_res = mine_rules.run()
    print("-" * 72)
    cls_res = train_domain.run()
    print("-" * 72)
    reg_res = train_price.run()
    print("=" * 72)

    summary = {
        "pipeline": "Phase 4 — Core ML",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "association_scope": assoc_res["mining_scope_label"],
        "association_rules_fpgrowth": assoc_res["comparison"]["fpgrowth"]["rules_count"],
        "classification_best_model": cls_res["best_model_by_test_f1_macro"],
        "regression_best_model": reg_res["best_model_by_test_log_rmse"],
    }
    summary_path = REPORTS_DIR / "phase4_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[run_phase4] Completed cleanly -> {summary_path}")


if __name__ == "__main__":
    main()
