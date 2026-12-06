"""`--quick` must never write where the reference run writes."""

import json

import main
from src import config as C


def test_quick_paths_are_separate_from_reference():
    ref, quick = C.output_paths(False), C.output_paths(True)
    for q in quick.all():
        assert C.QUICK_ROOT in q.parents
        for r in ref.all():
            assert q != r and r not in q.parents and q not in r.parents
    assert ref.paper_tables == C.ROOT / "paper" / "tables"


def test_quick_outputs_are_git_ignored():
    assert "results/quick/" in (C.ROOT / ".gitignore").read_text().splitlines()


def test_quick_run_writes_only_under_quick(isolated_outputs, synthetic_raw, monkeypatch):
    """Full pipeline in quick mode on synthetic market data: nothing appears in the reference folders."""
    monkeypatch.setattr(main, "QUICK", main.RunSize(sims=200, propagation=40, bootstrap=40))
    main.main(quick=True)
    reference = [C.PROCESSED, C.TABLES, C.FIGURES, C.PAPER_TABLES]
    assert not any(p.exists() and any(p.iterdir()) for p in reference)
    quick = C.output_paths(True)
    assert (quick.processed / "companies.csv").exists()
    assert (quick.tables / "stage1_exposure.csv").exists()
    assert (quick.figures / "fig2_climate_var.png").exists()
    assert (quick.paper_tables / "exposure_rows.tex").exists()
    summary = json.loads((quick.tables / "summary.json").read_text())
    assert summary["run"]["quick"] is True and summary["run"]["n_sims"] == 200
    assert summary["draw_diagnostics"]["theta_bootstrap"]["valid"] == 40
    assert "tpi_robustness" not in summary  # TPI absent: optional step skipped, not invented
