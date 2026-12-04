"""Cohort correctness, read-only APIs, and report exports for the dashboard."""

import io
import json
import threading
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from bounded_memory.dashboard import episode_replay, export_report, make_server
from bounded_memory.dashboard_data import STUDIES, load_study, paired_difference

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("study", STUDIES)
@pytest.mark.parametrize("setting", ("fixed", "context"))
def test_preserved_cohorts_have_complete_consistent_metrics(study, setting):
    data = load_study(ROOT, study)
    assert data["budget"] == (500000 if study == "agent-state" else 30000)
    group = data["settings"][setting]
    for row in group["methods"]:
        assert sum((row["accuracy"][0], row["missing"][0], row["stale"][0])) == pytest.approx(1)
        assert len(row["per_seed"]) in (1, 10)
        if row["curve"]:
            assert len(row["curve"]["mean"]) == len(row["curve"]["episodes"])
            assert row["curve"]["episodes"][-1] == data["budget"]
    delta = paired_difference(data, setting, group["primary"], group["baseline"])
    if study == "agent-state":
        saved = json.loads((ROOT / data["source"]).read_text())[setting][
            "paired_test_accuracy_differences"
        ]
    elif study == "marginal":
        saved = json.loads((ROOT / data["source"]).read_text())["settings"][setting][
            "paired_differences"
        ]
    else:
        saved = json.loads((ROOT / data["source"]).read_text())["settings"][setting][
            "paired_test_accuracy_differences"
        ]
    expected = saved[group["primary"] + " - " + group["baseline"]]
    assert [delta["mean"], delta["interval"]] == pytest.approx(expected, abs=1e-14)


def test_fallback_to_original_confirmation_when_independent_rerun_is_absent(tmp_path):
    target = tmp_path / "results/agent-state-extension-001"
    target.mkdir(parents=True)
    target.joinpath("summary.json").write_bytes(
        (ROOT / "results/agent-state-extension-001/summary.json").read_bytes()
    )
    data = load_study(tmp_path, "agent-state")
    assert not data["verified_reproduction"]
    assert data["source"].startswith("results/agent-state-extension-001/")


def test_comparison_rejects_unmatched_methods_and_baseline_only_intervals():
    data = load_study(ROOT, "agent-state")
    with pytest.raises(ValueError):
        paired_difference(data, "context", "mc_agent_state", "terminal")
    with pytest.raises(ValueError):
        paired_difference(data, "context", "seen_count", "fifo")
    with pytest.raises(ValueError):
        load_study(ROOT, "../../outside")


@pytest.mark.parametrize(
    "setting,policy", [("context", "fifo"), ("context", "seen_count"), ("fixed", "random")]
)
def test_replay_is_deterministic_and_credit_preserves_return(setting, policy):
    result = episode_replay(setting, 42, policy)
    assert result == episode_replay(setting, 42, policy)
    assert result["kind"] == "planner_or_baseline_demonstration"
    assert len(result["steps"]) == 8 and len(result["quiz"]) == 4
    for before, after in zip(result["steps"], result["steps"][1:]):
        assert before["after"] == after["before"]
    for rule in ("terminal", "write", "loss", "marginal"):
        assert sum(row["rewards"][rule] for row in result["steps"]) == pytest.approx(
            result["accuracy"]
        )
    with pytest.raises(ValueError):
        episode_replay("fixed", 42, "seen_count")


def test_report_bundle_contains_vector_figures_captions_and_source_checksums(tmp_path):
    output = export_report(ROOT, tmp_path / "figures", "agent-state")
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["figures"]) == 18
    assert (output / "agent-state-context-accuracy.pdf").read_bytes().startswith(b"%PDF")
    assert "<svg" in (output / "agent-state-context-learning.svg").read_text()
    assert "conditional" in (output / "captions.md").read_text()
    assert "\\includegraphics" in (output / "figures.tex").read_text()
    with pytest.raises(FileExistsError):
        export_report(ROOT, output, "agent-state")


def test_http_serves_packaged_assets_and_rejects_unknown_inputs():
    server = make_server(ROOT, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/") as response:
            assert "Results overview" in response.read().decode()
        with urlopen(base + "/app.js") as response:
            assert "loadStudy" in response.read().decode()
        with urlopen(base + "/api/study?study=agent-state") as response:
            assert json.load(response)["budget"] == 500000
        with urlopen(base + "/api/table.csv?study=marginal&setting=context") as response:
            assert "mean_accuracy_fraction" in response.read().decode()
        with urlopen(base + "/api/report.zip?study=agent-state") as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as bundle:
                assert len(bundle.namelist()) == 21
                assert "agent-state-report-figures/figures.tex" in bundle.namelist()
        for path, status in (
            ("/api/study?study=invalid", 400),
            ("/../pyproject.toml", 404),
            ("/api/export?format=bad", 400),
        ):
            with pytest.raises(HTTPError) as error:
                urlopen(base + path)
            assert error.value.code == status
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
