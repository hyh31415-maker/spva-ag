from copy import deepcopy

from scripts.run_spva_ag_synthetic_contract_benchmark_r1 import (
    load_config,
    run,
)


def test_synthetic_contract_benchmark_exposes_both_failure_mechanisms() -> None:
    config = load_config(
        __import__("pathlib").Path(
            "configs/spva_ag_synthetic_contract_benchmark_r1.yaml"
        )
    )
    config = deepcopy(config)
    config["replicates"]["count"] = 3
    config["evidence_dependence"]["components"] = 180
    config["target_support"]["spectra"] = 250
    frame = run(config)

    leakage = frame.loc[frame["mechanism"] == "evidence_dependence"]
    row = leakage.loc[leakage["condition"] == "naive_row_random"]
    safe = leakage.loc[leakage["condition"] == "component_safe"]
    assert (row["crossing_components"] > 0).all()
    assert (safe["crossing_components"] == 0).all()
    assert row["r2"].median() > safe["r2"].median() + 0.10

    support = frame.loc[frame["mechanism"] == "target_support"]
    pseudo = support.loc[support["condition"] == "interpolated_cells_as_truth"]
    oracle = support.loc[support["condition"] == "synthetic_dense_oracle"]
    assert pseudo["r2"].median() > oracle["r2"].median() + 0.10
