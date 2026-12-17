"""Integration & validation tests for Workload IR, DSE, determinism, and FastAPI."""

from fastapi.testclient import TestClient

from apps.api.main import app
from engine.experiments import run_dse, run_experiment
from shared.schemas import (
    AcceleratorConfig,
    CpuConfig,
    CpuModel,
    DseRequest,
    ExperimentConfig,
    Precision,
    ReplacementPolicy,
    WorkloadConfig,
    WorkloadKind,
)


def test_workload_ir_gemm_cpu_naive_tiled_softmul_and_systolic() -> None:
    for tiling in (False, True):
        for rv32m in (True, False):
            cfg = ExperimentConfig(
                name=f"gemm-tiling={tiling}-m={rv32m}",
                cpu=CpuConfig(model=CpuModel.PIPELINE, enable_rv32m=rv32m),
                workload=WorkloadConfig(
                    kind=WorkloadKind.MATMUL,
                    matrix_size=8,
                    tiling=tiling,
                    tile_size=4,
                    precision=Precision.INT8,
                ),
            )
            res = run_experiment(cfg)
            assert res.accuracy is not None
            assert res.accuracy.exact_match is True
            assert res.energy.measurement_class == "analytical_estimate"
            assert res.host.host_wall_time_ms > 0
            assert res.simulated.sim_cycles > 0

    # Accelerator execution of exact same WorkloadIR
    acc_cfg = ExperimentConfig(
        name="gemm-systolic",
        accelerator=AcceleratorConfig(enabled=True, array_size=4),
        workload=WorkloadConfig(kind=WorkloadKind.MATMUL, matrix_size=8, precision=Precision.INT8),
    )
    acc_res = run_experiment(acc_cfg)
    assert acc_res.accuracy is not None
    assert acc_res.accuracy.exact_match is True
    assert acc_res.accelerator is not None
    assert acc_res.accelerator.total_macs == 8 * 8 * 8


def test_workload_ir_mlp_inference_on_riscv_and_determinism() -> None:
    cfg = ExperimentConfig(
        name="mlp-int8",
        cpu=CpuConfig(model=CpuModel.PIPELINE, enable_rv32m=True, branch_predictor="two_bit_bht"),
        workload=WorkloadConfig(kind=WorkloadKind.MLP, matrix_size=6, precision=Precision.INT8, seed=123),
    )
    r1 = run_experiment(cfg)
    r2 = run_experiment(cfg)
    assert r1.manifest_hash == r2.manifest_hash
    assert r1.simulated.sim_cycles == r2.simulated.sim_cycles
    assert r1.accuracy is not None
    assert r1.accuracy.exact_match is True
    assert r1.accuracy.simulated_accuracy is not None
    assert r1.accuracy.simulated_accuracy >= 0.75


def test_dse_pareto_frontier() -> None:
    req = DseRequest(
        name="small-dse",
        base_config=ExperimentConfig(
            workload=WorkloadConfig(kind=WorkloadKind.MATMUL, matrix_size=8, precision=Precision.INT8)
        ),
        l1d_sizes=[256, 4096],
        associativities=[1, 2],
        replacements=[ReplacementPolicy.LRU],
        precisions=[Precision.INT8],
    )
    out = run_dse(req)
    assert out.total_runs == 4
    assert len(out.pareto_ids) >= 1


def test_api_end_to_end_experiments_sessions_and_compare() -> None:
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200

        # Compare 3 processors
        cmp_resp = client.post(
            "/api/v1/compare/processors",
            json={"workload": {"kind": "matmul", "matrix_size": 6, "precision": "int8"}},
        )
        assert cmp_resp.status_code == 200
        procs = cmp_resp.json()
        assert len(procs) == 3
        exp_id = procs[2]["id"]

        # Export CSV and Markdown report
        csv_resp = client.get(f"/api/v1/experiments/{exp_id}/export?fmt=csv")
        assert csv_resp.status_code == 200
        assert "sim_cycles" in csv_resp.text

        md_resp = client.get(f"/api/v1/experiments/{exp_id}/export?fmt=markdown")
        assert md_resp.status_code == 200
        assert "analytical_estimate" in md_resp.text

        # Interactive live session step
        sess = client.post(
            "/api/v1/sessions",
            json={"assembly": "addi x1, x0, 10\naddi x2, x0, 20\nadd x3, x1, x2\necall"},
        )
        assert sess.status_code == 200
        sid = sess.json()["session_id"]
        stepped = client.post(f"/api/v1/sessions/{sid}/step", json={"cycles": 40})
        assert stepped.status_code == 200
        data = stepped.json()
        assert data["halted"] is True
        assert data["registers"][3] == 30

        # Accelerator trace
        acc_t = client.post("/api/v1/accelerator/trace", json={"m": 4, "k": 4, "n": 4})
        assert acc_t.status_code == 200
        assert len(acc_t.json()["snapshots"]) == 10
