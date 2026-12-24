import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _local_script(name):
    script = REPO / "scripts/train" / name
    if not script.is_file():
        pytest.skip(f"Local training script {name} is unavailable")
    return script


def _launch(tmp_path, *args):
    launcher = _local_script("run_alignment_full.sh")
    uv = tmp_path / "uv"
    uv.write_text(
        """#!/usr/bin/env python3
import os, sys, time
from pathlib import Path

if "-c" in sys.argv:
    print("ippo 1 fixed diverse")
    sys.exit(0)

assert "scripts/train/algorithms/ippo_jax.py" in sys.argv
seed = sys.argv[sys.argv.index("--seed") + 1]
calls = Path.home() / "calls"
with calls.open("a") as log:
    print(seed, os.environ["CUDA_VISIBLE_DEVICES"], os.environ["XLA_CLIENT_MEM_FRACTION"],
          os.environ["JAXBORG_SKIP_POST_TRAINING_EVAL"], file=log)

# Require the three workers to overlap before allowing any of them to finish.
for _ in range(200):
    if len(calls.read_text().splitlines()) == 3:
        sys.exit(0)
    time.sleep(0.01)
sys.exit("Three concurrent workers expected")
"""
    )
    uv.chmod(0o755)
    return subprocess.run(
        ["bash", str(launcher), *args],
        env={
            "HOME": str(tmp_path),
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "JAXBORG_REPO_DIR": str(REPO),
            "JAXBORG_EXP_DIR": str(tmp_path / "experiment"),
            "JAXBORG_LOG_DIR": str(tmp_path / "logs"),
            "JAXBORG_RECIPES": "cotraining/diverse",
            "JAXBORG_SEEDS": "42 100 200",
            "JAXBORG_JOBS_PER_GPU": "3",
            "GPU_COUNT": "1",
            "CUDA_VISIBLE_DEVICES": "GPU-abc123",
            "CUDA_MPS_PIPE_DIRECTORY": str(tmp_path / "mps"),
            "XLA_CLIENT_MEM_FRACTION": "0.80",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_train_only_shares_gpu_without_waiting_for_baseline(tmp_path):
    result = _launch(tmp_path, "--train-only")
    assert result.returncode == 0, result.stdout + result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 3
    assert set(calls) == {f"{seed} GPU-abc123 0.28 1" for seed in (42, 100, 200)}
    assert not list((tmp_path / "logs").glob("eval_*.log"))


def test_normal_launch_still_requires_paired_baseline(tmp_path):
    result = _launch(tmp_path)
    assert result.returncode != 0
    assert "requires fixed in JAXBORG_RECIPES" in result.stderr
    assert not (tmp_path / "calls").exists()


def _retry(tmp_path, mode, index, *, devices="2", recovery="None", requeue=False, pin="", used="2", pids=""):
    launcher = _local_script("run_unaligned_pbt_3gpu.sh")
    (tmp_path / "scripts/train").mkdir(parents=True)
    (tmp_path / "scripts/train/check_allocated_gpu.sh").symlink_to(_local_script("check_allocated_gpu.sh"))
    controls = tmp_path / "jaxborg-alignment-full/unaligned"
    for root in (controls / "pbt-fsm-only", controls / "pbt", tmp_path / "jaxborg-blue-only-alignment/unaligned/pbt"):
        for subdir in ("logs", "eval", "ippo_jax", "mappo_jax"):
            (root / subdir).mkdir(parents=True)
        (root / "mlflow.db").touch()
    stubs = {
        "scripts/jax_env.sh": "",
        "scripts/train/with_gpu_mps.sh": 'export UNDER_MPS=1\nexec "$@"',
        "scripts/train/run_alignment_full.sh": """
            echo "$JAXBORG_READONLY_BASELINE" >> baselines
            if [[ $* == *--dry-run* ]]; then exit 0; fi
            echo "$*|$CUDA_VISIBLE_DEVICES|$GPU_COUNT|$JAXBORG_JOBS_PER_GPU|${UNDER_MPS:-0}|$JAXBORG_EVAL_ONLY" >> calls
            echo "$JAXBORG_SEEDS|$JAXBORG_RESUME_TRAIN|$JAXBORG_RESUME_EVAL" >> calls
            for key in $JAXBORG_RECIPES; do echo "${key##*/}" >> calls; done
        """,
        "nvidia-smi": """
            case "$*" in
                *query-gpu=uuid*) echo "GPU-$2" ;;
                *query-compute-apps=pid*) echo "$PIDS" ;;
                *) echo "$RECOVERY" ;;
            esac
        """,
        "scontrol": """
            if [[ $1 == requeue ]]; then echo "$@" >> requeued
            else echo "GresUsed=gpu:rtxa6000:1(IDX:$USED),mps:0"
            fi
        """,
        "sleep": 'echo "$1" >> waited',
        "nvidia-cuda-mps-control": "exit 1",
        "uv": """
            case "$*" in
                *checkpoint_every_updates*even*) echo 7776000 ;;
                *checkpoint_every_updates*) echo 10032000 ;;
                *eval_env_diversity.py*) echo "$CUDA_VISIBLE_DEVICES" >> comparisons ;;
                *) cat >/dev/null ;;
            esac
        """,
    }
    for name, body in stubs.items():
        script = tmp_path / name
        script.write_text("#!/bin/bash\n" + body + "\n")
        script.chmod(0o755)
    return subprocess.run(
        ["bash", str(launcher), mode],
        env={
            "HOME": str(tmp_path),
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "SLURM_JOB_ID": "7000",
            "SLURM_ARRAY_JOB_ID": "6999",
            "SLURM_ARRAY_TASK_ID": str(index),
            "SLURMD_NODENAME": "test",
            "JAXBORG_PIN_GPU": pin,
            "USED": used,
            "PIDS": pids,
            "JAXBORG_REQUEUE_GPU": str(int(requeue)),
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "JAXBORG_ARCHIVE_DIR": str(tmp_path),
            "CUDA_VISIBLE_DEVICES": devices,
            "RECOVERY": recovery,
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("family,workers,mps", [("ippo", 3, 1), ("mappo", 1, 0)])
@pytest.mark.parametrize("index", range(3))
def test_retry_trains_one_recipe_on_assigned_gpu(tmp_path, family, workers, mps, index):
    result = _retry(tmp_path, f"--retry-{family}", index)
    assert result.returncode == 0, result.stdout + result.stderr
    recipes = [
        f"cotraining_{family}_unaligned_pbt_even",
        f"cotraining_{family}_env_diversity_unaligned_pbt_even",
        f"blue_{family}_env_diversity_unaligned_pbt_5050",
    ]
    assert (tmp_path / "calls").read_text().splitlines() == [
        f"--train-only|2|1|{workers}|{mps}|0",
        "42 100 200|1|1",
        recipes[index],
    ]
    assert not (tmp_path / "comparisons").exists()


@pytest.mark.parametrize("family", ["ippo", "mappo"])
@pytest.mark.parametrize("index,comparisons", [(0, 6), (1, 8), (2, 0)])
def test_retry_evaluates_one_group_serially(tmp_path, family, index, comparisons):
    result = _retry(tmp_path, f"--retry-eval-{family}", index)
    assert result.returncode == 0, result.stdout + result.stderr
    groups = [
        [f"cotraining_{family}_env_diversity_unaligned_pbt_5050"],
        [f"cotraining_{family}_unaligned_pbt_even", f"cotraining_{family}_env_diversity_unaligned_pbt_even"],
        [f"blue_{family}_env_diversity_unaligned_pbt_5050"],
    ]
    assert (tmp_path / "calls").read_text().splitlines() == ["|2|1|1|0|1", "42 100 200|1|1", *groups[index]]
    paired = tmp_path / "comparisons"
    assert (paired.read_text().splitlines() if paired.exists() else []) == ["2"] * comparisons


@pytest.mark.parametrize(
    "index,recipe,baseline,comparisons",
    [
        (0, "cotraining_mappo_unaligned_pbt_even", "", 0),
        (2, "blue_mappo_env_diversity_unaligned_pbt_5050", "", 0),
        (1, "cotraining_mappo_env_diversity_unaligned_pbt_even", "cotraining_mappo_unaligned_pbt_even", 8),
        (3, "cotraining_mappo_env_diversity_unaligned_pbt_5050", "cotraining_mappo_unaligned_pbt_5050", 6),
    ],
)
def test_mappo_evaluation_per_recipe(tmp_path, index, recipe, baseline, comparisons):
    result = _retry(tmp_path, "--retry-eval-recipe-mappo", index)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == ["|2|1|1|0|1", "42 100 200|1|1", recipe]
    assert (tmp_path / "baselines").read_text().splitlines() == [baseline, baseline]
    paired = tmp_path / "comparisons"
    assert (paired.read_text().splitlines() if paired.exists() else []) == ["2"] * comparisons


def test_extra_fsm_index_is_evaluation_only(tmp_path):
    result = _retry(tmp_path, "--retry-mappo", 3)
    assert result.returncode == 2
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("devices,recovery", [("1,2,3", "None"), ("2", "Reset")])
def test_retry_rejects_wrong_allocation_or_unhealthy_gpu(tmp_path, devices, recovery):
    result = _retry(tmp_path, "--retry-ippo", 0, devices=devices, recovery=recovery)
    assert result.returncode != 0
    assert not (tmp_path / "calls").exists()
    assert not (tmp_path / "requeued").exists()


def test_requeue_only_bad_array_task_before_training(tmp_path):
    result = _retry(tmp_path, "--retry-ippo", 1, recovery="Reset", requeue=True)
    assert result.returncode != 0
    assert not (tmp_path / "calls").exists()
    assert (tmp_path / "waited").read_text().strip() == "300"
    assert (tmp_path / "requeued").read_text().strip() == "requeue 6999_1"


@pytest.mark.parametrize("mode", ["--retry-ippo", "--retry-mappo", "--retry-eval-mappo"])
def test_pin_one_gpu_for_all_workers(tmp_path, mode):
    result = _retry(tmp_path, mode, 1, pin="1", used="0,2-3")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "|GPU-1|1|" in (tmp_path / "calls").read_text()
    if "eval" in mode:
        assert (tmp_path / "comparisons").read_text().splitlines() == ["GPU-1"] * 8


@pytest.mark.parametrize("used,pids", [("0-2", ""), ("0,1,3", ""), ("2", "12345")])
def test_pin_requeues_if_busy_or_reserved(tmp_path, used, pids):
    result = _retry(tmp_path, "--retry-ippo", 1, pin="1", used=used, pids=pids, requeue=True)
    assert result.returncode != 0
    assert not (tmp_path / "calls").exists()
    assert (tmp_path / "requeued").read_text().strip() == "requeue 6999_1"


def test_recovery_waits_for_both_devices_and_retries_unavailable_status(tmp_path):
    gate = _local_script("wait_for_gpu_recovery.sh")
    for name, body in {
        "sleep": 'echo "$1" >> waited',
        "nvidia-smi": """
            if [[ $2 == GPU-b && ! -e waited ]]; then echo Reset
            elif [[ $2 == GPU-a && -e waited && $(wc -l < waited) == 1 ]]; then exit 1
            else echo None
            fi
        """,
    }.items():
        script = tmp_path / name
        script.write_text("#!/bin/bash\n" + body + "\n")
        script.chmod(0o755)
    result = subprocess.run(
        ["bash", str(gate), "GPU-a", "GPU-b"],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=5,
        check=True,
    )
    assert "Reset" in result.stdout and "unavailable" in result.stdout
    assert (tmp_path / "waited").read_text().splitlines() == ["300", "300"]
