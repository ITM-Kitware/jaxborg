import json

import matplotlib.pyplot as plt
import pytest
import yaml

from plots.plot_blue_pbt_checkpoints import HMARL, REDS, SEEDS, load_scores, plot_scores, training_curves


def test_even_curves_join_supplemental_and_learned_results_by_run(tmp_path):
    evaluations = tmp_path / "eval"
    evaluations.mkdir()
    steps = [*range(10_032_000, 69_984_000, 10_032_000), 69_984_000]
    for family in ("mappo", "ippo"):
        for seed in SEEDS:
            tag = f"blue_{family}_unaligned_pbt_even_seed{seed}"
            path = tmp_path / f"{family}_jax" / tag
            path.mkdir(parents=True)
            recipe = {
                "train": {"topology_generation": {"count": 1}},
                "run": {"seed": seed, "total_steps": steps[-1], "train_run_id": tag},
                "eval": {"checkpoint_scripted_reds": {"every_steps": steps[0]}},
            }
            (path / f"recipe_{tag}.yaml").write_text(yaml.safe_dump(recipe))
            with (path / "metrics.jsonl").open("w") as fh:
                for step in [48_000, *steps]:
                    print(json.dumps({"env_steps": step, "train_episode_reward_mean": -seed}), file=fh)
            for step in steps:
                for red in REDS:
                    data = {"train_run_id": tag, "mean_reward": -step - seed}
                    if red == "learned":
                        log = evaluations / f"model_{tag}_non_pbt_red_1.jsonl"
                        data.update(eval_name="non_pbt_red_summary", blue_step=step)
                    else:
                        suite = "hmarl" if family == "mappo" and red in HMARL else "scripted"
                        log = evaluations / f"{tag}_checkpoint_{suite}_reds_1.jsonl"
                        data.update(eval_name="checkpoint_scripted_reds", checkpoint_step=step, eval_red=red)
                    with log.open("a") as fh:
                        print(json.dumps(data), file=fh)
                        print(json.dumps(dict(data, train_run_id="stale", mean_reward=0)), file=fh)

    scores = load_scores(tmp_path, "even", 1)
    assert len(scores) == 2 * 3 * 7 * 8
    assert (scores.reward == -scores.step - scores.seed).all()
    mappo = scores[scores.algorithm == "mappo"]
    fig = plot_scores(mappo, training_curves(tmp_path, mappo))
    assert len(fig.axes) == 10
    assert fig.axes[0].lines[0].get_xdata()[0] == pytest.approx(0.048)
    for ax in fig.axes[2:]:
        assert ax.lines[0].get_xdata() == pytest.approx([step / 1e6 for step in steps])
    plt.close(fig)

    next(evaluations.glob("*_checkpoint_hmarl_reds_*.jsonl")).unlink()
    with pytest.raises(ValueError, match="Missing or invalid reward.*aggressive"):
        load_scores(tmp_path, "even", 1)
