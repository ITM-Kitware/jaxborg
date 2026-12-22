import pytest

from jaxborg.blue_observation_contract import recipe_blue_obs_size
from jaxborg.evaluation.checkpoint_scripted_reds import CheckpointScriptedRedsSettings
from jaxborg.evaluation.env_diversity_config import EnvDiversitySettings
from jaxborg.opponent_population import OpponentPopulationSettings
from jaxborg.recipe import load


@pytest.mark.parametrize("family", ["mappo", "ippo"])
@pytest.mark.parametrize(
    "prefix,split,topologies,learned,supplemental",
    [
        ("cotraining", "5050", 100, 48, 48),
        ("cotraining", "even", 1, 12, 84),
        ("cotraining", "even", 100, 12, 84),
        ("blue", "5050", 100, 0, 0),
    ],
)
def test_unaligned_pbt_recipes(family, prefix, split, topologies, learned, supplemental):
    diversity = "_env_diversity" if topologies == 100 else ""
    name = f"{prefix}_{family}{diversity}_unaligned_pbt_{split}"
    recipe = load(name)
    train, jax = recipe["train"], recipe["jax"]
    assert recipe["meta"]["name"] == name
    assert recipe["algorithm"] == family and recipe["arch"]["name"] == "shared"
    assert recipe_blue_obs_size(recipe) == 450
    assert train["topology_generation"]["count"] == topologies
    assert train["total_timesteps"] == 70_000_000
    assert (jax["num_envs"], train["episode_length"]) == (96, 500)

    population = OpponentPopulationSettings.from_config(train["opponent_population"])
    assert population.primary_learned_envs(96) == learned
    assert population.supplemental_envs(96) == supplemental
    if prefix == "blue":
        assert train["teams"] == "blue" and train["scripted_red"] == "fsm"
        assert population.percentages == pytest.approx((0, 50) + (50 / 6,) * 6)
    else:
        assert train["teams"] == "both" and train["update_every"] == {"blue": 1, "red": 1}
        assert population.preserve_red_batch_size and learned + supplemental == 96
        assert population.percentages == ((12.5,) * 8 if split == "even" else (50, 50) + (0,) * 6)

    paired = EnvDiversitySettings.from_recipe(recipe)
    assert paired.enabled == (prefix == "cotraining" and topologies == 100)
    if paired.enabled:
        assert paired.baseline_recipe == f"cotraining_{family}_unaligned_pbt_{split}"
        assert load(paired.baseline_recipe)["train"]["topology_generation"]["count"] == 1

    suite = CheckpointScriptedRedsSettings.from_recipe(recipe)
    assert suite.enabled and suite.required and suite.include_final
    assert set(suite.reds) == {"fsm", "cia_c", "cia_i", "cia_a", "aggressive", "stealthy", "impact"}
    assert suite.seeds == tuple(range(1000, 1010))
    batch = jax["num_envs"] * train["episode_length"]
    final = train["total_timesteps"] // batch * batch
    assert final == 69_984_000
    stride = jax["checkpoint_every_updates"] * batch
    assert stride == suite.every_steps == recipe["mlflow"]["checkpoint_eval"]["every_steps"]
    count = len(range(stride, final, stride)) + 1
    assert (stride, count) == ((7_776_000, 9) if split == "even" else (10_032_000, 7))
    pools = {"non-pbt-red": f"cotraining_{family}_unaligned"}
    if prefix == "cotraining":
        pools["diverse-non-pbt-red"] = f"cotraining_{family}_env_diversity_unaligned"
        for key in ("cross_seed_play", "play_priors", "cross_play"):
            assert recipe["eval"][key]["enabled"] and recipe["eval"][key]["max_checkpoints"] == count
    jobs = {job["name"]: job for job in recipe["eval"]["after_training"]}
    if paired.enabled:
        args = jobs["nondiverse-red"]["args"]
        assert args[args.index("--mlflow-source-team") + 1] == "blue"
    for job, baseline in pools.items():
        args = jobs[job]["args"]
        assert jobs[job]["required"] and args[args.index("--red-recipe") + 1] == baseline
        assert ("--diverse" in args) == (job == "diverse-non-pbt-red")
        assert args[args.index("--max-checkpoints") + 1] == str(count)
