# Co-trained alignment evidence and reproduction

On ITM use `/data/shared/jaxborg/jaxborg-alignment-full/`. The `a/`, `c/`, and `i/` directories contain per-objective runs, training recipes, checkpoints and evaluations. Legacy source paths in the exported reports may begin with a personal project path. Resolve the portion beginning at `jaxborg-alignment-full/` under the shared root.

| Evidence | Relative path |
| --- | --- |
| Matched learned-Red episode results and report | `plots/learned_red_generalization/shared_opponent_episodes.csv`, `shared_opponent_results.png`, `manifest.json` |
| Learned-Red summaries and checkpoint pairs | `plots/learned_red_generalization/shared_opponent_summary.csv`, `shared_opponent_matchups.csv`, `selected_runs.csv` |
| Near-50M scripted comparisons | `plots/ci_comparison/common_budget_changes.csv`, `common_50m_ci_reward_and_score_bars.png`, `endpoint_seed_means.csv` |
| Case metadata and producing runs for the scripted comparisons | `plots/ci_comparison/evaluation_records.csv`, `selected_runs.csv`, `manifest.json` |

To rebuild the README figure, select `objective=c` and `family=lstm` in `shared_opponent_episodes.csv`. Match records across `blue_condition` on Blue seed, Red training condition, Red seed, Red run ID, layout fingerprint, episode seed, and role-map ID. The selected conditions have equal per-seed and per-Red coverage. Average `reward` and `c` independently and check those against the corresponding `red_pool=both` rows of `shared_opponent_summary.csv`. The [results CSV](results/confidentiality-shared-reds.csv) records the rebuilt values and source checksums.

Before reporting the near-50M aligned versus unaligned contrast, check the selected recipes, exact budget, and case equality separately. Verify availability coverage from `a/eval/` using the same selection rules. Keep learned-Red generalization separate from the scripted comparison when rebuilding the existing charts.


## Rebuild the figures

Run `python ../plot_alignment.py` in this directory with Pillow and Arial installed. The script reads both alignment CSVs and writes each study’s figures under `results/`. Both scores are higher closer to zero.
