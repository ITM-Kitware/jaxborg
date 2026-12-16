# Blue-only alignment evidence and reproduction

On ITM the producing archive is `/data/shared/jaxborg/jaxborg-blue-only-alignment/`. The `ippo_jax/` and `mappo_jax/` directories hold the saved checkpoints and their resolved recipes. The `eval/` directory holds the evaluation JSONL, including the `jax_scripted_red_scripted-reds` records used here.

Start with the [seed-level CSV](results/matched-scripted-reds.csv). Each record gives the source file relative to `/data/shared/jaxborg/`, its SHA-256 and evaluation ID, the revision and step count, and the per-matchup means. Verify the per-episode tuples of layout fingerprint, episode seed, and role-map ID across arms. For stock reward average `per_episode_reward_default`. For confidentiality use `cia_summary.c.mean`. Average across the three Blue training seeds within each algorithm, map count, test Red, and arm.

The archived adaptive-constraint checkpoint folders are a separate extension. Audit their complete evaluations and resolved reference targets before adding them. Compare the resolved training recipes for the two audited arms before attributing any changes solely to the bonus.


## Rebuild the figures

Run `python ../plot_alignment.py` in this directory with Pillow and Arial installed. The script reads both alignment CSVs and writes each study’s figures under `results/`. Both scores are higher closer to zero.
