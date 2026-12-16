# Study instructions

Follow the [study guide](GUIDE.md). Check existing studies and saved evidence before scheduling runs. Launch from clean, committed checkouts and record the full study and runtime revisions.

## Study artifacts

- Store large artifacts (checkpoints, detailed logs and raw evaluations) on ITM under `/data/shared/jaxborg/studies/<study>/`, using the same study directory name as in Git.
- Link the selected run and exact artifacts from `REPRODUCE.md`. Verify that a teammate can rebuild a reported value from saved inputs.

## Before review

- Check all five headings. Can a reader understand the comparison and leading result without private context?
- Verify plotted values against the selected evidence. Disclose gaps.
- Check rendered figures, links and reproduction commands.
- Update the [index](README.md). Keep each study and its supporting files in one reviewable commit.
