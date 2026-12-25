# Study guide

Organize studies by question. Add follow-up runs to the same directory when they answer the same question.

## Plan the comparison

Start with the decision the result could change. Cite sources readers can access. Check whether saved measurements or policies already answer the question.

Record the conditions, controls, independent runs, evaluation cases, budget and selection rule before running. State how missing cases will be handled. Label comparisons chosen after seeing outcomes as exploratory.

## Run or revisit a study

Before launching, commit the study code and any changes to the simulator, trainer, or evaluator used by the run. Keep independently reviewable changes to shared code in separate commits. Launch from clean checkouts and record the full Git commit IDs in the run record, including the study and runtime revisions when they are separate.

Use the recorded entry point with the protocol, trial, source revision, and an explicit evidence root. Supply site-specific storage paths, tracking endpoints, interpreter paths, and caches through the execution environment.

For a replay, use the runtime and policy revisions recorded for the selected run. Put rebuilds in a fresh directory and retain the original evidence. Identify the producing run and exact artifact selection in the study README or its linked run record. Keep the original execution revisions retrievable from a Git ref or source archive available to the intended readers, including after a study is rebased or moved into a shared branch.

## Write the study README

Use all five headings. Aim for one or two sentences per section. Explain the baseline, what changed and any specialized terms without assuming access to private slides or discussions.

| Heading | What the reader needs |
| --- | --- |
| Abstract | Answer the question and give its scope. For ongoing work, state the question and what is pending. |
| Background and motivation | Link the earlier claim and explain what this comparison resolves. |
| Methods | Name the comparison and how performance was measured. Link the protocol or resolved recipe for settings. |
| Results | Lead with the difference and comparator. Give completed versus planned independent runs when known. Explain meaningful exclusions and what varies in any interval. Link the selected measurements beside the claim. |
| Conclusions | State what the finding supports and what remains open for the decision. Put any qualification that changes the meaning of a number beside that number. |

Lead Results with the comparison that answers the question. Embed the key plot when data permit. Keep titles short and put checkpoint details in linked reproduction notes.

Rebuild plots from measurements. Preserve the original baselines, metrics and uncertainty. Flag changes in evaluation cases or opponents. Held-out opponents can differ across groups. Label visual estimates as approximate.

Link each study README near the top of the PR description.

## Check what actually ran

Read the resolved settings and the analyzer. In Jaxborg, check checkpoint and training budget, familiar or held-out layouts, opponents, episode seeds, action selection (sampling or argmax), score and aggregation. Count independently trained policies separately from retries and evaluation episodes. Explain consequential differences before combining scores.

## Keep results reproducible

- **In Git** keep the question, protocol, recipe or configuration, analysis code and rebuild command. Put lengthy execution instructions in a linked file when needed.
- **In shared storage** keep selected checkpoints, resolved settings and per-episode measurements. Retain traces or logs used to support a finding. Link the selected run or versioned artifact manifest. Keep filenames, hashes and run settings there.
- **For each reported version** link the run ID or versioned manifest, the selected artifact names and hashes, and the runtime and analysis revisions. Give a changed selection or calculation a new report, link the prior version and say what changed.
- **Before handoff** retrieve the selected inputs in a fresh directory and rebuild one reported value. Check that the source and evidence links work for the intended readers. Disclose any unavailable evidence or unverified result.
