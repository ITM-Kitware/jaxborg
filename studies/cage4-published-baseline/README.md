# Reproduce the published CAGE 4 defender baseline

## Abstract

H-MARL Expert provides a published native CybORG baseline for CAGE 4 Blue. Measure the released policy under the authors' scoring convention and define a separately paired JAXborg versus CybORG engine comparison.

## Methods

Use the released Expert and CybORG revisions pinned in [protocol.json](protocol.json). Run ten seeded streams of ten episodes and report the mean, episode spread, and bootstrap interval across streams. For the engine comparison, keep the case ledger, checkpoint, observations, and scoring convention paired. Report the mean difference and the declared equivalence margin.

## Execution

The upstream checkouts, native environment, CPU runner, and separate matched-engine analysis are described in [reproduce.md](reproduce.md).
