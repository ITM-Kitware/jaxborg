# Does higher reward mean better confidentiality in co-training?

## Abstract

Against the same learned Reds, confidentiality-aligned IPPO-LSTM earned more stock reward after training on 100 maps, but protected confidentiality less well.

## Background and motivation

Does training across more layouts help Blue improve game reward and confidentiality together? We compare both Blue policies against the same opponents.

## Methods

Both [co-training conditions](https://github.com/ITM-Kitware/jaxborg/tree/77b180a70b19e226292e181c3590089d83930e09/recipes/cotraining/alignment) targeted confidentiality. At 69.984M steps, three Blue seeds per condition faced the same frozen Reds trained on 1 or 100 maps across [1,200 matched episodes per condition](REPRODUCE.md).

## Results

Compared with one map, 100 maps raised [mean stock reward](results/confidentiality-shared-reds.csv) by **145 points** while confidentiality fell **0.076**. Higher is better on both measures.

![Stock reward rose from −1,230 to −1,085 while confidentiality fell from −0.157 to −0.234](results/learned.png)

## Conclusions

Selecting Blue by stock reward would favor the weaker confidentiality result here. This exploratory comparison varies map count and cannot estimate the bonus effect without an unaligned control.
