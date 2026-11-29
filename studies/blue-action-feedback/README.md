# Test previous-action feedback for Blue recovery

## Abstract

Does giving Blue its previous sampled action and target improve recovery or reduce repeated ineffective choices?

## Methods

Pair two training seeds and hold input dimensions fixed across a zero-filled control and a previous-action treatment. Keep the observation contract, opponent, layout bank, and budget matched. Score exact-target Remove retries, useful recovery, and stock return. Use sampled actions for the primary comparison and argmax for the secondary comparison. See [protocol.json](protocol.json).

## Execution

Apply [runtime.patch](runtime.patch) to the compatible runtime described in the study index and commit the runtime and study source. Use [run_itm.sh](run_itm.sh) with a fresh output root, that checkout, its Python executable, and the retained width-study inputs. Start with `prepare`, then run the paired training and evaluation phases.
