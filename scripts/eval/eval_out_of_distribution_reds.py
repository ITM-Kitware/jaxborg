#!/usr/bin/env python3
"""Evaluate one trained Blue checkpoint against out-of-distribution CAGE 4 Reds."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

if __name__ == "__main__":
    from jaxborg.evaluation.out_of_distribution_reds import main

    main()
