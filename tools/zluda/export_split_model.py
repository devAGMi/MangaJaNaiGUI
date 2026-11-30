#!/usr/bin/env python3
"""Export an experimental bias-split model without overwriting the source."""
import argparse
from pathlib import Path
from probe import split_conv_bias

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("destination", type=Path)
a = p.parse_args()
source = a.source.resolve(strict=True)
destination = a.destination.resolve()
if source == destination or destination.exists():
    p.error("destination must be a new file")
data = split_conv_bias(source)
with destination.open("xb") as f:
    f.write(data)
print(f"exported={destination}")
