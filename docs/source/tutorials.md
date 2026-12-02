# Tutorials

Three notebooks introduce bri step by step. Read them in order: each builds on
the one before.

- **Part 1** loads a protein structure by PDB ID, file path or URL, inspects
  its chains and residues, computes the Backbone Rigid Invariant (BRI) and the
  Length Angle Invariant (LAI), and draws a chain as a Backbone Invariant
  Diagram (BID) and a Backbone Invariant Barcode (BIB).
- **Part 2** compares two or more chains, quantifies how different they are,
  and shows the results as distance matrices and projections, for example of
  an NMR ensemble.
- **Part 3** scales the comparison up: it indexes a set of structures in a k-d
  tree and finds the nearest neighbours of a chain, instead of comparing all
  pairs.

The notebooks run when this documentation is built, so their outputs match
this version of bri. To run them yourself, download them with the button at
the top of each page, or get them from
[`examples/`](https://github.com/AAAAAkki/Backbone_invariant-public_release/tree/main/examples)
in the repository. They download their structures from RCSB.

```{toctree}
:maxdepth: 1

Part 1 — Loading structures and computing invariants <tutorials/examples-part1>
Part 2 — Comparing chains <tutorials/examples-part2>
Part 3 — Finding similar structures with a k-d tree <tutorials/examples-part3>
```
