# Supporting results for the Discussion

The archived scores use the same gap-specific interface fit after changing the input scores. The baseline rows in Table 1 use the models' own outputs. For the earlier shared readouts use `python recount.py results --archived-readouts` and `python recount_follow.py results --archived-readouts`.

To recover the first training repeat of a path score map, run:

~~~sh
python initialisations.py --method redis.trend_lift --models weights --indices 0 --output starting_maps.csv
~~~

For the other inputs, replace the method and training directory together: `--method arch.dynds --models dyn`, `--method tubular.dynds --models skeleton`, `--method kernel.local --models kernel` or `--method pool.p2r10_one --models quadratic`. Choose distinct output names. For the four outer dolomite fields, append `--off-centre`. The coefficients b0 to b12 are fixed within a gap.

To generate all five sets of scores, extract the code, fields, main
weights and `PoreRelay_controls.zip` into one directory. Run
`python paired_readouts.py`. The 720 records go to
`readouts/paired_readouts.csv`. To score just PoreRelay
in the first training repeat, run
`python paired_readouts.py --methods redis.trend_lift --indices 0`.
