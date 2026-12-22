# Mechanistic follow-up

These comparisons use the six test depths and the dolomite fields from
the paper. For scoring, extract `PoreRelay_controls.zip` into the same
directory as the code, fields and main weights. The software README also
gives instructions for fitting the controls from scratch. Pair results by
training source and seed across the twelve repeats. Average depths within rock before giving rocks equal weight.
For dolomite, pair the same source, seed, position and depth before averaging.

## Which feature of the initial tree matters?

Fit three modified models, for 1,400 updates with the original random draws.
Change only how the offsets are coupled in the initial fit. Use the actual
components for the subsequent count constraints in every case.

* Per-root chains: collapse equal heights within each connected root. This
  retains separation across disconnected networks but not branches within one.
* Independent nodes: assign each node a two-sided offset with its original
  marginal variance, without inheritance. Keep the global trend and the
  assignment of sites to nodes.
* Rewired: reassign parents within a root among edges with identical child
  height and parent height. Order by parent and then child; rotate the parent
  list by the maximum multiplicity in each group. Report how many edges
  change. Counts, node memberships, roots, degrees, edge heights and marginal
  variances all remain fixed at a given value of the variance parameters.

Compare to the actual tree and to the single chain, before the paths (with
closed pores suppressed), after redistribution and after interface fitting.
Report IoU at 0.5 on both gap lengths. Check output and derivatives against
dense direct fits. Measure nested count residuals of the actual path update
over the full untrimmed gap, before and after changing numerical precision.

## What do the observed bands contribute?

Compare the per-gap interface coefficients to one set fitted to the source
training stacks only. Pool all eligible interior centres with two planes
on each side, using the same ring features, seven ridge iterations and
eligibility rules. Keep the network, both boundary bands, update mask,
initial field and iteration count unchanged. Evaluate all six 32-plane
gaps; include binary overlap, voxel ranking and connections.

On these gaps, group reference oil bodies by the number of adjacent observed
faces they touch, using face adjacency in the gap augmented with the nearest
plane of each band. Include every component with interior oil. Report voxel
recall and mean fraction recovered per body, and repeat excluding bodies that
meet a lateral crop edge. The reference partition is for scoring only.

## What can a single count move between pores?

Keep the trained PoreRelay weights, initial logits and path increments fixed.
Change only the shift: zero, one per gap, or one per disjoint stratum.
Run the same local rule from each result. The shifts apply on the whole
eligible field before cropping for overlap. Define moved mass as half the sum
of absolute probability changes. Pool *signed* changes within strata or
connected roots before taking the absolute values. The ratio to the original
moved mass gives the minimum fraction exchanged across the indicated sets.
These amounts concern predicted probabilities, not a simulated flow.
Use the original twelve seeds and both gap lengths.

For the volume comparison, measure oil on the central crop at every
integer aperture level. Sum the absolute difference between predicted and
measured oil in each component, then divide by the total number of sites
counted over all levels. Use the stored probabilities for this calculation.
For the loss difference, take the global projection as the starting point.
The shift to the branch solution is the branch shift minus the global shift.
Use the pre-cast logits on eligible sites in the crop for this identity.

## What does resampling change?

Use the original weights of both PoreRelay and tiled kernel regression in the
central and four off-centre fields of Pak. Compare the input, the closed-pore
mask and the final mask. Starting from the same closed field, remove the seven
other copies of each native voxel from the inner neighbourhood in both the
fit and the iterations. Keep the outer shell unchanged. As a separate
contrast, remove zero-coded observed neighbours from both shell denominators,
without changing the set of update sites, dry geometry or padding. Fields
without such codes retain the original prediction. Report native-grid overlap
and false and recovered links against the same labelled support.

## Inheritance in a third rock

Use the networks trained separately with full inheritance (`full/`)
and independent offsets (`interventions/fits/independent/`). Compare
each with the network trained with learned retention in the
12 central fields and the 48 off-centre fields of dolomite. Keep the standard
neighbourhood rule, including the replication of the native grid. Average
the two training sources for each seed and use all twelve paired differences.
These are follow-up comparisons, separate from the eight spatial contrasts.
No network is refitted on dolomite.
