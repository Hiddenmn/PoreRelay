# PoreRelay

**Count-preserving path competition on pore trees for 3D oil reconstruction in rock micro-CT**

[Download the data, results and trained models](https://github.com/Hiddenmn/PoreRelay/releases/tag/v2.0.0) · [Data sources](DATA_SOURCES.md)

PoreRelay estimates how much oil each branch of a pore tree contains from a registered dry scan and two labelled bands. Paths from oil and water compete to place the oil inside each branch. A scalar shift per disjoint region keeps all branch counts fixed in expectation during this step. An interface rule fitted to the two bands then adjusts the boundaries. Use the final mask to map deposits and the scores before refinement to rank connections.

## Getting started

Clone this repository or unpack `PoreRelay_code.zip`. Run the commands below from the directory containing `relay.py`.

- **Results only.** Install the dependencies below and unpack `PoreRelay_results.zip` here. Run `python recount.py results` to reproduce the main comparisons or `python results/graphics/replot.py` to draw all eight figures. Both commands run on CPU.
- Unpack the **fields** archive in the same directory to create `registered/`. In `registered/fields.csv` the band and reference paths are relative to `registered/`. Acquisition and annotation credits are in `registered/SOURCES.md`.
- Unpack the **weights** archive here to create `weights/BC` and `weights/WF`. These directories contain the 24 main fits: 12 from sandstone (BC) and 12 from limestone (WF).
- To rerun baselines, ablations or resampling checks, unpack **PoreRelay_controls.zip** here. It contains 24 fits each for `dyn/`, `skeleton/`, `kernel/`, `quadratic/`, `full/` and `chain/`, plus 72 tree variants in `interventions/fits/`. Skip this archive for PoreRelay alone or for statistical summaries.
- The summary script recomputes oil IoU from voxel counts, weights both rocks equally and evaluates all 4,096 sign patterns for each paired comparison. It also reports native dolomite IoU and link counts, pooled IoU per fit and results for the 41 fully labelled off-centre fields.
- To examine the two neighbourhood rings on CPU, unpack the fields and results here, then run `python ring_contrast.py`. It uses the dry geometry, visible bands and fitted coefficients. No model weights or gap labels are needed.
- The sampling grids, oil masks and tree estimator build on PoreRelay 1.2.0. All inputs for the examples below are in this release.

For a CPU-only check of the core operations, run `python test_structure.py`. It compares travel costs and their derivatives with a sparse shortest-path solver. It also checks the nested sums, access from every site in small grids, conditional odds and the log-loss formula. Run `python test_interface.py` for an independent voxel-by-voxel calculation of the neighbourhood fit and updates. The function `rank_trace.trace(y, p)` computes precision, recall, AP and the effect of tied voxel scores; run `python rank_trace.py` for small enumerated examples.

## Recreate the paper figures

The results archive includes the plotting code and the exact arrays shown in the paper. Run `python results/graphics/replot.py` for all eight figures or `python results/graphics/replot.py 1 3 S1` for a subset. This step uses NumPy, SciPy, Matplotlib and Numba, without a GPU. It writes PDFs to `rendered/` and PNGs to `rendered/preview/`. See `results/README.md` for the correspondence between plots and data.

## Environment

Use Python 3.12. Install PyTorch 2.11 for the target device before installing the other packages. The study used a GeForce RTX 5070. Prediction works on a CPU, but CUDA uses bfloat16 convolutions, so scores and some threshold crossings can differ. The first call compiles numerical kernels and caches geometric descriptors in `runs/`.

```sh
python -m pip install -r requirements.txt
python relay.py verify
python relay.py list
```

## Reconstruct a gap with the included files

This example uses the first sandstone fit and the first 32-section test gap in Ketton limestone. It needs only the code, fields and weights above. Prediction takes the two observed bands and registered dry field. Scoring uses the withheld labels in a separate call.

```sh
python relay.py predict --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --model weights/BC/587460120 --output single
python relay.py score --folder single --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --truth registered/test/g32/reference/WF_base_test_184.npz --save single.json
```

The array `oil` in `single/predictions.npz` is indexed by depth, row and column. With the decision rule `oil >= 0.5`, the archived CUDA run has 114,363 oil voxels in the intersection and 156,518 in the union (IoU 73.07%). It recovers two links and adds no false link. This is one fit on one gap, not a mean across runs.

For a geometric prediction from the same input, omit the model directory and use `--method nearest` for the nearest-phase rule or `--method clip` for signed distance. Write each prediction to a separate directory and use the same scoring command with the new folder and output name. Run `python visibility.py` to compare the nearest-phase distances with analytical values in an open box.

For CPU inference, append `--device cpu` to the prediction command. For a Pak field, add `--pak` instead of changing the decision rule. This averages the scores in each 2 × 2 × 2 block **before** thresholding at native resolution. The series command below applies the appropriate choice to each input.

## Rank possible connections

For a binary oil mask use the final probabilities above. For ranking possible connections between oil patches, retain the probabilities after the path step. In this example the second command uses only the two observed faces and the predicted volume:

~~~sh
python relay.py predict --method redis.trend_lift --model weights/BC/587460120 --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --output ranked
python rank_links.py --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --prediction ranked/predictions.npz --output links.csv
~~~

Each row identifies a lower and an upper patch by the first pixel of each patch in row-major order, with zero-based row and column indices on the scoring grid. The score is the largest threshold at which an oil path connects the patches through the gap and the fixed faces. For the central dolomite field, use `--pak` in both commands. To recalculate the link metrics and the precision–recall curves for all stored models from the pair scores, run `python rank_links.py --archive results` with the code and results archives.

## Train and predict on the original benchmark

`PoreRelay_fields.zip` supplies the registered stacks and the list of gap locations. The training files are indexed by `registered/fit/BC/index.json` and `registered/fit/WF/index.json`. See [Data sources](DATA_SOURCES.md) for the original scans and annotations, `protocols/affines.json` for registration parameters and Supplementary Section S2 for the sampling grids.

```sh
python relay.py train --data registered --source BC --index 0 --output fitted-bc
python relay.py predict --model fitted-bc --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --output limestone
python relay.py score --folder limestone --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --truth registered/test/g32/reference/WF_base_test_184.npz --save limestone/scores.json
```

Use a new output path for each call. Replace `fitted-bc` with `weights/BC/587460120` to use the first supplied fit. Repeat indices 0 to 11 for the 12 paired training repeats. A BC fit predicts the four WF windows and a WF fit predicts the two BC windows. Use both sources on Pak. Each network handles both 16- and 32-section gaps.

## Reconstruct a series

The following calls use the supplied checkpoint directories. The first runs the six test depths at both lengths for one paired seed. The second covers both gap lengths on sandstone and limestone, the centre and four outer fields on dolomite, and all 12 paired seeds. Each invocation writes a new file with one row per source, seed and gap. The fields and results must be unpacked before using `--strict`, which requires the same integer counts as the archived run. Hardware and software differences may change a few threshold crossings, so it is optional.

```sh
python series.py --indices 0 --output seed0.csv
python series.py --split test pak diagonal --output all.csv
```

To reproduce a matched change in the readout, add `--method redis.trend_lift~bypass` for the same weights without route information, or `--method redis.trend_lift` to stop before the local iterations. The retrained no-path control instead uses `--method redis.trend_gate~front`. It needs its own model directories under an alternative `--models` path. Here is a complete example for one training repeat in one direction:

```sh
python relay.py train --data registered --source BC --index 0 --method redis.trend_gate~front --output no_paths/BC/587460120
python series.py --models no_paths --source BC --indices 0 --method redis.trend_gate~front --output no_paths_BC.csv
```

## Array layout

| File | Contents |
| --- | --- |
| bands.npz | low, high: uint8 arrays (8, 352, 352); gap: scalar integer 16 or 32 |
| dry.npz | dry: float16 (gap + 16, 352, 352); 1 means pore, 0 means rock, interpolated values between them |
| predictions.npz | oil: float16 (gap, 320, 320), or float32 (16, 160, 160) with --pak |
| Benchmark reference | ids: uint8 and alternate: bool, both (gap, 320, 320); the Pak reference uses oil and valid: bool, both (16, 160, 160) |

Place the dry and band arrays in the same directory. The last plane of low and the first plane of high border the gap. On the registered grid, 0 marks a site with no phase label, 1 rock, 2 water and 3 oil. A zero code provides neither a path seed nor a labelled target. In the standard rule it contributes zero to the oil indicator and is included in the neighbourhood size. The valid-neighbour sensitivity test omits these codes from the two denominators. The output omits the outer 16 transverse voxels on each side. The dry grid covers both bands and the gap. Prediction does not take a reference argument. On Pak, add `--pak` to prediction for both `registered/pak` (centre) and `registered/diagonal` (four lateral fields). A native gap of 16 planes spans 32 network planes. Scoring excludes unlabelled native voxels using `valid`. In the central Pak reference all voxels are labelled, so the validity mask is optional. The input bands can still have unlabelled sites.

## Methods and controls

The default method is `redis.trend_lift~front`. In `methods.csv` the checkpoint column gives the training architecture. The suffix `~front` adds the observed-band fit and one synchronous update per missing plane. Suffixes change the readout of the same fitted model. Use `--method` in both training and prediction to select an alternative. The two fixed rules need no model. For example, the following call returns the path redistribution before neighbourhood updates:

```sh
python relay.py predict --method redis.trend_lift --model weights/BC/587460120 --bands registered/test/g32/inputs/WF_base_test_184/bands.npz --output paths-only
```

- `aperture/d8crown.py` and `aperture/throat.py`: tree-conditioned initial prediction.
- `aperture/d8redis.py` and `aperture/arrival.py`: learned metric, multi-source search and backward pass.
- `aperture/conserve.py`: strata, projection and differentiation through the predicted target.
- `aperture/interface.py` and `frontier.py`: observed-band fitting, synchronous updates and matched controls.
- `aperture/boundary.py` and `variant.py`: controls with a bounded neighbourhood correction.
- `aperture/d8contrast.py`, `d8matched.py`, `d8through.py` and `d8tubular.py`: matched comparisons.

## Results in the paper

Table 1 compares each predictor's own output. The Matched column fixes the number of oil voxels per plane, using an estimate from the bands and dry scan. Table 2 changes the initial tree fit, the path constraint or the interface step within PoreRelay. Table 3 applies the sandstone and limestone models to dolomite without retraining. See `results/README.md` for the table columns and filenames.

Run `python recount.py results` to recover the main scores and paired differences. Run `python recount_follow.py results` on CPU for [tree, interface and sampling ablations](Interventions.md). With the fields installed, `python band_oil.py` groups the dolomite gaps by the amount of oil visible in their measured bands. [Additional readouts](ReadoutComparison.md) document the shared refinement mentioned in the Discussion.

To regenerate the records below, use the same environment as for the main experiments. Unpack the code, fields and **main** weights together, then run these commands from the code directory. The source-coefficient and oil-body comparisons use only the included fits:

~~~sh
python source_fixed.py fit
python source_fixed.py score
python source_fixed.py collect
~~~

This writes three tables to `coefficients/`. Running `python traffic.py` followed by `python traffic.py --collect` compares the three projections at inference with the same logits and routes. The file `traffic/traffic.csv` contains both the redistribution amounts on the whole field and overlaps on the common crop. Run `python branch_error.py` to measure the errors in oil fraction across the tree with the same starting logits and to compare log losses. For an independent check of how the component errors are computed, run `python branch_error.py --verify`. To reproduce the component map in Figure 4a, run `python root_example.py`. It exports `roots.npz` for the first fit at Ketton 277. Each component with eligible sites has one index; zero marks sites outside the analysis.

Run `python node_support.py` on CPU with the fields archive to count sites by the location of their node's observed labels. It writes `support.csv`. Run `python inheritance.py parameters` with the main weights for the fitted exponents and inheritance fractions. For the tree and dolomite tests, unpack **PoreRelay_controls.zip** as well. These commands use the comparison weights from the paper:

~~~sh
python test_covariance.py
python intervene.py structure
python intervene.py score
python intervene.py collect
python native_rings.py verify
python native_rings.py score
python native_rings.py collect
python inheritance.py score
python inheritance.py collect
~~~

The tree experiments write to `interventions/`. The dolomite comparisons write to `native/` for neighbourhood changes and `inheritance/` for the two limits of parent coupling. Training and scoring accept `--indices 0` for just the first repeat. Collection requires all twelve. If you have no comparison checkpoints, `python intervene.py score --modes actual --indices 0` and `python native_rings.py score --methods redis.trend_lift --indices 0` exercise the supplied weights directly. Use a fresh output directory when changing data or code.

## Training the comparisons from scratch

In a fresh directory with code, fields and the main weights, run `python fit_controls.py chain kernel dyn skeleton quadratic full`, followed by `python intervene.py train` for the three modified trees. Select a subset by naming fewer controls or passing `--indices 0` for one paired repeat. The seed and the sequence of training samples match the main run for each rock. Fresh fits can differ even at the same seed: some CUDA pooling operations in the kernel and clDice models have nondeterministic gradients. Use the supplied checkpoints to evaluate exactly the same fits.

See [Data sources](DATA_SOURCES.md) for attribution, transformations and terms of reuse. The original scans remain with their providers.
