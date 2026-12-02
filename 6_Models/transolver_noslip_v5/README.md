# transolver-noslip-v5 (run ft-v5-corner-e40; the Studio's field model since 1 December 2026)

The fifth version of the NeuraFlow field surrogate for AirfRANS aerofoils: v4 fine tuned for 40 epochs with 32 CFD
cases of our own in the corner where v4 was weak (high camber placed far forward, Reynolds 4.5 to 6 million). Same
architecture and inputs as v2 to v4 (8 Transolver blocks of width 256, 3.28 M parameters), learning rate 3e-5, the
32 cases each drawn 4 times per epoch next to the 700 benchmark training cases. 35 minutes on one A10G.

In production in the Studio since 1 December 2026, in one pass over the whole mesh, with the calibrator
transolver-noslip-v5.cal-v1. It passed the promotion rule set on 27 November against v4; details in
NeuraFlow_Studio/docs/results/2026-12-01_field_model_v5.md.

## Files

| File | What it is |
|---|---|
| best.pt | PyTorch state dict, the final checkpoint (epoch 40) of run ft-v5-corner-e40 (named best.pt for the loaders). |
| norm.npy | Normalisation statistics, shape 2 x 12. |
| train_config.json | The training configuration (NeuraFlow_Studio/examples/train_v5_corner.json). |

The same weights are on the Modal volume neuraflow-weights under transolver-noslip-v5/.

## How good it is

| | v4 | v5 |
|---|---|---|
| Field error, 200 test meshes | 1.27 % | 1.21 % |
| Drag, median error, 200 test meshes | 3.54 % | 3.10 % |
| Drag, rank correlation | 0.967 | 0.971 |
| Drag, mean error on the 36 verified designs both were scored on | 5.63 % | 3.04 % |
| Drag, mean error on 8 held out cases in the corner | 11.4 % | 3.5 % |
| Drag error on study G's four designs | 21 to 30 % low | within 1.5 % |

Still weak: study A's thick high lift sections at Reynolds 2 million (about 10 to 12 percent low, as v4), and the
front edge of the camber position range (one held out case 17 percent high).
