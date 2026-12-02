# Third party material

| Material | Where we use it | Licence | Source |
|---|---|---|---|
| AirfRANS dataset | training and evaluation of the aerofoil field model | ODbL 1.0 | Bonnet et al., NeurIPS 2022 Datasets and Benchmarks, https://github.com/Extrality/AirfRANS |
| NACA_simulation (case template, grading and NACA generator, ported) | NeuraFlow_Studio/src/neuraflow/cfd and geometry | ODbL 1.0, see NeuraFlow_Studio/third_party | https://github.com/Extrality/NACA_simulation |
| airfrans library | reading the benchmark and integrating forces | MIT, see NeuraFlow_Studio/third_party | https://github.com/Extrality/airfrans_lib |
| OpenFOAM v2112 (opencfd/openfoam-run image) | CFD meshing and solving in containers | GPL 3.0 | https://www.openfoam.com |
| Transolver architecture | field model | MIT (reference implementation) | Wu et al., ICML 2024, https://github.com/thuml/Transolver |
| DrivAerNet++ | 3D cars: training data, car geometries and predictions shown in the Studio | CC BY NC 4.0, non commercial use only | Elrefaie et al., NeurIPS 2024, https://github.com/Mohamedelrefaie/DrivAerNet |
| Navier Stokes benchmark of the FNO paper | Lab check 2A (downloaded inside Kaggle, not included here) | as released by the authors | Li et al., ICLR 2021 |
| ONNX Runtime Web 1.19.2 | runs the lab's networks in the browser (loaded from the jsDelivr CDN) | MIT | https://github.com/microsoft/onnxruntime |
| Inter and JetBrains Mono fonts | lab and Studio pages | SIL Open Font License 1.1 (licence files next to the fonts) | https://rsms.me/inter, https://www.jetbrains.com/lp/mono |

The ported files carry a header naming their origin.
