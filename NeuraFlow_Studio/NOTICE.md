# Third party material

| Material | Where we use it | Licence | Source |
|---|---|---|---|
| NACA_simulation (case template, grading and NACA generator, ported) | src/neuraflow/cfd/templates/airfoil2d, src/neuraflow/cfd/grading.py, src/neuraflow/cfd/case.py, src/neuraflow/geometry/naca.py | ODbL 1.0, see third_party/NACA_simulation_LICENSE_ODbL.txt | https://github.com/Extrality/NACA_simulation (commit in third_party/NACA_simulation_COMMIT.txt) |
| airfrans library | installed dependency, reading and force integration | MIT, see third_party/airfrans_lib_LICENSE_MIT.txt | https://github.com/Extrality/airfrans_lib |
| AirfRANS dataset | training and evaluation of the aerofoil surrogate | ODbL 1.0 | Bonnet et al., NeurIPS 2022 Datasets and Benchmarks |
| OpenFOAM v2112 (opencfd/openfoam-run image) | CFD meshing and solving in containers | GPL 3.0 | https://www.openfoam.com |
| Transolver architecture | surrogate model | MIT (reference implementation) | Wu et al., ICML 2024, https://github.com/thuml/Transolver |
| DrivAerNet++ | 3D car pillar, research and teaching only | CC BY-NC 4.0 | Elrefaie et al., NeurIPS 2024, https://github.com/Mohamedelrefaie/DrivAerNet |

The ported files carry a header naming their origin. Our changes to them are limited to
matching template lines by key instead of by line number, with byte for byte parity tested.
