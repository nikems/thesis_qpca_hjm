# qPCA for HJM caplet pricing

Classical PCA and quantum PCA (qPCA) are used to build the
volatility factors of an HJM model, and the factors are used to price a 3M x 3M caplet on
ECB AAA forward rates. The qPCA part follows Martin et al. (2021), Phys. Rev. Research 3, 013167.

## Notebooks

- `b0_baseline.ipynb`: classical baseline (PCA, HJM, exact and Monte Carlo price)
- `e1_replica_martin.ipynb`: classical replication of Martin et al.
- `e2_qpca_martin2x2.ipynb`, `e2_qpca_fAAA2x2.ipynb`: qPCA on 2x2 matrices, ideal simulator
- `e3_qpca_martin3x3.ipynb`, `e3_qpca_fAAA3x3.ipynb`: qPCA on 3x3 matrices, ideal simulator
- `e4_qpca_noisy.ipynb`: qPCA with the noise model of `FakeFez`
- `e5_qpca_hardware.ipynb`, `e5b_qpca_hardware_full.ipynb`: qPCA on the IBM processor `ibm_fez`
- `e6_qpca_pricing.ipynb`: caplet price with the qPCA factors


Tables and figures of each notebook are in `results/`. The input data are in `data/`.
`QPCA Martin/` contains the original code of Martin et al. (Qiskit 0.7.1), only as reference.

`ibm_screenshots/` contains one example of the job page that IBM shows after a run on the processor (job dc51tvqnj2vs73dkt39g)

## How to run

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then open the notebooks in the order B0, E1, ..., E6. The two hardware notebooks (E5) need an
IBM Quantum account. Their results are already saved in `results/e5_qpca_hardware/` and
`results/e5b_qpca_hardware_full/`, with the IBM job IDs.
