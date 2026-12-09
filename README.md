# HiTRAD V4

HiTRAD detects anomalies in multivariate time series by combining time–frequency reconstruction with prediction across variables. This repository contains the Python modules that define the model and compute its anomaly scores.

## Model architecture

```mermaid
flowchart TD
    X["Multivariate time series"] --> T["Multiscale temporal SSM"]
    X --> F["Wavelet-domain SSM"]
    T --> D["Frequency-anchored attention decoder"]
    F --> D
    D --> A["Reconstruction evidence"]
    X --> L["Lagged history of other variables"]
    L --> P["Additive pairwise prediction"]
    L --> H["Higher-order corrections"]
    P --> M["Mixed prediction"]
    H --> M
    P --> P2["Pairwise evidence"]
    M --> HM["Mixed evidence"]
    A --> S["Additive fusion and temporal pooling"]
    P2 --> S
    HM --> S
    S --> O["Anomaly score and alarm"]
```

- **Reconstruction.** MSTFAD combines four temporal scales with a three-level db4 wavelet encoder. The decoder uses the frequency features as queries over the temporal features. In the full detector, each 100-point window contributes residuals from its 64-point core after a 36-point context. [Backbone](models/mstfad.py) · [Temporal encoder](models/ms_ssm.py) · [Frequency encoder](models/freq_ssm.py) · [Decoder](models/decoder.py)
- **Relations.** Each target is predicted from the lagged histories of the other variables. An additive model provides the pairwise prediction. Accepted higher-order interactions add corrections to form the mixed prediction. The two residuals are scored separately. [Lagged network](models/dynamic_lagged_hypergraph.py) · [Pairwise and mixed residuals](models/order_complete_hypergraph.py)
- **Scoring.** The detector aligns the reconstruction and relation residuals from index 128 onward, adds their calibrated evidence, and pools the result over time. Alarms use an empirical upper-tail cutoff from normal calibration scores. The full detector uses fitted weights and calibration statistics. [Detector](models/unified_hypergraph_detector.py) · [Scoring functions](models/unified_hypergraph_scoring.py)

## Run a backbone forward pass

Use Python 3.11 and install the dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

The example uses random initialization and two synthetic windows. Input and output are both shaped `(batch, time, variables)`.

```python
import torch

from models import MSTFAD

model = MSTFAD(input_dims=5).eval()
x = torch.randn(2, 100, 5)

with torch.inference_mode():
    reconstruction = model(x)

print(tuple(reconstruction.shape))  # (2, 100, 5)
```

## Benchmark datasets

The preprocessed PSM and SMD arrays are available in the [`datasets/` directory](datasets/README.md), with upstream licenses and SHA-256 checksums.
