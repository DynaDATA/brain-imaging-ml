# brain-imaging-ml

Small, NumPy-based utilities for machine-learning workflows with brain-imaging data. The initial module focuses on safe conversion between symmetric connectivity matrices and feature vectors, plus Fisher correlation transforms.

## Install

```bash
python -m pip install .
```

Requires Python 3.9+ and NumPy.

## Connectome features

```python
import numpy as np
from brainimaging_ml import connectome_to_vector, vector_to_connectome

connectome = np.array([[1.0, 0.25, -0.1],
                       [0.25, 1.0, 0.4],
                       [-0.1, 0.4, 1.0]])
features = connectome_to_vector(connectome)  # [0.25, -0.1, 0.4], diagonal excluded
reconstructed = vector_to_connectome(features, n_rois=3)
```

Both conversion functions support batches with arbitrary leading dimensions. Off-diagonal features use the upper-triangle order from `numpy.triu_indices`; reconstruction mirrors those values to keep matrices symmetric. Set `include_diagonal=True` to include diagonal values in the vector.

```python
from brainimaging_ml import fisher_z, fisher_r

z_values = fisher_z(np.array([0.0, 0.5, -0.5]))
correlations = fisher_r(z_values)
```

`fisher_z` clips correlations to `[-1 + eps, 1 - eps]` before applying `arctanh`, avoiding infinities at the bounds. NaNs propagate as NumPy normally does.

## Development

```bash
python -m pip install -e '.[test]'
python -m pytest
```

## License

MIT. See [LICENSE](LICENSE).
