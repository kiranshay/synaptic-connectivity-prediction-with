# Synaptic Connectivity Prediction with GNNs

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> An interactive Streamlit demo exploring how Graph Attention Networks (GATs)
> could predict synaptic connectivity from neuronal morphology.

## What This App Does

This is a **concept demonstration** that visualizes the idea of predicting
neural connections from 3D morphological features. The app lets you:

- Generate synthetic neuron populations with configurable parameters
- View predicted connectivity matrices based on distance, morphology, and cell-type heuristics
- Explore a 3D network visualization of neuron positions and connections
- Examine the GAT architecture concept and how it would apply to this problem

## How It Works

The demo uses hand-crafted heuristics (distance decay, axon-dendrite overlap,
cell-type compatibility rules) to simulate what a trained GAT might produce.
No actual GNN training or inference occurs. The architecture diagram and
parameter controls illustrate the design of a real system.

## Running Locally

```bash
pip install streamlit numpy matplotlib
streamlit run app.py
```

## Limitations

- **Synthetic data only.** Neuron positions and morphological features are
  randomly generated -- no real data from NeuroMorpho.org or other sources
  is loaded or processed.
- **No trained model.** The connectivity predictions come from simple
  heuristics, not a trained Graph Attention Network. PyTorch / PyTorch
  Geometric are not used.
- **Metrics are illustrative.** Any accuracy figures shown in the UI
  (e.g., AUC, precision, recall) are hard-coded for demonstration purposes
  and do not reflect actual model evaluation.
- **Not validated.** The predictions have not been compared against
  experimental connectomics data.

## References

- Velickovic, P. et al. (2018). "Graph Attention Networks." _ICLR 2018._
- Ascoli, G.A. et al. (2007). "NeuroMorpho.Org: A central resource for
  neuronal morphologies." _Journal of Neuroscience, 27_(35), 9247--9251.
- MICrONS Consortium (2021). "Functional connectomics spanning multiple
  areas of mouse visual cortex." _bioRxiv._

## License

MIT License -- see [LICENSE](LICENSE) for details.
