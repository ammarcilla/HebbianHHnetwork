# Hebbian network of Hodgkin-Huxley neurons with STDP plasticity

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Simulation of a random network of Hodgkin-Huxley neurons connected by synapses whose weight changes with the STDP rule (spike-timing-dependent plasticity). The project reproduces part of the results of the paper by Borges et al. (2015) on synchronization and adds an original experiment to see whether the network is able to remember patterns. It is written in Python and the computation part is compiled with Numba.

## Reference paper

R. R. Borges, F. S. Borges, A. M. Batista, E. L. Lameu, R. L. Viana, K. C. Iarosz, I. L. Caldas and M. A. F. Sanjuán. *Effects of the spike timing-dependent plasticity on the synchronisation in a random Hodgkin-Huxley neuronal network*. arXiv:1503.02213, 2015. [https://arxiv.org/abs/1503.02213](https://arxiv.org/abs/1503.02213)

## Results

The results agree with those of the paper in the trends but not in the exact values. Here the transitions appear with fewer connections and the weights do not stabilize. The parameter R measures the synchronization of the network (0 is none and 1 is total) and p is the connection probability between neurons.

**An isolated neuron.** With a constant current of 9–10 µA/cm² the neuron fires periodically and the phases of a spike can be recognized.

![Firing of a neuron](figures/0_plot_single_neuron.png)

**Synchronization increases with connectivity.** With p = 0.1 the network is barely coordinated and with p = 1 the spikes line up and R approaches 1.

![Synchronization as a function of p](figures/1_R_plot.png)

**Noise desynchronizes the network.** Without STDP and without noise R exceeds 0.8 already with p = 0.3. With noise of intensity γ = 5 p = 0.5 is needed and with γ = 10 0.8 is not reached even with p = 1.

![R as a function of p for different noise intensities](figures/2_R_p_sweep.png)

**Weights grow with STDP.** They grow for all values of p and more the higher the connectivity. Noise and low connectivity slow down learning and with p = 0.3 and γ = 5 the weights end up at 0.

![Evolution of the mean weight](figures/3_wm_p.png)

**STDP helps to synchronize against noise.** With low or medium noise the network with STDP reaches more synchronization than without it. With the strongest noise (γ = 10) it only succeeds with p = 1 and up to p = 0.8 it is worse than without STDP.

![Synchronization with and without STDP](figures/4_R_p_gamma.png)

**Associative memory.** The network is trained with three patterns (A, B and C) and then given only half of each one. The trained network partially completes the missing half and the control with untrained weights only fires in the neurons that receive current.

![Spikes with incomplete signals](figures/5_memory.png)

## Structure

- `scripts/`: simulation code.
  - `simulation.py`: class that prepares and launches each simulation.
  - `computation.py`: model, STDP and main loop compiled with Numba.
  - `utils.py`: connections between neurons and computation of the synchronization.
  - `parameters.py`: model constants with their units (Pint library).
- `experiments/`: one script per experiment. Each one runs the simulations, analyzes the data and saves its figure.
- `main.py`: runs all the experiments in series.
- `figures/`: result figures.

| Script | Experiment |
|---|---|
| `0_single_neuron.py` | an isolated neuron |
| `1_R_connections.py` | sparsely connected network versus fully connected network |
| `2_R_p_sweep.py` | synchronization as a function of connectivity and noise without STDP |
| `3_wm_p.py` | evolution of the weights with STDP |
| `4_R_p_gamma.py` | synchronization with and without STDP |
| `5_memory.py` | memory: training with three patterns and test with incomplete signals |

## Running

Python 3.12 or higher is required. From the project folder, create the environment and install the libraries:

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

To run a single experiment:

```
python experiments/1_R_connections.py
```

To run all of them in series:

```
python main.py
```

The results are saved in an `outputs/` folder that is created when running. If an experiment already has results there it does not simulate again and only regenerates the figure. To repeat the simulations its folder has to be deleted. The exception is `5_memory.py`, which always simulates. All the experiments use fixed seeds, so the results are reproducible.

The first run takes somewhat longer because Numba compiles the code. The complete run to obtain the results above was executed on HPC infrastructure and took 7 hours. For a quick test `t_final` can be reduced in each script, although the results will then not match those shown.

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). You can share and adapt it as long as you give appropriate credit. The full text is in `LICENSE`.
