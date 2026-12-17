"""Experiment 0: firing of a single isolated neuron.

Simulates 50 ms of a single neuron under constant current and plots its membrane
potential. Results are saved in outputs/0_single_neuron.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.parameters import UnitsDict
from scripts.utils import runSimulations
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Simulates an isolated neuron and plots its membrane potential"""
    exp_path = Path(r"outputs/0_single_neuron")

    p_simulation = [
        [[1]], # topologies
        ["random_connection"], # connection types
        [0], # p_connection, a single neuron has no synapses
        [0.01], # dt
        [50], # t_final
        [[("base", 50)]], # signals
        [True], # vary_parameters
        [False], # stdp
        [exp_path], # save path
        [1000], # batch_size
        [False], # show_info
        [True], # save_vs
        [False], # save_ws, we only need v now
        [0] # gamma
    ]

    file_paths = runSimulations(simulation_parameters=p_simulation)

    data = np.load(file_paths[0]) # it will only have one npz, 1 simulation
    vs = data['vs']
    ts = data['ts']
    data.close()

    plt.figure() # new figure: main.py runs all the experiments in the same process
    plt.plot(ts, vs[:, 0])
    plt.xlabel(f"t [{UnitsDict['time']}]")
    plt.ylabel(f"V [{UnitsDict['voltage']}]")
    plt.title("Membrane potential of a stimulated HH neuron")
    plt.savefig(exp_path/"0_plot_single_neuron.png")

if __name__ == "__main__":
    run() 



