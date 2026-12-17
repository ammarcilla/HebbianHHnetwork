"""Experiment 1: synchronization as a function of connectivity.

Compares a network of 100 neurons with p = 0.1 and p = 1 through their raster plots
and the evolution of R. Results are saved in outputs/1_R_connections.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.parameters import UnitsDict
from scripts.utils import runSimulations, orderParameter
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Compares synchronization with low and high connectivity"""
    exp_path = Path(r"outputs/1_R_connections")

    p_simulation = [
        [[100], [100]], # topologies
        ["random_connection", "random_connection"], # connection types
        [0.1, 1], # p_connection <-------- I vary the probability
        [0.01, 0.01], # dt
        [4200, 4200], # t_final ms
        [[("base", 4200)], [("base", 4200)]], # signals
        [True, True], # vary_parameters
        [False, False], # stdp
        [exp_path, exp_path], # save path
        [10000, 10000], # batch_size
        [False, False], # show_info
        [False, False], # save_vs now we only want the raster plot
        [False, False], # save_ws
        [0, 0], # gamma
    ]

    file_paths = runSimulations(simulation_parameters=p_simulation)

    t_begin, t_end = 4000, 4200 # range of the first 2 plots

    tss = []
    spikes_all = []
    Rs = []
    for i in file_paths:
        data = np.load(i)
        ts = data['ts']
        spikes = data['spikes']
        window = (ts>=t_begin) & (ts<=t_end) # steps inside the plot range
        tss.append(ts[window])
        spikes_all.append(spikes[window])

        t_R, R = orderParameter(ts=ts, spikes=spikes, t_begin=0)

        Rs.append((t_R, R))

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    panel = ["a)", "b)"]
    for i in range(0, len(file_paths)):
        steps, neurons = np.where(spikes_all[i]==True)

        ax[i].scatter(tss[i][steps], neurons, s=0.7)
        ax[i].set_title(f"{panel[i]} Simulation of 100 neurons with p = {p_simulation[2][i]}")
        ax[i].set_xlabel(f"t [{UnitsDict['time']}]")
        ax[i].set_ylabel(f"Neuron")

    ax[2].plot(Rs[0][0], Rs[0][1], label='p = 0.1')
    ax[2].plot(Rs[1][0], Rs[1][1], label='p = 1')
    ax[2].set_title("c) Synchronization parameter R")
    ax[2].set_xlabel(f"t [{UnitsDict['time']}]")
    ax[2].set_ylabel('R')
    ax[2].legend()

    plt.tight_layout()
    plt.savefig(exp_path/'1_R_plot.png')

if __name__ == "__main__":
    run() 