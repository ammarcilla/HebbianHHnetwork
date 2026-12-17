"""Experiment 3: evolution of the mean weight with STDP.

Simulates 500 s for several values of p, with and without external perturbation.
Results are saved in outputs/3_wm_p.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.utils import runSimulations
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Plots the mean weight over time with STDP"""
    exp_path = Path(r"outputs/3_wm_p")

    gammas = [0, 5]
    p = [0.1*x for x in range(3, 9, 2)]+[1] # 0.3 0.5 0.7 1

    n_grid = len(p)
    n_rep = 1 
    n_gamma = len(gammas)
    # parameters that I vary in p_simulation
    ps_sim = [x_grid for gam in gammas for x_grid in p for rep in range(n_rep)]
    gams_sim = [gam for gam in gammas for x_grid in p for rep in range(n_rep)]

    total_sim = n_gamma*n_grid*n_rep
    p_simulation = [
        [[100] for x_grid in range(0, total_sim)], # topologies
        ["random_connection" for x_grid in range(0, total_sim)], # connection types
        ps_sim, # p_connection <-------- P CHANGES
        [0.01 for x_grid in range(0, total_sim)], # dt
        [500000 for x_grid in range(0, total_sim)], # t_final ms 500 s
        [[("base", 500000)] for x_grid in range(0, total_sim)], # signals
        [True for x_grid in range(0, total_sim)], # vary_parameters
        [True for x_grid in range(0, total_sim)], # stdp
        [exp_path for x_grid in range(0, total_sim)], # save path
        [10000 for x_grid in range(0, total_sim)], # batch_size
        [False for x_grid in range(0, total_sim)], # show_info
        [False for x_grid in range(0, total_sim)], # save_vs now we only want the raster plot
        [False for x_grid in range(0, total_sim)], # save_ws
        gams_sim, # gamma <-------- GAMMA CHANGES
    ]


    file_paths = runSimulations(simulation_parameters=p_simulation)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    panel = ["a)", "b)"]
    for i in range(len(gammas)):
        ax = axs[i]
        gam_ax = gammas[i]

        for j in range(0, len(file_paths)):
            if gams_sim[j] == gam_ax:
                data = np.load(file_paths[j])
                ts = data['ts']
                wm = data['wm']
                ax.plot(ts[::1000]/1000, wm[::1000], marker='o',label=f'p = {round(ps_sim[j], 1)}')

        ax.set_title(rf'{panel[i]} Perturbation with $\gamma$ = {gam_ax}')
        ax.set_xlabel('t [s]')
        ax.grid(alpha=0.2)
        ax.legend()

    axs[0].set_ylabel('mean w')

    plt.tight_layout()
    plt.savefig(exp_path/'3_wm_p.png')


if __name__ == "__main__":
    run() 