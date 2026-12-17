"""Experiment 2: synchronization as a function of p and gamma, without STDP.

Sweeps the connection probability and the intensity of the external perturbation,
with three seeds per point. Results are saved in outputs/2_R_p_sweep.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.parameters import UnitsDict
from scripts.utils import runSimulations, orderParameter
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Computes R as a function of p and gamma without STDP"""
    exp_path = Path(r"outputs/2_R_p_sweep")

    gammas = [0, 5, 10]
    p = [0.1*x for x in range(1, 11)] # from 0.1 to 1

    n_grid = len(p) # 10 simulations
    n_rep = 3 # 3 reps. 90 simulations in total
    n_gamma = len(gammas) # series of 10 simulations each (30 simulations)
    t_final = 30000 # ms
    t_begin_R = t_final - 10000
    # parameters that I vary in p_simulation
    ps_sim = [x_grid for gam in gammas for x_grid in p for rep in range(n_rep)]
    gams_sim = [gam for gam in gammas for x_grid in p for rep in range(n_rep)]

    total_sim = n_gamma*n_grid*n_rep
    p_simulation = [
        [[100] for x_grid in range(0, total_sim)], # topologies
        ["random_connection" for x_grid in range(0, total_sim)], # connection types
        ps_sim, # p_connection <-------- P CHANGES
        [0.01 for x_grid in range(0, total_sim)], # dt
        [t_final for x_grid in range(0, total_sim)], # t_final ms
        [[("base", t_final)] for x_grid in range(0, total_sim)], # signals
        [True for x_grid in range(0, total_sim)], # vary_parameters
        [False for x_grid in range(0, total_sim)], # stdp
        [exp_path for x_grid in range(0, total_sim)], # save path
        [10000 for x_grid in range(0, total_sim)], # batch_size
        [False for x_grid in range(0, total_sim)], # show_info
        [False for x_grid in range(0, total_sim)], # save_vs now we only want the raster plot
        [False for x_grid in range(0, total_sim)], # save_ws
        gams_sim, # gamma <-------- GAMMA CHANGES
        [17+rep for gam in gammas for x_grid in p for rep in range(n_rep)] # different seeds for different repetitions
    ]


    file_paths = runSimulations(simulation_parameters=p_simulation)


    i=1
    Rs = [] # temporary list to group the reps
    Rmean_plot = []
    Rstd_plot = []
    ps = []
    gams = []
    for path, p, gam in zip(file_paths, ps_sim, gams_sim):
        data = np.load(path)
        ts = data['ts']
        spikes = data['spikes']
        t_R, R = orderParameter(ts=ts, spikes=spikes, t_begin=t_begin_R)
        Rmean = R.mean()
        Rs.append(Rmean)

        if i % n_rep == 0:
            R_plot = np.mean(Rs)
            R_std_plot = np.std(Rs)
            Rmean_plot.append(R_plot)
            Rstd_plot.append(R_std_plot)
            Rs = []
            ps.append(p)
            gams.append(gam)

        print(f"\rR computation progress: {100*(i/total_sim):5.1f} %", end="", flush=True)
        i+=1
    print()

    value_lists = [Rmean_plot, Rstd_plot, ps, gams]
    for values_list in value_lists:
        if len(values_list) != n_grid*n_gamma:
            raise ValueError('The lists that feed the plot do not have the same number of elements!')

    Rmean_plot, Rstd_plot, ps, gams = np.asarray(Rmean_plot), np.asarray(Rstd_plot), np.asarray(ps), np.asarray(gams)

    plt.figure() # new figure: without this, running from main.py draws on the one from experiment 1
    for gam in gammas:
        mask = (gams==gam)
        plt.errorbar(ps[mask], Rmean_plot[mask], yerr=Rstd_plot[mask], marker='o', label=rf'$\gamma$ = {gam}')
    plt.title(r'Synchronization R as a function of connection p and $\gamma$')
    plt.xlabel('p')
    plt.ylabel('R')
    plt.legend()
    plt.grid()
    plt.savefig(exp_path/'2_R_p_sweep.png')


if __name__ == "__main__":
    run() 

