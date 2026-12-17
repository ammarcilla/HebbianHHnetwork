"""Experiment 4: STDP versus perturbations.

Compares R with and without STDP while varying p and gamma, with three seeds per point.
Results are saved in outputs/4_R_p_gamma.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.parameters import UnitsDict
from scripts.utils import runSimulations, orderParameter
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Compares R with and without STDP as a function of p and gamma"""
    exp_path = Path(r"outputs/4_R_p_gamma")

    gammas = [0, 3, 5, 10]
    stdps = [True, False] # with and without STDP
    p = [0.2*x for x in range(1, 6)] # from 0.2 to 1

    n_grid = len(p) # points in p
    n_rep = 3
    n_gamma = len(gammas) # 15 per series
    
    t_final_stdp, t_final_no_stdp = 100000, 30000 # ms, to save time
    # in both cases the last 10 s are averaged
    n_stdp = len(stdps)
    # the txt will contain the 3 repetitions of each (p, gamma) point one after another, and so on for each p until the first gamma is finished
    # parameters that I vary in p_simulation
    ps_sim = [x_grid for st in stdps for gam in gammas for x_grid in p for rep in range(n_rep)]
    gams_sim = [gam for st in stdps for gam in gammas for x_grid in p for rep in range(n_rep)]
    stdps_sim = [st for st in stdps for gam in gammas for x_grid in p for rep in range(n_rep)]

    tfs_sim = [t_final_stdp if st else t_final_no_stdp for st in stdps for gam in gammas for x_grid in p for rep in range(n_rep)]

    total_sim = n_stdp*n_gamma*n_grid*n_rep
    p_simulation = [
        [[100] for x_grid in range(0, total_sim)], # topologies
        ["random_connection" for x_grid in range(0, total_sim)], # connection types
        ps_sim, # p_connection <-------- P CHANGES
        [0.01 for x_grid in range(0, total_sim)], # dt
        tfs_sim, # t_final ms <-------- DEPENDS ON STDP
        [[("base", tf)] for tf in tfs_sim], # signals
        [True for x_grid in range(0, total_sim)], # vary_parameters
        stdps_sim, # stdp <-------- STDP CHANGES
        [exp_path for x_grid in range(0, total_sim)], # save path
        [10000 for x_grid in range(0, total_sim)], # batch_size
        [False for x_grid in range(0, total_sim)], # show_info
        [False for x_grid in range(0, total_sim)], # save_vs now we only want the raster plot
        [False for x_grid in range(0, total_sim)], # save_ws
        gams_sim, # gamma <-------- GAMMA CHANGES
        [17+rep for st in stdps for gam in gammas for x_grid in p for rep in range(n_rep)] # seeds for the deviation
    ]


    file_paths = runSimulations(simulation_parameters=p_simulation)


    i=1
    Rs = [] # temporary list to group the reps
    Rmean_plot = []
    Rstd_plot = []
    ps = []
    gams = []
    stdps_plot = []
    for path, p, gam, st, tf in zip(file_paths, ps_sim, gams_sim, stdps_sim, tfs_sim):
        data = np.load(path)
        ts = data['ts']
        spikes = data['spikes']
        t_R, R = orderParameter(ts=ts, spikes=spikes, t_begin=tf-10000, step_ms=10)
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
            stdps_plot.append(st)

        print(f"\rR computation progress: {100*(i/total_sim):5.1f} %", end="", flush=True)
        i+=1
    print()

    value_lists = [Rmean_plot, Rstd_plot, ps, gams, stdps_plot]
    for values_list in value_lists:
        if len(values_list) != n_grid*n_gamma*n_stdp:
            raise ValueError('The lists that feed the plot do not have the same number of elements!')

    Rmean_plot, Rstd_plot, ps, gams, stdps_plot = np.asarray(Rmean_plot), np.asarray(Rstd_plot), np.asarray(ps), np.asarray(gams), np.asarray(stdps_plot)

    fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axs = axs.flatten()

    panel = ["a)", "b)", "c)", "d)"]
    for i in range(len(gammas)):
        ax = axs[i]
        gam = gammas[i]

        mask_stdp = (gams==gam) & (stdps_plot==True)
        ax.errorbar(ps[mask_stdp], Rmean_plot[mask_stdp], yerr=Rstd_plot[mask_stdp], fmt='ko-', label='with STDP')

        mask_no_stdp = (gams==gam) & (stdps_plot==False)
        ax.errorbar(ps[mask_no_stdp], Rmean_plot[mask_no_stdp], yerr=Rstd_plot[mask_no_stdp], fmt='r^-', label='without STDP')

        ax.set_title(rf'{panel[i]} Perturbation with $\gamma$ = {gam}')
        ax.set_xlabel('p')
        ax.set_ylabel('R')
        ax.legend()

    plt.tight_layout()
    plt.savefig(exp_path/'4_R_p_gamma.png')

if __name__ == "__main__":
    run() 