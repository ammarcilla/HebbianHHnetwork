"""Experiment 5: network memory.

Trains the network with patterns A, B and C, with and without STDP, and checks which
neurons fire when it receives only half of each pattern. Results are
saved in outputs/5_memory.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # go up one level so that it finds scripts

from scripts.parameters import UnitsDict
from scripts.simulation import Simulation
import numpy as np
import matplotlib.pyplot as plt

def run() -> None:
    """Trains the network with STDP and tests what it remembers.
    It also trains a network without STDP that serves as a control"""
    fixed_seed = 17
    # ABC 100 times, one network with stdp and one without


    exp_path = Path(r"outputs/5_memory")
    train_path = exp_path/'train'
    test_path = exp_path/'test'

    t_signals = 500

    ws_trained = []
    for stdp_bool in [False, True]: # we generate one trained network and one untrained
        sim_train = Simulation(topology=[99],
                        connectionType='random_connection',
                        p_connection=0.7,
                        dt=0.01,
                        t_final=t_signals*3*100,
                        signals=[("A", t_signals), ("B", t_signals), ("C", t_signals)]*100, # we teach it 100 times so that it has time to learn
                        vary_parameters=True,
                        stdp=stdp_bool,
                        path=train_path,
                        batch_size=10000,
                        show_info=False,
                        save_vs=False,
                        save_ws=False, # for this we only need the spikes for the raster
                        gamma=0,
                        seed=fixed_seed)
        sim_train.runSimulation()
        ws_trained.append(sim_train.w_synapse)


    # --- memory test ---
    # I load the weights, switch off stdp and see how the network responds when I give it different inputs (incomplete A B and C, A B C)

    test_names = [] # first the test with untrained weights (without stdp) and then with the trained ones
    for ws in ws_trained:
        sim_test = Simulation(topology=[99],
                        connectionType='random_connection',
                        p_connection=0.7,
                        dt=0.01,
                        t_final=300*3+100*3,
                        signals=[("A_incomplete", 300), 
                                ("silence", 100),
                                ("B_incomplete", 300), 
                                ("silence", 100),
                                ("C_incomplete", 300),
                                ("silence", 100)],
                        vary_parameters=True,
                        stdp=False,# freeze the weights
                        path=test_path,
                        batch_size=10000,
                        show_info=False,
                        save_vs=False,
                        save_ws=False,
                        gamma=0,
                        seed=fixed_seed)
        
        sim_test.w_synapse = ws # load the weights before running
        test_names.append(sim_test.simulation_name)
        sim_test.runSimulation()

    fig, ax = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    # I define regions to show which neurons fire because they receive the input signal and which fire on their own
    N =99
    third=N//3
    sixth = third//2
    regions =[
        (0, sixth, "  Receive A_incomplete", "tab:orange"),
        (sixth, third, "  Receive nothing", "tab:blue"),
        (third, third+sixth, "  Receive B_incomplete", "tab:orange"),
        (third+sixth, 2*third, "  Receive nothing", "tab:blue"),
        (2*third, 2*third+sixth, "  Receive C_incomplete", "tab:orange"),
        (2*third+sixth, N, "  Receive nothing", "tab:blue")
    ]


    for i, (name, title_text) in enumerate(zip(test_names, ["Untrained weights", "Trained weights"])):
        data = np.load(test_path/(name+'.npz'))
        ts = data['ts']
        spikes = data['spikes']
        steps, neurons = np.where(spikes==True)

        ax[i].set_xlim(ts[0], ts[-1]) # so that the text is close
        for start, stop, message, color in regions:
            ax[i].axhspan(start-0.5, stop-0.5, color=color, alpha=0.09) # color bands
            if i==1: # so that they do not cover the first plot
                ax[i].text(ts[-1], (start+stop)/2, message, va="center", color=color, fontsize=8) 

        ax[i].scatter(ts[steps], neurons, s=0.7, color="k")
        ax[i].set_title(title_text)
        ax[i].set_xlabel(f"t [{UnitsDict['time']}]")
        if i==0: ax[i].set_ylabel(f"Neuron")

    plt.tight_layout()
    plt.savefig(exp_path/'5_memory.png')

if __name__ == "__main__":
    run() 