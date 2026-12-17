"""Shared helper functions.

Creation of the network connections, measurement of execution time, computation
of the synchronization parameter R and execution of simulations in series.
"""
import numpy as np
import time as time
from pathlib import Path
import os, logging

logger = logging.getLogger('runSimulations')

def createBinaryMap(connectionType: str, N_neurons: int, networkTopology: list, generator: np.random.Generator, p: float | None = None) -> np.ndarray:
    """Creates the matrix of connections between neurons.
    Only the "random_connection" type is implemented: each pair is connected with probability p
    and no neuron connects to itself. networkTopology is not used in this type"""
    # Connection map ===
    if connectionType == "random_connection":
        if p==None: raise ValueError("Probability p of random_connection not specified")
        if p==0: # with no synapses there is no need to spend random numbers
            return np.zeros((N_neurons, N_neurons), dtype=bool)

        adjacency = generator.random((N_neurons, N_neurons)) < p
        np.fill_diagonal(adjacency, False)
        return adjacency
    else:
        raise NotImplementedError
    

def timed(func):
    """Measures the execution time of a function"""
    def wrapper(*args) -> tuple:
        """Returns the result of the function and its execution time"""
        t_start = time.time()
        result = func(*args)
        return result, time.time() - t_start
    return wrapper


# --- NETWORK ANALYSIS ---

def orderParameter(ts: np.ndarray, spikes: np.ndarray, t_begin: float, step_ms: float = 1.0) -> tuple[np.ndarray, np.ndarray]: # ts is 1D, spikes is 2D
    ''' The parameter R, which is bounded to [0, 1],
    captures the synchronization state of the network.
    1 if all the neurons fire at the same time, 0
    if they are totally decoupled.
    
    To compute it, we take the firing instants
    of a neuron, for an instant t we take the previous
    and next spike, and with them we compute the phase psi
    of the neuron, we do the same for all of them at different instants
    of time and obtain R(t)

    The instants go from t_begin to the end every step_ms.
    If at any of them a neuron has no phase it is skipped.
    Returns two arrays: the computed instants and the value of R at each one'''

    # first I get the times of the neurons that fired. spikes (steps, neurons)
    N = spikes.shape[1] # N_neurons
    times_R = [] # instants at which R could be computed
    R_t = [] # value of R at each one

    times_neurons = [] # firing times of each neuron
    for i in range(0, N):
        times_neurons.append(ts[spikes[:, i]])

    for t in np.arange(t_begin, ts[-1], step_ms): # loop over the instants t
        psis = []
        for i in range(0, N):
            times = times_neurons[i] # times at which neuron i fires

            # get the last firing instant and the next one for a given t
            previous = times[times<t]
            following = times[times>=t]
            if len(previous) == 0 or len(following) == 0:
                break # this neuron has no phase at t
            t_prev = previous[-1]
            t_next = following[0]
            m = len(previous)-1 # index of the spike
            psi = 2*np.pi*(m+(t-t_prev)/(t_next-t_prev))
            psis.append(psi)

        if len(psis) < N:
            continue # some neuron without phase: skip this t
        R = np.abs(sum(np.exp(1j*np.array(psis))))/N
        times_R.append(t)
        R_t.append(R)

    return np.array(times_R), np.array(R_t)


def runSimulations(simulation_parameters: list) -> list[Path]: 
    ''' Runs several simulations in series, freeing memory between them. Saves the paths
    of the npz files in a file npz_names.txt. If that file already exists nothing is simulated
    and its paths are returned. If the parameters are changed it has to be deleted first
    It takes as input a list with the parameters of all the simulations, for example:
    
    simulation_parameters = [
    [[1]], # topologies
    ["random_connection"], # connection types
    [1], # p_connection
    [0.01], # dt
    [1000], # t_final
    [[("base", 1000)]], # signals
    [False], # vary_parameters
    [False], # stdp
    [exp_path], # save path
    [1000], # batch_size
    [False], # show_info
    [True], # save_vs
    [True], # save_ws
    [0], # gamma
    [17] # optional seed
    ]
    Returns a list with the paths to each of the .npz files'''
    
    from scripts.simulation import Simulation # imported here because otherwise it gave a circular import error

    print(' --- RUNNING runSimulations --- ')
    exp_path = Path(simulation_parameters[8][0]) # a set of simulations will belong to a single experiment
    npz_list_name = 'npz_names.txt'
    npz_list_path=Path(exp_path)/npz_list_name

    n_simulations = len(simulation_parameters[0])
    for p in simulation_parameters:
        if len(p) != n_simulations:
            raise ValueError("Check simulation_parameters. There are simulations with missing parameters!")
    
    # by default 17 is used as the seed
    seeds = simulation_parameters[14] if len(simulation_parameters) > 14 else [17]*n_simulations

    if not os.path.exists(npz_list_path):
        logging.getLogger('simulation').setLevel(logging.WARNING) # do not flood the console
        npz_names = []
        for i in range(0, len(simulation_parameters[0])):
                sim = Simulation(
                        topology=simulation_parameters[0][i],
                        connectionType=simulation_parameters[1][i],
                        p_connection=simulation_parameters[2][i],
                        dt=simulation_parameters[3][i],
                        t_final=simulation_parameters[4][i],
                        signals=simulation_parameters[5][i],
                        vary_parameters=simulation_parameters[6][i],
                        stdp=simulation_parameters[7][i],
                        path=simulation_parameters[8][i],
                        batch_size=simulation_parameters[9][i],
                        show_info=simulation_parameters[10][i],
                        save_vs=simulation_parameters[11][i],
                        save_ws=simulation_parameters[12][i],
                        gamma=simulation_parameters[13][i],
                        seed=seeds[i]
                    )
                sim.runSimulation()
                npz_names.append(sim.simulation_name)
                del sim # free memory before launching the next simulation
                logger.info(f"Progress: simulation {i+1}/{n_simulations} ({100*((i+1)/n_simulations):.1f} %)")
        logging.getLogger('simulation').setLevel(logging.INFO)

        file_paths = []
        with open(npz_list_path, 'w') as a:
            for n in npz_names:
                file_path=exp_path/f'{n}.npz'
                file_paths.append(Path(file_path))
                a.write(str(file_path)+'\n')

        return file_paths
    
    else:
        file_paths = []
        with open(npz_list_path, 'r') as a:
            for line in a:
                file_paths.append(Path(line.strip()))

        return file_paths

