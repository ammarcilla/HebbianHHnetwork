"""Preparation and launch of a simulation.

The Simulation class initializes the network, the neurons and the synapses, runs
the loop of computation.py and merges the generated batches into a single npz file.
"""
import numpy as np
import pint as pt
import os, shutil
from pathlib import Path
from datetime import datetime
import logging

import scripts.parameters as params
from scripts.utils import createBinaryMap
from scripts.computation import runLoop, f_m0, f_n0, f_h0


logger = logging.getLogger('simulation')
logging.basicConfig(level=logging.INFO, format="%(asctime)s:%(name)s:%(levelname)s: %(message)s", datefmt="%H:%M:%S")



# PARAMETER DEFINITION AND RANGES ============================================================
class Simulation:
    """A simulation of the Hodgkin-Huxley neuron network.

    When created, it initializes the connections, the neurons and the synapses with their parameters.
    With runSimulation() it is run and the results are saved in an npz file in path.
    Each object has its own random generator with the given seed"""
    def __init__(self,
                 # network ------------------------------
                 topology: list,
                 connectionType: str,
                 p_connection: float,
                 # time ---------------------------
                 dt: float,
                 t_final: float,
                 # input --------------------------
                 signals: list,
                 # model ---------------------------
                 vary_parameters: bool,
                 stdp: bool,
                 # saving -------------------------
                 path: str, # path of the generated data
                 batch_size: int,
                 show_info: bool, # shows information about the simulation on initialization
                 # optional -----------------------
                 save_vs: bool = True, # vs and ws are the matrices that take up the most space to save and we do not always need both
                 save_ws: bool = True, # by default I save w_medio/step but not every w
                 gamma: float = 0, # intensity of the external perturbation
                 seed: int = 17) -> None:
        """Initializes the parameters and variables of the simulation"""

        # the date names the simulation
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.simulation_name = f'Simulation_{self.timestamp}'

        # GENERATOR AND ARGUMENTS ======================================================
        self.seed = seed
        self.generator = np.random.default_rng(seed)

        self.topology = topology
        self.connectionType = connectionType
        self.p_connection = p_connection
        self.dt = dt
        self.t_final = t_final
        self.vary_parameters = vary_parameters
        self.stdp = stdp
        self.gamma = float(gamma)
        self.save_vs = save_vs
        self.save_ws = save_ws
        self.n_steps = int(t_final/dt)

        # NETWORK =========================================================================
        self.N_neurons = sum(topology)
        self.N_layers = len(topology)
        self.N_neurons_input = topology[0] # the input neurons are always all those of the first layer

        self.neurons_pre, self.neurons_post = self.buildSynapses() # sizes N-synapses
        self.N_synapses = len(self.neurons_pre)
        self.omega = self.N_neurons # I tried the mean degree but it moves away from the paper

        # INPUT =====================================================================
        logger.info(f"Initializing Simulation_{self.timestamp}")
        self.i_base = self.generator.uniform(params.i_base_min.magnitude, params.i_base_max.magnitude, size=self.N_neurons)
        self.pulse_t = np.zeros(self.N_neurons) # ms of pulse of the external perturbations

        self.signals = signals # list of tuples ("signal_name": duration)
        self.signals_names = []
        self.signals_t = []

        signal_ids = { # I cannot pass str to njit if I want to use numba
            "base": 0, # applies i_base
            "noise": 1,
            "A": 2,
            "B": 3,
            "C": 4,
            "A_incomplete": 5,
            "B_incomplete": 6,
            "C_incomplete": 7,
            "silence": 8}

        for name, t in signals:
            self.signals_names.append(signal_ids[name])
            self.signals_t.append(t)

        if sum(self.signals_t) != self.t_final:
            raise ValueError(f'The specified signals do not cover the interval [0, t_final] = [0, {self.t_final}] ms.')
        self.signals_names = np.asarray(self.signals_names, dtype=int)
        self.signals_t = np.asarray(self.signals_t, dtype=float)

        # NEURONS ====================================================================
        # variables integrated by euler
        self.v_membrane = self.generator.uniform(params.v0_min.magnitude, params.v0_max.magnitude, size=self.N_neurons) # random init because the t_finales are short and they take a long time to converge to a state
        self.m_membrane = f_m0(self.v_membrane) # arrays already initialized at their t=0 value
        self.n_membrane = f_n0(self.v_membrane)
        self.h_membrane = f_h0(self.v_membrane)

        # dynamic variables
        self.i_syn = np.zeros(shape=(self.N_neurons,), dtype=float)
        self.spikes_neuron = np.zeros(shape=(self.N_neurons,), dtype=bool)
        # we do not initialize with 0 or empty because there may be leftover previous values and the neurons did not fire there
        self.t_spikes = np.full(shape=(self.N_neurons,), fill_value=-np.inf, dtype=float)

        # fixed parameters
        self.g_na = self.initParameter(params.g_na)
        self.g_k = self.initParameter(params.g_k)
        self.g_l = self.initParameter(params.g_l)
        self.E_na = self.initParameter(params.E_na)
        self.E_k = self.initParameter(params.E_k)
        self.E_l = self.initParameter(params.E_l)
        self.C_m = self.initParameter(params.C_m)
        self.v_threshold = self.initParameter(params.v_threshold)

        # SYNAPSES ====================================================================
        # dynamic variables
        self.w_synapse = self.generator.normal(params.w_mean.magnitude, params.w_sigma.magnitude, size=self.N_synapses)
        self.s = np.zeros(self.N_neurons, dtype=float)

        # fixed parameters and STDP
        self.E_syn = self.initParameter(params.E_syn, size=self.N_synapses)
        self.tau_plus = self.initParameter(params.tau_plus, size=self.N_synapses)
        self.tau_minus = self.initParameter(params.tau_minus, size=self.N_synapses)

        if self.stdp:
            self.A_plus = self.initParameter(params.A_plus, size=self.N_synapses)
            self.A_minus = self.initParameter(params.A_minus, size=self.N_synapses)
        else:
            self.A_plus = self.A_minus = self.initParameter(0.0, size=self.N_synapses)

        # DATA SAVING ===========================================================
        self.path = path
        self.batch_size = batch_size
        self.f_save = 1 # I had to set it to 1 because otherwise neuron spikes were lost.
        

        # INFORMATION =================================================================
        if show_info:
            print(55*"-", "\n", f"SIMULATION {self.timestamp}")
            print("-"*55)
            print(f"{'Parameter':<30} | Value")
            print("-"*55)

            print(f"{'Topology':<30} | {self.topology}")
            print(f"{'Connection type':<30} | {self.connectionType}")
            print(f"{'Connection probability':<30} | {self.p_connection}")
            print(f"{'Number of neurons':<30} | {self.N_neurons}")
            print(f"{'Number of synapses':<30} | {self.N_synapses}")
            print(f"{'omega':<30} | {round(self.omega, 2)}")
            print(f"{'STDP':<30} | {self.stdp}")
            print(f"{'gamma':<30} | {self.gamma}")
            print(f"{'Time step':<30} | {self.dt}")
            print(f"{'Total time':<30} | {self.t_final}")
            print(f"{'Signals':<30} | {[s[0] for s in self.signals]}")
            print(f"{'Signal durations':<30} | {self.signals_t.tolist()}")

            print("-"*55)

    def initParameter(self, value: float, size: int = None, deviation_fraction: float = 0.01) -> np.ndarray:
        ''' Initializes the parameter arrays. If value is a pint object like those in parameters.py,
        its units are removed and it is converted to float. It can also add variation to the array of the parameter
        generated so that not all the neurons have exactly the same value.'''

        if isinstance(value, pt.Quantity):
            value = float(value.magnitude)

        if size is None:
            size = self.N_neurons
        parameter = np.full(size, value)

        if self.vary_parameters:
            parameter *= 1+deviation_fraction*self.generator.uniform(-1, 1, size)
        return parameter
    
    def buildSynapses(self) -> tuple:
        ''' Creates sparse vectors from the binary map (N_neurons, N_neurons)
        Returns two arrays with the pre neuron and the post neuron connected in each synapse.

        Example: Neuron 1 is connected to 6, 2 to 9 and 3 to 4.
            pre: [1, 2, 3]
            post: [6, 9, 4]
        '''

        binary_map = createBinaryMap(connectionType=self.connectionType,
                                N_neurons=self.N_neurons,
                                networkTopology=self.topology, 
                                generator=self.generator,
                                p=self.p_connection)

        neurons_pre, neurons_post = np.where(binary_map==True) # gives me the coordinates (row, column) of where there is a True
        return neurons_pre, neurons_post # both with size N_synapses

    def initStorage(self) -> str:
        ''' Creates the temporary folder path/temp_fecha where the generated
            data batches will be saved and returns its path.
            Each simulation has its own so that its batches are not mixed with those
            of a previous run that failed'''

        temp_path = os.path.join(self.path, f"temp_{self.timestamp}") # here we save the generated batches

        os.makedirs(temp_path, exist_ok=True)
        return temp_path

    def endStorage(self, t_exe: float) -> None:
        ''' Merges the generated batches into a single npz file together with
        the selection of parameters that gave rise to the simulation.
        The batches are stored in a temporary folder that is deleted
        after merging.'''

        logger.info('Merging generated batches')
        temp = Path(os.path.join(self.path, f"temp_{self.timestamp}"))
        files = sorted(temp.glob("batch_*.npz"))
        data = [np.load(f) for f in files]
        
        file_name = f"Simulation_{self.timestamp}.npz"
        file_path = os.path.join(self.path, file_name)

        np.savez_compressed(
            file_path,

            # data generated in the simulation
            vs=np.concatenate([d["vs"] for d in data], axis=0),
            spikes=np.concatenate([d["spikes"] for d in data], axis=0),
            ws=np.concatenate([d["ws"] for d in data], axis=0),
            wm=np.concatenate([d["wm"] for d in data], axis=0),
            ts = np.concatenate([d["ts"] for d in data], axis=0),

            # parameters that gave rise to the simulation
            topology=self.topology,
            N_neurons=self.N_neurons,
            neurons_pre=self.neurons_pre, # I need them to rebuild ws 2x2
            neurons_post=self.neurons_post,
            connectionType=self.connectionType,
            dt=self.dt,
            t_final=self.t_final,
            vary_parameters=self.vary_parameters,
            signals=self.signals,
            f_save=self.f_save,
            batch_size=self.batch_size,
            seed=self.seed,
            t_exe=t_exe)

        for item in data: 
            item.close()

        shutil.rmtree(temp)
        logger.info(f'Batches merged into file: {file_name}')


    def runSimulation(self) -> None:
        ''' Runs the simulation from start to finish by calling runLoop from computation.py. 
        When it finishes, it merges the batches by calling endStorage'''

        logger.info(f"START of Simulation_{self.timestamp}")
        # group the variables in tuples to pass them to runLoop
        # general parameters
        general = (
            self.dt,
            self.n_steps,
            self.N_synapses,
            self.N_neurons,
            self.N_neurons_input,
            self.omega)

        # signals
        signal_params = (
            self.signals_names,
            self.signals_t,
            self.i_base,
            self.gamma,
            self.pulse_t,
            self.generator)

        # neurons, variables and parameters
        neurons = (
            self.neurons_pre,
            self.neurons_post,
            self.v_membrane,
            self.m_membrane,
            self.n_membrane,
            self.h_membrane,
            self.v_threshold,
            self.spikes_neuron,
            self.t_spikes,
            self.g_na,
            self.g_k,
            self.g_l,
            self.E_na,
            self.E_k,
            self.E_l,
            self.C_m)

        # synapses, variables and parameters
        synapses = (
            self.w_synapse,
            self.i_syn,
            self.E_syn,
            self.s,
            self.tau_plus,
            self.tau_minus,
            self.A_plus,
            self.A_minus)
        
        temp_path = self.initStorage() 
        saving = (self.batch_size, 
                    self.f_save, 
                    temp_path, 
                    self.save_vs, 
                    self.save_ws)
        
        _, t_exe = runLoop(saving, general, signal_params, neurons, synapses)
        self.endStorage(t_exe)
        logger.info(f"END of Simulation_{self.timestamp} in {round(t_exe/60, 3)} minutes.\n" + "-"*55 + 3*"\n")