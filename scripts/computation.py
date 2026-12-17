"""Numerical core of the simulation, compiled with Numba.

Contains the Hodgkin-Huxley equations, the input signals, the integration step
(explicit Euler and STDP) and the loop that saves the data in batches. Only the
disk saving runs in plain, non-compiled Python.
"""
import numpy as np
import os
from scripts.utils import timed
from numba import njit

# FUNCTIONS ============================================================
    # alpha and beta parameters
@njit(cache=True)
def f_an(v: np.ndarray) -> np.ndarray:
    """Alpha rate of variable n"""
    return 0.01*((10-v)/(np.exp((10-v)/10)-1))
@njit(cache=True)
def f_bn(v: np.ndarray) -> np.ndarray:
    """Beta rate of variable n"""
    return 0.125*np.exp(-v/80)

@njit(cache=True)
def f_am(v: np.ndarray) -> np.ndarray:
    """Alpha rate of variable m"""
    return 0.1*((25-v)/(np.exp((25-v)/10)-1))
@njit(cache=True)
def f_bm(v: np.ndarray) -> np.ndarray:
    """Beta rate of variable m"""
    return 4*np.exp(-v/18)

@njit(cache=True)
def f_ah(v: np.ndarray) -> np.ndarray:
    """Alpha rate of variable h"""
    return 0.07*np.exp(-v/20)
@njit(cache=True)
def f_bh(v: np.ndarray) -> np.ndarray:
    """Beta rate of variable h"""
    return (np.exp((30-v)/10)+1)**-1

    # initialization of m n h
@njit(cache=True)
def f_m0(v0: np.ndarray) -> np.ndarray:
    """Initial value of variable m"""
    return f_am(v0)/(f_am(v0)+f_bm(v0))
@njit(cache=True)
def f_h0(v0: np.ndarray) -> np.ndarray:
    """Initial value of variable h"""
    return f_ah(v0)/(f_ah(v0)+f_bh(v0))
@njit(cache=True)
def f_n0(v0: np.ndarray) -> np.ndarray:
    """Initial value of variable n"""
    return f_an(v0)/(f_an(v0)+f_bn(v0))

    # channel currents
@njit(cache=True)
def f_I_na(v: np.ndarray, m: np.ndarray, h: np.ndarray, g_na: np.ndarray, E_na: np.ndarray) -> np.ndarray:
    """Sodium channel current"""
    return g_na*m**3*h*(v-E_na)
@njit(cache=True)
def f_I_k(v: np.ndarray, n: np.ndarray, g_k: np.ndarray, E_k: np.ndarray) -> np.ndarray:
    """Potassium channel current"""
    return g_k*n**4*(v-E_k)
@njit(cache=True)
def f_I_l(v: np.ndarray, g_l: np.ndarray, E_l: np.ndarray) -> np.ndarray:
    """Leak current"""
    return g_l*(v-E_l)
@njit(cache=True)
def f_I_syn(w: np.ndarray, s: np.ndarray, v_post: np.ndarray, E_syn: np.ndarray) -> np.ndarray:
    """Synaptic current"""
    return w*s*(v_post-E_syn)

    # HH system
@njit(cache=True)
def f_dvdt(i_input: np.ndarray, I_na: np.ndarray, I_k: np.ndarray, I_l: np.ndarray, I_syn: np.ndarray, C_m: np.ndarray) -> np.ndarray:
    """Derivative of the membrane potential"""
    return (i_input-I_na-I_k-I_l-I_syn)/C_m
@njit(cache=True)
def f_dmdt(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Derivative of variable m"""
    return f_am(v)*(1-m)-f_bm(v)*m
@njit(cache=True)
def f_dhdt(v: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Derivative of variable h"""
    return f_ah(v)*(1-h)-f_bh(v)*h
@njit(cache=True)
def f_dndt(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Derivative of variable n"""
    return f_an(v)*(1-n)-f_bn(v)*n


# INPUT SIGNAL ======================================================
@njit(cache=True)
def setSignal(N_neurons: int, signalType: int, i_base: np.ndarray) -> np.ndarray:
    """Sets the current input that the network receives:
    
    - signalType == 0: generates a constant current that is applied to all the neurons
    - signalType == 1: generates noise for all the neurons
    - signalType == 2, 3, 4: Signals A B C for the memory experiment. Each one turns on a third of the network
    - signalType == 5, 6, 7: Incomplete signals A B C for the memory experiment. They only turn on half of their third
    - signalType == 8: The network receives no external current input"""

    if signalType == 0: # constant current
        return i_base.copy()

    if signalType == 1: # noise
        return np.random.uniform(-1, 1, N_neurons)

    if signalType in (2, 3, 4): # turns on a third of the network, signals A B C
        third = N_neurons//3
        start = (signalType-2)*third
        stop = start+third

        i_input = np.zeros(N_neurons)
        i_input[start:stop] = i_base[start:stop]
        return i_input

    if signalType in (5, 6, 7): # incomplete
        third = N_neurons//3
        start = (signalType-5)*third # this gives 0, 1, 2 (the 3 zones)
        stop = start+third//2 # to send the signal to half of the neurons

        i_input = np.zeros(N_neurons)
        i_input[start:stop] = i_base[start:stop]
        return i_input

    if signalType== 8: # silence
        return np.zeros(N_neurons)
    else:
        raise NotImplementedError


@njit(cache=True)
def step(t: float, general: tuple, signal_params: tuple, neurons: tuple, synapses: tuple) -> tuple:
    ''' Advances the whole simulation one step: current input, neurons, synapses and STDP.
    Returns the membrane potentials, the neurons that fired, the weights and the instant t.
    It is called by runBatch until the batch is complete. runBatch is called by runLoop to fill each of the batches'''

    (dt, n_steps, N_synapses, N_neurons, N_neurons_input, omega) = general
    (signals_names, signals_t, i_base, gamma, pulse_t, generator) = signal_params
    (neurons_pre, neurons_post, v_membrane, m_membrane, n_membrane, h_membrane, 
     v_threshold, spikes_neuron, t_spikes, 
     g_na, g_k, g_l, E_na, E_k, E_l, C_m) = neurons
    (w_synapse, i_syn, E_syn, s, tau_plus, tau_minus, A_plus, A_minus) = synapses
    
    # the signal now has to be given to the network according to t
    t_accumulated_intervals = 0
    for i, elapsed in enumerate(signals_t):
        t_accumulated_intervals += elapsed

        if t<t_accumulated_intervals:
            index = i
            break
    
    signal = signals_names[index]


    # 0- clear the values of the previous step
    i_syn[:] = 0 # size N_neurons
    spikes_neuron[:] = False # reset all the spikes to zero again

    # normalize the weights with the omega factor. V_pre controls s_pre. neurons_pre/post have N_synapses elements
    I_syn_full = f_I_syn(w_synapse/omega, s[neurons_pre], v_membrane[neurons_post], E_syn) # but this has size N_synapses
    # group and add the partial currents that each neuron receives
    for i in range(N_synapses):
        position = neurons_post[i]
        i_syn[position] += I_syn_full[i]

    i_input = setSignal(N_neurons, signal, i_base)

    # add an external perturbation of 1 ms every 14 ms
    pulse_prob = dt/14 # ms between perturbations
    if gamma>0 and signal not in (5, 6, 7): # in the memory experiment gamma has to be removed because the randomness drowns the memory
        for i in range(N_neurons):
            if pulse_t[i]>0: # there is still time left to perturb. we perturb and reduce the time that remains.
                i_input[i] += gamma
                pulse_t[i] -= dt
            
            elif generator.random()< pulse_prob:
                pulse_t[i] = 1 # ms of perturbation per neuron

    # 1- advance the neurons one Euler step
    v_membrane_last = v_membrane.copy()

    I_na = f_I_na(v_membrane_last, m_membrane, h_membrane, g_na, E_na)
    I_k = f_I_k(v_membrane_last, n_membrane, g_k, E_k)
    I_l = f_I_l(v_membrane_last, g_l, E_l)

    v_membrane += dt*f_dvdt(i_input, I_na, I_k, I_l, i_syn, C_m)
    m_membrane += dt*f_dmdt(v_membrane_last, m_membrane)
    n_membrane += dt*f_dndt(v_membrane_last, n_membrane)
    h_membrane += dt*f_dhdt(v_membrane_last, h_membrane)
    s += dt*(5*(1-s)/(1+np.exp(-(v_membrane_last-62)/8))-s)

    # detect the spikes
    spikes_neuron[:] = (v_membrane > v_threshold) & (v_membrane_last < v_threshold) # size N_neurons
    t_spikes[spikes_neuron] = t # size N_neurons

    # 2- STDP: if any neuron has fired, update the weights of its synapses
    if spikes_neuron.sum()>0:
        pre_fires = spikes_neuron[neurons_pre] # size N_synapses
        post_fires = spikes_neuron[neurons_post] # size N_synapses

        # pre first positive, post first negative
        delta_t = t_spikes[neurons_post]-t_spikes[neurons_pre]# size N_synapses

        potentiate = post_fires & (delta_t>=0) # the post has just fired and the pre fired before, size N_synapses
        depress = pre_fires & (delta_t<0) # the pre has just fired and the post fired before, size N_synapses

        if signal not in (5, 6, 7): # while measuring the memory forgetting I have to switch off stdp
            w_synapse[potentiate] += A_plus[potentiate]*np.exp(-delta_t[potentiate]/tau_plus[potentiate])
            w_synapse[depress] -= A_minus[depress]*np.exp(delta_t[depress]/tau_minus[depress])
            w_synapse[depress] = np.maximum(w_synapse[depress], 0)

    return v_membrane, spikes_neuron, w_synapse, t


@njit(cache=True)
def runBatch(i: int, n_steps: int, batch_size: int, f_save: int, t: float, general: tuple, signal_params: tuple, neurons: tuple, synapses: tuple, vs: np.ndarray, spikes: np.ndarray, ws: np.ndarray, wm: np.ndarray, ts: np.ndarray) -> tuple:
    ''' Runs the function step as many times as needed to fill a batch or until the simulation ends.
    It is called by runLoop between batch saves (non-compiled Python) to run the simulation in compiled pieces.
    Returns the step i of n_steps at which we stopped at the end of the batch, the row where the batch ended and the instant t at which the batch ended'''

    dt = general[0]
    row = 0
    while i<n_steps and row<batch_size: # until the batch is filled or the steps run out

        v_membrane, spikes_neuron, w_synapse, t_ = step(t, general, signal_params, neurons, synapses)

        if i % f_save == 0:

            if vs.shape[1]>0:
                vs[row] = v_membrane
            spikes[row] = spikes_neuron

            if ws.shape[1]> 0:
                ws[row] = w_synapse

            ts[row] = t_
            wm[row] = w_synapse.mean()

            row += 1

        t += dt
        i += 1

    return i, row, t


@timed
def runLoop(saving: tuple, general: tuple, signal_params: tuple, neurons: tuple, synapses: tuple) -> None:
    ''' Calls runBatch for each of the batches and saves the data generated in each batch as an npz file in a temporary path.
    From simulation.py, it is called by runSimulation to run an initialized simulation'''

    batch_size, f_save, temp_path, save_vs, save_w = saving
    dt, n_steps, N_synapses, N_neurons, N_neurons_input, omega = general

    vs = np.empty((batch_size, N_neurons if save_vs else 0), dtype=np.float64)
    spikes = np.empty((batch_size, N_neurons), dtype=np.bool_)
    ws = np.empty((batch_size, N_synapses if save_w else 0), dtype=np.float64)
    wm = np.empty((batch_size,), dtype=np.float64)
    ts = np.empty((batch_size,), dtype=np.float64)

    t = 0
    i = 0
    n_batch = 0 
    while i <n_steps:
        i, row, t = runBatch(i, n_steps, batch_size, f_save, t,
                              general, signal_params, neurons, synapses, vs, spikes, ws, wm, ts)

        if row>0:
            # save the values I have filled in the batch
            np.savez_compressed(os.path.join(temp_path, f"batch_{n_batch:06d}.npz"),
                vs=vs[:row],
                spikes=spikes[:row],
                ws=ws[:row],
                wm=wm[:row],
                ts=ts[:row])

            n_batch += 1

        print(f"\rSimulation progress: {100*(i/n_steps):5.1f} %", end="", flush=True)
    print("\r" + " "*60 + "\r", end="", flush=True)

