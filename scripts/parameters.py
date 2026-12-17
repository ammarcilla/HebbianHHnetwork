"""
Biological parameters of the HH neurons, the synapses and the STDP update.
"""
import pint

u = pint.UnitRegistry()

UnitsDict = {"time": u.ms,
              "voltage": u.mV,
              "current": u.uA/u.cm**2,
              "conductance": u.mS/u.cm**2,
              "capacitance": u.uF/u.cm**2,
              "frequency": u.Hz}

# initial membrane potential
v0_min = 0*UnitsDict['voltage']
v0_max = 40*UnitsDict['voltage']

# Conductances
g_na = 120*UnitsDict["conductance"]
g_k = 36*UnitsDict["conductance"]
g_l = 0.3*UnitsDict["conductance"]

# Equilibrium V
E_na = 120*UnitsDict["voltage"]
E_k = -12*UnitsDict["voltage"]
E_l = 10.6*UnitsDict["voltage"]

# Capacitance
C_m = 1*UnitsDict["capacitance"]

# Spike detection threshold
v_threshold = 20*UnitsDict["voltage"]

# Synapses
E_syn = 85*UnitsDict["voltage"] # V_r=20 mV absolute + 65
w_mean = 0.1*UnitsDict["conductance"] # the ws are initialized in simulation to take advantage of the generator
w_sigma = 0.02*UnitsDict["conductance"]

# STDP
tau_plus = 1.8*UnitsDict["time"]
tau_minus = 6*UnitsDict["time"]

A_plus = 1e-3
A_minus = 5e-4

# input current i_base
i_base_min = 9*UnitsDict['current']
i_base_max = 10*UnitsDict['current']
