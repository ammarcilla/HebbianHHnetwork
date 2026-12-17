"""Runs all the experiments of the project in series.

Usage: python main.py
"""
import importlib

experiments = [
    '0_single_neuron',
    '1_R_connections',
    '2_R_p_sweep',
    '3_wm_p',
    '4_R_p_gamma',
    '5_memory'
]

for exp in experiments: 
    print(f'--- RUNNING: {exp} ---')
    importlib.import_module(f'experiments.{exp}').run()
