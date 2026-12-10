#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  1 06:07:27 2023

@author: walidajalil
"""

import os
import numpy as np

# Initialize variables
global_max = float('-inf')
global_max_file = ""
global_max_index = None

# List all files in the directory
directory = "/Users/walidajalil/genea_numerical_evaluations/data/trn/extracted_motion_features_fullbody/"
all_files = os.listdir(directory)

# Filter out .npy files
npy_files = [f for f in all_files if f.endswith('.npy')]

# Loop through each .npy file
for npy_file in npy_files:
    # Load the 2D array from the file
    arr = np.load(os.path.join(directory, npy_file))
    
    # Find the max value and its index in the array
    local_max = np.amax(arr)
    local_max_index = np.unravel_index(np.argmax(arr), arr.shape)
    
    # Update global max if needed
    if local_max > global_max:
        global_max = local_max
        global_max_file = npy_file
        global_max_index = local_max_index

# Print the results
print(f"Global max value: {global_max}")
print(f"Found in file: {global_max_file}")
print(f"Index in array: {global_max_index}")
