#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  1 06:13:32 2023

@author: walidajalil
"""

import os
import numpy as np

# Initialize variables
global_min = float('inf')
global_min_file = ""
global_min_index = None

# List all files in the directory
directory = "/Users/walidajalil/genea_numerical_evaluations/data/trn/extracted_motion_features_fullbody/"
all_files = os.listdir(directory)

# Filter out .npy files
npy_files = [f for f in all_files if f.endswith('.npy')]

# Loop through each .npy file
for npy_file in npy_files:
    # Load the 2D array from the file
    arr = np.load(os.path.join(directory, npy_file))
    
    # Find the min value and its index in the array
    local_min = np.amin(arr)
    local_min_index = np.unravel_index(np.argmin(arr), arr.shape)
    
    # Update global min if needed
    if local_min < global_min:
        global_min = local_min
        global_min_file = npy_file
        global_min_index = local_min_index

# Print the results
print(f"Global min value: {global_min}")
print(f"Found in file: {global_min_file}")
print(f"Index in array: {global_min_index}")
