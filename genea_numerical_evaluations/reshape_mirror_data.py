#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  1 01:42:46 2023

@author: walidajalil
"""

import glob
import os
import sys
from argparse import ArgumentParser
import joblib as jl
import numpy as np





def reshape(npy_dir, files, dest_dir, mirror=False):
    arrays = []
    i = 0
    for file in files:
        file_name = file.split("/")[-1]
        if mirror:
            print("\nReshaping & creating a mirror for following file:")
            print(file_name,"\n")
        else:
            print("\nReshaping following file:")
            print(file_name,"\n")
            
        ff = np.load(file)
        print("From Shape: ", ff.shape)
        reshaped = ff.reshape(ff.shape[0], ff.shape[1] // 3, 3)
        print("To Shape: ", reshaped.shape)
        #np.save(dest_dir+"/"+file_name, reshaped)
        slices = []
        n_frames = reshaped.shape[0]
        window = 390
        step = 195
        
        for start in range(0, n_frames - window + 1, step):
            end = start + window
            slices.append(reshaped[start:end, :, :])
        final_data = np.stack(slices, axis=0)
        #np.save(dest_dir+"/"+file_name[:-4]+"_sliced.npy", final_data)
        
        
        if mirror:
            reshaped[:,:,0] = -reshaped[:,:,0]
            #np.save(dest_dir+"/"+file_name[:-4]+"_mirrored.npy", reshaped)
            
            slices = []
            n_frames = reshaped.shape[0]
            window = 390
            step = 195
            
            for start in range(0, n_frames - window + 1, step):
                end = start + window
                slices.append(reshaped[start:end, :, :])
            final_data_mirrored = np.stack(slices, axis=0)
            #np.save(dest_dir+"/"+file_name[:-4]+"_mirrored_sliced.npy", final_data)
            combined_sequences = np.concatenate((final_data, final_data_mirrored), axis=0)
            arrays.append(combined_sequences)
        
    final_array = np.concatenate(arrays, axis=0)
            
    np.save(dest_dir+"/"+"val_data.npy", final_array)
            
            
        
    return None

if __name__ == '__main__':

    # Setup parameter parser
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--npy_dir', '-orig', required=True,
                                   help="Path where original motion files (in .npy format) are stored")
    parser.add_argument('--dest_dir', '-dest', required=True,
                                   help="Path where extracted motion features will be stored")

    params = parser.parse_args()

    files = []
    # Go over all .npy files
    files = sorted([f for f in glob.iglob(params.npy_dir+'/*.npy')])

    reshape(params.npy_dir, files, params.dest_dir, mirror=True)
    print("\nFinished preprocessing.")
    
    