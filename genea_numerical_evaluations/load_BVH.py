#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 24 21:31:05 2023

@author: walidajalil
"""
import sys
sys.path.append("/Users/walidajalil/PyMO")

import bvh
#import bvhio
import numpy as np

#genea_data_PATH = "/Users/walidajalil/genea_numerical_evaluations/data/trn/bvh/trn_2022_v1_171.bvh"
genea_data_PATH = "/Users/walidajalil/Downloads/beat_genea/1/1_wayne_0_1_1_genea.bvh"  #ACTUALLY BEAT_GENEA PATH
# Parse the BVH file
with open(genea_data_PATH) as f:
    bvh_data = bvh.Bvh(f.read())

# Get the motion data as a numpy array
motion_data = np.array(bvh_data.frames)

print(f"Number of joints: {len(bvh_data.get_joints_names())}")
#root = bvhio.readAsHierarchy('Training_data/Motion/Recording_001.bvh')
#root.printTree()

#[str(item) for item in bvh_data.root]

#trinity1_genea_PATH = "/Users/walidajalil/desktop/Master's Thesis/Git Repos/genea_numerical_evaluations/data/Trinity/trinityspeechgesture.scss.tcd.ie/data/Trinity Speech-Gesture I/GENEA_Challenge_2020_data_release/Training_data/Motion/Recording_001.bvh"
# Parse the BVH file
#with open(trinity1_genea_PATH) as f:
    #bvh_data_genea = bvh.Bvh(f.read())
    
#motion_data_genea = np.array(bvh_data_genea.frames)

#bvh_data.get_joints_names()

#bvh_data_genea.get_joints_names()

target_joints = ['p_r_scap', 'p_l_scap', 'body_world', 'b_root', 'b_l_upleg', 'b_l_leg', 'b_r_upleg', 'b_r_leg', 'b_spine0', 'b_spine1', 'b_spine2', 'b_spine3', 'b_l_shoulder', 'b_l_arm', 'b_l_arm_twist', 'b_l_forearm', 'b_l_wrist_twist', 'b_l_wrist', 'b_l_pinky1', 'b_l_pinky2', 'b_l_pinky3', 'b_l_ring1', 'b_l_ring2', 'b_l_ring3', 'b_l_middle1', 'b_l_middle2', 'b_l_middle3', 'b_l_index1', 'b_l_index2', 'b_l_index3', 'b_l_thumb0', 'b_l_thumb1', 'b_l_thumb2', 'b_l_thumb3', 'b_r_shoulder', 'b_r_arm', 'b_r_arm_twist', 'b_r_forearm', 'b_r_wrist_twist', 'b_r_wrist', 'b_r_thumb0', 'b_r_thumb1', 'b_r_thumb2', 'b_r_thumb3', 'b_r_pinky1', 'b_r_pinky2', 'b_r_pinky3', 'b_r_middle1', 'b_r_middle2', 'b_r_middle3', 'b_r_ring1', 'b_r_ring2', 'b_r_ring3', 'b_r_index1', 'b_r_index2', 'b_r_index3', 'b_neck0', 'b_head']
# #=============================================================================
from pymo.parsers import BVHParser
import pymo.viz_tools

parser = BVHParser()
parsed_data = parser.parse(genea_data_PATH)
pymo.viz_tools.print_skel(parsed_data)


from pymo.preprocessing import *
from sklearn.pipeline import Pipeline

mp = MocapParameterizer('position')
positions = mp.fit_transform([parsed_data])



pymo.viz_tools.draw_stickfigure(positions[0], frame=800)
# #=============================================================================


# python bvh2npy.py --bvh_dir "/Users/walidajalil/genea_numerical_evaluations/data/trn/bvh/" --dest_dir "/Users/walidajalil/genea_numerical_evaluations/data/trn/extracted_motion_features"