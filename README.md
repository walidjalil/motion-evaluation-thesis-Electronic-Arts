# Automating the Evaluation of Generated Motion
**Master's Thesis – SEED (Electronic Arts) & KTH Royal Institute of Technology**

Research code from my master's thesis on the automatic evaluation of human-likeness in generated motion using data from the GENEA 2022 and 2023 challenges.

The project investigates self-supervised motion representation learning with hierarchical transformers (Hi-TRS), alternative motion embeddings and distributional similarity metrics for gesture evaluation. The experiments involved single- and multi-GPU training, including gradient accumulation for memory-intensive transformer training.

[Master's thesis (PDF)](https://github.com/walidjalil/selected-ml-projects/blob/main/reports/master-thesis-seed.pdf) | [Selected ML projects](https://github.com/walidjalil/selected-ml-projects)

## Repository structure

| Path | Contents |
| --- | --- |
| `model/`, `loss/`, `dataset/`, `cfg/` | Hi-TRS models, training objectives, dataset loaders and experiment configurations |
| `pretrain_on_NTU.py`, `pretrain_on_NTU_single_gpu.py` | Multi-GPU and single-GPU pre-training scripts |
| `train_on_NTU_AR.py`, `test_on_NTU_AR.py` | Action recognition training and evaluation scripts |
| `GENEA_preprocessing/`, `PyMO_genea_mod/` | Motion data preprocessing |
| `genea_numerical_evaluations/` | Gesture evaluation scripts, including Fréchet Gesture Distance (FGD) |
| `checkpoint/`, `training_log/` | Model checkpoints and training logs |

## Adaptation of Hi-TRS to GENEA motion data

I adapted the original Hi-TRS implementation, developed for NTU-60 skeleton action recognition, for motion representation learning and automatic gesture quality evaluation on GENEA data. The thesis involved changes to the input representation, model outputs, embedding dimensionality, data pipeline and training procedure. Original filenames and configuration layout are retained in this repository.

| Component | Thesis adaptations and experiments |
| --- | --- |
| Input representation | Adapted the dataset loader and hierarchical transformer to 58 joints with 3D coordinates (174 values per frame), including changes to joint-dependent tensor shapes, positional encodings and attention masks. |
| Motion preprocessing | Converted BVH joint rotations to 3D positions using PyMO, segmented motion into overlapping windows (300 frames at 30 fps for 10-second windows), normalized joint coordinates and experimented with mirrored motion augmentation. |
| Representation learning | Used the penultimate representation as a motion embedding rather than an action-class prediction. Evaluated 512-dimensional embeddings and modified the final projection for 128-dimensional embeddings. |
| Downstream prediction | Fine-tuned the pre-trained model for Mean Opinion Score (MOS) regression by replacing the classification output with a continuous scalar prediction. |
| Temporal modelling | Experimented with different motion window sizes and dynamic temporal masking to handle variation in sequence length. |
| Training | Used single- and multi-GPU training (PyTorch `DataParallel` in the archived multi-GPU script), gradient accumulation and memory-conscious training configurations. |
| Evaluation | Compared learned motion embeddings using Fréchet Gesture Distance (FGD) and RBF and polynomial kernel distances, and evaluated agreement with human ratings. |

See Sections 2.7–2.8 and Chapter 3 of the thesis for the full methodology. The table summarizes the work documented in the thesis; the archived code does not necessarily contain every experimental variant, particularly the reduced-dimensional projection and MOS regression variants.

### Training setup for the modified code

The thesis experiments used Python 3.9.13, PyTorch 1.13 and PyYAML 5.3.1. The thesis documents training on an NVIDIA A100 SXM (80 GB VRAM), with peak memory usage of 76 GB for Hi-TRS.

The dataset loader retains the NTU directory naming convention. With the supplied `label_num: 60` and `benchmark: xsub` settings, it expects `train_single_person.npy`, `val_single_person.npy`, `train_fnum_single_person.pkl` and `val_fnum_single_person.pkl` in `data/NTU_60/xsub/`. Motion arrays must contain 58 joints with 3 coordinates per joint. The BVH conversion scripts and the dataset loader are included, but the complete conversion and dataset assembly workflow is not packaged as a single runnable command. Local paths may need updating.

Pre-training entry points (from the repository root, after preparing the data):

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python pretrain_on_NTU_single_gpu.py --cfg_pth cfg/NTU/pretrain/cfg.yaml

# Multiple GPUs (example with four devices)
CUDA_VISIBLE_DEVICES=0,1,2,3 python pretrain_on_NTU.py --cfg_pth cfg/NTU/pretrain/cfg.yaml
```

Batch size and gradient accumulation are configurable in `cfg/NTU/pretrain/cfg.yaml`. See the thesis for the experiment methodology and [GENEA numerical evaluation documentation](genea_numerical_evaluations/README.md) for the evaluation scripts.

## Background and attribution

The code builds on the original Hi-TRS implementation from *Hierarchically Self-Supervised Transformer for Human Skeleton Representation Learning* (Chen et al., CVPR 2023), along with [GENEA numerical evaluation scripts](https://github.com/genea-workshop/genea_numerical_evaluations) and [PyMO](https://github.com/youngwoo-yoon/PyMO). The repository includes adaptations and research code used during the thesis. Original documentation and available license files are retained. The Hi-TRS code is licensed under [Apache 2.0](LICENSE); bundled third-party components retain their respective licenses.

This is a retrospective snapshot of research code, not a complete reproduction package for every experiment reported in the thesis. The original Hi-TRS setup instructions are also preserved in [README.txt](README.txt) and reproduced below.

## Original Hi-TRS setup instructions

The following is the original NTU-60 documentation, including my PyYAML compatibility note. These instructions describe the upstream NTU-60 experiments, not the GENEA-specific thesis workflow. The modified 58-joint code should not be assumed to reproduce the original NTU-60 experiments unchanged.

```text
########## The codes are to reproduce our reported results on the NTU-60 dataset.

########## Prerequisites:
python-3.8
pytorch-1.7.0
pyyaml-5.3.1  (pyyaml-6.x wont work, also 5.4.x might fail with newer python versions. /Walid)
numpy
tensorboardx

########## Data Preparation
1. Download the NTU-60 3D skeleton data from its official website, and unzip the downloaded data to './data'.
2. run 'python data_process/NTU_RGBD/prepare_NTU_60.py' to pre-process the data for action recognition.
3. run 'python data_process/NTU_RGBD/split_to_single_person.py' to pre-process the data for pre-training.

########## Pre-training
1. run " CUDA_VISIBLE_DEVICES=0,1,2,3 python pretrain_on_NTU.py --cfg_pth 'cfg/NTU/pretrain/cfg.yaml' " to pre-train the Hi-TRS
(our pre-trained checkpoint under the xsub setting is provided at './checkpoint')

########## Fine-tuning
1. run "CUDA_VISIBLE_DEVICES=0,1 python train_on_NTU_AR.py --ft_cfg_pth 'cfg/NTU/AR/cfg.yaml'" to fine-tune the pre-trained Hi-TRS for action recognition under the supervised setting.
2. set the data_part in 'cfg/NTU/AR/cfg.yaml' file to 'ten' (10%), 'five' (5%) and 'one' (1%) and run the previous command to conduct the experiments the semi-supervised setting.
3. set the linear, data_part, lr as 1, 'all', 0.01 in the 'cfg/NTU/AR/cfg.yaml' to run our experiments under the linear setting.
```
