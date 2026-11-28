<h1 align="center">D<sup>3</sup>-Track</h1>

<h3 align="center">Denoising-Driven RGB-T Tracking via Distillation and Dynamic Fusion</h3>

<p align="center">
  Fangmei Chen, Weixin Kong, Lifeng Wang, Fasheng Wang, Fuming Sun, Haojie Li
</p>

<p align="center">
  <strong>IEEE Transactions on Multimedia (TMM), 2026 — Accepted</strong><br>
  <a href="https://doi.org/10.1109/TMM.2026.3753798">Paper / DOI</a>
</p>

## Overview

This repository provides the PyTorch implementation of D³-Track, a denoising-driven RGB-T single-object tracking framework that addresses three sources of task-induced noise: fusion noise, modality-quality noise, and temporal bias.

Rather than relying on dense cross-modal backbone interactions at inference, D³-Track transfers cross-modal discriminative knowledge during training, adaptively fuses search features according to token-level modality reliability, and dynamically maintains complementary templates over time.

**Implementation note:** D³-Track is the name used in the paper. The existing code, configurations, and scripts retain the identifier `dftrack` (DFTrack), and the TAGR implementation uses the filename `IRIS.py`.

## Framework

<p align="center">
  <img src="./docs/dftrack_framework.png" alt="Overall framework of D3-Track" width="100%">
</p>
<p align="center"><em>Overall architecture of D³-Track (Fig. 3).</em></p>

The framework consists of a training-time dual-teacher supervision pathway and a teacher-free inference pathway.

## Method

- **Hierarchical Cross-modal Knowledge-Alignment Distillation (HCKD):** Transfers complementary discriminative knowledge through bidirectional RGB–TIR teacher–student supervision, with shallow statistical alignment and deep semantic distillation. The teacher branches are removed at inference, introducing no additional inference-time parameters or computation.
- **Token-wise Adaptive Gating & Recalibration (TAGR):** Estimates complementary RGB/TIR weights for individual search tokens, followed by channel and spatial recalibration, to suppress unreliable modality cues. Implementation: [`lib/models/layers/IRIS.py`](lib/models/layers/IRIS.py).
- **Event-Driven Template Update (EDTU):** Maintains a four-slot template pool (Long-term, Short-term, Best, and Diversity), using quality, stability, and novelty cues to guide template updates. Implementation: [`lib/test/tracker/dftrack.py`](lib/test/tracker/dftrack.py).

## Benchmark Results

Results reported in the accepted paper (%). Bold indicates the higher score between our two variants for each metric.

| Model | LasHeR PR | LasHeR NPR | LasHeR SR | RGBT234 MPR | RGBT234 MSR | VTUAV-ST MPR | VTUAV-ST MSR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D³-Track-B256 | 78.9 | 76.2 | 61.8 | **93.6** | **69.7** | **91.9** | **78.3** |
| D³-Track-B384 | **80.2** | **77.2** | **62.9** | 93.2 | 68.0 | 87.8 | 75.7 |

On LasHeR, D³-Track-B384 improves PR, NPR, and SR over the best competing results in the paper by 2.5, 3.3, and 1.3 percentage points, respectively. On VTUAV-ST, D³-Track-B256 improves MPR and MSR by 5.9 and 4.2 percentage points, respectively.

### Inference Efficiency

| Method | LasHeR PR | NPR | SR | Params | MACs | FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 71.9 | 70.0 | 57.0 | 183.1M | 57.8G | 151.30 |
| D³-Track-B256 | **78.9** | **76.2** | **61.8** | 185.4M | 91.1G | 116.51 |

Inference efficiency is reported on an NVIDIA RTX 4090D GPU. Training-only teacher branches are excluded.

### Cross-task Transferability

The paper additionally evaluates the same core framework on RGB-D and RGB-event tracking under the respective benchmark training and evaluation protocols.

| Benchmark | Metrics | D³-Track-B256 (%) |
| :--- | :--- | :--- |
| DepthTrack (RGB-D) | F-score / Recall / Precision | 63.0 / 62.7 / 63.4 |
| VisEvent (RGB-E) | PR / NPR / SR | 78.2 / 74.1 / 61.8 |

## Qualitative Results

<p align="center">
  <img src="./docs/dftrack_qualitative.png" alt="Qualitative tracking comparison on challenging RGB-T sequences" width="100%">
</p>
<p align="center"><em>Qualitative comparison on challenging RGB-T sequences (Fig. 11). Green: ground truth; red: D³-Track; blue: STTrack; orange: CKD; purple: BAT; magenta: TBSI.</em></p>

## Project Structure

```text
DFTrack/
+-- experiments/dftrack/        # Experiment YAML configs
+-- lib/config/dftrack/         # Default configuration
+-- lib/models/dftrack/         # DFTrack network architecture
+-- lib/models/layers/          # Head, attention, IRIS/TAGR, and related modules
+-- lib/train/                  # Training entry points, actors, dataloaders, trainers
+-- lib/test/                   # Tracker and evaluation dataset wrappers
+-- tracking/                   # Training, testing, profiling, and utility scripts
+-- eval_tracker/               # RGBT toolkit evaluation scripts
+-- pretrained/                 # Local pretrained weights, ignored by Git
+-- output/                     # Local checkpoints, logs, and tracking results, ignored by Git
+-- tensorboard/                # Local TensorBoard logs, ignored by Git
```

## Environment Setup

A separate Conda environment is recommended. Install the PyTorch build that matches your CUDA version; the command below is only an example.

```bash
conda create -n dftrack python=3.9 -y
conda activate dftrack

# Choose the PyTorch installation command that matches your CUDA version.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install opencv-python easydict pyyaml timm thop tqdm numpy pandas matplotlib pillow
pip install lmdb jpeg4py visdom wandb gdown numba pycocotools tikzplotlib greenlet

# Required only when using eval_tracker/*.py for official metric evaluation.
pip install rgbt==1.0.1
```

If `jpeg4py` fails to install, you can use OpenCV for image loading first. The current training dataloader passes `opencv_loader` by default.

## Dataset Setup

The default experiment uses the LasHeR training and testing sets. The code expects each sequence to follow this structure:

```text
/path/to/lasher/
+-- trainingset/
|   +-- sequence_name/
|       +-- visible/
|       +-- infrared/
|       +-- init.txt
+-- testingset/
    +-- sequence_name/
        +-- visible/
        +-- infrared/
        +-- init.txt
```

For RGBT234, GTOT, VTUAV, and other datasets, keep a similar `visible/`, `infrared/`, and annotation-file layout, then set the corresponding directories in the local path configuration files.

## Local Path Configuration

Training and testing use separate local path configuration files. Check both files first when moving the project to a new machine.

### Training Paths

Edit `lib/train/admin/local.py`:

```python
self.workspace_dir = "."
self.tensorboard_dir = "./tensorboard/"

self.lasher_dir = "/path/to/lasher/"
self.lasher_trainingset_dir = "/path/to/lasher/trainingset/"
self.lasher_testingset_dir = "/path/to/lasher/testingset/"
self.rgbt234_dir = "/path/to/RGBT234/"
self.gtot_dir = "/path/to/GTOT/"
```

### Testing Paths

Edit `lib/test/evaluation/local.py`:

```python
settings.prj_dir = "./"
settings.save_dir = "./"
settings.results_path = "./output"

settings.lasher_path = "/path/to/lasher/testingset/"
settings.lashertestingset_path = "/path/to/lasher/testingset/"
settings.rgbt234_path = "/path/to/RGBT234/"
settings.gtot_path = "/path/to/GTOT/"
```

Note: `lib/test/evaluation/lasherdataset.py` builds sequence paths from `settings.lasher_path`. Make sure this path points to the LasHeR testing set before evaluation.

## Pretrained Weights and Configuration

Model weights are intentionally not tracked by Git. Before training or testing, download the required pretrained weights or trained checkpoints separately, then place them under the paths expected by the configuration, or update the YAML/command-line paths to your local files.

The default configuration file is:

```text
experiments/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25.yaml
```

Key settings include:

- Pretrained weight path: `pretrained/DropTrack_k700_800E_alldata.pth.tar`
- Training set: `LasHeR_trainingSet`
- Validation set: `LasHeR_testingSet`
- Number of template frames: `4`
- Template/search sizes: `128 / 256`
- Training epochs: `30`
- Default testing epoch: `30`

For the default configuration, put the DropTrack pretrained weight at:

```text
pretrained/DropTrack_k700_800E_alldata.pth.tar
```

For testing with a trained DFTrack checkpoint, either put the checkpoint at:

```text
output/checkpoints/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/OSTrack_DFTrack_ep0030.pth.tar
```

or pass its actual location with `--checkpoint_path`. If no trained checkpoint is available, train the model first with the steps below.

## Training

Using `lib/train/run_training.py` is recommended because its arguments are explicit.

Single-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0 python lib/train/run_training.py \
  --script dftrack \
  --config dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --save_dir ./output \
  --use_lmdb 0 \
  --use_wandb 0
```

Multi-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
  --nproc_per_node 2 \
  --master_port 20001 \
  --use-env \
  lib/train/run_training.py \
  --script dftrack \
  --config dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --save_dir ./output \
  --use_lmdb 0 \
  --use_wandb 0
```

Training outputs are saved by default to:

```text
output/checkpoints/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/
output/logs/
tensorboard/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/
```

## Testing

The testing entry point is `tracking/test.py`. If `settings.results_path = "./output"` in `lib/test/evaluation/local.py`, tracking results are saved to:

```text
output/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25_ep030/<dataset_name>/
```

Test on LasHeR with an epoch-30 checkpoint:

```bash
python tracking/test.py dftrack dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --dataset_name lasher \
  --threads 4 \
  --num_gpus 1 \
  --vis_gpus 0 \
  --checkpoint_path output/checkpoints/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/OSTrack_DFTrack_ep0030.pth.tar
```

If you want to use the configurable-path version of the LasHeR testing set:

```bash
python tracking/test.py dftrack dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --dataset_name lashertestingset \
  --threads 4 \
  --num_gpus 1 \
  --vis_gpus 0 \
  --checkpoint_path output/checkpoints/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/OSTrack_DFTrack_ep0030.pth.tar
```

Test on RGBT234:

```bash
python tracking/test.py dftrack dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --dataset_name rgbt234 \
  --threads 4 \
  --num_gpus 1 \
  --vis_gpus 0 \
  --checkpoint_path output/checkpoints/train/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25/OSTrack_DFTrack_ep0030.pth.tar
```

`--threads` controls the number of sequences tested in parallel, `--num_gpus` controls GPU allocation during parallel testing, and `--vis_gpus` sets the visible GPU IDs.

## LasHeR Metric Evaluation

`eval_tracker/lasher.py` evaluates generated tracking results with the `rgbt` toolkit. The current script hard-codes `result_path`, so change it to your result directory before running, for example:

```python
result_path = "/path/to/DFTrack/output/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25_ep030/lasher"
```

Then run:

```bash
python eval_tracker/lasher.py
```

The script uses `where_seq_already()` in `eval_tracker/seqList.py` to find completed sequences. This function depends on each sequence having a corresponding `*_time.txt` file, so the result directory should contain:

```text
sequence_name.txt
sequence_name_time.txt
```

If the testing result directory is `lashertestingset`, set `result_path` to that directory instead:

```text
output/dftrack/dftrack_4b_dropmae_dftrack_tf_cc_mask.25_ep030/lashertestingset
```

## Speed Profiling

Use `tracking/profile_model.py` to profile DFTrack inference speed:

```bash
python tracking/profile_model.py \
  --script dftrack \
  --config dftrack_4b_dropmae_dftrack_tf_cc_mask.25 \
  --warmup 50 \
  --timing 200
```

The DFTrack branch in this script reports FPS only. It does not report FLOPs or parameter count.

## FAQ

### 1. Dataset paths cannot be found

Check these files first:

- `lib/train/admin/local.py`
- `lib/test/evaluation/local.py`
- Whether `lib/test/evaluation/lasherdataset.py` still contains a hard-coded LasHeR path

### 2. No sequences are evaluated after testing

`eval_tracker/seqList.py` only counts sequences with `_time.txt` files. If the result directory only has `sequence_name.txt`, `seq num` will be 0.

### 3. Default checkpoint path

If `--checkpoint_path` is not provided during testing, the code loads weights from:

```text
./output/checkpoints/train/dftrack/<config>/OSTrack_DFTrack_ep0030.pth.tar
```

The `0030` part comes from `TEST.EPOCH` in the YAML file.

### 4. CUDA out of memory

Reduce `TRAIN.BATCH_SIZE` in the YAML file or reduce `--threads` during parallel testing. The current default configuration uses `BATCH_SIZE: 4`; the paper training setting is 30 epochs with 60000 training pairs per epoch.

## Citation

If you find D³-Track useful in your research, please cite our paper:

```bibtex
@article{chen2026d3track,
  title   = {Denoising-Driven RGB-T Tracking via Distillation and Dynamic Fusion},
  author  = {Chen, Fangmei and Kong, Weixin and Wang, Lifeng and Wang, Fasheng and Sun, Fuming and Li, Haojie},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  doi     = {10.1109/TMM.2026.3753798}
}
```

The paper has been accepted by IEEE Transactions on Multimedia. Volume, issue, and page information should be updated when the final bibliographic record becomes available.

## Acknowledgments

We thank the authors of OSTrack and DropMAE for their foundational tracking framework and pretrained representations, respectively, and the RGB-T benchmark authors for making their datasets available.
