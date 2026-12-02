"""
This file is for re-organizing the scannet structure
from:
scannetv2
├── scans
│   ├── [scene_id]_vh_clean_2.ply & [scene_id]_vh_clean_2.labels.ply & [scene_id]_vh_clean_2.0.010000.segs.json & [scene_id].aggregation.json
├── test
│   ├── [scene_id]_vh_clean_2.ply
├── scannetv2-labels.combined.tsv

to:
scannetv2
├── scans_train
│   ├── [scene_id]_vh_clean_2.ply & [scene_id]_vh_clean_2.labels.ply & [scene_id]_vh_clean_2.0.010000.segs.json & [scene_id].aggregation.json
├── scans_val
│   ├── [scene_id]_vh_clean_2.ply & [scene_id]_vh_clean_2.labels.ply & [scene_id]_vh_clean_2.0.010000.segs.json & [scene_id].aggregation.json
├── test
│   ├── [scene_id]_vh_clean_2.ply
├── scannetv2-labels.combined.tsv

"""

import os, argparse, os.path as osp, shutil
from glob import glob
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser('ScanNet Processing')
parser.add_argument('--data_root', type=str, default='../../../data/ScanNet')
args, opts = parser.parse_known_args()

# read train list
train_list_path = osp.join(BASE_DIR, 'scannetv2_train.txt')
val_list_path = osp.join(BASE_DIR, 'scannetv2_val.txt')
train_list = open(train_list_path, 'r').read().splitlines()
val_list = open(val_list_path, 'r').read().splitlines()

# move
train_dir = osp.join(BASE_DIR, 'train')
val_dir = osp.join(BASE_DIR, 'val')
test_dir = osp.join(BASE_DIR, 'test')

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

trainval_src_dir = osp.join(BASE_DIR, 'scans')
test_src_dir = osp.join(BASE_DIR, 'scans_test')
for f in train_list:
    src_file = osp.join(trainval_src_dir, f)
    if not osp.isdir(src_file):
        print(f'{src_file} does not exist, skip')
        continue
    for path in glob(osp.join(src_file, '*')):
        shutil.move(path, train_dir)

for f in val_list:
    src_file = osp.join(trainval_src_dir, f)
    if not osp.isdir(src_file):
        print(f'{src_file} does not exist, skip')
        continue
    for path in glob(osp.join(src_file, '*')):
        shutil.move(path, val_dir)

for path in glob(osp.join(test_src_dir, '*/*')):
    if osp.isfile(path):
        shutil.move(path, test_dir)
