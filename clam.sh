#!/bin/bash
#SBATCH --job-name=clam         
#SBATCH --account=aip-xli135             
#SBATCH --time=24:00:00                  
#SBATCH --gres=gpu:l40s:1 
#SBATCH --cpus-per-task=4               
#SBATCH --mem=48G                
#SBATCH --output=/project/aip-xli135/jeff418/Yolo_Integration/sh_log/%x-%j.out
#SBATCH --error=/project/aip-xli135/jeff418/Yolo_Integration/sh_log/%x-%j.err
#SBATCH --chdir=/project/aip-xli135/jeff418/Yolo_Integration

module load python/3.11
module load gcc opencv/4.11.0

source /project/aip-xli135/jeff418/yolo_env/bin/activate

cd /project/aip-xli135/jeff418/Yolo_Integration/CLAM

python /project/aip-xli135/jeff418/Yolo_Integration/CLAM/create_patches_fp.py --source /project/aip-xli135/jeff418/Yolo_Integration/DATA_DIRECTORY --save_dir /project/aip-xli135/jeff418/Yolo_Integration/CLAM_result --patch_size 1048 --preset modfied.csv --seg --patch --stitch