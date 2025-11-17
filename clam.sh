#!/bin/bash
#SBATCH --job-name=clam         
#SBATCH --account=aip-xli135             
#SBATCH --time=24:00:00                  
#SBATCH --gres=gpu:l40s:1 
#SBATCH --cpus-per-task=4               
#SBATCH --mem=64G                
#SBATCH --output=/project/aip-xli135/jeff418/Yolo_Integration/sh_log/%x-%j.out
#SBATCH --error=/project/aip-xli135/jeff418/Yolo_Integration/sh_log/%x-%j.err
#SBATCH --chdir=/project/aip-xli135/jeff418/Yolo_Integration

module load python/3.11
module load gcc opencv/4.11.0

source /project/aip-xli135/jeff418/yolo_env/bin/activate

cd /project/aip-xli135/jeff418/Yolo_Integration/

python /project/aip-xli135/jeff418/Yolo_Integration/CLAM/create_patches_fp.py --source /datasets/project-tea/cervical/temp_svs_folder --save_dir /datasets/project-tea/cervical/clam_result_2048 --patch_size 2048 --step_size 1024 --preset /project/aip-xli135/jeff418/Yolo_Integration/CLAM/presets/modified.csv --seg --patch --stitch