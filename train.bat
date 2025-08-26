python train.py ^
  --dataset-root Dataset ^
  --csv-name Scores_Overall.csv ^
  --target-col JOD ^
  --epochs 20 ^
  --lr 1e-4 ^
  --weight-decay 1e-4 ^
  --num-workers 4 ^
  --amp ^
  --prefer-face

pause
