# Wipe the logs folder with a warning
echo "WARNING! Wiping vanilla agent log files ..."
# rm -f logs/*early_chkpt*
# rm -f logs/*later_chkpt*
rm -f logs/*default*
rm -f logs/*upswing*
mkdir -p logs

for i in $(seq 1 20)
do

PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
    --base-model "./artifacts/checkpoints_upswing_seed500/ppo_vispendulum_131072_steps_perturb0.02.zip" \
    --feature-name "upswing" \
    --log --console --seed $i

PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
    --base-model "./artifacts/checkpoints_seed100/ppo_vispendulum_131072_steps.zip" \
    --feature-name "default" \
    --log --console --seed $i

done
