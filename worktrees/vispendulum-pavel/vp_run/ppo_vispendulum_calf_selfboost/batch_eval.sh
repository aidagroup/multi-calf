# Wipe the logs folder with a warning
echo "WARNING! Wiping vanilla agent log files ..."
rm -f logs/*early_chkpt*
rm -f logs/*later_chkpt*

echo "WARNING! Wiping CALF log files ..."
rm -f logs/*relaxprob*
mkdir -p logs

declare -a relax_prob_arr=(0.0 0.05 0.1)

# Save relax_prob_arr to a file for analysis notebooks
echo "${relax_prob_arr[@]}" > relax_prob_arr.txt

for i in $(seq 1 40)
do

    PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
        --base-model "./artifacts/checkpoints_upswing_seed500/ppo_vispendulum_131072_steps_perturb0.02.zip" \
        --feature-name "upswing" \
        --log --console --seed $i

    PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
        --base-model "./artifacts/checkpoints_seed100/ppo_vispendulum_131072_steps.zip" \
        --feature-name "default" \
        --log --console --seed $i

    for relax_prob in ${relax_prob_arr[@]}
    do
    PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
        --debug \
        --calf \
        --calf-init-relax $relax_prob \
        --calf-change-rate 0.01 \
        --base-model "./artifacts/checkpoints_upswing_seed500/ppo_vispendulum_131072_steps_perturb0.02.zip" \
        --alt-model "./artifacts/checkpoints_seed100/ppo_vispendulum_131072_steps.zip" \
        --feature-name "relaxprob_${relax_prob}" \
        --log --console --seed $i
    done

done