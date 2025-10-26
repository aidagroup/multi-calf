# Wipe the logs folder with a warning
echo "WARNING! Wiping the logs in the current directory..."
rm -rf logs
mkdir -p logs

declare -a relax_prob_arr=(0.9 0.75 0.5)

generate_tasks() {
    for i in $(seq 1 5); do
        echo "PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
            --base-model './artifacts/checkpoints/ppo_vispendulum_131072_steps.zip' \
            --feature-name 'later_chkpt' \
            --log --console --seed $i"
        
        echo "PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
            --base-model './artifacts/checkpoints/ppo_vispendulum_98304_steps.zip' \
            --feature-name 'early_chkpt' \
            --log --console --seed $i"
        
        for relax_prob in ${relax_prob_arr[@]}; do
            echo "PYTHONFAULTHANDLER=1 python eval_ppo_vispendulum_calf.py \
                --calf \
                --calf-init-relax $relax_prob \
                --calf-change-rate 1.0 \
                --base-model './artifacts/checkpoints/ppo_vispendulum_131072_steps.zip' \
                --alt-model './artifacts/checkpoints/ppo_vispendulum_98304_steps.zip' \
                --feature-name 'relaxprob_${relax_prob}' \
                --log --console --seed $i"
        done
    done
}

generate_tasks | parallel --line-buffer -j $(nproc)
