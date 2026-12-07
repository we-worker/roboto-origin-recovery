#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    echo 'Usage: bash scripts/train_rpo.sh STAGE DATA_ROOT RUN_DIR [INIT_PT]' >&2
    echo 'Stages: bootstrap, lafan1, power60, g1-demos, human, support, sole' >&2
    exit 2
fi
stage=$1
data_root=$2
run_dir=$3
init=${4:-}
if [[ $stage != bootstrap && ! -f $init ]]; then
    echo 'Supply the preceding stage last.pt as INIT_PT.' >&2
    exit 2
fi

export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PM_LAZY_FK=1
common=(--robot rpo --log_dir "$run_dir" --recovery --push-recovery --recovery_wait_for_landing
        --fall_replay 0.45 --wrist_kernel 0 --wrist_payload 0 --num_envs 256
        --buffer_steps 512 --pi_batch 128 --wm_batch 256 --v_gcons 0)
amp=(--joint_power_limit 0.60 --recovery_amp_phase --recovery_amp_match_pose
     --recovery_amp_until_standing --recovery_amp_softplus_reward
     --recovery_amp_weight 0.35 --recovery_amp_grad_ratio 0.20 --recovery_action_rate_weight 0.5)
form=(--sil 0.25 --recovery_form_weight 0.30 --recovery_rise_weight 3.0 --recovery_rise_limit 0.75)
motions="$data_root/roboto-origin-final-train"
case $stage in
    bootstrap)
        unset PM_LAZY_FK
        motions="$data_root/roboto-origin-recovery-train"
        options=(--recovery_success_weight 0.05 --iterations 2400 --ckpt_every 200 --ckpt_minutes 10 --log_every 10)
        ;;
    lafan1)
        motions="$data_root/roboto-origin-lafan1-train"
        options=(--recovery_success_weight 0.05 --iterations 2400 --ckpt_every 200 --ckpt_minutes 10 --log_every 10)
        ;;
    power60|g1-demos)
        if [[ $stage == power60 ]]; then motions="$data_root/roboto-origin-lafan1-train"; fi
        options=("${amp[@]}" --recovery_success_weight 0.05 --recovery_rise_weight 1.0
                 --recovery_rise_limit 0.85 --iterations 1200 --ckpt_every 200 --log_every 20)
        ;;
    human)
        options=("${amp[@]}" "${form[@]}" --iterations 1200 --ckpt_every 300 --log_every 20)
        ;;
    support)
        options=("${amp[@]}" "${form[@]}" --recovery_support_weight 0.65 --pi_lr_mult 0.75
                 --iterations 160 --ckpt_every 80 --log_every 20)
        ;;
    sole)
        options=("${amp[@]}" "${form[@]}" --recovery_support_weight 0.65 --recovery_sole_weight 0.45
                 --pi_lr_mult 0.60 --iterations 240 --ckpt_every 120 --log_every 20)
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
if [[ ! -d $motions ]]; then
    echo "Missing motion directory: $motions" >&2
    exit 2
fi
init_options=()
if [[ $stage != bootstrap ]]; then init_options=(--init "$init"); fi
exec "${PARTYMIMIC_PYTHON:-.venv/bin/python}" -u -m partymimic.train \
    "${common[@]}" --motion_dir "$motions" "${init_options[@]}" "${options[@]}"
