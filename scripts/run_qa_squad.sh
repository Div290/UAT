CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 \
    /home/iitb/fast_robust_early_exit/run_question_answering.py \
    --model_name_or_path t5-large \
    --do_train \
    --do_eval \
    --dataset_name squad \
    --context_column context \
    --question_column question \
    --answer_column answers \
    --output_dir ./save/squad_t5_large/ \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 32 \
    --overwrite_output_dir \
    --predict_with_generate \
    --save_steps 1 \
    --learning_rate 1e-4 \
    --num_train_epochs 10 \
    --max_seq_length 512 \
    --output_hidden_states_decoder True \
    --intermediate_loss_fn weighted_ce_with_gating \
    --exit_conf_threshold 1.0



CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nproc_per_node=1 \
    run_question_answering.py \
    --model_name_or_path ./save/squad_t5_large/ \
    --do_eval \
    --dataset_name squad \
    --context_column context \
    --question_column question \
    --answer_column answers \
    --output_dir ./save/squad_t5_large/ \
    --per_device_eval_batch_size 1 \
    --deploy_scenario True \
    --use_synchronize True \
    --overwrite_output_dir \
    --predict_with_generate \
    --max_seq_length 512 \
    --use_early_exit True \
    --exit_conf_type softmax \
    --exit_conf_threshold 0.9 \
    --exit_min_layer 4 \

    # static-exiting
    # --static_exit_layer 6 \
