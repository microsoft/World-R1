"""Base configuration schema for World-R1 training and evaluation."""

import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    ###### General ######
    # Run name for logging and checkpoint saving; auto-generated from datetime if empty.
    config.run_name = ""
    # Random seed for reproducibility.
    config.seed = 42
    # Top-level logging directory.
    config.logdir = "logs"
    # Save directory for checkpoints and logs.
    config.save_dir = ""
    # Optional checkpoint directory (or parent run directory, or "auto") to resume training from.
    config.resume_from = ""
    # Number of outer epochs to train.
    config.num_epochs = 100000
    # Number of epochs between saving model checkpoints.
    config.save_freq = 20
    # Number of epochs between evaluating the model.
    config.eval_freq = 20
    # Whether to run a baseline evaluation at step 0 before any policy updates.
    config.eval_at_start = False
    # Offload frozen text encoder to CPU between prompt encodings (saves ~11GB VRAM for Wan UMT5).
    config.offload_text_encoder = False
    # Number of checkpoints to keep before pruning oldest ones.
    config.num_checkpoint_limit = 5
    # Mixed precision training: "fp16", "bf16", or "no".
    config.mixed_precision = "bf16"
    # Allow TF32 on Ampere+ GPUs.
    config.allow_tf32 = True
    # Whether to use LoRA adapters on the video transformer.
    config.use_lora = True
    # Video model backend: "wan" or "cogvideox".
    config.model_family = "wan"
    # Max token length for prompt encoding / prompt-id logging.
    config.text_max_length = 512
    # Dataset directory containing train.txt, test.txt, and optional dynamic.txt.
    config.dataset = ""
    # Video spatial/temporal geometry.
    config.resolution = 768
    config.height = 480
    config.width = 832
    config.frames = 81
    # Whether to enable W&B logging (automatically disabled if WANDB_MODE=disabled or wandb unavailable).
    config.use_wandb = True
    # Reserved flag from Flow-GRPO configs.
    config.diffusion_loss = True

    ###### Pretrained Model ######
    config.pretrained = pretrained = ml_collections.ConfigDict()
    pretrained.model = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    pretrained.revision = "main"

    ###### Sampling ######
    config.sample = sample = ml_collections.ConfigDict()
    # Number of denoising steps during training rollouts.
    sample.num_steps = 40
    # Number of denoising steps during evaluation.
    sample.eval_num_steps = 40
    # Classifier-free guidance scale (1.0 disables CFG).
    sample.guidance_scale = 5.0
    # Batch size per GPU during rollout sampling.
    sample.train_batch_size = 1
    # Number of rollouts generated per unique prompt across the distributed group.
    sample.num_image_per_prompt = 2
    # Batch size per GPU during evaluation.
    sample.test_batch_size = 1
    # Optional cap on evaluation batches per rank (0 = evaluate full test set).
    sample.max_eval_batches = 0
    # Number of rollout batches collected per GPU per outer epoch.
    sample.num_batches_per_epoch = 2
    # Number of repeated rollout calls per sampled prompt batch.
    sample.sample_time_per_prompt = 1
    # Whether to normalize advantages using global std across all prompts in the epoch.
    sample.global_std = True
    # Flow-SDE / DDIM stochasticity scale `a` (> 0 enables step-level SDE exploration during training).
    sample.noise_level = 0.7
    # MixGRPO hybrid SDE-ODE window size (0 = SDE on all steps; > 0 = contiguous SDE window only).
    sample.sde_window_size = 0
    # Inclusive-exclusive [min_step, max_step) range for sampling the MixGRPO SDE window (0, 0 = full range).
    sample.sde_window_range = (0, 0)
    # Whether to save training rollout MP4 videos to disk on main rank.
    sample.save_rl_videos = True
    # Whether to save evaluation MP4 videos to `{save_dir}/eval_videos/step_{step}` on main rank.
    sample.save_eval_videos = False
    # Whether to reuse the same initial latent noise for identical prompts within an epoch.
    sample.same_latent = False
    # Optional per-step KL penalty reward coefficient during rollout.
    sample.kl_reward = 0.0
    # Whether to run deterministic ODE sampling during evaluation.
    sample.deterministic_eval = True
    # Camera-aware noise warping controls.
    sample.remove_camera_keywords = False
    sample.force_camera_movement = ""
    sample.noise_wrap_compute_dtype = "fp32"
    sample.noise_downtemp_interp = "nearest"
    sample.noise_downspatial_mode = "resize_noise"
    sample.noise_degradation = 0.35
    sample.noise_wrap_flow_scale = 16
    sample.wrap_strength = 0.45
    sample.wrap_injection_mode = "stepwise_delta"
    sample.delta_lowpass_kernel = 9
    sample.stepwise_guidance_steps = 8

    ###### Training ######
    config.train = train = ml_collections.ConfigDict()
    # Micro-batch size per GPU during PPO/GRPO policy updates.
    train.batch_size = 1
    # Whether to use bitsandbytes 8-bit AdamW.
    train.use_8bit_adam = False
    # Learning rate.
    train.learning_rate = 3e-4
    train.adam_beta1 = 0.9
    train.adam_beta2 = 0.999
    train.adam_weight_decay = 1e-4
    train.adam_epsilon = 1e-8
    # Gradient accumulation steps (in micro-batches; multiplied by num_train_timesteps inside trainer).
    train.gradient_accumulation_steps = 1
    # Max gradient norm for clipping.
    train.max_grad_norm = 1.0
    # Number of inner PPO passes over the collected epoch rollouts.
    train.num_inner_epochs = 1
    # Whether to apply CFG during policy log-prob recomputation.
    train.cfg = True
    # Compute unconditional CFG branch under torch.no_grad() during training (exact ratio, ~45% faster backward).
    train.cfg_uncond_no_grad = False
    # Enable gradient checkpointing on transformer during training.
    train.gradient_checkpointing = True
    # Clip advantages to [-adv_clip_max, adv_clip_max].
    train.adv_clip_max = 5.0
    # PPO clip range epsilon.
    train.clip_range = 1e-4
    # Fraction of denoising timesteps randomly sampled per rollout for policy updates.
    train.timestep_fraction = 1.0
    # Reference KL regularization weight (0 disables reference adapter pass).
    train.beta = 0.0
    # Optional SFT auxiliary loss weight.
    train.sft = 0.0
    train.sft_batch_size = 3
    # Optional pretrained LoRA adapter directory to initialize from.
    train.lora_path = ""
    # Maintain EMA shadow weights for evaluation/checkpointing.
    train.ema = False
    train.ema_decay = 0.9
    train.ema_update_interval = 8

    ###### Prompt & Reward ######
    config.prompt_fn = "general_ocr"
    config.prompt_fn_kwargs = {}
    config.reward_fn = ml_collections.ConfigDict()

    ###### Per-Prompt Stat Tracking ######
    config.per_prompt_stat_tracking = True

    ###### Dynamic Training ######
    config.dynamic_training = dynamic_training = ml_collections.ConfigDict()
    dynamic_training.enabled = False
    dynamic_training.main_steps = 100
    dynamic_training.dynamic_steps = 50
    # Reward keys skipped for dynamic prompts (evaluated per item, not per batch).
    dynamic_training.skip_3d_rewards = ["reward_3d"]

    return config
