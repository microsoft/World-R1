<p align="center">
  <img src="https://microsoft.github.io/World-R1/assets/banner.png" alt="World-R1" width="480"/>
</p>

<h1 align="center">Reinforcing 3D Constraints for Text-to-Video Generation</h1>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/wang26bs.html"><img src="https://img.shields.io/badge/ICML%202026-1F4E79?style=for-the-badge" alt="ICML 2026"></a>
  <a href="https://arxiv.org/abs/2604.24764"><img src="https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://aka.ms/world-r1"><img src="https://img.shields.io/badge/Project%20Page-000000?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/microsoft/World-R1"><img src="https://img.shields.io/badge/Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Dataset"></a>
</p>

<p align="center">
  <a href="https://lhmd.top/">Weijie Wang</a><sup>1,2,*&#8224;</sup> &nbsp;
  <a href="https://github.com/Shredded-Pork">Xiaoxuan He</a><sup>1,*</sup> &nbsp;
  <a href="https://github.com/Tacossp">Youping Gu</a><sup>1,*</sup> &nbsp;
  <a href="https://www.microsoft.com/en-us/research/people/yifanyang/">Yifan Yang</a><sup>2,&#8225;</sup>
  <a href="https://steve-zeyu-zhang.github.io/">Zeyu Zhang</a><sup>3</sup> &nbsp;
  <a href="https://openreview.net/profile?id=~Yefei_He1">Yefei He</a><sup>1</sup> &nbsp;
  <a href="https://github.com/DINGYANB">Yanbo Ding</a><sup>2</sup> &nbsp;
  <a href="https://openreview.net/profile?id=~Xirui_Hu1">Xirui Hu</a><sup>3</sup>
  <a href="https://donydchen.github.io/">Donny Y. Chen</a><sup>3</sup> &nbsp;
  <a href="https://www.microsoft.com/en-us/research/people/zhiyuhe/">Zhiyuan He</a><sup>2</sup> &nbsp;
  <a href="https://www.microsoft.com/en-us/research/people/yuqyang/">Yuqing Yang</a><sup>2,&#8225;</sup> &nbsp;
  <a href="https://bohanzhuang.github.io/">Bohan Zhuang</a><sup>1,&#8225;</sup>
</p>

<p align="center">
  <sup>1</sup>Zhejiang University &nbsp;&nbsp;
  <sup>2</sup>Microsoft Research &nbsp;&nbsp;
  <sup>3</sup>Independent Researcher
</p>

<p align="center">
  <img src="https://microsoft.github.io/World-R1/assets/teaser.jpg" alt="World-R1 teaser" width="100%">
</p>

World-R1 aligns text-to-video generation with 3D constraints through reinforcement learning. Instead of changing the base video model architecture or relying on large-scale 3D supervision, it combines camera-aware latent initialization, 3D-aware rewards from pre-trained foundation models, and a periodic decoupled training strategy to improve geometric consistency while preserving visual quality and motion diversity.

## Highlights

- 3D-aware reinforcement learning aligns generated videos with geometric constraints through meta-view assessment, reconstruction consistency, and trajectory alignment rewards.
- General visual quality is preserved by combining the 3D-aware reward with an aesthetic reward during Flow-GRPO-based post-training.
- A periodic dynamic-only training phase regularizes the model with dynamic-scene prompts, improving motion diversity while retaining learned 3D consistency.
- Camera-aware latent initialization converts text-specified camera motion into trajectory-guided noise wrapping, enabling implicit camera conditioning without changing the base video architecture.

## Method

<p align="center">
  <img src="https://microsoft.github.io/World-R1/assets/pipeline.jpg" alt="World-R1 pipeline" width="100%">
</p>

World-R1 first converts camera instructions in text prompts into explicit trajectories and injects the motion prior into the initial video latents through noise wrapping. During RL fine-tuning, the model is optimized with 3D-aware feedback from reconstruction and camera-control metrics, together with a general visual reward. A periodic dynamic-only phase prevents the model from overfitting to rigid static scenes.

## Setup

Use a Python 3.10+ environment with CUDA and a PyTorch build that matches your driver. A practical setup flow is:

1. Create and activate a clean environment:

```bash
conda create -n world-r1 python=3.10 -y
conda activate world-r1
pip install --upgrade pip
```

2. Install PyTorch first. Replace the wheel index below with the one that matches your CUDA version:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

3. Install the repository and the core runtime packages used by training and inference:

```bash
pip install -e ".[reward,dev]"
```

Or install dependencies manually:

```bash
pip install -e .
pip install accelerate diffusers transformers peft wandb absl-py ml-collections \
  numpy pillow imageio tqdm requests httpx flask addict omegaconf einops \
  ftfy sentencepiece protobuf scipy opencv-python huggingface_hub
```

4. Install the extra packages used by the 3D reward stack, HPSv2.1 scorer (`open-clip-torch`), and visualization utilities:

```bash
pip install lpips trimesh plyfile moviepy pycolmap gsplat evo e3nn open-clip-torch qwen-vl-utils
```

5. Optional acceleration packages, depending on your machine and base model setup:

```bash
pip install xformers bitsandbytes
```

The launcher scripts default to `python3` and `torchrun` from `PATH`. If your environment uses different executables, set them explicitly:

```bash
export WAN_PYTHON=$(which python)
export WAN_TORCHRUN=$(which torchrun)
```

For WAN-based utilities, you can either pass `--model /path/to/checkpoint` or set:

```bash
export WORLD_R1_WAN_MODEL=/path/to/Wan-Diffusers-checkpoint
```

A simple smoke test after setup:

```bash
python -c "import torch, diffusers, transformers, peft, flask, lpips; print('env ok')"
```

Run the camera, noise transport, and reward regression tests on CPU from the repository root. No model weights or running reward servers are required.

```bash
python -m unittest discover -s tests -b
```

## Training

Single-node training with local reward servers:

```bash
MODEL_PATH=/path/to/Wan2.1-T2V-1.3B-Diffusers \
TRAIN_CONFIG=config/world_r1.py:world_r1_fast_8gpu \
SERVER_VISIBLE_DEVICES=0,1 \
TRAIN_VISIBLE_DEVICES=2,3,4,5,6,7 \
NUM_PROCESSES=6 \
bash scripts/run_single_node.sh
```

Preset highlights:
- `config/world_r1.py:world_r1_fast_8gpu`: accelerated single-node recipe for `Wan2.1-T2V-1.3B` using BF16 base weights + FP32 LoRA, MixGRPO windowed SDE-ODE sampling (`sde_window_size=4`), `cfg_uncond_no_grad=True`, paired-seed baseline/periodic evaluation, automatic `best_lora/` and `final_lora/` export, and `resume_from="auto"`.
- `config/world_r1.py:world_r1_small` / `world_r1_large` / `world_r1_cogvideox_5b`: full-horizon paper presets (`81` frames, `50` denoising steps).
- `config/world_r1.py:world_r1_debug`: lightweight smoke-test preset.

If reward servers are already running, launch training directly:

```bash
REWARD_3D_SERVER_URL=http://127.0.0.1:8089 \
GENERAL_REWARD_SERVER_URL=http://127.0.0.1:8090 \
MODEL_PATH=/path/to/Wan2.1-T2V-14B-Diffusers \
NUM_PROCESSES=6 \
bash scripts/run_training.sh
```

For multi-node training, start external reward servers first and then provide `REWARD_3D_SERVER_URL`, `GENERAL_REWARD_SERVER_URL`, `MASTER_ADDR`, `MASTER_PORT`, `NNODES`, and `NODE_RANK` before running `scripts/run_multi_node.sh`.

## Reward Servers and Utilities

Start the two release reward services independently:

```bash
bash scripts/run_reward_3d_server.sh
bash scripts/run_general_reward_server.sh
```

Useful utilities included in this release:

- `scripts/train_world_r1.py`: main RL training entry point.
- `scripts/infer_wan_lora.py`: batch inference for WAN checkpoints or LoRAs (with optional `--use-camera-trajectory` / `--wrap-strength`).
- `scripts/infer_cogvideox_lora.py`: batch inference for CogVideoX checkpoints or LoRAs (with optional camera-aware noise wrapping).
- `scripts/noise_wrap_ablation.py`: visualize latent wrapping and generation effects.
- `scripts/noise_wrap_multi_prompt_suite.py`: sweep wrap strengths over a prompt set.
- `scripts/serve_reward_3d.py` and `scripts/serve_general_reward.py`: reward service backends (expose `GET /health` and `POST /`).

## Dataset

The repository ships prompt-only data used by the release:

- `dataset/final/`: the base prompt split used for training, validation, and dynamic regularization.
- `dataset/enhanced/`: expanded prompt variants used for richer post-training supervision.

The prompt-processing helpers under `scripts/` are configured to read and write these repository-local directories by default.

## License

This project is licensed under the [MIT License](LICENSE).

The top-level `licenses/` directory is reserved for bundled third-party source code that remains under its upstream license:

- `flow_grpo/` includes adapted `Flow-GRPO` code. See [`licenses/FLOW_GRPO_LICENSE`](licenses/FLOW_GRPO_LICENSE).
- `reward_server/depth_anything_3/` includes modified `Depth Anything 3` code. See [`licenses/DEPTH_ANYTHING_3_LICENSE`](licenses/DEPTH_ANYTHING_3_LICENSE).

Unless a file states otherwise, the rest of this repository is covered by the root MIT license. Please review the third-party license files before redistributing derivative work based on the bundled upstream code.

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{wang2026worldr1,
  title     = {World-R1: Reinforcing 3{D} Constraints for Text-to-Video Generation},
  author    = {Wang, Weijie and He, Xiaoxuan and Gu, Youping and Yang, Yifan and Zhang, Zeyu and He, Yefei and Ding, Yanbo and Hu, Xirui and Chen, Donny Y. and He, Zhiyuan and Yang, Yuqing and Zhuang, Bohan},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {126569--126597},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/wang26bs.html}
}
```

## Acknowledgements

World-R1 builds on top of several strong open-source projects and model ecosystems, including [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Flow-GRPO](https://github.com/yifan123/flow_grpo), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). We thank the original authors and maintainers for making those foundations available.

## Support

See [SUPPORT.md](SUPPORT.md) for usage support and [SECURITY.md](SECURITY.md) for vulnerability reporting.

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately. Simply follow the instructions provided by the bot. You will
only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information, see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
