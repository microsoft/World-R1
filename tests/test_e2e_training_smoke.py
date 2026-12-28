"""End-to-end CPU smoke test: HTTP reward servers + PEFT LoRA Flow-GRPO training + checkpoint resume."""

import os
import tempfile
import threading
import types
import unittest
from werkzeug.serving import make_server

import torch
import torch.nn as nn
from diffusers import FlowMatchEulerDiscreteScheduler

from config.world_r1 import world_r1_debug
from flow_grpo.rewards import wait_for_reward_server
from reward_server.general_reward import MultiGPUGeneralRewardManager
from scripts import serve_general_reward, serve_reward_3d
from scripts.train_world_r1 import run_training


class _StubReward3DManager:
    def __init__(self):
        self.num_gpus = 1
        self.is_ready = True

    def compute_batch_scores_with_details(self, batch_videos, batch_prompts, camera_trajectories=None):
        outputs = []
        details = []
        for idx, (frames, prompt) in enumerate(zip(batch_videos, batch_prompts)):
            # Deterministic non-constant score so per-prompt std > 0 across rollouts
            score = 0.5 + 0.1 * ((len(frames[0]) + idx) % 5)
            outputs.append(score * 3.0)
            details.append(
                {
                    "video_id": idx,
                    "prompt": prompt,
                    "gs_score": score,
                    "meta_score": score,
                    "camera_motion_score": score,
                    "final_score": score * 3.0,
                    "gs_video_path": "",
                    "meta_view_path": "",
                    "trajectory_comparison_path": "",
                }
            )
        return outputs, details


class _MockTokenizer:
    def __init__(self):
        self._vocab = {}
        self._inv = {}

    def _id_for(self, token: str) -> int:
        if token not in self._vocab:
            idx = len(self._vocab) + 1
            self._vocab[token] = idx
            self._inv[idx] = token
        return self._vocab[token]

    def __call__(self, prompts, padding="max_length", max_length=16, truncation=True, **kwargs):
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = []
        masks = []
        for text in prompts:
            words = text.split()[:max_length]
            row = [self._id_for(w) for w in words]
            mask = [1] * len(row)
            pad = max_length - len(row)
            ids.append(row + [0] * pad)
            masks.append(mask + [0] * pad)
        return types.SimpleNamespace(
            input_ids=torch.tensor(ids, dtype=torch.long),
            attention_mask=torch.tensor(masks, dtype=torch.long),
        )

    def batch_decode(self, token_ids, skip_special_tokens=True):
        out = []
        for row in token_ids:
            words = [self._inv.get(int(tok), "") for tok in row if int(tok) != 0]
            out.append(" ".join(w for w in words if w))
        return out


class _MockTextEncoder(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(256, dim)

    @property
    def device(self):
        return self.emb.weight.device

    @property
    def dtype(self):
        return self.emb.weight.dtype

    def forward(self, input_ids, attention_mask=None):
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids.clamp(0, 255)))


class _AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class _MockWanTransformer(nn.Module):
    def __init__(self, channels: int = 4, cond_dim: int = 8):
        super().__init__()
        self.config = _AttrDict(in_channels=channels, _name_or_path="mock-wan")
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(cond_dim, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    @property
    def dtype(self):
        return self.to_q.weight.dtype

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_kwargs=None, return_dict=False):
        x = hidden_states.permute(0, 2, 3, 4, 1)  # [B, T, H, W, C]
        q = self.to_q(x)
        k = self.to_k(encoder_hidden_states.mean(dim=1)).view(-1, 1, 1, 1, x.shape[-1])
        t_scale = (timestep.float() / 1000.0).view(-1, 1, 1, 1, 1)
        out = self.to_out[0](torch.tanh(q + 0.1 * k) + 0.05 * t_scale)
        return (out.permute(0, 4, 1, 2, 3).contiguous(),)


class _MockVAE(nn.Module):
    def __init__(self, channels: int = 4):
        super().__init__()
        self.config = types.SimpleNamespace(
            z_dim=channels,
            latents_mean=[0.0] * channels,
            latents_std=[1.0] * channels,
        )
        self.conv = nn.Conv3d(channels, 3, kernel_size=1)

    @property
    def dtype(self):
        return self.conv.weight.dtype

    def decode(self, latents, return_dict=False):
        # Upsample spatially & temporally just enough to produce valid RGB video [B, 3, T, H, W]
        out = torch.sigmoid(self.conv(latents))
        return (out,)


class _MockVideoProcessor:
    def postprocess_video(self, video, output_type="pt"):
        # [B, C, T, H, W] -> [B, T, C, H, W] in [0, 1]
        return video.permute(0, 2, 1, 3, 4).clamp(0.0, 1.0).contiguous()


class _MockWanPipeline:
    def __init__(self, channels: int = 4):
        self.transformer = _MockWanTransformer(channels=channels)
        self.vae = _MockVAE(channels=channels)
        self.text_encoder = _MockTextEncoder()
        self.tokenizer = _MockTokenizer()
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        self.video_processor = _MockVideoProcessor()
        self.vae_scale_factor_temporal = 4
        self.config = types.SimpleNamespace(boundary_ratio=None, expand_timesteps=False)
        self._guidance_scale = 5.0

    @property
    def _execution_device(self):
        return next(self.transformer.parameters()).device

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1.0

    def check_inputs(self, *args, **kwargs):
        return None

    def encode_prompt(self, prompt=None, negative_prompt=None, do_classifier_free_guidance=True,
                      num_videos_per_prompt=1, prompt_embeds=None, negative_prompt_embeds=None,
                      max_sequence_length=16, device=None):
        return prompt_embeds, negative_prompt_embeds

    def progress_bar(self, total=None):
        class _Bar:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def update(self, n=1):
                pass

        return _Bar()

    def maybe_free_model_hooks(self):
        pass


class _ServerThread:
    def __init__(self, app):
        self.server = make_server("127.0.0.1", 0, app, threaded=True)
        self.port = self.server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.thread.join(timeout=5)


class EndToEndTrainingSmokeTest(unittest.TestCase):
    def test_full_http_reward_lora_training_and_resume(self):
        # 1. Start both real Flask reward servers on ephemeral localhost ports
        app_3d = serve_reward_3d.create_app(manager=_StubReward3DManager())
        gen_mgr = MultiGPUGeneralRewardManager(
            score_fn=lambda imgs, prompt: [0.4 + 0.05 * len(prompt.split()) for _ in imgs]
        )
        gen_mgr.initialize()
        app_gen = serve_general_reward.create_app(manager=gen_mgr)

        srv_3d = _ServerThread(app_3d).start()
        srv_gen = _ServerThread(app_gen).start()
        self.addCleanup(srv_3d.stop)
        self.addCleanup(srv_gen.stop)
        self.addCleanup(gen_mgr.shutdown)

        self.assertTrue(wait_for_reward_server(srv_3d.url, timeout=10, poll_interval=0.1))
        self.assertTrue(wait_for_reward_server(srv_gen.url, timeout=10, poll_interval=0.1))

        old_3d = os.environ.get("REWARD_3D_SERVER_URL")
        old_gen = os.environ.get("GENERAL_REWARD_SERVER_URL")
        os.environ["REWARD_3D_SERVER_URL"] = srv_3d.url
        os.environ["GENERAL_REWARD_SERVER_URL"] = srv_gen.url

        def _restore_env():
            if old_3d is None:
                os.environ.pop("REWARD_3D_SERVER_URL", None)
            else:
                os.environ["REWARD_3D_SERVER_URL"] = old_3d
            if old_gen is None:
                os.environ.pop("GENERAL_REWARD_SERVER_URL", None)
            else:
                os.environ["GENERAL_REWARD_SERVER_URL"] = old_gen

        self.addCleanup(_restore_env)

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            os.makedirs(dataset_dir)
            with open(os.path.join(dataset_dir, "train.txt"), "w", encoding="utf-8") as f:
                f.write("Camera push in. A wooden cabin in snowy mountains.\n")
                f.write("Camera pan left. A lighthouse beside crashing waves.\n")
            with open(os.path.join(dataset_dir, "test.txt"), "w", encoding="utf-8") as f:
                f.write("Camera orbit left. A ceramic teapot on an oak table.\n")
            with open(os.path.join(dataset_dir, "dynamic.txt"), "w", encoding="utf-8") as f:
                f.write("A golden retriever running across a grassy park.\n")

            save_dir = os.path.join(tmpdir, "run_out")
            cfg = world_r1_debug()
            cfg.dataset = dataset_dir
            cfg.save_dir = save_dir
            cfg.logdir = os.path.join(tmpdir, "logs")
            cfg.height = 32
            cfg.width = 32
            cfg.frames = 9
            cfg.text_max_length = 16
            cfg.sample.num_steps = 3
            cfg.sample.eval_num_steps = 2
            cfg.sample.noise_wrap_flow_scale = 2
            cfg.sample.wrap_strength = 0.35
            cfg.sample.wrap_injection_mode = "stepwise_delta"
            cfg.sample.stepwise_guidance_steps = 2
            cfg.sample.save_rl_videos = False
            cfg.train.timestep_fraction = 0.67
            cfg.train.beta = 0.01
            cfg.train.ema = True
            cfg.num_epochs = 2
            cfg.save_freq = 1
            cfg.eval_freq = 1
            cfg.use_wandb = False

            pipe = _MockWanPipeline(channels=4)
            target_modules = ["to_q", "to_k", "to_out.0"]

            result1 = run_training(cfg, pipeline=pipe, lora_target_modules=target_modules)
            self.assertGreaterEqual(result1["global_step"], 4)
            self.assertIsNotNone(result1["last_checkpoint"])
            self.assertTrue(os.path.isdir(os.path.join(result1["last_checkpoint"], "lora")))
            self.assertTrue(os.path.isfile(os.path.join(result1["last_checkpoint"], "ema.pt")))
            self.assertTrue(os.path.isfile(os.path.join(result1["last_checkpoint"], "trainer_state.json")))

            for row in result1["history"]:
                self.assertTrue(torch.isfinite(torch.tensor(row["loss"])))
                self.assertTrue(torch.isfinite(torch.tensor(row["kl_loss"])))

            # Verify LoRA B weights moved away from zero init (real gradient update occurred!)
            lora_b_norms = [
                p.detach().norm().item()
                for name, p in pipe.transformer.named_parameters()
                if "lora_B" in name
            ]
            self.assertTrue(len(lora_b_norms) > 0)
            self.assertGreater(max(lora_b_norms), 0.0)

            # 2. Resume from saved checkpoint and train 1 additional epoch
            cfg_resume = world_r1_debug()
            cfg_resume.dataset = dataset_dir
            cfg_resume.save_dir = save_dir
            cfg_resume.logdir = os.path.join(tmpdir, "logs")
            cfg_resume.height = 32
            cfg_resume.width = 32
            cfg_resume.frames = 9
            cfg_resume.text_max_length = 16
            cfg_resume.sample.num_steps = 3
            cfg_resume.sample.eval_num_steps = 2
            cfg_resume.sample.noise_wrap_flow_scale = 2
            cfg_resume.sample.wrap_strength = 0.35
            cfg_resume.sample.save_rl_videos = False
            cfg_resume.train.timestep_fraction = 0.67
            cfg_resume.train.beta = 0.01
            cfg_resume.train.ema = True
            cfg_resume.num_epochs = 3
            cfg_resume.save_freq = 1
            cfg_resume.eval_freq = 1
            cfg_resume.use_wandb = False
            cfg_resume.resume_from = save_dir

            pipe_resume = _MockWanPipeline(channels=4)
            result2 = run_training(cfg_resume, pipeline=pipe_resume, lora_target_modules=target_modules)
            self.assertGreater(result2["global_step"], result1["global_step"])

    def test_mixgrpo_windowed_sde_best_lora_and_auto_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            os.makedirs(dataset_dir, exist_ok=True)
            with open(os.path.join(dataset_dir, "train.txt"), "w", encoding="utf-8") as f:
                f.write("Camera orbit right. A sunlit stone courtyard.\n")
                f.write("Camera push in. A timber cabin in pine woods.\n")
            with open(os.path.join(dataset_dir, "test.txt"), "w", encoding="utf-8") as f:
                f.write("Camera pan left. A harbor pier at sunrise.\n")

            save_dir = os.path.join(tmpdir, "fast_run")
            cfg = world_r1_debug()
            cfg.dataset = dataset_dir
            cfg.save_dir = save_dir
            cfg.logdir = os.path.join(tmpdir, "logs")
            cfg.height = 32
            cfg.width = 32
            cfg.frames = 9
            cfg.text_max_length = 16
            cfg.sample.num_steps = 4
            cfg.sample.eval_num_steps = 2
            cfg.sample.sde_window_size = 2
            cfg.sample.sde_window_range = (1, 4)
            cfg.sample.noise_wrap_flow_scale = 2
            cfg.sample.wrap_strength = 0.35
            cfg.sample.save_rl_videos = False
            cfg.train.cfg_uncond_no_grad = True
            cfg.train.beta = 0.01
            cfg.train.ema = True
            cfg.offload_text_encoder = True
            cfg.eval_at_start = True
            cfg.resume_from = "auto"
            cfg.num_epochs = 1
            cfg.save_freq = 1
            cfg.eval_freq = 1
            cfg.use_wandb = False

            call_counter = {"n": 0}

            def _stub_reward_fn(videos, prompts, metadata, only_strict=True):
                del videos, metadata, only_strict
                call_counter["n"] += 1
                bsz = len(prompts)
                vals = [1.0 + 0.1 * call_counter["n"] + 0.05 * idx for idx in range(bsz)]
                return (
                    {
                        "reward_3d": vals,
                        "reward_general": [0.2] * bsz,
                        "reward_total": [v + 0.2 for v in vals],
                        "score_reconstruction": [0.5] * bsz,
                        "score_meta_view": [0.4] * bsz,
                        "score_trajectory_alignment": [0.3] * bsz,
                    },
                    {},
                )

            pipe = _MockWanPipeline(channels=4)
            target_modules = ["to_q", "to_k", "to_out.0"]
            res1 = run_training(
                cfg,
                pipeline=pipe,
                reward_fn=_stub_reward_fn,
                eval_reward_fn=_stub_reward_fn,
                lora_target_modules=target_modules,
            )
            self.assertGreaterEqual(res1["global_step"], 2)
            # Step 0 must still have exact on-policy ratio == 1.0 under MixGRPO + cfg_uncond_no_grad!
            self.assertAlmostEqual(res1["history"][0]["approx_kl"], 0.0, places=5)
            self.assertTrue(os.path.isdir(os.path.join(save_dir, "best_lora")))
            self.assertTrue(os.path.isfile(os.path.join(save_dir, "best_lora", "metrics.json")))
            self.assertTrue(os.path.isdir(os.path.join(save_dir, "final_lora")))

            # Auto-resume from the same save_dir for 1 more epoch
            cfg.num_epochs = 2
            pipe2 = _MockWanPipeline(channels=4)
            res2 = run_training(
                cfg,
                pipeline=pipe2,
                reward_fn=_stub_reward_fn,
                eval_reward_fn=_stub_reward_fn,
                lora_target_modules=target_modules,
            )
            self.assertGreater(res2["global_step"], res1["global_step"])


if __name__ == "__main__":
    unittest.main()
