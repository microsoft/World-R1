#!/usr/bin/env python3
"""HTTP server for the World-R1 multi-GPU 3D reward backend."""

import argparse
import os
import pickle
import signal
import sys
import traceback

from flask import Blueprint, Flask, jsonify, request

from reward_server.reward_3d import MultiGPUReward3DManager

root = Blueprint("root", __name__)
reward_3d_manager = None


def signal_handler(sig, frame):
    del sig, frame
    global reward_3d_manager
    print("\nReceived shutdown signal. Cleaning up...")
    if reward_3d_manager is not None:
        reward_3d_manager.shutdown()
    sys.exit(0)


def create_app(scorer_type: str = "qwen", use_lpips: bool = True, manager=None):
    global reward_3d_manager
    if manager is not None:
        reward_3d_manager = manager
    else:
        print(f"Initializing multi-GPU 3D reward server (scorer: {scorer_type}, lpips: {use_lpips})...")
        reward_3d_manager = MultiGPUReward3DManager(scorer_type=scorer_type, use_lpips=use_lpips)
        reward_3d_manager.initialize()
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    app = Flask(__name__)
    app.register_blueprint(root)
    return app


@root.route("/health", methods=["GET"])
def health():
    ready = reward_3d_manager is not None and reward_3d_manager.is_ready
    status_code = 200 if ready else 503
    return (
        jsonify(
            {
                "status": "ok" if ready else "not_ready",
                "ready": ready,
                "num_gpus": reward_3d_manager.num_gpus if reward_3d_manager is not None else 0,
            }
        ),
        status_code,
    )


@root.route("/", methods=["POST"])
def inference():
    data = request.get_data()
    try:
        payload = pickle.loads(data)
        batch_videos = payload["videos"]
        batch_prompts = payload["prompts"]
        batch_camera_trajectories = payload.get("camera_trajectories")
        batch_size = len(batch_videos)

        global reward_3d_manager
        if reward_3d_manager is None:
            return b"3D reward server is not initialized", 503

        outputs, details = reward_3d_manager.compute_batch_scores_with_details(
            batch_videos,
            batch_prompts,
            camera_trajectories=batch_camera_trajectories,
        )
        return pickle.dumps({"outputs": outputs, "details": details}), 200
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        return tb.encode("utf-8"), 500


HOST = "127.0.0.1"
PORT = 8089


if __name__ == "__main__":
    import multiprocessing as mp

    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(description="3D reward server")
    parser.add_argument("--host", default=os.getenv("REWARD_3D_HOST", HOST))
    parser.add_argument("--port", type=int, default=int(os.getenv("REWARD_3D_PORT", PORT)))
    parser.add_argument(
        "--scorer",
        type=str,
        choices=["qwen", "openai"],
        default=os.getenv("REWARD_3D_SCORER", "qwen"),
    )
    parser.add_argument("--lpips", dest="lpips", action="store_true")
    parser.add_argument("--no-lpips", dest="lpips", action="store_false")
    parser.set_defaults(
        lpips=os.getenv("REWARD_3D_USE_LPIPS", "1").strip().lower() not in {"0", "false", "no"}
    )
    args = parser.parse_args()

    create_app(scorer_type=args.scorer, use_lpips=args.lpips).run(
        host=args.host, port=args.port, threaded=True
    )
