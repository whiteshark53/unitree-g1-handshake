from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from envs import G1BHandshakeEnv

WEIGHTS_PATH = ROOT / "models" / "g1b_policy_stage2_final_757904_export.npz"


def load_policy(env):
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Policy weights not found: {WEIGHTS_PATH}")

    policy = ActorCriticPolicy(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: 3e-4,
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
        activation_fn=nn.Tanh,
    )

    weights = np.load(WEIGHTS_PATH)
    state_dict = {
        key: torch.from_numpy(weights[key].copy())
        for key in weights.files
    }
    policy.load_state_dict(state_dict, strict=True)
    policy.set_training_mode(False)

    return policy


def main():
    env = G1BHandshakeEnv(
        render_mode="human",
        curriculum_stage=2,
    )

    try:
        policy = load_policy(env)
        print("G1 HANDSHAKE: policy loaded")
        print("Weights:", WEIGHTS_PATH.name)

        obs, info = env.reset()
        print("G1 HANDSHAKE: simulation started")
        print("Start pose (deg):", np.round(np.degrees(env.home), 2))

        step = 0

        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()

            step += 1

            if step % 25 == 0 or terminated or truncated:
                print(
                    f"step={step} | "
                    f"phase={info.get('phase')} | "
                    f"distance={info.get('surface_distance', float('nan')):.4f} | "
                    f"contact={info.get('physical_contact')} | "
                    f"reached={info.get('handshake_reached')} | "
                    f"return_error={info.get('return_error', float('nan')):.5f}"
                )

            if terminated or truncated:
                print("\nG1 HANDSHAKE: episode finished")
                print("Success:", info.get("success"))
                print("Return stable count:", info.get("return_stable_count"))
                print("Final info:", info)
                break

        input("\nPress Enter to close the simulation...")

    except KeyboardInterrupt:
        print("\nG1 HANDSHAKE: interrupted by user")

    finally:
        env.close()
        print("G1 HANDSHAKE: environment closed")


if __name__ == "__main__":
    main()
