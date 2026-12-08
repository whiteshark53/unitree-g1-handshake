import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn
from envs import G1BHandshakeEnv

WEIGHTS_PATH = str(Path(__file__).resolve().parents[1] / "models/g1b_policy_export.npz")

env = G1BHandshakeEnv(render_mode="human", curriculum_stage=2)

try:
    policy = ActorCriticPolicy(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: 3e-4,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        activation_fn=nn.Tanh,
    )

    weights = np.load(WEIGHTS_PATH)
    state_dict = {
        key: torch.from_numpy(weights[key].copy())
        for key in weights.files
    }

    policy.load_state_dict(state_dict, strict=True)
    policy.set_training_mode(False)

    print("POLICY LOADED")
    print("Tensors:", len(state_dict))
    print("Parameters:", sum(x.numel() for x in policy.parameters()))

    obs, info = env.reset()
    env.render()

    print("\n========== VISUAL HANDSHAKE TEST ==========")

    for step in range(600):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        env.render()
        time.sleep(0.02)

        if step < 120:
            home_error = float(np.linalg.norm(
                env.data.qpos[env.qpos_ids] - env.home
            ))
            palm_state = env._palm_state()
            opposition = float(palm_state[3])
            orientation_error = float(palm_state[4])

            print(
                f"step={step:3d} | "
                f"phase={info.get('phase', '?')} | "
                f"home_error={home_error:.4f} | "
                f"distance={info.get('surface_distance', float('nan')):.4f} | "
                f"opposition={opposition:.4f} | "
                f"orientation={orientation_error:.4f} | "
                f"contact={info.get('physical_contact', False)} | "
                f"reached={info.get('handshake_reached', False)} | "
                f"hold_count={env.hold_count} | "
                f"approach_steps={env.approach_steps}"
            )

        if terminated or truncated:
            print("\nEPISODE FINISHED")
            print("Info:", info)

            actual = env.data.qpos[env.qpos_ids].copy()
            home = env.home.copy()
            error_deg = np.degrees(actual - home)

            print("\n===== FINAL HOME ERROR =====")
            for name, current, target, error in zip(
                env.ARM_JOINTS, actual, home, error_deg
            ):
                print(
                    f"{name}: actual={np.degrees(current):+.2f} deg | "
                    f"home={np.degrees(target):+.2f} deg | "
                    f"error={error:+.2f} deg"
                )

            print("TOTAL ERROR:", np.linalg.norm(actual - home), "rad")
            print("RETURN STABLE COUNT:", env.return_stable_count)
            break

    input("\nНажми Enter для закрытия Viewer...")

finally:
    env.close()
