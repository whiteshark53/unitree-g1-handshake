import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs import G1BHandshakeEnv

WEIGHTS_PATH = ROOT / "models" / "g1b_policy_learned_return_500k_export.npz"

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
    print("LEARNED PPO POLICY LOADED")
    print("Tensors:", len(state_dict))
    print("Parameters:", sum(x.numel() for x in policy.parameters()))

    obs, info = env.reset()
    env.render()

    print("\n========== LEARNED RETURN VISUAL TEST ==========")
    previous_state = None

    for step in range(600):
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        time.sleep(0.02)

        target = env.return_target
        actual = env.data.qpos[env.qpos_ids]
        return_error = float(np.linalg.norm(actual - target))

        palm_state = env._palm_state()
        opposition = float(palm_state[3])
        orientation_error = float(palm_state[4])

        phase = info.get("phase", "?")
        contact = info.get("physical_contact", False)
        reached = info.get("handshake_reached", False)
        state = (phase, contact, reached)

        if step % 10 == 0 or state != previous_state:
            print(
                f"step={step:3d} | phase={phase} | "
                f"return_error={return_error:.4f} | "
                f"distance={info.get('surface_distance', float('nan')):.4f} | "
                f"opposition={opposition:.4f} | "
                f"orientation={orientation_error:.4f} | "
                f"contact={contact} | reached={reached} | "
                f"hold_count={env.hold_count}"
            )

        previous_state = state

        if terminated or truncated:
            print("\nEPISODE FINISHED")
            print("Info:", info)

            actual = env.data.qpos[env.qpos_ids].copy()
            target = env.return_target.copy()
            error_deg = np.degrees(actual - target)

            print("\n===== FINAL RETURN TARGET ERROR =====")
            for name, current, goal, error in zip(
                env.ARM_JOINTS, actual, target, error_deg
            ):
                print(
                    f"{name}: actual={np.degrees(current):+.2f} deg | "
                    f"target={np.degrees(goal):+.2f} deg | "
                    f"error={error:+.2f} deg"
                )

            print("TOTAL RETURN ERROR:", np.linalg.norm(actual - target), "rad")
            print("RETURN STABLE COUNT:", env.return_stable_count)

            print("\n===== ACTIVE MUJOCO CONTACTS =====")
            print("ncon:", env.data.ncon)

            for i in range(env.data.ncon):
                c = env.data.contact[i]
                details = []

                for gid in (int(c.geom1), int(c.geom2)):
                    gname = mujoco.mj_id2name(
                        env.model, mujoco.mjtObj.mjOBJ_GEOM, gid
                    )
                    bid = int(env.model.geom_bodyid[gid])
                    bname = mujoco.mj_id2name(
                        env.model, mujoco.mjtObj.mjOBJ_BODY, bid
                    )
                    details.append(
                        f"geom={gname!r}, body={bname!r}"
                    )

                force = np.zeros(6)
                mujoco.mj_contactForce(env.model, env.data, i, force)

                print(
                    f"{details[0]} <-> {details[1]} | "
                    f"dist={c.dist:+.6f} m | "
                    f"normal_force={force[0]:.4f} N"
                )
            break

    input("\nНажми Enter для закрытия Viewer...")

finally:
    env.close()
