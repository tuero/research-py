"""Drive a seeded CartPole episode with a handwritten controller."""

from research.envs.cart_pole import Action
from research.envs.cart_pole.adapters import make_env


def main() -> None:
    env = make_env(seed=42, max_steps=100)
    obs = env.reset(seed=42)
    for step in range(1, 101):
        action = Action.RIGHT if obs[2] + 0.1 * obs[3] > 0 else Action.LEFT
        result = env.step(action)
        obs = result.observation
        if result.reward != 1:
            raise RuntimeError("expected unit reward")
        if result.done:
            print(
                f"Episode reward: {step}; terminated: {result.terminated}; truncated: {result.truncated}"
            )
            return
    raise RuntimeError("episode did not finish")


if __name__ == "__main__":
    main()
