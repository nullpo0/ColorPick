import argparse
from pathlib import Path

from colorpush.training.evaluate import evaluate

from _common import add_config_argument
from _common import add_env_arguments
from _common import load_optional_config
from _common import resolve_algorithm
from _common import resolve_env_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ColorPush policy.")
    parser.add_argument("model_path", type=Path)
    add_config_argument(parser)
    add_env_arguments(parser)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_config(args.config)
    env_options = resolve_env_options(args, config)
    algorithm = resolve_algorithm(args, config)
    metrics = evaluate(
        model_path=args.model_path,
        env_id=env_options["env_id"],
        algorithm=algorithm,
        episodes=args.episodes,
        seed=args.seed,
        reward_type=env_options["reward_type"],
        control_type=env_options["control_type"],
        renderer=env_options["renderer"],
        block_gripper=env_options["block_gripper"],
        lock_push_height=env_options["lock_push_height"],
        push_height=env_options["push_height"],
        device=args.device,
        task_kwargs=env_options["task_kwargs"],
    )
    print(metrics)


if __name__ == "__main__":
    main()
