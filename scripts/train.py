import argparse

from colorpush.training.train import train

from _common import add_config_argument
from _common import add_env_arguments
from _common import load_optional_config
from _common import resolve_algorithm
from _common import resolve_env_options
from _common import resolve_save_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ColorPush policy.")
    add_config_argument(parser)
    add_env_arguments(parser)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--checkpoint-freq", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save-name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_optional_config(args.config)
    env_options = resolve_env_options(args, config)
    algorithm = resolve_algorithm(args, config)
    policy = config.algorithm.policy if config else "MultiInputPolicy"
    total_timesteps = (
        args.total_timesteps
        if args.total_timesteps is not None
        else (config.algorithm.total_timesteps if config else 300_000)
    )
    checkpoint_freq = (
        args.checkpoint_freq
        if args.checkpoint_freq is not None
        else (config.algorithm.checkpoint_freq if config else 0)
    )
    seed = args.seed if args.seed is not None else (config.algorithm.seed if config else 0)
    log_dir = config.log_dir if config else "runs"
    model_dir = config.model_dir if config else "models"
    model_kwargs = config.algorithm.hyperparameters if config else {}
    save_name = resolve_save_name(args, config)
    output_path = train(
        env_id=env_options["env_id"],
        algorithm=algorithm,
        policy=policy,
        total_timesteps=total_timesteps,
        seed=seed,
        reward_type=env_options["reward_type"],
        control_type=env_options["control_type"],
        render_mode=env_options["render_mode"],
        renderer=env_options["renderer"],
        block_gripper=env_options["block_gripper"],
        lock_push_height=env_options["lock_push_height"],
        push_height=env_options["push_height"],
        log_dir=log_dir,
        model_dir=model_dir,
        checkpoint_freq=checkpoint_freq,
        task_kwargs=env_options["task_kwargs"],
        save_name=save_name,
        **model_kwargs,
    )
    print(output_path)


if __name__ == "__main__":
    main()
