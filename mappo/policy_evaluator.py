
import numpy as np
import torch

from environment.cyborg_setup import create_cyborg_environment

from mappo.environment_runner import (
    CAGE4MAPPOEnvironmentRunner
)


class PolicyEvaluator:
    """
    Multi-episode evaluator for SAGE-Defence MAPPO policies.

    Evaluates a fixed policy across multiple CAGE4 seeds.

    No training, replay, or drift adaptation is performed.
    """

    def __init__(
        self,
        actors,
        trainer,
        max_steps=100,
        device="cpu"
    ):

        self.actors = actors
        self.trainer = trainer
        self.max_steps = max_steps
        self.device = device

    # -------------------------------------------------
    # Capture model parameters
    # -------------------------------------------------

    def _capture_parameters(self):

        actor_parameters = {
            name: [
                parameter.detach().clone()
                for parameter in actor.parameters()
            ]
            for name, actor in self.actors.items()
        }

        critic_parameters = [
            parameter.detach().clone()
            for parameter in self.trainer.critic.parameters()
        ]

        return actor_parameters, critic_parameters

    # -------------------------------------------------
    # Verify model parameters
    # -------------------------------------------------

    def _verify_parameters(
        self,
        actor_parameters,
        critic_parameters
    ):

        for name, actor in self.actors.items():

            for before, after in zip(
                actor_parameters[name],
                actor.parameters()
            ):

                if not torch.equal(before, after.detach()):
                    raise RuntimeError(
                        f"Actor parameters changed during evaluation: {name}"
                    )

        for before, after in zip(
            critic_parameters,
            self.trainer.critic.parameters()
        ):

            if not torch.equal(before, after.detach()):
                raise RuntimeError(
                    "Critic parameters changed during evaluation"
                )

        return True

    # -------------------------------------------------
    # Evaluate multiple episodes
    # -------------------------------------------------

    def evaluate(
        self,
        seeds=None,
        num_episodes=5
    ):

        if seeds is None:
            seeds = list(range(100, 100 + num_episodes))

        else:
            seeds = list(seeds)

        if not seeds:
            raise ValueError(
                "At least one evaluation seed is required"
            )

        if len(seeds) != len(set(seeds)):
            raise ValueError(
                "Evaluation seeds must be unique"
            )

        # Save original training/evaluation mode
        actor_modes = {
            name: actor.training
            for name, actor in self.actors.items()
        }

        critic_mode = self.trainer.critic.training

        # Capture model weights
        actor_before, critic_before = (
            self._capture_parameters()
        )

        # Evaluation mode
        for actor in self.actors.values():
            actor.eval()

        self.trainer.critic.eval()

        episode_results = []

        action_totals = {}

        try:

            # -----------------------------------------
            # Run independent CAGE4 episodes
            # -----------------------------------------

            for seed in seeds:

                print(
                    f"\nEvaluating episode with seed {seed}..."
                )

                cyborg = create_cyborg_environment(
                    steps=self.max_steps,
                    seed=seed
                )

                runner = CAGE4MAPPOEnvironmentRunner(
                    cyborg=cyborg,
                    actors=self.actors,
                    trainer=self.trainer,
                    max_steps=self.max_steps,
                    device=self.device
                )

                result = runner.evaluate_episode(
                    seed=seed
                )

                episode_results.append(result)

                # Aggregate action counts
                for action, count in result[
                    "action_counts"
                ].items():

                    action_totals[action] = (
                        action_totals.get(action, 0) + count
                    )

                print(
                    f"Reward: {result['episode_reward']:.3f}"
                )

                print(
                    f"Steps: {result['episode_steps']}"
                )

        finally:

            # Restore original network modes
            for name, actor in self.actors.items():
                actor.train(actor_modes[name])

            self.trainer.critic.train(critic_mode)

        # ---------------------------------------------
        # Verify no model parameters changed
        # ---------------------------------------------

        self._verify_parameters(
            actor_before,
            critic_before
        )

        # ---------------------------------------------
        # Calculate evaluation statistics
        # ---------------------------------------------

        rewards = np.asarray(
            [
                result["episode_reward"]
                for result in episode_results
            ],
            dtype=np.float64
        )

        episode_lengths = np.asarray(
            [
                result["episode_steps"]
                for result in episode_results
            ],
            dtype=np.float64
        )

        average_rewards = np.asarray(
            [
                result["average_team_reward_per_step"]
                for result in episode_results
            ],
            dtype=np.float64
        )

        completed_episodes = sum(
            result["episode_done"]
            for result in episode_results
        )

        truncated_episodes = sum(
            result["truncated"]
            for result in episode_results
        )

        statistics = {

            "number_of_episodes": len(episode_results),

            "evaluation_seeds": seeds,

            "mean_episode_reward": float(
                np.mean(rewards)
            ),

            "std_episode_reward": float(
                np.std(rewards)
            ),

            "mean_reward_per_step": float(
                np.mean(average_rewards)
            ),

            "mean_episode_length": float(
                np.mean(episode_lengths)
            ),

            "std_episode_length": float(
                np.std(episode_lengths)
            ),

            "termination_rate": float(
                completed_episodes / len(episode_results)
            ),

            "truncation_rate": float(
                truncated_episodes / len(episode_results)
            ),

            "action_totals": action_totals,

            "model_parameters_unchanged": True
        }

        return {
            "statistics": statistics,
            "episodes": episode_results
        }
