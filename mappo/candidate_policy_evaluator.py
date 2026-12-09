
import numpy as np
import torch

from mappo.policy_evaluator import PolicyEvaluator


class CandidatePolicyEvaluator:
    """
    Compares an active MAPPO policy against a candidate MAPPO policy.

    Both policies are evaluated using identical CAGE4 seeds.

    Evaluation does not perform training, replay, or drift adaptation.
    """

    def __init__(
        self,
        max_steps=100,
        device="cpu"
    ):
        self.max_steps = max_steps
        self.device = device

    # -------------------------------------------------
    # Capture model parameters
    # -------------------------------------------------

    @staticmethod
    def _capture_parameters(actors, trainer):

        actor_parameters = {
            name: [
                parameter.detach().clone()
                for parameter in actor.parameters()
            ]
            for name, actor in actors.items()
        }

        critic_parameters = [
            parameter.detach().clone()
            for parameter in trainer.critic.parameters()
        ]

        return actor_parameters, critic_parameters

    # -------------------------------------------------
    # Verify model parameters
    # -------------------------------------------------

    @staticmethod
    def _verify_parameters(
        actors,
        trainer,
        actor_before,
        critic_before
    ):

        for name, actor in actors.items():

            for before, after in zip(
                actor_before[name],
                actor.parameters()
            ):

                if not torch.equal(before, after.detach()):
                    raise RuntimeError(
                        f"Actor parameters changed: {name}"
                    )

        for before, after in zip(
            critic_before,
            trainer.critic.parameters()
        ):

            if not torch.equal(before, after.detach()):
                raise RuntimeError(
                    "Critic parameters changed during evaluation"
                )

        return True

    # -------------------------------------------------
    # Evaluate one policy
    # -------------------------------------------------

    def _evaluate_policy(
        self,
        actors,
        trainer,
        seeds
    ):

        evaluator = PolicyEvaluator(
            actors=actors,
            trainer=trainer,
            max_steps=self.max_steps,
            device=self.device
        )

        return evaluator.evaluate(seeds=seeds)

    # -------------------------------------------------
    # Compare active and candidate policies
    # -------------------------------------------------

    def compare(
        self,
        active_trainer,
        candidate_trainer,
        seeds
    ):

        if not seeds:
            raise ValueError(
                "At least one evaluation seed is required"
            )

        seeds = list(seeds)

        if len(seeds) != len(set(seeds)):
            raise ValueError(
                "Evaluation seeds must be unique"
            )

        if active_trainer is candidate_trainer:
            raise ValueError(
                "Active and candidate trainers must be different"
            )

        # Capture active policy parameters
        active_before = self._capture_parameters(
            active_trainer.actors,
            active_trainer
        )

        # Capture candidate policy parameters
        candidate_before = self._capture_parameters(
            candidate_trainer.actors,
            candidate_trainer
        )

        # ---------------------------------------------
        # Evaluate active policy
        # ---------------------------------------------

        print("\nEvaluating ACTIVE policy...")

        active_results = self._evaluate_policy(
            actors=active_trainer.actors,
            trainer=active_trainer,
            seeds=seeds
        )

        # ---------------------------------------------
        # Evaluate candidate policy
        # ---------------------------------------------

        print("\nEvaluating CANDIDATE policy...")

        candidate_results = self._evaluate_policy(
            actors=candidate_trainer.actors,
            trainer=candidate_trainer,
            seeds=seeds
        )

        # ---------------------------------------------
        # Verify parameters unchanged
        # ---------------------------------------------

        active_unchanged = self._verify_parameters(
            active_trainer.actors,
            active_trainer,
            active_before[0],
            active_before[1]
        )

        candidate_unchanged = self._verify_parameters(
            candidate_trainer.actors,
            candidate_trainer,
            candidate_before[0],
            candidate_before[1]
        )

        # ---------------------------------------------
        # Extract statistics
        # ---------------------------------------------

        active_stats = active_results["statistics"]
        candidate_stats = candidate_results["statistics"]

        active_rewards = np.asarray(
            [
                episode["episode_reward"]
                for episode in active_results["episodes"]
            ],
            dtype=np.float64
        )

        candidate_rewards = np.asarray(
            [
                episode["episode_reward"]
                for episode in candidate_results["episodes"]
            ],
            dtype=np.float64
        )

        if len(active_rewards) != len(candidate_rewards):
            raise RuntimeError(
                "Evaluation episode counts do not match"
            )

        # Paired differences use the same seed order
        paired_differences = (
            candidate_rewards - active_rewards
        )

        mean_improvement = float(
            np.mean(paired_differences)
        )

        std_improvement = float(
            np.std(paired_differences)
        )

        # ---------------------------------------------
        # Comparison report
        # ---------------------------------------------

        comparison = {

            "evaluation_seeds": seeds,

            "active_policy": active_stats,

            "candidate_policy": candidate_stats,

            "comparison": {

                "mean_reward_improvement": mean_improvement,

                "std_reward_improvement": std_improvement,

                "paired_seed_differences": (
                    paired_differences.tolist()
                ),

                "candidate_mean_reward_better": (
                    candidate_stats["mean_episode_reward"]
                    > active_stats["mean_episode_reward"]
                )
            },

            "integrity": {

                "active_parameters_unchanged": active_unchanged,

                "candidate_parameters_unchanged": (
                    candidate_unchanged
                )
            }
        }

        return comparison
