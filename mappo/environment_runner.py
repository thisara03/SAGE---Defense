
import importlib.util
import importlib.machinery
from pathlib import Path

import torch

from environment.observation_memory import ObservationMemory


# ---------------------------------------------------------
# Load the recovered original CAGE4 MAPPO environment runner
# ---------------------------------------------------------

_recovered_path = (
    Path(__file__).resolve().with_name(
        "environment_runner_recovered.pyc"
    )
)

if not _recovered_path.exists():
    raise FileNotFoundError(
        f"Recovered runner not found: {_recovered_path}"
    )

_loader = importlib.machinery.SourcelessFileLoader(
    "mappo._environment_runner_recovered",
    str(_recovered_path)
)

_spec = importlib.util.spec_from_loader(
    "mappo._environment_runner_recovered",
    _loader
)

_recovered_module = importlib.util.module_from_spec(_spec)
_loader.exec_module(_recovered_module)

_RecoveredRunner = (
    _recovered_module.CAGE4MAPPOEnvironmentRunner
)


# ---------------------------------------------------------
# Extended CAGE4 MAPPO Environment Runner
# ---------------------------------------------------------

class CAGE4MAPPOEnvironmentRunner(_RecoveredRunner):

    # -----------------------------------------------------
    # Observation memory integration
    # -----------------------------------------------------

    def __init__(
        self,
        cyborg,
        actors,
        trainer,
        max_steps=100,
        device="cpu",
        continual_learning_manager=None,
        drift_detector=None,
    ):
        super().__init__(
            cyborg=cyborg,
            actors=actors,
            trainer=trainer,
            max_steps=max_steps,
            device=device,
            continual_learning_manager=continual_learning_manager,
            drift_detector=drift_detector,
        )

        self.observation_memory = ObservationMemory(
            agent_names=self.AGENT_NAMES,
            adapter=self.observation_adapter,
        )

    def reset_buffers(self):
        """Reset rollout buffers and episode-scoped observation memory."""
        super().reset_buffers()
        self.observation_memory.reset()

    def get_agent_observation(self, agent_name):
        """Encode the agent's accumulated CAGE4 observation knowledge."""
        raw_observation = self.cyborg.get_observation(agent_name)

        features = self.observation_memory.update(
            agent_name,
            raw_observation,
        )

        return torch.as_tensor(
            features,
            dtype=torch.float32,
            device=self.device,
        )


    # -----------------------------------------------------
    # Select actions
    # -----------------------------------------------------

    def select_actions(self, observations, deterministic=False):
        """
        Select actions for all five Blue agents.

        Args:
            observations: Local observations for each agent.
            deterministic: If True, select the highest-probability
                           valid action.

        Returns:
            actions: CAGE4 actions for each Blue agent.
            selected_indices: Selected action information.
        """

        actions = {}
        selected_indices = {}

        for agent_name in self.AGENT_NAMES:

            observation = observations[agent_name]

            action_mask, valid_actions = (
                self.get_valid_actions(agent_name)
            )

            with torch.no_grad():

                action, log_prob, action_probs = (
                    self.actors[agent_name].get_action(
                        observation.unsqueeze(0),
                        action_mask.unsqueeze(0),
                        deterministic=deterministic
                    )
                )

            action_index = int(action.item())

            action_name = self.ACTION_NAMES[action_index]

            if action_name not in valid_actions:
                raise RuntimeError(
                    f"Selected invalid action {action_name} "
                    f"for {agent_name}"
                )

            actions[agent_name] = valid_actions[action_name]

            selected_indices[agent_name] = {
                "action": action_index,
                "log_prob": log_prob.squeeze(0).detach(),
                "action_mask": action_mask.detach().clone(),
                "action_probs": action_probs.squeeze(0).detach(),
                "action_name": action_name
            }

        return actions, selected_indices

    # -----------------------------------------------------
    # Evaluate episode
    # -----------------------------------------------------

    def evaluate_episode(self, seed=None):
        """
        Evaluate the current MAPPO policies without training.

        This method:
        - Resets the CAGE4 environment.
        - Uses deterministic action selection.
        - Executes actions through CAGE4.
        - Collects team rewards and action statistics.

        This method does NOT:
        - Update actor or critic networks.
        - Store rollout experiences.
        - Perform historical rehearsal.
        - Trigger concept drift detection.
        - Trigger candidate adaptation.
        """

        # Reset observation memory for the new evaluation episode.
        self.observation_memory.reset()

        # Reset environment
        self.cyborg.reset(seed=seed)

        # Obtain initial observations
        observations = {
            agent: self.get_agent_observation(agent)
            for agent in self.AGENT_NAMES
        }

        # Episode statistics
        episode_reward = 0.0
        episode_steps = 0

        episode_done = False
        truncated = False

        action_counts = {
            action_name: 0
            for action_name in self.ACTION_NAMES
        }

        # Evaluation loop
        for step in range(self.max_steps):

            # Deterministic action selection
            actions, selected = self.select_actions(
                observations,
                deterministic=True
            )

            # Record selected actions
            for agent_name, selected_action in selected.items():

                action_name = selected_action["action_name"]

                action_counts[action_name] += 1

            # Execute actions in CAGE4
            next_observations_raw, rewards, dones, infos = (
                self.cyborg.parallel_step(actions)
            )

            # Calculate team reward
            team_reward = self.extract_team_reward(rewards)

            episode_reward += team_reward

            # Check termination
            episode_done = self.check_episode_done(dones)

            # Obtain next observations
            observations = {
                agent: self.get_agent_observation(agent)
                for agent in self.AGENT_NAMES
            }

            episode_steps += 1

            if episode_done:
                break

        else:
            # Maximum episode steps reached
            truncated = True

        # Calculate average reward
        average_reward = (
            episode_reward / episode_steps
            if episode_steps > 0
            else 0.0
        )

        # Return evaluation results
        return {
            "episode_reward": float(episode_reward),

            "episode_steps": episode_steps,

            "episode_done": episode_done,

            "truncated": truncated,

            "average_team_reward_per_step": float(
                average_reward
            ),

            "action_counts": action_counts,

            "evaluation_seed": seed
        }
