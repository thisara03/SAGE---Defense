"""Asynchronous duration-sensitive MAPPO trainer for SAGE-Defence."""

import math

import torch
import torch.nn.functional as F
from torch.optim import Adam


class MAPPOTrainerV2:
    """MAPPO with per-agent semi-Markov actor returns and a tick-level critic.

    Actor updates consume each agent's accepted decision transitions. The
    centralized critic consumes the synchronized environment-step timeline.
    """

    def __init__(
        self,
        actors,
        critic,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        epochs=10,
        max_grad_norm=0.5,
    ):
        if not actors:
            raise ValueError("At least one actor is required")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        self.actors = actors
        self.critic = critic
        self.actor_optimizers = {
            name: Adam(actor.parameters(), lr=actor_lr)
            for name, actor in actors.items()
        }
        self.critic_optimizer = Adam(critic.parameters(), lr=critic_lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.epochs = epochs
        self.max_grad_norm = float(max_grad_norm)

    def calculate_semimarkov_gae(self, rewards, durations, dones, values, next_values):
        """Compute GAE where each transition spans a variable number of ticks.

        rewards must contain the within-decision discounted reward sum.
        The bootstrap discount is gamma**duration and the trace discount is
        (gamma*gae_lambda)**duration.
        """
        rewards = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
        durations = torch.as_tensor(durations, dtype=torch.long).reshape(-1)
        dones = torch.as_tensor(dones, dtype=torch.float32).reshape(-1)
        values = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
        next_values = torch.as_tensor(next_values, dtype=torch.float32).reshape(-1)

        lengths = {x.numel() for x in (rewards, durations, dones, values, next_values)}
        if len(lengths) != 1:
            raise ValueError("All semi-Markov GAE inputs must have equal lengths")
        if rewards.numel() == 0:
            raise ValueError("Semi-Markov GAE inputs cannot be empty")
        if bool((durations <= 0).any()):
            raise ValueError("All decision durations must be positive")

        advantages = torch.zeros_like(rewards)
        gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)

        for index in reversed(range(rewards.numel())):
            duration = int(durations[index].item())
            bootstrap_discount = self.gamma ** duration
            trace_discount = (self.gamma * self.gae_lambda) ** duration
            continuation = 1.0 - dones[index]

            delta = (
                rewards[index]
                + bootstrap_discount * next_values[index] * continuation
                - values[index]
            )
            gae = delta + trace_discount * continuation * gae
            advantages[index] = gae

        returns = advantages + values
        return advantages, returns

    def _calculate_environment_gae(self, batch):
        states = batch["global_states"]
        next_states = batch["next_global_states"]
        rewards = batch["rewards"]
        dones = batch["dones"]

        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            next_values = self.critic(next_states).squeeze(-1)

            deltas = rewards + self.gamma * next_values * (1.0 - dones) - values
            advantages = torch.zeros_like(deltas)
            gae = torch.zeros((), dtype=deltas.dtype, device=deltas.device)

            for index in reversed(range(deltas.numel())):
                gae = (
                    deltas[index]
                    + self.gamma * self.gae_lambda
                    * (1.0 - dones[index]) * gae
                )
                advantages[index] = gae

            returns = advantages + values

        return returns.detach()

    def update(self, decision_buffers, environment_buffer):
        expected_agents = set(self.actors)
        if set(decision_buffers) != expected_agents:
            raise ValueError("Decision buffers must match actor names")
        if len(environment_buffer) == 0:
            raise ValueError("Environment-step buffer cannot be empty")

        environment_batch = environment_buffer.get_batch()
        critic_returns = self._calculate_environment_gae(environment_batch)
        global_states = environment_batch["global_states"]

        prepared = {}
        decision_counts = {}
        for agent_name, buffer in decision_buffers.items():
            transitions = buffer.get_batch()
            transitions = [item for item in transitions if item["accepted"]]
            decision_counts[agent_name] = len(transitions)
            if not transitions:
                continue

            observations = torch.stack([item["observation"] for item in transitions])
            states = torch.stack([item["global_state"] for item in transitions])
            next_states = torch.stack([item["next_global_state"] for item in transitions])
            actions = torch.tensor([item["action"] for item in transitions], dtype=torch.long)
            old_log_probs = torch.tensor(
                [item["log_prob"] for item in transitions], dtype=torch.float32
            )
            masks = torch.stack([item["action_mask"] for item in transitions])
            rewards = torch.tensor([item["reward"] for item in transitions], dtype=torch.float32)
            durations = torch.tensor([item["duration"] for item in transitions], dtype=torch.long)
            dones = torch.tensor([item["done"] for item in transitions], dtype=torch.float32)

            with torch.no_grad():
                values = self.critic(states).squeeze(-1)
                next_values = self.critic(next_states).squeeze(-1)
                advantages, _ = self.calculate_semimarkov_gae(
                    rewards, durations, dones, values, next_values
                )
                if advantages.numel() > 1:
                    advantages = (
                        advantages - advantages.mean()
                    ) / (advantages.std(unbiased=False) + 1e-8)

            prepared[agent_name] = {
                "observations": observations,
                "actions": actions,
                "old_log_probs": old_log_probs,
                "action_masks": masks,
                "advantages": advantages.detach(),
            }

        actor_losses = {}
        entropy_values = {}
        critic_loss_value = 0.0

        for _ in range(self.epochs):
            for agent_name, data in prepared.items():
                actor = self.actors[agent_name]
                logits = actor(data["observations"], data["action_masks"])
                distribution = torch.distributions.Categorical(logits=logits)
                new_log_probs = distribution.log_prob(data["actions"])
                ratio = torch.exp(new_log_probs - data["old_log_probs"])

                surrogate_1 = ratio * data["advantages"]
                surrogate_2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * data["advantages"]
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                entropy = distribution.entropy().mean()
                actor_loss = policy_loss - self.entropy_coef * entropy

                optimizer = self.actor_optimizers[agent_name]
                optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    actor.parameters(), self.max_grad_norm
                )
                optimizer.step()

                actor_losses[agent_name] = float(policy_loss.detach().item())
                entropy_values[agent_name] = float(entropy.detach().item())

            predicted_values = self.critic(global_states).squeeze(-1)
            critic_loss = F.mse_loss(predicted_values, critic_returns)
            self.critic_optimizer.zero_grad()
            (self.value_coef * critic_loss).backward()
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.max_grad_norm
            )
            self.critic_optimizer.step()
            critic_loss_value = float(critic_loss.detach().item())

        return {
            "actor_losses": actor_losses,
            "critic_loss": critic_loss_value,
            "entropy": entropy_values,
            "decision_counts": decision_counts,
            # Compatibility metric: number of synchronized critic records.
            "critic_steps": len(environment_buffer),
            "critic_environment_records": len(environment_buffer),
            # One centralized-critic optimizer step is performed per PPO epoch.
            "critic_optimizer_updates": self.epochs,
        }

    def rehearse(self, agent_name, experiences, rehearsal_coef=0.01):
        """Apply supervised historical-action rehearsal to one actor."""
        if agent_name not in self.actors:
            raise ValueError("Unknown agent name")
        if not experiences:
            raise ValueError("Historical experiences cannot be empty")
        if not math.isfinite(float(rehearsal_coef)) or rehearsal_coef <= 0:
            raise ValueError("rehearsal_coef must be positive and finite")

        actor = self.actors[agent_name]
        observations, actions, masks = [], [], []

        for experience in experiences:
            data = experience.get("data", experience)
            required = {"observation", "action", "action_mask"}
            if not required.issubset(data):
                raise ValueError("Experience is missing rehearsal fields")

            observation = torch.as_tensor(
                data["observation"], dtype=torch.float32
            ).reshape(-1)
            mask = torch.as_tensor(
                data["action_mask"], dtype=torch.bool
            ).reshape(-1)
            action = int(data["action"])

            if observation.numel() == 0:
                raise ValueError("Historical observation cannot be empty")
            if mask.numel() != actor.action_size:
                raise ValueError("Historical action mask has invalid size")
            if not bool(mask.any()):
                raise ValueError("Historical mask has no valid actions")
            if action < 0 or action >= actor.action_size:
                raise ValueError("Historical action index is invalid")
            if not bool(mask[action]):
                raise ValueError("Historical action was invalid")

            observations.append(observation)
            actions.append(action)
            masks.append(mask)

        observation_batch = torch.stack(observations)
        action_batch = torch.tensor(actions, dtype=torch.long)
        mask_batch = torch.stack(masks)
        logits = actor(observation_batch, mask_batch)
        rehearsal_loss = F.cross_entropy(logits, action_batch)
        total_loss = float(rehearsal_coef) * rehearsal_loss

        optimizer = self.actor_optimizers[agent_name]
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
        optimizer.step()

        return {
            "rehearsal_loss": float(rehearsal_loss.detach().item()),
            "total_rehearsal_loss": float(total_loss.detach().item()),
            "samples_used": len(experiences),
        }