import torch
import torch.nn.functional as F
from torch.optim import Adam


class MAPPOTrainer:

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
        epochs=10
    ):

        self.actors = actors
        self.critic = critic

        self.actor_optimizers = {
            name: Adam(actor.parameters(), lr=actor_lr)
            for name, actor in actors.items()
        }

        self.critic_optimizer = Adam(
            critic.parameters(),
            lr=critic_lr
        )

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.epochs = epochs

    def calculate_gae(self, rewards, dones, values, next_value):
        """Calculate Generalized Advantage Estimation.

        Supports both Python sequences and PyTorch tensors. When at least
        one input is a tensor, the returned advantages and returns are
        tensors on the same device and with a compatible floating dtype.
        When all inputs are non-tensor values, the outputs are Python lists
        for compatibility with the original MAPPO update implementation.

        ``dones`` must indicate true episode termination. For a time-limit
        truncation, pass 0.0 so that ``next_value`` is used for bootstrapping.
        """

        tensor_input = any(
            torch.is_tensor(item)
            for item in (rewards, dones, values, next_value)
        )

        reference = next(
            (
                item for item in (rewards, dones, values, next_value)
                if torch.is_tensor(item)
            ),
            None
        )

        if reference is not None:
            device = reference.device
            dtype = (
                reference.dtype
                if torch.is_floating_point(reference)
                else torch.float32
            )
        else:
            device = torch.device("cpu")
            dtype = torch.float32

        rewards_t = torch.as_tensor(
            rewards,
            dtype=dtype,
            device=device
        ).reshape(-1)

        dones_t = torch.as_tensor(
            dones,
            dtype=dtype,
            device=device
        ).reshape(-1)

        values_t = torch.as_tensor(
            values,
            dtype=dtype,
            device=device
        ).reshape(-1)

        next_value_t = torch.as_tensor(
            next_value,
            dtype=dtype,
            device=device
        ).reshape(-1)

        if next_value_t.numel() != 1:
            raise ValueError("next_value must contain exactly one value")

        if not (
            rewards_t.numel()
            == dones_t.numel()
            == values_t.numel()
        ):
            raise ValueError(
                "rewards, dones and values must have equal lengths"
            )

        values_extended = torch.cat(
            (values_t, next_value_t)
        )

        advantages = torch.zeros_like(rewards_t)
        gae = torch.zeros((), dtype=dtype, device=device)

        for step in reversed(range(rewards_t.numel())):

            non_terminal = 1.0 - dones_t[step]

            delta = (
                rewards_t[step]
                + self.gamma
                * values_extended[step + 1]
                * non_terminal
                - values_extended[step]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * non_terminal
                * gae
            )

            advantages[step] = gae

        returns = advantages + values_t

        if tensor_input:
            return advantages, returns

        return advantages.tolist(), returns.tolist()

    def update(self, buffers, next_global_state=None):

        agent_names = list(self.actors.keys())

        if set(buffers.keys()) != set(agent_names):
            raise ValueError("Rollout buffers must match actor names")

        lengths = [len(buffers[name]) for name in agent_names]

        if not lengths or lengths[0] == 0:
            raise ValueError("Rollout buffers cannot be empty")

        if len(set(lengths)) != 1:
            raise ValueError("All agents must have equal rollout lengths")

        batch_size = lengths[0]

        batch = {
            name: buffers[name].get_batch()
            for name in agent_names
        }

        reference = batch[agent_names[0]]

        global_states = reference["global_states"]
        rewards = reference["rewards"]
        dones = reference["dones"]

        for name in agent_names[1:]:

            if not torch.allclose(
                batch[name]["global_states"],
                global_states
            ):
                raise ValueError("Agents must share global states")

            if not torch.allclose(
                batch[name]["rewards"],
                rewards
            ):
                raise ValueError("Agents must share team rewards")

            if not torch.allclose(
                batch[name]["dones"],
                dones
            ):
                raise ValueError("Agents must share termination flags")

        with torch.no_grad():

            values = self.critic(global_states).squeeze(-1)

            if next_global_state is None:
                next_value = 0.0
            else:
                next_state = torch.as_tensor(
                    next_global_state,
                    dtype=torch.float32
                ).unsqueeze(0)

                next_value = self.critic(next_state).item()

        advantages, returns = self.calculate_gae(
            rewards.tolist(),
            dones.tolist(),
            values.tolist(),
            next_value
        )

        advantages = torch.tensor(
            advantages,
            dtype=torch.float32
        )

        returns = torch.tensor(
            returns,
            dtype=torch.float32
        )

        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

        actor_losses = {}
        critic_loss_value = 0.0
        entropy_values = {}

        for _ in range(self.epochs):

            for name in agent_names:

                actor = self.actors[name]
                data = batch[name]

                logits = actor(
                    data["observations"],
                    data["action_masks"]
                )

                distribution = torch.distributions.Categorical(
                    logits=logits
                )

                new_log_probs = distribution.log_prob(
                    data["actions"]
                )

                old_log_probs = data["log_probs"]

                ratio = torch.exp(
                    new_log_probs - old_log_probs
                )

                surrogate_1 = ratio * advantages

                surrogate_2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon
                ) * advantages

                policy_loss = -torch.min(
                    surrogate_1,
                    surrogate_2
                ).mean()

                entropy = distribution.entropy().mean()

                actor_loss = (
                    policy_loss
                    - self.entropy_coef * entropy
                )

                self.actor_optimizers[name].zero_grad()
                actor_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    actor.parameters(),
                    max_norm=0.5
                )

                self.actor_optimizers[name].step()

                actor_losses[name] = policy_loss.item()
                entropy_values[name] = entropy.item()

            predicted_values = self.critic(
                global_states
            ).squeeze(-1)

            critic_loss = F.mse_loss(
                predicted_values,
                returns
            )

            self.critic_optimizer.zero_grad()
            (self.value_coef * critic_loss).backward()

            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(),
                max_norm=0.5
            )

            self.critic_optimizer.step()

            critic_loss_value = critic_loss.item()

        return {
            "actor_losses": actor_losses,
            "critic_loss": critic_loss_value,
            "entropy": entropy_values
        }

    def rehearse(self, agent_name, experiences, rehearsal_coef=0.01):

        if agent_name not in self.actors:
            raise ValueError("Unknown agent name")

        if not experiences:
            raise ValueError("Historical experiences cannot be empty")

        if rehearsal_coef <= 0:
            raise ValueError("rehearsal_coef must be positive")

        actor = self.actors[agent_name]

        observations = []
        actions = []
        masks = []

        for experience in experiences:

            data = experience.get("data", experience)

            required = {
                "observation",
                "action",
                "action_mask"
            }

            if not required.issubset(data):
                raise ValueError(
                    "Experience is missing rehearsal fields"
                )

            observation = torch.as_tensor(
                data["observation"],
                dtype=torch.float32
            ).reshape(-1)

            action_mask = torch.as_tensor(
                data["action_mask"],
                dtype=torch.bool
            ).reshape(-1)

            action = int(data["action"])

            if observation.numel() == 0:
                raise ValueError("Historical observation cannot be empty")

            if action_mask.numel() != actor.action_size:
                raise ValueError("Historical action mask has invalid size")

            if not action_mask.any():
                raise ValueError("Historical mask has no valid actions")

            if action < 0 or action >= actor.action_size:
                raise ValueError("Historical action index is invalid")

            if not action_mask[action]:
                raise ValueError("Historical action was invalid")

            observations.append(observation)
            actions.append(action)
            masks.append(action_mask)

        observation_batch = torch.stack(observations)
        action_batch = torch.tensor(actions, dtype=torch.long)
        mask_batch = torch.stack(masks)

        logits = actor(
            observation_batch,
            mask_batch
        )

        rehearsal_loss = F.cross_entropy(
            logits,
            action_batch
        )

        total_loss = rehearsal_coef * rehearsal_loss

        self.actor_optimizers[agent_name].zero_grad()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            actor.parameters(),
            max_norm=0.5
        )

        self.actor_optimizers[agent_name].step()

        return {
            "rehearsal_loss": rehearsal_loss.item(),
            "total_rehearsal_loss": total_loss.item(),
            "samples_used": len(experiences)
        }
