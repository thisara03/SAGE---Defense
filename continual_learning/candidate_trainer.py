
import copy
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer


def create_candidate_trainer(active_trainer, copy_optimizer_state=True):
    """
    Create an independent candidate trainer from the active MAPPO trainer.

    Candidate actors, critic and optimizers are separate objects.
    The active trainer is not modified.
    """

    if not isinstance(active_trainer, MAPPOTrainer):
        raise TypeError("active_trainer must be a MAPPOTrainer instance.")

    if not isinstance(active_trainer.actors, dict):
        raise TypeError("active_trainer.actors must be a dictionary.")

    if not active_trainer.actors:
        raise ValueError("Active trainer has no actors.")

    # Deep-copy model parameters into independent model objects.
    candidate_actors = copy.deepcopy(active_trainer.actors)
    candidate_critic = copy.deepcopy(active_trainer.critic)

    # Preserve the active trainer's hyperparameters.
    candidate_trainer = MAPPOTrainer(
        actors=candidate_actors,
        critic=candidate_critic,
        actor_lr=active_trainer.actor_optimizers[
            next(iter(active_trainer.actor_optimizers))
        ].param_groups[0]["lr"],
        critic_lr=active_trainer.critic_optimizer.param_groups[0]["lr"],
        gamma=active_trainer.gamma,
        gae_lambda=active_trainer.gae_lambda,
        clip_epsilon=active_trainer.clip_epsilon,
        value_coef=active_trainer.value_coef,
        entropy_coef=active_trainer.entropy_coef,
        epochs=active_trainer.epochs,
    )

    # Optionally copy optimizer history (e.g. Adam momentum).
    if copy_optimizer_state:
        for agent_name in active_trainer.actors:
            if agent_name not in candidate_trainer.actor_optimizers:
                raise ValueError(
                    f"Candidate optimizer missing for {agent_name}"
                )

            candidate_trainer.actor_optimizers[
                agent_name
            ].load_state_dict(
                copy.deepcopy(
                    active_trainer.actor_optimizers[
                        agent_name
                    ].state_dict()
                )
            )

        candidate_trainer.critic_optimizer.load_state_dict(
            copy.deepcopy(
                active_trainer.critic_optimizer.state_dict()
            )
        )

    # Confirm model parameters are physically independent.
    verify_trainer_isolation(active_trainer, candidate_trainer)

    return candidate_trainer


def verify_trainer_isolation(active_trainer, candidate_trainer):
    """
    Verify that active and candidate models do not share parameter memory.
    """

    active_parameters = []

    for actor in active_trainer.actors.values():
        active_parameters.extend(list(actor.parameters()))

    active_parameters.extend(
        list(active_trainer.critic.parameters())
    )

    candidate_parameters = []

    for actor in candidate_trainer.actors.values():
        candidate_parameters.extend(list(actor.parameters()))

    candidate_parameters.extend(
        list(candidate_trainer.critic.parameters())
    )

    active_pointers = {
        parameter.data_ptr()
        for parameter in active_parameters
    }

    candidate_pointers = {
        parameter.data_ptr()
        for parameter in candidate_parameters
    }

    shared_pointers = active_pointers.intersection(
        candidate_pointers
    )

    if shared_pointers:
        raise RuntimeError(
            "Isolation failed: active and candidate models share memory."
        )

    return True


def verify_initial_weights_match(active_trainer, candidate_trainer):
    """
    Confirm candidate models initially contain the same weights
    as the active models.
    """

    for agent_name in active_trainer.actors:
        active_state = active_trainer.actors[
            agent_name
        ].state_dict()

        candidate_state = candidate_trainer.actors[
            agent_name
        ].state_dict()

        for key in active_state:
            if not torch.equal(
                active_state[key],
                candidate_state[key]
            ):
                return False

    active_critic_state = active_trainer.critic.state_dict()
    candidate_critic_state = candidate_trainer.critic.state_dict()

    for key in active_critic_state:
        if not torch.equal(
            active_critic_state[key],
            candidate_critic_state[key]
        ):
            return False

    return True
