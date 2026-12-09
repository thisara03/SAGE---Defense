
    def load_checkpoint(
        self,
        trainer,
        version_id,
        restore_optimizers=True
    ):
        """
        Restore a policy checkpoint transactionally.

        If any restoration operation fails, restore the trainer
        to its state immediately before recovery began.
        """

        # 1. Validate checkpoint availability
        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        checkpoint_path = self._checkpoint_path(version_id)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # 2. Load checkpoint
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu"
            )

        # 3. Validate checkpoint structure
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint structure.")

        saved_state = checkpoint.get("trainer_state")

        if not isinstance(saved_state, dict):
            raise ValueError("Invalid trainer state.")

        required_keys = [
            "actors",
            "critic"
        ]

        if restore_optimizers:
            required_keys.extend([
                "actor_optimizers",
                "critic_optimizer"
            ])

        for key in required_keys:
            if key not in saved_state:
                raise ValueError(
                    f"Checkpoint is missing required state: {key}"
                )

        saved_actors = saved_state["actors"]

        # Validate actor structure
        if isinstance(trainer.actors, dict):

            if not isinstance(saved_actors, dict):
                raise ValueError(
                    "Actor structure mismatch."
                )

            if set(trainer.actors.keys()) != set(
                saved_actors.keys()
            ):
                raise ValueError(
                    "Actor names do not match."
                )

        else:

            if not isinstance(saved_actors, (list, tuple)):
                raise ValueError(
                    "Actor structure mismatch."
                )

            if len(trainer.actors) != len(saved_actors):
                raise ValueError(
                    "Actor count mismatch."
                )

        # Validate critic structure
        if not isinstance(saved_state["critic"], dict):
            raise ValueError(
                "Invalid critic state structure."
            )

        # 4. Validate optimizer structures before modification
        if restore_optimizers:

            actor_optimizers = trainer.actor_optimizers
            saved_actor_optimizers = saved_state[
                "actor_optimizers"
            ]

            if isinstance(actor_optimizers, dict):

                if not isinstance(
                    saved_actor_optimizers, dict
                ):
                    raise ValueError(
                        "Optimizer structure mismatch."
                    )

                if set(actor_optimizers.keys()) != set(
                    saved_actor_optimizers.keys()
                ):
                    raise ValueError(
                        "Optimizer names do not match."
                    )

                for name, optimizer in actor_optimizers.items():

                    self._validate_single_optimizer_state(
                        optimizer,
                        saved_actor_optimizers[name]
                    )

            else:

                if not isinstance(
                    saved_actor_optimizers, (list, tuple)
                ):
                    raise ValueError(
                        "Optimizer structure mismatch."
                    )

                if len(actor_optimizers) != len(
                    saved_actor_optimizers
                ):
                    raise ValueError(
                        "Optimizer count mismatch."
                    )

                for optimizer, state in zip(
                    actor_optimizers,
                    saved_actor_optimizers
                ):

                    self._validate_single_optimizer_state(
                        optimizer,
                        state
                    )

            self._validate_single_optimizer_state(
                trainer.critic_optimizer,
                saved_state["critic_optimizer"]
            )

        # 5. Snapshot original actor states
        if isinstance(trainer.actors, dict):

            original_actors = {
                name: copy.deepcopy(actor.state_dict())
                for name, actor in trainer.actors.items()
            }

        else:

            original_actors = [
                copy.deepcopy(actor.state_dict())
                for actor in trainer.actors
            ]

        # Snapshot original critic state
        original_critic = copy.deepcopy(
            trainer.critic.state_dict()
        )

        # Snapshot original optimizer states
        if restore_optimizers:

            original_actor_optimizers = (
                self._optimizer_states(
                    trainer.actor_optimizers
                )
            )

            original_critic_optimizer = copy.deepcopy(
                trainer.critic_optimizer.state_dict()
            )

        # 6. Attempt checkpoint restoration
        try:

            # Restore actors
            if isinstance(trainer.actors, dict):

                for name, actor in trainer.actors.items():

                    actor.load_state_dict(
                        saved_actors[name]
                    )

            else:

                for actor, state in zip(
                    trainer.actors,
                    saved_actors
                ):

                    actor.load_state_dict(state)

            # Restore critic
            trainer.critic.load_state_dict(
                saved_state["critic"]
            )

            # Restore optimizers
            if restore_optimizers:

                self._restore_optimizer_states(
                    trainer.actor_optimizers,
                    saved_state["actor_optimizers"]
                )

                trainer.critic_optimizer.load_state_dict(
                    saved_state["critic_optimizer"]
                )

        except Exception:

            # 7. Roll back all trainer states
            try:

                # Restore original actors
                if isinstance(trainer.actors, dict):

                    for name, actor in trainer.actors.items():

                        actor.load_state_dict(
                            original_actors[name]
                        )

                else:

                    for actor, state in zip(
                        trainer.actors,
                        original_actors
                    ):

                        actor.load_state_dict(state)

                # Restore original critic
                trainer.critic.load_state_dict(
                    original_critic
                )

                # Restore original optimizers
                if restore_optimizers:

                    self._restore_optimizer_states(
                        trainer.actor_optimizers,
                        original_actor_optimizers
                    )

                    trainer.critic_optimizer.load_state_dict(
                        original_critic_optimizer
                    )

            except Exception as rollback_error:

                raise RuntimeError(
                    "Checkpoint recovery failed and trainer "
                    "rollback also failed. Manual trainer-state "
                    "inspection is required."
                ) from rollback_error

            # Re-raise the original recovery exception
            raise

        # 8. Commit successful recovery
        return version_id
