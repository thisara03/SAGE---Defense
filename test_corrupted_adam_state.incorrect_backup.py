
import json
import copy
from datetime import datetime, timezone
from pathlib import Path

import torch


class PolicyVersionManager:
    """
    SAGE-Defence policy checkpoint and version manager.

    Features:
    - Approved policy checkpoints
    - Candidate policy checkpoints
    - Policy restoration
    - Candidate validation
    - Safe candidate promotion
    - Policy rollback
    - Persistent audit history
    """

    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history_file = self.checkpoint_dir / "policy_history.json"

        self.versions = {}
        self.active_version = None
        self.candidate_version = None
        self.version_counter = 0

        self._load_history()

    # --------------------------------------------------
    # Utility methods
    # --------------------------------------------------

    @staticmethod
    def _timestamp():
        return datetime.now(timezone.utc).isoformat()

    def _generate_version_id(self):
        self.version_counter += 1
        return f"policy_v{self.version_counter:04d}"

    def _checkpoint_path(self, version_id):
        return self.checkpoint_dir / f"{version_id}.pt"

    def _save_history(self):
        history = {
            "version_counter": self.version_counter,
            "active_version": self.active_version,
            "candidate_version": self.candidate_version,
            "versions": self.versions
        }

        temporary_file = self.history_file.with_suffix(".tmp")

        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=4)

        temporary_file.replace(self.history_file)

    def _load_history(self):
        if not self.history_file.exists():
            return

        with open(self.history_file, "r", encoding="utf-8") as file:
            history = json.load(file)

        self.version_counter = history.get("version_counter", 0)
        self.active_version = history.get("active_version")
        self.candidate_version = history.get("candidate_version")
        self.versions = history.get("versions", {})

    # --------------------------------------------------
    # Optimizer helpers
    # --------------------------------------------------

    
    @staticmethod
    def _validate_single_optimizer_state(optimizer, saved_state):
        """
        Validate saved optimizer parameter groups and tensor states
        before loading them into the live optimizer.
        """

        if not isinstance(saved_state, dict):
            raise ValueError("Invalid optimizer state structure.")

        saved_groups = saved_state.get("param_groups")
        saved_values = saved_state.get("state")

        if not isinstance(saved_groups, list):
            raise ValueError("Invalid optimizer parameter groups.")

        if not isinstance(saved_values, dict):
            raise ValueError("Invalid optimizer state values.")

        current_groups = optimizer.param_groups

        if len(current_groups) != len(saved_groups):
            raise ValueError(
                "Optimizer parameter-group count mismatch."
            )

        valid_parameter_ids = set()

        for current_group, saved_group in zip(
            current_groups, saved_groups
        ):
            if not isinstance(saved_group, dict):
                raise ValueError("Invalid saved parameter group.")

            saved_parameters = saved_group.get("params")

            if not isinstance(saved_parameters, list):
                raise ValueError("Invalid saved parameter list.")

            current_parameters = current_group["params"]

            if len(current_parameters) != len(saved_parameters):
                raise ValueError(
                    "Optimizer parameter count mismatch."
                )

            for parameter, parameter_id in zip(
                current_parameters, saved_parameters
            ):
                if parameter_id in valid_parameter_ids:
                    raise ValueError(
                        "Duplicate optimizer parameter ID."
                    )

                valid_parameter_ids.add(parameter_id)

                parameter_state = saved_values.get(parameter_id)

                if parameter_state is None:
                    continue

                if not isinstance(parameter_state, dict):
                    raise ValueError(
                        "Invalid optimizer parameter state."
                    )

                for key in (
                    "exp_avg",
                    "exp_avg_sq",
                    "max_exp_avg_sq",
                ):
                    if key not in parameter_state:
                        continue

                    tensor = parameter_state[key]

                    if not isinstance(tensor, torch.Tensor):
                        raise ValueError(
                            f"Optimizer {key} must be a tensor."
                        )

                    if tensor.shape != parameter.shape:
                        raise ValueError(
                            f"Optimizer {key} shape mismatch: "
                            f"expected {tuple(parameter.shape)}, "
                            f"got {tuple(tensor.shape)}."
                        )

        unknown_ids = set(saved_values.keys()) - valid_parameter_ids

        if unknown_ids:
            raise ValueError(
                "Optimizer state contains unknown parameter IDs."
            )

    @staticmethod
    def _optimizer_states(optimizers):
        """
        Collect optimizer states for checkpoint storage.
        """

        if isinstance(optimizers, dict):
            return {
                name: copy.deepcopy(optimizer.state_dict())
                for name, optimizer in optimizers.items()
            }

        return [
            copy.deepcopy(optimizer.state_dict())
            for optimizer in optimizers
        ]
    # --------------------------------------------------
    # Collect trainer state
    # --------------------------------------------------
    
     
    @staticmethod
    def _restore_optimizer_states(optimizers, saved_states):
        """
        Validate all optimizer states before restoring any optimizer.
        """

        if isinstance(optimizers, dict):
            if not isinstance(saved_states, dict):
                raise ValueError("Optimizer structure mismatch.")

            if set(optimizers.keys()) != set(saved_states.keys()):
                raise ValueError("Optimizer names do not match.")

            # Validate all optimizers first.
            for name, optimizer in optimizers.items():
                PolicyVersionManager._validate_single_optimizer_state(
                    optimizer,
                    saved_states[name]
                )

            # Restore only after validation succeeds.
            for name, optimizer in optimizers.items():
                optimizer.load_state_dict(saved_states[name])

        else:
            if not isinstance(saved_states, (list, tuple)):
                raise ValueError("Optimizer structure mismatch.")

            if len(optimizers) != len(saved_states):
                raise ValueError("Optimizer count mismatch.")

            # Validate all optimizers first.
            for optimizer, state in zip(optimizers, saved_states):
                PolicyVersionManager._validate_single_optimizer_state(
                    optimizer,
                    state
                )

            # Restore only after validation succeeds.
            for optimizer, state in zip(optimizers, saved_states):
                optimizer.load_state_dict(state)
   
    # --------------------------------------------------
    # Collect trainer state
    # --------------------------------------------------

    def _collect_trainer_state(self, trainer):
        required_attributes = [
            "actors",
            "critic",
            "actor_optimizers",
            "critic_optimizer"
        ]

        for attribute in required_attributes:
            if not hasattr(trainer, attribute):
                raise ValueError(
                    f"Trainer is missing required attribute: {attribute}"
                )

        actors = trainer.actors

        if isinstance(actors, dict):
            actor_states = {
                name: copy.deepcopy(actor.state_dict())
                for name, actor in actors.items()
            }
        else:
            actor_states = [
                copy.deepcopy(actor.state_dict())
                for actor in actors
            ]

        return {
            "actors": actor_states,
            "critic": copy.deepcopy(trainer.critic.state_dict()),
            "actor_optimizers": self._optimizer_states(
                trainer.actor_optimizers
            ),
            "critic_optimizer": copy.deepcopy(
                trainer.critic_optimizer.state_dict()
            )
        }



    # --------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------

    def save_checkpoint(
        self,
        trainer,
        checkpoint_type="candidate",
        description="",
        parent_version=None
    ):
        if checkpoint_type not in ("approved", "candidate"):
            raise ValueError(
                "checkpoint_type must be approved or candidate."
            )

        if checkpoint_type == "approved":
            if self.active_version is not None:
                raise ValueError(
                    "An active policy already exists. "
                    "Promote a validated candidate instead."
                )

        if checkpoint_type == "candidate":
            if self.candidate_version is not None:
                raise ValueError(
                    "A candidate already exists. "
                    "Validate or reject it first."
                )

        if parent_version is not None:
            if parent_version not in self.versions:
                raise ValueError("Parent policy version does not exist.")

        version_id = self._generate_version_id()

        checkpoint = {
            "version_id": version_id,
            "checkpoint_type": checkpoint_type,
            "created_at": self._timestamp(),
            "trainer_state": self._collect_trainer_state(trainer),
            "description": description,
            "parent_version": parent_version
        }

        checkpoint_path = self._checkpoint_path(version_id)

        torch.save(checkpoint, checkpoint_path)

        if checkpoint_type == "approved":
            status = "ACTIVE"
            validation_status = "NOT_REQUIRED"
            self.active_version = version_id

        else:
            status = "CANDIDATE"
            validation_status = "NOT_VALIDATED"
            self.candidate_version = version_id

        self.versions[version_id] = {
            "version_id": version_id,
            "checkpoint_type": checkpoint_type,
            "created_at": checkpoint["created_at"],
            "description": description,
            "parent_version": parent_version,
            "checkpoint_file": checkpoint_path.name,
            "status": status,
            "validation_status": validation_status,
            "validation": None
        }

        self._save_history()

        return version_id
    
    # --------------------------------------------------
    # Refresh candidate checkpoint after training
    # --------------------------------------------------

    def refresh_candidate_checkpoint(self, trainer, version_id):
        """
        Update the existing candidate checkpoint with its latest
        trainer state without creating a new policy version.

        This must be called after candidate training and before
        candidate validation.
        """

        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        if version_id != self.candidate_version:
            raise ValueError(
                "Only the current candidate checkpoint can be refreshed."
            )

        candidate = self.versions[version_id]

        if candidate["status"] != "CANDIDATE":
            raise ValueError(
                "Only an unvalidated candidate can be refreshed."
            )

        checkpoint_path = self._checkpoint_path(version_id)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Candidate checkpoint not found: {checkpoint_path}"
            )

        checkpoint = {
            "version_id": version_id,
            "checkpoint_type": "candidate",
            "created_at": candidate["created_at"],
            "updated_at": self._timestamp(),
            "trainer_state": self._collect_trainer_state(trainer),
            "description": candidate["description"],
            "parent_version": candidate["parent_version"],
        }

        temporary_path = checkpoint_path.with_suffix(".tmp")

        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_path)

        candidate["checkpoint_updated_at"] = checkpoint["updated_at"]

        self._save_history()

        return version_id


    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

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

        required_keys = ["actors", "critic"]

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
                raise ValueError("Actor structure mismatch.")

            if set(trainer.actors.keys()) != set(saved_actors.keys()):
                raise ValueError("Actor names do not match.")

        else:
            if not isinstance(saved_actors, (list, tuple)):
                raise ValueError("Actor structure mismatch.")

            if len(trainer.actors) != len(saved_actors):
                raise ValueError("Actor count mismatch.")

        # Validate critic structure
        if not isinstance(saved_state["critic"], dict):
            raise ValueError("Invalid critic state structure.")

        # 4. Validate optimizer structures before modification
        if restore_optimizers:
            actor_optimizers = trainer.actor_optimizers
            saved_actor_optimizers = saved_state[
                "actor_optimizers"
            ]

            if isinstance(actor_optimizers, dict):
                if not isinstance(saved_actor_optimizers, dict):
                    raise ValueError("Optimizer structure mismatch.")

                if set(actor_optimizers.keys()) != set(
                    saved_actor_optimizers.keys()
                ):
                    raise ValueError("Optimizer names do not match.")

                for name, optimizer in actor_optimizers.items():
                    self._validate_single_optimizer_state(
                        optimizer,
                        saved_actor_optimizers[name]
                    )

            else:
                if not isinstance(
                    saved_actor_optimizers, (list, tuple)
                ):
                    raise ValueError("Optimizer structure mismatch.")

                if len(actor_optimizers) != len(
                    saved_actor_optimizers
                ):
                    raise ValueError("Optimizer count mismatch.")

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

        # 5. Snapshot the trainer's current state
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

        original_critic = copy.deepcopy(
            trainer.critic.state_dict()
        )

        if restore_optimizers:
            original_actor_optimizers = self._optimizer_states(
                trainer.actor_optimizers
            )

            original_critic_optimizer = copy.deepcopy(
                trainer.critic_optimizer.state_dict()
            )

        # 6. Attempt checkpoint restoration
        try:
            if isinstance(trainer.actors, dict):
                for name, actor in trainer.actors.items():
                    actor.load_state_dict(saved_actors[name])
            else:
                for actor, state in zip(
                    trainer.actors,
                    saved_actors
                ):
                    actor.load_state_dict(state)

            trainer.critic.load_state_dict(
                saved_state["critic"]
            )

            if restore_optimizers:
                self._restore_optimizer_states(
                    trainer.actor_optimizers,
                    saved_state["actor_optimizers"]
                )

                trainer.critic_optimizer.load_state_dict(
                    saved_state["critic_optimizer"]
                )

        except Exception:
            # 7. Roll back every trainer component if restoration fails
            try:
                if isinstance(trainer.actors, dict):
                    for name, actor in trainer.actors.items():
                        actor.load_state_dict(original_actors[name])
                else:
                    for actor, state in zip(
                        trainer.actors,
                        original_actors
                    ):
                        actor.load_state_dict(state)

                trainer.critic.load_state_dict(original_critic)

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
                    "Checkpoint recovery failed and trainer rollback "
                    "also failed. Manual trainer-state inspection "
                    "is required."
                ) from rollback_error

            # Re-raise the original recovery exception unchanged
            raise

        # 8. Return only after complete successful restoration
        return version_id

    # --------------------------------------------------
    # Candidate validation
    # --------------------------------------------------

    def record_validation(
        self,
        version_id,
        approved,
        reason="",
        metrics=None
    ):
        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        if version_id != self.candidate_version:
            raise ValueError(
                "Only the current candidate can be validated."
            )

        if not isinstance(approved, bool):
            raise TypeError("approved must be a boolean.")

        if self.versions[version_id]["validation"] is not None:
            raise ValueError("Candidate has already been validated.")

        validation_record = {
            "validated_at": self._timestamp(),
            "approved": approved,
            "reason": reason,
            "metrics": metrics or {}
        }

        self.versions[version_id]["validation"] = validation_record

        if approved:
            self.versions[version_id]["validation_status"] = "APPROVED"
            self.versions[version_id]["status"] = "VALIDATED"

        else:
            self.versions[version_id]["validation_status"] = "REJECTED"
            self.versions[version_id]["status"] = "REJECTED"
            self.candidate_version = None

        self._save_history()

        return validation_record

    # --------------------------------------------------
    # Safe candidate promotion
    # --------------------------------------------------

    def promote_candidate(self, version_id, trainer=None):
        """
        Promote a validated candidate.

        If trainer is supplied, load the candidate checkpoint into
        the running trainer before updating active policy metadata.

        Passing trainer is recommended for actual policy deployment.
        """

        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        if version_id != self.candidate_version:
            raise ValueError(
                "Requested version is not the current candidate."
            )

        candidate = self.versions[version_id]

        if candidate["status"] != "VALIDATED":
            raise ValueError(
                "Candidate must be validated before promotion."
            )

        if candidate["validation_status"] != "APPROVED":
            raise ValueError(
                "Candidate validation has not been approved."
            )

        previous_active = self.active_version

        # Load candidate into the running trainer first.
        # If loading fails, do not update policy version metadata.
        if trainer is not None:
            self.load_checkpoint(
                trainer,
                version_id,
                restore_optimizers=True
            )

        # Preserve previous active policy for rollback.
        if previous_active is not None:
            self.versions[previous_active]["status"] = "SUPERSEDED"

        self.versions[version_id]["status"] = "ACTIVE"

        self.active_version = version_id
        self.candidate_version = None

        self._save_history()

        return {
            "promoted": True,
            "promoted_version": version_id,
            "previous_active_version": previous_active,
            "trainer_updated": trainer is not None,
            "promoted_at": self._timestamp()
        }

    # --------------------------------------------------
    # Reject candidate
    # --------------------------------------------------

    def reject_candidate(self, version_id, reason=""):
        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        if version_id != self.candidate_version:
            raise ValueError(
                "Requested version is not the current candidate."
            )

        candidate = self.versions[version_id]

        if candidate["validation"] is not None:
            raise ValueError(
                "Candidate has already been validated."
            )

        self.record_validation(
            version_id=version_id,
            approved=False,
            reason=reason or "Candidate rejected."
        )

        return {
            "rejected": True,
            "rejected_version": version_id,
            "reason": reason,
            "rejected_at": self._timestamp()
        }

    # --------------------------------------------------
    # Rollback
    # --------------------------------------------------

    def rollback(self, trainer, version_id):
        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        target = self.versions[version_id]

        if target["status"] not in ("ACTIVE", "SUPERSEDED"):
            raise ValueError(
                "Rollback target must be an approved policy."
            )

        if target["validation_status"] not in (
            "NOT_REQUIRED",
            "APPROVED"
        ):
            raise ValueError(
                "Rollback target is not approved."
            )

        previous_active = self.active_version

        # Restore selected policy checkpoint.
        self.load_checkpoint(
            trainer,
            version_id,
            restore_optimizers=True
        )

        if previous_active is not None and previous_active != version_id:
            self.versions[previous_active]["status"] = "SUPERSEDED"

        self.versions[version_id]["status"] = "ACTIVE"

        self.active_version = version_id

        self._save_history()

        return {
            "rollback_successful": True,
            "rolled_back_to": version_id,
            "previous_active_version": previous_active,
            "rolled_back_at": self._timestamp()
        }

    # --------------------------------------------------
    # Get policy information
    # --------------------------------------------------

    def get_active_version(self):
        return self.active_version

    def get_candidate_version(self):
        return self.candidate_version

    def get_policy_history(self):
        return [
            copy.deepcopy(version)
            for version in self.versions.values()
        ]

    def get_version(self, version_id):
        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        return copy.deepcopy(self.versions[version_id])
