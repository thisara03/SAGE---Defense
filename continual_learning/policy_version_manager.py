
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
        self._recovery_required = False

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

        try:
            with open(temporary_file, "w", encoding="utf-8") as file:
                json.dump(history, file, indent=4)
                file.flush()

            temporary_file.replace(self.history_file)
        except Exception:
            if temporary_file.exists():
                temporary_file.unlink()
            raise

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
    # Transaction helpers
    # --------------------------------------------------

    def _snapshot_metadata(self):
        return {
            "versions": copy.deepcopy(self.versions),
            "active_version": self.active_version,
            "candidate_version": self.candidate_version,
            "version_counter": self.version_counter,
        }

    def _restore_metadata_snapshot(self, snapshot):
        self.versions = copy.deepcopy(snapshot["versions"])
        self.active_version = snapshot["active_version"]
        self.candidate_version = snapshot["candidate_version"]
        self.version_counter = snapshot["version_counter"]

    def _ensure_healthy(self):
        if self._recovery_required:
            raise RuntimeError(
                "PolicyVersionManager requires reinitialization after "
                "a failed trainer rollback. Do not use this manager "
                "for policy operations."
            )

    def _restore_trainer_snapshot(self, trainer, saved_state):
        """Restore a previously collected, trusted trainer snapshot."""
        actors = trainer.actors
        saved_actors = saved_state["actors"]

        if isinstance(actors, dict):
            for name, actor in actors.items():
                actor.load_state_dict(saved_actors[name], strict=True)
        else:
            for actor, actor_state in zip(actors, saved_actors):
                actor.load_state_dict(actor_state, strict=True)

        trainer.critic.load_state_dict(
            saved_state["critic"], strict=True
        )
        self._restore_optimizer_states(
            trainer.actor_optimizers,
            saved_state["actor_optimizers"]
        )
        trainer.critic_optimizer.load_state_dict(
            saved_state["critic_optimizer"]
        )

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
        self._ensure_healthy()

        if checkpoint_type not in ("approved", "candidate"):
            raise ValueError(
                "checkpoint_type must be approved or candidate."
            )

        if checkpoint_type == "approved" and self.active_version is not None:
            raise ValueError(
                "An active policy already exists. "
                "Promote a validated candidate instead."
            )

        if checkpoint_type == "candidate" and self.candidate_version is not None:
            raise ValueError(
                "A candidate already exists. "
                "Validate or reject it first."
            )

        if parent_version is not None and parent_version not in self.versions:
            raise ValueError("Parent policy version does not exist.")

        metadata_snapshot = self._snapshot_metadata()
        version_id = self._generate_version_id()
        checkpoint_path = self._checkpoint_path(version_id)
        temporary_path = checkpoint_path.with_suffix(".tmp")

        if checkpoint_path.exists():
            self._restore_metadata_snapshot(metadata_snapshot)
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint: {checkpoint_path}"
            )

        try:
            checkpoint = {
                "version_id": version_id,
                "checkpoint_type": checkpoint_type,
                "created_at": self._timestamp(),
                "trainer_state": self._collect_trainer_state(trainer),
                "description": description,
                "parent_version": parent_version
            }

            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)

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

        except Exception:
            self._restore_metadata_snapshot(metadata_snapshot)
            if temporary_path.exists():
                temporary_path.unlink()
            if checkpoint_path.exists():
                checkpoint_path.unlink()
            raise

    # --------------------------------------------------
    # Refresh candidate checkpoint after training
    # --------------------------------------------------

    def refresh_candidate_checkpoint(self, trainer, version_id):
        """
        Transactionally update the existing candidate checkpoint with
        its latest trainer state without creating a new policy version.

        The checkpoint file and policy history metadata are restored if
        either checkpoint replacement or history persistence fails.
        """

        self._ensure_healthy()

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

        # Capture every piece of state that this operation may change.
        metadata_snapshot = self._snapshot_metadata()
        original_checkpoint_bytes = checkpoint_path.read_bytes()

        history_existed = self.history_file.exists()
        original_history_bytes = (
            self.history_file.read_bytes()
            if history_existed
            else None
        )

        temporary_path = checkpoint_path.with_suffix(".tmp")
        checkpoint_restore_path = checkpoint_path.with_suffix(
            ".restore.tmp"
        )
        history_restore_path = self.history_file.with_suffix(
            ".restore.tmp"
        )

        temporary_paths = (
            temporary_path,
            checkpoint_restore_path,
            history_restore_path,
        )

        for path in temporary_paths:
            if path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing transaction file: {path}"
                )

        try:
            checkpoint = {
                "version_id": version_id,
                "checkpoint_type": "candidate",
                "created_at": candidate["created_at"],
                "updated_at": self._timestamp(),
                "trainer_state": self._collect_trainer_state(trainer),
                "description": candidate["description"],
                "parent_version": candidate["parent_version"],
            }

            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)

            self.versions[version_id][
                "checkpoint_updated_at"
            ] = checkpoint["updated_at"]

            self._save_history()

            return version_id

        except Exception as operation_error:
            recovery_errors = []

            # Restore in-memory metadata first.
            try:
                self._restore_metadata_snapshot(metadata_snapshot)
            except Exception as error:
                recovery_errors.append(
                    f"metadata restoration failed: {error}"
                )

            # Restore the original checkpoint file atomically.
            try:
                checkpoint_restore_path.write_bytes(
                    original_checkpoint_bytes
                )
                checkpoint_restore_path.replace(checkpoint_path)
            except Exception as error:
                recovery_errors.append(
                    f"checkpoint restoration failed: {error}"
                )

            # Restore the original history file, or remove a newly
            # created history file if none existed before the operation.
            try:
                if history_existed:
                    history_restore_path.write_bytes(
                        original_history_bytes
                    )
                    history_restore_path.replace(self.history_file)
                elif self.history_file.exists():
                    self.history_file.unlink()
            except Exception as error:
                recovery_errors.append(
                    f"history restoration failed: {error}"
                )

            # Remove any transaction files left behind.
            for path in temporary_paths:
                try:
                    if path.exists():
                        path.unlink()
                except Exception as error:
                    recovery_errors.append(
                        f"temporary-file cleanup failed for {path}: {error}"
                    )

            if recovery_errors:
                self._recovery_required = True
                raise RuntimeError(
                    "Candidate checkpoint refresh failed and recovery "
                    "was incomplete. The policy manager is now blocked. "
                    + " | ".join(recovery_errors)
                ) from operation_error

            raise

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
        Transactionally restore a policy checkpoint.

        The complete checkpoint is validated before any live model
        or optimizer state is changed. If an unexpected error occurs
        during restoration, the original trainer state is restored.
        """

        self._ensure_healthy()

        if version_id not in self.versions:
            raise ValueError(
                f"Unknown policy version: {version_id}"
            )

        checkpoint_path = self._checkpoint_path(version_id)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Fail closed: never retry with unrestricted pickle loading.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint structure.")

        saved_state = checkpoint.get("trainer_state")
        if not isinstance(saved_state, dict):
            raise ValueError("Invalid trainer state.")

        # ------------------------------------------
        # 1. Validate actor structure
        # ------------------------------------------

        if not hasattr(trainer, "actors"):
            raise ValueError("Trainer is missing actors.")

        saved_actors = saved_state.get("actors")

        if isinstance(trainer.actors, dict):
            if not isinstance(saved_actors, dict):
                raise ValueError("Actor structure mismatch.")

            if set(trainer.actors.keys()) != set(saved_actors.keys()):
                raise ValueError("Actor names do not match.")

            actor_pairs = [
                (name, actor, saved_actors[name])
                for name, actor in trainer.actors.items()
            ]
        else:
            if not isinstance(saved_actors, (list, tuple)):
                raise ValueError("Actor structure mismatch.")

            if len(trainer.actors) != len(saved_actors):
                raise ValueError("Actor count mismatch.")

            actor_pairs = [
                (str(index), actor, saved_state)
                for index, (actor, saved_state) in enumerate(
                    zip(trainer.actors, saved_actors)
                )
            ]

        # ------------------------------------------
        # 2. Validate model state dictionaries
        # ------------------------------------------

        def validate_model_state(model, saved_model_state, label):
            if not isinstance(saved_model_state, dict):
                raise ValueError(
                    f"Invalid {label} state structure."
                )

            current_state = model.state_dict()

            if set(current_state.keys()) != set(
                saved_model_state.keys()
            ):
                raise ValueError(
                    f"{label} parameter names do not match."
                )

            for key, current_tensor in current_state.items():
                saved_tensor = saved_model_state[key]

                if not isinstance(saved_tensor, torch.Tensor):
                    raise ValueError(
                        f"Invalid tensor in {label}: {key}"
                    )

                if current_tensor.shape != saved_tensor.shape:
                    raise ValueError(
                        f"{label} shape mismatch for {key}: "
                        f"expected {tuple(current_tensor.shape)}, "
                        f"got {tuple(saved_tensor.shape)}."
                    )

        for name, actor, actor_state in actor_pairs:
            validate_model_state(
                actor,
                actor_state,
                f"Actor {name}"
            )

        if not hasattr(trainer, "critic"):
            raise ValueError("Trainer is missing critic.")

        saved_critic = saved_state.get("critic")
        validate_model_state(
            trainer.critic,
            saved_critic,
            "Central critic"
        )

        # ------------------------------------------
        # 3. Validate ALL optimizer states before
        #    modifying any live model or optimizer
        # ------------------------------------------

        if restore_optimizers:
            required_optimizer_attributes = (
                "actor_optimizers",
                "critic_optimizer"
            )

            for attribute in required_optimizer_attributes:
                if not hasattr(trainer, attribute):
                    raise ValueError(
                        f"Trainer is missing {attribute}."
                    )

            saved_actor_optimizers = saved_state.get(
                "actor_optimizers"
            )
            saved_critic_optimizer = saved_state.get(
                "critic_optimizer"
            )

            if isinstance(trainer.actor_optimizers, dict):
                if not isinstance(saved_actor_optimizers, dict):
                    raise ValueError(
                        "Actor optimizer structure mismatch."
                    )

                if (
                    set(trainer.actor_optimizers.keys())
                    != set(saved_actor_optimizers.keys())
                ):
                    raise ValueError(
                        "Actor optimizer names do not match."
                    )

                for name, optimizer in (
                    trainer.actor_optimizers.items()
                ):
                    self._validate_single_optimizer_state(
                        optimizer,
                        saved_actor_optimizers[name]
                    )
            else:
                if not isinstance(
                    saved_actor_optimizers,
                    (list, tuple)
                ):
                    raise ValueError(
                        "Actor optimizer structure mismatch."
                    )

                if len(trainer.actor_optimizers) != len(
                    saved_actor_optimizers
                ):
                    raise ValueError(
                        "Actor optimizer count mismatch."
                    )

                for optimizer, optimizer_state in zip(
                    trainer.actor_optimizers,
                    saved_actor_optimizers
                ):
                    self._validate_single_optimizer_state(
                        optimizer,
                        optimizer_state
                    )

            # Validate critic optimizer before any state is loaded.
            self._validate_single_optimizer_state(
                trainer.critic_optimizer,
                saved_critic_optimizer
            )

        # ------------------------------------------
        # 4. Snapshot all current live trainer state
        # ------------------------------------------

        original_actor_states = [
            copy.deepcopy(actor.state_dict())
            for _, actor, _ in actor_pairs
        ]

        original_critic_state = copy.deepcopy(
            trainer.critic.state_dict()
        )

        if restore_optimizers:
            original_actor_optimizer_states = (
                self._optimizer_states(trainer.actor_optimizers)
            )

            original_critic_optimizer_state = copy.deepcopy(
                trainer.critic_optimizer.state_dict()
            )

        # ------------------------------------------
        # 5. Apply checkpoint state transactionally
        # ------------------------------------------

        try:
            for _, actor, actor_state in actor_pairs:
                actor.load_state_dict(
                    actor_state,
                    strict=True
                )

            trainer.critic.load_state_dict(
                saved_critic,
                strict=True
            )

            if restore_optimizers:
                self._restore_optimizer_states(
                    trainer.actor_optimizers,
                    saved_actor_optimizers
                )

                trainer.critic_optimizer.load_state_dict(
                    saved_critic_optimizer
                )

        except Exception as restore_error:
            # --------------------------------------
            # 6. Roll back every component
            # --------------------------------------

            try:
                for (_, actor, _), original_state in zip(
                    actor_pairs,
                    original_actor_states
                ):
                    actor.load_state_dict(
                        original_state,
                        strict=True
                    )

                trainer.critic.load_state_dict(
                    original_critic_state,
                    strict=True
                )

                if restore_optimizers:
                    if isinstance(trainer.actor_optimizers, dict):
                        for name, optimizer in (
                            trainer.actor_optimizers.items()
                        ):
                            optimizer.load_state_dict(
                                original_actor_optimizer_states[name]
                            )
                    else:
                        for optimizer, original_state in zip(
                            trainer.actor_optimizers,
                            original_actor_optimizer_states
                        ):
                            optimizer.load_state_dict(
                                original_state
                            )

                    trainer.critic_optimizer.load_state_dict(
                        original_critic_optimizer_state
                    )

            except Exception as rollback_error:
                raise RuntimeError(
                    "Checkpoint restoration failed and rollback "
                    "also failed. "
                    f"Restoration error: {restore_error}. "
                    f"Rollback error: {rollback_error}."
                ) from rollback_error

            raise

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
        self._ensure_healthy()

        if version_id not in self.versions:
            raise ValueError(f"Unknown policy version: {version_id}")

        if version_id != self.candidate_version:
            raise ValueError("Only the current candidate can be validated.")

        if not isinstance(approved, bool):
            raise TypeError("approved must be a boolean.")

        if self.versions[version_id]["validation"] is not None:
            raise ValueError("Candidate has already been validated.")

        metadata_snapshot = self._snapshot_metadata()
        validation_record = {
            "validated_at": self._timestamp(),
            "approved": approved,
            "reason": reason,
            "metrics": metrics or {}
        }

        try:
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

        except Exception:
            self._restore_metadata_snapshot(metadata_snapshot)
            raise

    # --------------------------------------------------
    # Safe candidate promotion
    # --------------------------------------------------

    def promote_candidate(self, version_id, trainer=None):
        """
        Transactionally promote an approved candidate.

        If history persistence fails after loading the candidate, the
        previous trainer and metadata states are restored.
        """
        self._ensure_healthy()

        if version_id not in self.versions:
            raise ValueError(f"Unknown policy version: {version_id}")

        if version_id != self.candidate_version:
            raise ValueError("Requested version is not the current candidate.")

        candidate = self.versions[version_id]
        if candidate["status"] != "VALIDATED":
            raise ValueError("Candidate must be validated before promotion.")

        if candidate["validation_status"] != "APPROVED":
            raise ValueError("Candidate validation has not been approved.")

        previous_active = self.active_version
        metadata_snapshot = self._snapshot_metadata()
        trainer_snapshot = (
            self._collect_trainer_state(trainer)
            if trainer is not None else None
        )

        try:
            if trainer is not None:
                self.load_checkpoint(
                    trainer, version_id, restore_optimizers=True
                )

            if previous_active is not None:
                self.versions[previous_active]["status"] = "SUPERSEDED"

            self.versions[version_id]["status"] = "ACTIVE"
            self.active_version = version_id
            self.candidate_version = None

            self._save_history()

        except Exception as operation_error:
            self._restore_metadata_snapshot(metadata_snapshot)

            if trainer is not None:
                try:
                    self._restore_trainer_snapshot(
                        trainer, trainer_snapshot
                    )
                except Exception as rollback_error:
                    self._recovery_required = True
                    raise RuntimeError(
                        "Candidate promotion failed and trainer rollback "
                        "also failed. Reinitialize the trainer and policy "
                        "manager before further use. "
                        f"Promotion error: {operation_error}. "
                        f"Rollback error: {rollback_error}."
                    ) from rollback_error
            raise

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
        self._ensure_healthy()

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
        self._ensure_healthy()

        if version_id not in self.versions:
            raise ValueError(f"Unknown policy version: {version_id}")

        target = self.versions[version_id]
        if target["status"] not in ("ACTIVE", "SUPERSEDED"):
            raise ValueError("Rollback target must be an approved policy.")

        if target["validation_status"] not in ("NOT_REQUIRED", "APPROVED"):
            raise ValueError("Rollback target is not approved.")

        previous_active = self.active_version
        metadata_snapshot = self._snapshot_metadata()
        trainer_snapshot = self._collect_trainer_state(trainer)

        try:
            self.load_checkpoint(
                trainer, version_id, restore_optimizers=True
            )

            if previous_active is not None and previous_active != version_id:
                self.versions[previous_active]["status"] = "SUPERSEDED"

            self.versions[version_id]["status"] = "ACTIVE"
            self.active_version = version_id

            self._save_history()

        except Exception as operation_error:
            self._restore_metadata_snapshot(metadata_snapshot)
            try:
                self._restore_trainer_snapshot(trainer, trainer_snapshot)
            except Exception as rollback_error:
                self._recovery_required = True
                raise RuntimeError(
                    "Policy rollback failed and restoring the previous "
                    "trainer state also failed. Reinitialize the trainer "
                    "and policy manager before further use. "
                    f"Operation error: {operation_error}. "
                    f"Recovery error: {rollback_error}."
                ) from rollback_error
            raise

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
