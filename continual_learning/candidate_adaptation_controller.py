
from datetime import datetime, timezone

from continual_learning.candidate_trainer import (
    create_candidate_trainer,
    verify_trainer_isolation,
    verify_initial_weights_match,
)


class CandidateAdaptationController:
    """
    Controls the lifecycle of a candidate MAPPO policy.

    Workflow:
    1. Initialise the active policy checkpoint.
    2. Create an isolated candidate trainer.
    3. Train the candidate using historical rehearsal.
    4. Refresh the candidate checkpoint.
    5. Record candidate evaluation.
    6. Promote or reject the candidate.
    """

    AGENT_NAMES = [
        "blue_agent_0",
        "blue_agent_1",
        "blue_agent_2",
        "blue_agent_3",
        "blue_agent_4",
    ]

    def __init__(
        self,
        active_trainer,
        continual_learning_manager,
        policy_version_manager,
    ):
        self.active_trainer = active_trainer
        self.continual_learning_manager = continual_learning_manager
        self.policy_version_manager = policy_version_manager

        self.active_initialised = False

        self._recovery_required = False

        self.candidate_trainer = None
        self.candidate_version = None
        self.adaptation_request_id = None
        self.adaptation_request = None

        self.training_history = []
        self.candidate_evaluation = None

    # --------------------------------------------------
    # Utility methods
    # --------------------------------------------------

    @staticmethod
    def timestamp():
        return datetime.now(timezone.utc).isoformat()

    def has_candidate(self):
        return (
            self.candidate_trainer is not None
            and self.candidate_version is not None
        )

    def _ensure_healthy(self):
        """
        Prevent candidate operations after failed transaction recovery.
        """

        if self._recovery_required:
            raise RuntimeError(
                "CandidateAdaptationController requires recovery "
                "after a failed cross-manager transaction. "
                "Reinitialize the trainer and managers before "
                "further candidate operations."
            )

        if getattr(
            self.policy_version_manager,
            "_recovery_required",
            False,
        ):
            raise RuntimeError(
                "PolicyVersionManager requires recovery. "
                "Candidate operations are blocked."
            )

    # --------------------------------------------------
    # Initialise active policy
    # --------------------------------------------------

    def initialise_active_policy(self):
        """
        Restore the existing active MAPPO policy from its checkpoint.

        If no active policy exists, save the current trainer as
        the initial approved policy.
        """

        self._ensure_healthy()

        active_version = (
            self.policy_version_manager.active_version
        )

        if active_version is None:
            # First-time initialization
            self.policy_version_manager.save_checkpoint(
                trainer=self.active_trainer,
                checkpoint_type="approved",
                description="Initial active MAPPO policy",
            )

            active_version = (
                self.policy_version_manager.active_version
            )

            if active_version is None:
                raise RuntimeError(
                    "Initial policy checkpoint was not registered."
                )

        else:
            # Restore the existing policy after an application restart
            self.policy_version_manager.load_checkpoint(
                trainer=self.active_trainer,
                version_id=active_version,
                restore_optimizers=True,
            )

        self.active_initialised = True

        return {
            "status": "INITIALISED",
            "active_version": active_version,
        }

    # --------------------------------------------------
    # Create candidate policy
    # --------------------------------------------------

    def create_candidate(self, adaptation_request):
        """
        Create an independent candidate trainer from the
        current active MAPPO trainer.
        """

        self._ensure_healthy()

        if not isinstance(adaptation_request, dict):
            raise TypeError("adaptation_request must be a dictionary.")

        required_fields = [
            "request_id",
            "status",
            "drift_event_id",
        ]

        for field in required_fields:
            if field not in adaptation_request:
                raise ValueError(
                    f"Missing adaptation request field: {field}"
                )

        if adaptation_request["status"] != "PENDING":
            raise ValueError(
                "Adaptation request must have PENDING status."
            )

        if self.has_candidate():
            raise RuntimeError(
                "A candidate policy is already being processed."
            )

        if not self.active_initialised:
            self.initialise_active_policy()

        # Create independent candidate models and optimizers.
        candidate_trainer = create_candidate_trainer(
            active_trainer=self.active_trainer,
            copy_optimizer_state=True,
        )

        # Verify that active and candidate models do not share memory.
        verify_trainer_isolation(
            self.active_trainer,
            candidate_trainer,
        )

        # Verify that the candidate starts with the active weights.
        verify_initial_weights_match(
            self.active_trainer,
            candidate_trainer,
        )

        # Save the initial candidate checkpoint.
        candidate_version = (
            self.policy_version_manager.save_checkpoint(
                trainer=candidate_trainer,
                checkpoint_type="candidate",
                description=(
                    "Candidate policy created after concept drift"
                ),
                parent_version=(
                    self.policy_version_manager.active_version
                ),
            )
        )

        # Register the candidate with the continual learning manager.
        self.continual_learning_manager.register_candidate_policy(
            request_id=adaptation_request["request_id"],
            candidate_policy_id=candidate_version,
        )

        self.candidate_trainer = candidate_trainer
        self.candidate_version = candidate_version

        self.adaptation_request_id = adaptation_request["request_id"]
        self.adaptation_request = adaptation_request.copy()

        self.training_history = []
        self.candidate_evaluation = None

        return {
            "status": "CANDIDATE_CREATED",
            "candidate_version": candidate_version,
            "parent_version": (
                self.policy_version_manager.active_version
            ),
            "adaptation_request_id": self.adaptation_request_id,
        }

    # --------------------------------------------------
    # Historical rehearsal
    # --------------------------------------------------

    def run_historical_rehearsal(
        self,
        batch_size=32,
        rehearsal_coef=0.01,
    ):
        """
        Train each candidate actor using its own historical
        experiences.

        Historical rehearsal is performed on the candidate
        trainer only. The active policy remains unchanged.

        The candidate checkpoint is refreshed after training
        so that promotion restores the updated candidate weights.
        """

        self._ensure_healthy()

        if not self.has_candidate():
            raise RuntimeError("No candidate policy is available.")

        if self.candidate_evaluation is not None:
            raise RuntimeError(
                "Candidate evaluation has already been recorded."
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer."
            )

        if (
            isinstance(rehearsal_coef, bool)
            or not isinstance(rehearsal_coef, (int, float))
            or rehearsal_coef <= 0
        ):
            raise ValueError(
                "rehearsal_coef must be positive."
            )

        rehearsal_results = {}

        for agent_name in self.AGENT_NAMES:

            # Retrieve historical experiences for this agent.
            historical_batch = (
                self.continual_learning_manager
                .sample_historical_agent_batch(
                    agent_name=agent_name,
                    batch_size=batch_size,
                )
            )

            if not historical_batch:
                rehearsal_results[agent_name] = {
                    "status": "SKIPPED",
                    "reason": (
                        "No historical experiences available"
                    ),
                    "samples_used": 0,
                }
                continue

            # Train only the candidate actor.
            metrics = self.candidate_trainer.rehearse(
                agent_name=agent_name,
                experiences=historical_batch,
                rehearsal_coef=rehearsal_coef,
            )

            rehearsal_results[agent_name] = {
                "status": "COMPLETED",
                **metrics,
            }

        # Confirm active and candidate models remain isolated.
        verify_trainer_isolation(
            self.active_trainer,
            self.candidate_trainer,
        )

        # Update the existing candidate checkpoint with the
        # latest candidate weights after historical rehearsal.
        self.policy_version_manager.refresh_candidate_checkpoint(
            self.candidate_trainer,
            self.candidate_version,
        )

        result = {
            "candidate_version": self.candidate_version,
            "rehearsal_results": rehearsal_results,
            "agents_rehearsed": sum(
                1
                for item in rehearsal_results.values()
                if item["status"] == "COMPLETED"
            ),
            "total_samples_used": sum(
                item.get("samples_used", 0)
                for item in rehearsal_results.values()
            ),
            "training_timestamp": self.timestamp(),
            "checkpoint_refreshed": True,
        }

        self.training_history.append(result)

        return result

    # --------------------------------------------------
    # Record candidate evaluation
    # --------------------------------------------------

    def record_candidate_evaluation(
        self,
        metrics,
        approved,
        reason="",
    ):
        """
        Record the result of candidate policy evaluation.

        The evaluation process must calculate the metrics and
        approval decision before calling this method.
        """

        self._ensure_healthy()

        if not self.has_candidate():
            raise RuntimeError("No candidate policy is available.")

        if not isinstance(metrics, dict) or not metrics:
            raise ValueError(
                "Evaluation metrics must be a non-empty dictionary."
            )

        if not isinstance(approved, bool):
            raise TypeError("approved must be a boolean.")

        if self.candidate_evaluation is not None:
            raise RuntimeError(
                "Candidate evaluation has already been recorded."
            )

        # Record the evaluation in the policy version manager.
        self.policy_version_manager.record_validation(
            version_id=self.candidate_version,
            approved=approved,
            reason=reason,
            metrics=metrics,
        )

        # Record the result in the continual learning manager.
        self.continual_learning_manager.record_validation(
            request_id=self.adaptation_request_id,
            approved=approved,
        )

        self.candidate_evaluation = {
            "candidate_version": self.candidate_version,
            "approved": approved,
            "reason": reason,
            "metrics": metrics.copy(),
            "timestamp": self.timestamp(),
        }

        return self.candidate_evaluation.copy()

    # --------------------------------------------------
    # Promote candidate
    # --------------------------------------------------

    def promote_candidate(self):
        """
        Promote a candidate using a cross-manager transaction.

        If either manager fails, restore:
        - Active trainer state
        - Policy version metadata and persisted history
        - Continual-learning request and policy history

        Candidate references are cleared only after both managers
        successfully complete promotion.
        """

        self._ensure_healthy()

        if not self.has_candidate():
            raise RuntimeError("No candidate policy is available.")

        if self.candidate_evaluation is None:
            raise RuntimeError(
                "Candidate must be evaluated before promotion."
            )

        if not self.candidate_evaluation["approved"]:
            raise RuntimeError(
                "Rejected candidate cannot be promoted."
            )

        candidate_version = self.candidate_version
        request_id = self.adaptation_request_id

        # --------------------------------------------------
        # STEP 1: Capture transaction snapshots
        # --------------------------------------------------

        trainer_snapshot = (
            self.policy_version_manager._collect_trainer_state(
                self.active_trainer
            )
        )

        policy_metadata_snapshot = (
            self.policy_version_manager._snapshot_metadata()
        )

        continual_learning_snapshot = (
            self.continual_learning_manager
            ._snapshot_promotion_state()
        )

        # --------------------------------------------------
        # STEP 2: Execute both manager operations
        # --------------------------------------------------

        try:

            promoted_version = (
                self.policy_version_manager.promote_candidate(
                    version_id=candidate_version,
                    trainer=self.active_trainer,
                )
            )

            self.continual_learning_manager.promote_policy(
                request_id=request_id,
            )

        except Exception as operation_error:

            rollback_errors = []

            # --------------------------------------------------
            # STEP 3: Restore continual-learning state
            # --------------------------------------------------

            try:

                self.continual_learning_manager._restore_promotion_state(
                    continual_learning_snapshot
                )

            except Exception as rollback_error:

                rollback_errors.append(
                    (
                        "ContinualLearningManager",
                        rollback_error,
                    )
                )

            # --------------------------------------------------
            # STEP 4: Restore policy metadata and persisted history
            # --------------------------------------------------

            try:

                self.policy_version_manager._restore_metadata_snapshot(
                    policy_metadata_snapshot
                )

                self.policy_version_manager._save_history()

            except Exception as rollback_error:

                rollback_errors.append(
                    (
                        "PolicyVersionManager metadata",
                        rollback_error,
                    )
                )

            # --------------------------------------------------
            # STEP 5: Restore active trainer and optimizers
            # --------------------------------------------------

            try:

                self.policy_version_manager._restore_trainer_snapshot(
                    self.active_trainer,
                    trainer_snapshot,
                )

            except Exception as rollback_error:

                rollback_errors.append(
                    (
                        "Active trainer",
                        rollback_error,
                    )
                )

            # --------------------------------------------------
            # STEP 6: Handle failed recovery
            # --------------------------------------------------

            if rollback_errors:

                self._recovery_required = True

                self.policy_version_manager._recovery_required = True

                details = "; ".join(
                    f"{component}: {error}"
                    for component, error in rollback_errors
                )

                raise RuntimeError(
                    "Cross-manager promotion failed and recovery "
                    "was incomplete. Reinitialize the trainer and "
                    "both managers before further use. "
                    f"Promotion error: {operation_error}. "
                    f"Recovery errors: {details}"
                ) from operation_error

            # All snapshots were restored successfully.
            # Preserve the original candidate state and re-raise.
            raise

        # --------------------------------------------------
        # STEP 7: Both managers committed successfully
        # --------------------------------------------------

        result = {
            "status": "PROMOTED",
            "candidate_version": promoted_version["promoted_version"],
            "timestamp": self.timestamp(),
        }

        # Clear candidate state only after both operations succeed.
        self._clear_candidate_state()

        return result

    # --------------------------------------------------
    # Reject candidate
    # --------------------------------------------------

    def reject_candidate(self, reason="Candidate rejected"):
        """
        Reject the current candidate and preserve the active policy.
        """

        self._ensure_healthy()

        if not self.has_candidate():
            raise RuntimeError("No candidate policy is available.")

        if self.candidate_evaluation is not None:
            if self.candidate_evaluation["approved"]:
                raise RuntimeError(
                    "An approved candidate cannot be rejected "
                    "through this method."
                )

            # Evaluation already recorded the rejection.
            # Avoid recording validation twice.

        else:
            self.policy_version_manager.reject_candidate(
                version_id=self.candidate_version,
                reason=reason,
            )

            self.continual_learning_manager.record_validation(
                request_id=self.adaptation_request_id,
                approved=False,
            )

        rejected_version = self.candidate_version

        result = {
            "status": "REJECTED",
            "candidate_version": rejected_version,
            "reason": reason,
            "timestamp": self.timestamp(),
        }

        self._clear_candidate_state()

        return result

    # --------------------------------------------------
    # Clear candidate state
    # --------------------------------------------------

    def _clear_candidate_state(self):
        """
        Clear in-memory candidate references after promotion
        or rejection.
        """

        self.candidate_trainer = None
        self.candidate_version = None

        self.adaptation_request_id = None
        self.adaptation_request = None

        self.training_history = []
        self.candidate_evaluation = None
