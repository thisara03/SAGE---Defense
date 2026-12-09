"""
Regression test: PolicyVersionManager recovery-required guards.

This test does not initialize the manager, create checkpoints, load models,
or modify the protected baseline checkpoint. It verifies that all seven
guarded public policy operations stop immediately when recovery is required.
"""

from continual_learning.policy_version_manager import PolicyVersionManager


def main():
    manager = PolicyVersionManager.__new__(PolicyVersionManager)
    manager._recovery_required = True

    dummy_trainer = object()
    test_cases = [
        (
            "save_checkpoint",
            lambda: manager.save_checkpoint(dummy_trainer),
        ),
        (
            "refresh_candidate_checkpoint",
            lambda: manager.refresh_candidate_checkpoint(
                dummy_trainer, "test_candidate"
            ),
        ),
        (
            "load_checkpoint",
            lambda: manager.load_checkpoint(
                dummy_trainer, "test_policy"
            ),
        ),
        (
            "record_validation",
            lambda: manager.record_validation(
                "test_candidate", approved=True
            ),
        ),
        (
            "promote_candidate",
            lambda: manager.promote_candidate(
                "test_candidate", trainer=dummy_trainer
            ),
        ),
        (
            "reject_candidate",
            lambda: manager.reject_candidate("test_candidate"),
        ),
        (
            "rollback",
            lambda: manager.rollback(
                dummy_trainer, "test_policy"
            ),
        ),
    ]

    print("POLICY VERSION MANAGER RECOVERY-GUARD TEST")
    print("No real manager initialization or checkpoint operations.")
    print()

    passed = 0

    for name, operation in test_cases:
        try:
            operation()
        except RuntimeError as exc:
            message = str(exc)
            if "requires reinitialization" not in message:
                print(f"[FAIL] {name}: unexpected RuntimeError: {message}")
                continue

            print(f"[PASS] {name} blocked while recovery is required")
            passed += 1
        except Exception as exc:
            print(
                f"[FAIL] {name}: expected recovery RuntimeError, "
                f"received {type(exc).__name__}: {exc}"
            )
        else:
            print(f"[FAIL] {name}: operation was not blocked")

    print()
    print(f"RESULT: {passed}/{len(test_cases)} operations blocked")

    if passed == len(test_cases):
        print("[RESULT] ALL POLICY MANAGER RECOVERY-GUARD TESTS PASSED")
        return 0

    print("[RESULT] POLICY MANAGER RECOVERY-GUARD TESTS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
