"""Acceptance tests for safe intra-episode policy switching."""
import math
import unittest

from arl.model import Policy
from arl.switching import (
    CANCELLED,
    EFFECTIVE,
    PolicyRegistry,
    SwitchAlreadyEffective,
    SwitchRequest,
    SwitchingActor,
    StaleSwitchSequence,
    DuplicateSwitchRequest,
    direct_reference_episode,
    verify_behavior_provenance,
)
from benchmarks.switching import (
    ACTORS,
    MAX_STEPS,
    SWITCH_POSITIONS as POSITIONS,
    make_requests,
    make_switch_policies,
    run_direct_reference,
    run_switching_actors,
    verify_records,
    verify_training,
)


def short_policies():
    base = Policy().theta
    return [
        Policy(version=0, theta=base),
        Policy(version=1, theta=tuple(x + 0.05 * (i + 1) * (1 if i % 2 else -1)
                                      for i, x in enumerate(base))),
        Policy(version=2, theta=tuple(x - 0.04 * (i + 1) for i, x in enumerate(base))),
    ]


def run_manual(actor):
    outcomes = []
    while not actor.done:
        outcome = actor.step()
        outcomes.append(outcome)
        if outcome.status == 'waiting':
            raise AssertionError('unexpected waiting outcome')
    return outcomes


class SwitchingContractTests(unittest.TestCase):
    def test_seed24_eight_actors_full_numeric_contract(self):
        actual = run_switching_actors()
        reference = run_direct_reference()
        records = verify_records(actual, reference)
        training = verify_training(actual, reference)

        self.assertEqual(len(actual), ACTORS)
        self.assertEqual(records['total_rows'], ACTORS * MAX_STEPS)
        self.assertEqual(records['total_switch_events'], ACTORS * len(POSITIONS))
        self.assertLessEqual(records['max_behavior_logp_error_vs_full_reference'], 1e-12)
        self.assertLessEqual(records['max_behavior_provenance_error'], 1e-12)
        self.assertLessEqual(training['gradient_reference_max_abs_error'], 1e-9)
        self.assertLessEqual(training['finite_difference_max_abs_error'], 1e-9)
        self.assertLessEqual(training['update_reference_max_abs_error'], 1e-9)
        self.assertLessEqual(training['manual_update_max_abs_error'], 1e-9)
        self.assertEqual(training['next_policy_version'], 9)
        self.assertEqual(training['train_state_step'], 1)

    def test_switch_at_zero_and_mid_episode_matches_reference(self):
        policies = short_policies()
        requests = [
            SwitchRequest('zero', 1, 0, policy=policies[1]),
            SwitchRequest('mid', 2, 4, policy=policies[2]),
        ]
        actor = SwitchingActor(0, seed=24, initial_policy=policies[0],
                               horizon=8, termination_probability=0.0)
        trajectory = actor.run_episode(requests, max_steps=8)
        reference = direct_reference_episode(
            0, requests, initial_policy=policies[0], seed=24, max_steps=8,
            termination_probability=0.0)

        self.assertEqual(trajectory.rows, reference.rows)
        self.assertEqual(trajectory.events, reference.events)
        self.assertEqual([e.position for e in trajectory.events], [0, 4])
        self.assertEqual(trajectory.rows[0].behavior_version, 1)
        self.assertEqual(trajectory.rows[4].behavior_version, 2)
        max_error, _ = verify_behavior_provenance(
            trajectory, {p.version: p for p in policies})
        self.assertLessEqual(max_error, 1e-12)
        self.assertAlmostEqual(trajectory.events[0].entry_hidden, 0.0, places=15)

    def test_unavailable_policy_blocks_without_rng_or_env_advance(self):
        policies = short_policies()
        registry = PolicyRegistry()
        request = SwitchRequest('unavailable-at-16', 1, 16, version=1)
        actor = SwitchingActor(
            actor=3, seed=24, initial_policy=policies[0], provider=registry,
            horizon=128, termination_probability=0.0)
        actor.submit(request)
        for _ in range(16):
            outcome = actor.step()
            self.assertEqual(outcome.status, 'action')

        action_state = actor.action_rng.getstate()
        env_state = actor.env.rng.getstate()
        observation = actor.observation
        hidden = actor.hidden
        row_count = len(actor.rows)

        waiting = actor.step()
        self.assertEqual(waiting.status, 'waiting')
        self.assertEqual(waiting.position, 16)
        self.assertEqual(waiting.request_id, 'unavailable-at-16')
        self.assertEqual(actor.action_rng.getstate(), action_state)
        self.assertEqual(actor.env.rng.getstate(), env_state)
        self.assertEqual(actor.observation, observation)
        self.assertEqual(actor.hidden, hidden)
        self.assertEqual(len(actor.rows), row_count)
        self.assertEqual(actor.position, 16)

        # Publishing and retrying the same unexpired request must switch at 16.
        registry.publish(policies[1])
        switched = actor.step()
        self.assertEqual(switched.status, 'action')
        self.assertIsNotNone(switched.event)
        self.assertEqual(switched.event.policy_version, 1)
        run_manual(actor)
        actual = actor.trajectory()
        reference = direct_reference_episode(
            3, [request], initial_policy=policies[0], seed=24, max_steps=128,
            termination_probability=0.0, policies={1: policies[1]})
        self.assertEqual(actual.rows, reference.rows)
        self.assertEqual(actual.events, reference.events)

    def test_cancel_unavailable_request_then_old_policy_is_reproducible(self):
        policies = short_policies()
        registry = PolicyRegistry()
        request = SwitchRequest('cancel-at-16', 1, 16, version=1)
        actor = SwitchingActor(
            actor=4, seed=24, initial_policy=policies[0], provider=registry,
            horizon=128, termination_probability=0.0)
        actor.submit(request)
        for _ in range(16):
            self.assertEqual(actor.step().status, 'action')
        waiting = actor.step()
        self.assertEqual(waiting.status, 'waiting')

        self.assertTrue(actor.cancel('cancel-at-16'))
        self.assertEqual(actor.receipt('cancel-at-16').status, CANCELLED)
        run_manual(actor)
        actual = actor.trajectory()
        reference = direct_reference_episode(
            4, [request], initial_policy=policies[0], seed=24, max_steps=128,
            termination_probability=0.0, cancelled_ids=('cancel-at-16',),
            policies={1: policies[1]})
        self.assertEqual(actual.rows, reference.rows)
        self.assertEqual(actual.events, ())
        self.assertTrue(all(r.behavior_version == 0 for r in actual.rows))

    def test_effective_switch_cannot_be_cancelled_or_replayed(self):
        policies = short_policies()
        actor = SwitchingActor(0, seed=24, initial_policy=policies[0],
                               horizon=8, termination_probability=0.0)
        request = SwitchRequest('effective-once', 1, 0, policy=policies[1])
        receipt = actor.submit(request)
        self.assertEqual(receipt.status, 'ready')
        outcome = actor.step()
        self.assertEqual(outcome.status, 'action')
        self.assertEqual(actor.receipt('effective-once').status, EFFECTIVE)

        with self.assertRaises(SwitchAlreadyEffective):
            actor.cancel('effective-once')

        # Idempotent replay of the same identity/payload returns the effective
        # record and does not reapply or overwrite anything.
        replayed = actor.board.submit(request)
        self.assertEqual(replayed.status, EFFECTIVE)
        self.assertIs(actor.policy, policies[1])

        with self.assertRaises(StaleSwitchSequence):
            actor.board.submit(SwitchRequest('old-sequence', 0, 1, policy=policies[0]))
        with self.assertRaises(DuplicateSwitchRequest):
            actor.board.submit(
                SwitchRequest('effective-once', 2, 0, policy=policies[2]))

    def test_latest_unrevoked_request_for_position_wins(self):
        policies = short_policies()
        first = SwitchRequest('same-position-old', 1, 8, policy=policies[1])
        latest = SwitchRequest('same-position-new', 2, 8, policy=policies[2])
        actor = SwitchingActor(1, seed=24, initial_policy=policies[0],
                               horizon=20, termination_probability=0.0)
        actor.submit(first)
        actor.submit(latest)
        self.assertTrue(actor.cancel('same-position-new'))
        run_manual(actor)
        actual = actor.trajectory()
        reference = direct_reference_episode(
            1, [first, latest], initial_policy=policies[0], seed=24, max_steps=20,
            termination_probability=0.0, cancelled_ids=('same-position-new',))
        self.assertEqual(actual.rows, reference.rows)
        self.assertEqual([e.request_id for e in actual.events], ['same-position-old'])
        self.assertEqual(actual.rows[8].behavior_version, 1)

    def test_request_positions_cannot_move_backwards(self):
        actor = SwitchingActor(0, seed=24, horizon=4, termination_probability=0.0)
        actor.submit(SwitchRequest('future', 1, 2, policy=Policy(version=1)))
        actor.step()
        with self.assertRaises(ValueError):
            actor.submit(SwitchRequest('past', 2, 0, policy=Policy(version=2)))

    def test_records_are_finite_and_logp_source_matches(self):
        policies = make_switch_policies()
        requests = make_requests(0, policies)
        trajectory = SwitchingActor(
            0, seed=24, initial_policy=policies[0], horizon=128,
            termination_probability=0.0).run_episode(requests, max_steps=128)
        self.assertEqual(len(trajectory.rows), 128)
        for row in trajectory.rows:
            self.assertTrue(math.isfinite(row.behavior_logp))
            self.assertLessEqual(row.behavior_logp, 0.0)
        max_error, _ = verify_behavior_provenance(
            trajectory, {p.version: p for p in policies})
        self.assertLessEqual(max_error, 1e-12)

    def test_original_stochastic_termination_matches_reference(self):
        policies = make_switch_policies()
        for actor in range(ACTORS):
            requests = make_requests(actor, policies)
            actual = SwitchingActor(
                actor, seed=24, initial_policy=policies[0], horizon=MAX_STEPS
            ).run_episode(requests, max_steps=MAX_STEPS)
            reference = direct_reference_episode(
                actor, requests, initial_policy=policies[0], seed=24, max_steps=MAX_STEPS
            )
            self.assertEqual(actual.rows, reference.rows, msg=f'actor {actor} rows')
            self.assertEqual(actual.events, reference.events, msg=f'actor {actor} events')
            self.assertTrue(actual.rows[-1].terminated)


if __name__ == '__main__':
    unittest.main()
