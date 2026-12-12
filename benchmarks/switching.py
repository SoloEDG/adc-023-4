"""Acceptance checks and five-round benchmark for safe intra-episode switches.

Workload fixed by the task:

* seed 24;
* eight sampling endpoints (actors 0..7);
* one episode per actor, at most 128 actions;
* eight switch positions per episode: 8, 24, 40, 56, 72, 88, 104, 120.

The numeric oracle is ``direct_reference_episode``: at every switch it rebuilds
the complete prefix with ``arl.fragments.replay``.  The production path is
``SwitchingActor``, which performs the same pure-policy prefix recurrence with
one scalar loop.  Both paths consume identical environment and action-RNG
streams and emit the same records.

Run:

    python3 -m benchmarks.switching check
    python3 -m benchmarks.switching bench
    python3 -m benchmarks.switching all
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

from arl.learner import TrainState, evaluate, frozen_loss, update
from arl.model import Policy
from arl.switching import (
    SwitchRequest,
    SwitchTrajectory,
    SwitchingActor,
    direct_reference_episode,
    verify_behavior_provenance,
)

SEED = 24
ACTORS = 8
MAX_STEPS = 128
SWITCH_POSITIONS = (8, 24, 40, 56, 72, 88, 104, 120)
LP_TOLERANCE = 1e-12
GRADIENT_TOLERANCE = 1e-9
FD_EPSILON = 1e-5
ROUNDS = 5
ARTIFACT_DIR = Path(__file__).resolve().parent.parent / 'artifacts'


def make_switch_policies(seed: int = SEED) -> List[Policy]:
    """Nine finite policies: version 0 is the historical default."""
    base = Policy().theta
    policies = [Policy(version=0, theta=base)]
    for version in range(1, len(SWITCH_POSITIONS) + 1):
        rng = random.Random(seed * 100003 + version * 97)
        theta = tuple(base[j] + 0.06 * (rng.random() * 2.0 - 1.0) for j in range(7))
        policies.append(Policy(version=version, theta=theta))
    return policies


POLICIES = make_switch_policies()


def make_requests(actor: int, policies: List[Policy] = POLICIES) -> List[SwitchRequest]:
    return [
        SwitchRequest(
            request_id=f'actor-{actor:02d}-switch-{index + 1:02d}',
            seq=index + 1,
            position=position,
            episode=0,
            policy=policies[index + 1],
        )
        for index, position in enumerate(SWITCH_POSITIONS)
    ]


def run_switching_actors() -> Tuple[SwitchTrajectory, ...]:
    outputs = []
    for actor in range(ACTORS):
        sampler = SwitchingActor(
            actor=actor,
            seed=SEED,
            initial_policy=POLICIES[0],
            horizon=MAX_STEPS,
            # The acceptance workload exercises all eight positions and the
            # full 128-step normal range; boundary behavior is covered by unit
            # tests with the original stochastic termination probability.
            termination_probability=0.0,
        )
        outputs.append(sampler.run_episode(make_requests(actor), max_steps=MAX_STEPS))
    return tuple(outputs)


def run_direct_reference() -> Tuple[SwitchTrajectory, ...]:
    return tuple(
        direct_reference_episode(
            actor=actor,
            requests=make_requests(actor),
            initial_policy=POLICIES[0],
            seed=SEED,
            max_steps=MAX_STEPS,
            termination_probability=0.0,
        )
        for actor in range(ACTORS)
    )


def _max_numeric_row_difference(actual: SwitchTrajectory, reference: SwitchTrajectory) -> float:
    if len(actual.rows) != len(reference.rows):
        raise AssertionError('row count differs')
    keys = ('observation', 'action', 'reward', 'next_observation',
            'terminated', 'truncated', 'behavior_logp', 'behavior_version',
            'source_request_id')
    worst = 0.0
    for a, b in zip(actual.rows, reference.rows):
        for key in keys:
            av, bv = getattr(a, key), getattr(b, key)
            if isinstance(av, float):
                worst = max(worst, abs(av - bv))
            elif av != bv:
                raise AssertionError(f'row field {key} differs: {av!r} != {bv!r}')
    return worst


def verify_records(actual: Tuple[SwitchTrajectory, ...],
                  reference: Tuple[SwitchTrajectory, ...]) -> Dict[str, Any]:
    if len(actual) != ACTORS or len(reference) != ACTORS:
        raise AssertionError('expected eight actor trajectories')
    per_actor = []
    max_lp_error = 0.0
    max_provenance_error = 0.0
    total_rows = 0
    total_events = 0
    for actor, (got, want) in enumerate(zip(actual, reference)):
        row_diff = _max_numeric_row_difference(got, want)
        if got.events != want.events:
            raise AssertionError(f'actor {actor}: switch events differ')
        if got.segments != want.segments:
            raise AssertionError(f'actor {actor}: policy segments differ')
        lp_error = max(
            abs(a.behavior_logp - b.behavior_logp)
            for a, b in zip(got.rows, want.rows)
        )
        provenance_error, row_errors = verify_behavior_provenance(got, {p.version: p for p in POLICIES})
        max_lp_error = max(max_lp_error, lp_error)
        max_provenance_error = max(max_provenance_error, provenance_error)
        total_rows += len(got.rows)
        total_events += len(got.events)
        per_actor.append({
            'actor': actor,
            'rows': len(got.rows),
            'switch_events': len(got.events),
            'positions': [e.position for e in got.events],
            'source_versions': got.source_versions(),
            'max_reference_row_field_error': row_diff,
            'max_behavior_logp_error': lp_error,
            'max_provenance_logp_error': provenance_error,
            'max_per_row_provenance_error': max(row_errors),
        })
    if max_lp_error > LP_TOLERANCE:
        raise AssertionError(f'behavior logp error {max_lp_error} exceeds {LP_TOLERANCE}')
    if max_provenance_error > LP_TOLERANCE:
        raise AssertionError(f'provenance error {max_provenance_error} exceeds {LP_TOLERANCE}')
    if total_rows != ACTORS * MAX_STEPS or total_events != ACTORS * len(SWITCH_POSITIONS):
        raise AssertionError('workload did not produce all expected rows/switches')
    return {
        'seed': SEED,
        'actors': ACTORS,
        'max_steps_per_episode': MAX_STEPS,
        'switch_positions': list(SWITCH_POSITIONS),
        'total_rows': total_rows,
        'total_switch_events': total_events,
        'max_behavior_logp_error_vs_full_reference': max_lp_error,
        'max_behavior_provenance_error': max_provenance_error,
        'behavior_logp_tolerance': LP_TOLERANCE,
        'per_actor': per_actor,
    }


def verify_training(actual: Tuple[SwitchTrajectory, ...],
                    reference: Tuple[SwitchTrajectory, ...]) -> Dict[str, Any]:
    target = POLICIES[-1]
    actual_fragments = [t.as_fragment(target.version) for t in actual]
    reference_fragments = [t.as_fragment(target.version) for t in reference]

    actual_results = [evaluate(target, f) for f in actual_fragments]
    reference_results = [evaluate(target, f) for f in reference_fragments]
    count = sum(r.count for r in actual_results)
    if count != ACTORS * MAX_STEPS:
        raise AssertionError('unexpected transition count')

    gradient = tuple(
        math.fsum(r.gradient[j] * r.count for r in actual_results) / count
        for j in range(7)
    )
    reference_gradient = tuple(
        math.fsum(r.gradient[j] * r.count for r in reference_results) / count
        for j in range(7)
    )
    gradient_diff = max(abs(a - b) for a, b in zip(gradient, reference_gradient))
    target_diff = max(
        max(abs(a - b) for a, b in zip(r.targets, q.targets))
        for r, q in zip(actual_results, reference_results)
    )
    advantage_diff = max(
        max(abs(a - b) for a, b in zip(r.advantages, q.advantages))
        for r, q in zip(actual_results, reference_results)
    )
    loss_diff = max(abs(r.loss - q.loss) for r, q in zip(actual_results, reference_results))
    if gradient_diff > GRADIENT_TOLERANCE:
        raise AssertionError(f'gradient reference diff {gradient_diff} exceeds {GRADIENT_TOLERANCE}')

    def batch_frozen_loss(theta: Tuple[float, ...]) -> float:
        candidate = Policy(target.version, theta)
        return math.fsum(
            frozen_loss(candidate, fragment, result.targets, result.advantages) * result.count
            for fragment, result in zip(actual_fragments, actual_results)
        ) / count

    finite_difference_errors = []
    for j, coordinate in enumerate(target.theta):
        plus = list(target.theta)
        minus = list(target.theta)
        plus[j] += FD_EPSILON
        minus[j] -= FD_EPSILON
        numerical = (batch_frozen_loss(tuple(plus)) - batch_frozen_loss(tuple(minus))) / (2.0 * FD_EPSILON)
        finite_difference_errors.append(abs(numerical - gradient[j]))
    fd_max = max(finite_difference_errors)
    if fd_max > GRADIENT_TOLERANCE:
        raise AssertionError(f'finite-difference gradient error {fd_max} exceeds {GRADIENT_TOLERANCE}')

    state = TrainState(policy=target, momentum=(0.0,) * 7, step=0)
    new_state, update_results = update(state, actual_fragments)
    reference_state, reference_update_results = update(
        TrainState(policy=target, momentum=(0.0,) * 7, step=0), reference_fragments)
    update_theta_diff = max(
        abs(a - b) for a, b in zip(new_state.policy.theta, reference_state.policy.theta)
    )
    expected_momentum = tuple(0.9 * 0.0 + g for g in gradient)
    expected_theta = tuple(w - 0.01 * m for w, m in zip(target.theta, expected_momentum))
    manual_update_diff = max(
        abs(a - b) for a, b in zip(new_state.policy.theta, expected_theta)
    )
    if update_theta_diff > GRADIENT_TOLERANCE or manual_update_diff > GRADIENT_TOLERANCE:
        raise AssertionError('parameter update does not match reference/manual update')

    return {
        'target_policy_version': target.version,
        'target_theta': list(target.theta),
        'transition_count': count,
        'losses_by_actor': [r.loss for r in update_results],
        'gradients_by_actor': [list(r.gradient) for r in update_results],
        'counts_by_actor': [r.count for r in update_results],
        'loss': math.fsum(r.loss * r.count for r in update_results) / count,
        'gradient': list(gradient),
        'reference_gradient': list(reference_gradient),
        'gradient_reference_max_abs_error': gradient_diff,
        'target_max_abs_error': target_diff,
        'advantage_max_abs_error': advantage_diff,
        'loss_max_abs_error': loss_diff,
        'finite_difference_epsilon': FD_EPSILON,
        'finite_difference_max_abs_error': fd_max,
        'finite_difference_errors_by_parameter': finite_difference_errors,
        'momentum_after_update': list(new_state.momentum),
        'theta_before_update': list(target.theta),
        'theta_after_update': list(new_state.policy.theta),
        'theta_reference_after_update': list(reference_state.policy.theta),
        'update_reference_max_abs_error': update_theta_diff,
        'manual_update_max_abs_error': manual_update_diff,
        'next_policy_version': new_state.policy.version,
        'train_state_step': new_state.step,
        'targets_by_actor': [list(r.targets) for r in actual_results],
        'advantages_by_actor': [list(r.advantages) for r in actual_results],
    }


def time_workload(fn, rounds: int = ROUNDS) -> Tuple[List[float], float]:
    fn()  # warm-up outside measured rounds
    times = []
    for _ in range(rounds):
        gc.collect()
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return times, statistics.median(times)


def peak_workload(fn) -> Dict[str, int]:
    gc.collect()
    tracemalloc.start(25)
    output = fn()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del output
    gc.collect()
    return {'traced_peak_bytes': int(peak)}


def run_benchmark() -> Dict[str, Any]:
    # Warm both implementations and keep one output alive as a sanity check.
    ours_warm = run_switching_actors()
    reference_warm = run_direct_reference()
    if len(ours_warm) != ACTORS or len(reference_warm) != ACTORS:
        raise AssertionError('warm workload failed')

    ours_times: List[float] = []
    reference_times: List[float] = []
    for round_index in range(ROUNDS):
        if round_index % 2 == 0:
            gc.collect()
            start = time.perf_counter(); run_switching_actors(); ours_times.append(time.perf_counter() - start)
            gc.collect()
            start = time.perf_counter(); run_direct_reference(); reference_times.append(time.perf_counter() - start)
        else:
            gc.collect()
            start = time.perf_counter(); run_direct_reference(); reference_times.append(time.perf_counter() - start)
            gc.collect()
            start = time.perf_counter(); run_switching_actors(); ours_times.append(time.perf_counter() - start)

    ours_median = statistics.median(ours_times)
    reference_median = statistics.median(reference_times)
    ours_peak = peak_workload(run_switching_actors)['traced_peak_bytes']
    reference_peak = peak_workload(run_direct_reference)['traced_peak_bytes']
    result = {
        'seed': SEED,
        'actors': ACTORS,
        'fragments_per_actor': 1,
        'max_steps': MAX_STEPS,
        'switch_positions': list(SWITCH_POSITIONS),
        'rounds': ROUNDS,
        'measurement_scope': 'full eight-actor switched episode sampling and record construction; policies and requests prebuilt; outputs retained only until each call returns; tracemalloc peak includes call allocations and returned records',
        'switching_seconds': ours_times,
        'switching_median_seconds': ours_median,
        'direct_reference_seconds': reference_times,
        'direct_reference_median_seconds': reference_median,
        'switching_traced_peak_bytes': ours_peak,
        'direct_reference_traced_peak_bytes': reference_peak,
        'median_speedup_reference_over_switching': reference_median / ours_median,
        'peak_difference_bytes_ours_minus_reference': ours_peak - reference_peak,
        'time_constraint_met': ours_median <= reference_median,
        'peak_constraint_met': ours_peak <= reference_peak,
        'time_tolerance_note': 'strict same-input/same-output comparison; paired alternating round order',
    }
    if not result['time_constraint_met']:
        raise AssertionError(f"switching median {ours_median} exceeds direct {reference_median}")
    if not result['peak_constraint_met']:
        raise AssertionError(f"switching peak {ours_peak} exceeds direct {reference_peak}")
    return result


def build_report() -> Dict[str, Any]:
    actual = run_switching_actors()
    reference = run_direct_reference()
    records_check = verify_records(actual, reference)
    training = verify_training(actual, reference)
    benchmark = run_benchmark()
    return {
        'title': 'Intra-episode safe policy switching acceptance report',
        'python': __import__('platform').python_version(),
        'platform': __import__('platform').platform(),
        'requirements': {
            'behavior_logp_abs_error_limit': LP_TOLERANCE,
            'training_gradient_abs_error_limit': GRADIENT_TOLERANCE,
            'rounds': ROUNDS,
        },
        'records': records_check,
        'training': training,
        'benchmark': benchmark,
        'action_records': [t.to_jsonable() for t in actual],
    }


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'bench', 'all'), nargs='?', default='all')
    parser.add_argument('--write', action='store_true', help='write artifacts/switching_report.json')
    args = parser.parse_args(argv)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == 'check':
        actual = run_switching_actors()
        reference = run_direct_reference()
        records = verify_records(actual, reference)
        training = verify_training(actual, reference)
        print('RECORD CHECK')
        print(json.dumps(records, indent=2, ensure_ascii=False))
        print('TRAINING CHECK')
        compact_training = {
            k: v for k, v in training.items()
            if k not in ('targets_by_actor', 'advantages_by_actor')
        }
        print(json.dumps(compact_training, indent=2, ensure_ascii=False))
        if args.write:
            out = ARTIFACT_DIR / 'switching_check.json'
            out.write_text(json.dumps(
                {'records': records, 'training': training,
                 'action_records': [t.to_jsonable() for t in actual]},
                indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            print(f'wrote {out}')
        return 0

    if args.mode == 'bench':
        benchmark = run_benchmark()
        print('BENCHMARK')
        print(json.dumps(benchmark, indent=2, ensure_ascii=False))
        if args.write:
            out = ARTIFACT_DIR / 'switching_bench.json'
            out.write_text(json.dumps(benchmark, indent=2, ensure_ascii=False, allow_nan=False),
                           encoding='utf-8')
            print(f'wrote {out}')
        return 0

    report = build_report()
    print('RECORD CHECK')
    print(json.dumps(report['records'], indent=2, ensure_ascii=False))
    print('TRAINING CHECK')
    print(json.dumps({
        k: v for k, v in report['training'].items()
        if k not in ('targets_by_actor', 'advantages_by_actor')
    }, indent=2, ensure_ascii=False))
    print('BENCHMARK')
    print(json.dumps(report['benchmark'], indent=2, ensure_ascii=False))
    out = ARTIFACT_DIR / 'switching_report.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
