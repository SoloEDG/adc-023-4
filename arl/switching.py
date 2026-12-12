"""Intra-episode policy switching with an exact full-prefix recurrent reference.

Position convention is zero-based and counts the action about to be generated:
``request.position == k`` is applied immediately before row ``k``.  Rows with
indices ``0..k-1`` have already been emitted and are never changed.

At a switch, the incoming policy cannot reuse the old policy's recurrent state.
The sampler instead feeds the *already observed* episode prefix through the new
policy from hidden zero.  This is the same recurrence as replaying the complete
prefix with the reference policy; it performs no environment or action-RNG
calls.  The switch is activated atomically at the action-generation point.

Requests have a globally unique ``request_id`` and a monotonically increasing
``seq``.  Replaying an already known request is idempotent and cannot overwrite
an effective switch.  At one position the highest-sequence request that is
still not cancelled or effective wins.  If its policy is unavailable, the
position returns ``waiting`` without drawing an action-RNG number or advancing
the environment.  The caller may cancel that pending request; afterwards the
next active request for the position, or the currently confirmed policy, is
used.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import random
import threading
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from .environment import Process
from .fragments import Fragment, Transition, replay
from .model import Policy

REQUESTED = 'requested'
READY = 'ready'
WAITING = 'waiting'
EFFECTIVE = 'effective'
CANCELLED = 'cancelled'

ACTION = 'action'
WAITING_STATUS = 'waiting'
EPISODE_END = 'episode_end'
DONE = 'done'

INITIAL_REQUEST_ID = 'initial-policy'


class SwitchError(ValueError):
    """Base class for invalid switching operations."""


class InvalidSwitchRequest(SwitchError):
    """A request does not satisfy the switching contract."""


class DuplicateSwitchRequest(SwitchError):
    """A new payload reused a request identity."""


class StaleSwitchSequence(SwitchError):
    """A request sequence number is older than the board's high-water mark."""


class SwitchPositionPassed(SwitchError):
    """A request targets a position whose action has already been generated."""


class PolicyUnavailable(SwitchError):
    """The requested policy cannot be resolved at the switch position."""

    def __init__(self, message: str, request: Optional['SwitchRequest'] = None):
        super().__init__(message)
        self.request = request


class SwitchAlreadyEffective(SwitchError):
    """An effective switch cannot be cancelled or replayed."""


@dataclass(frozen=True)
class SwitchRequest:
    """One external switch proposal.

    ``policy`` may be supplied directly.  Otherwise ``version`` is resolved
    through the actor's policy provider/registry.
    """

    request_id: str
    seq: int
    position: int
    episode: int = 0
    policy: Optional[Policy] = None
    version: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise InvalidSwitchRequest('request_id must be a non-empty string')
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise InvalidSwitchRequest('seq must be a non-negative integer')
        if isinstance(self.position, bool) or not isinstance(self.position, int) or self.position < 0:
            raise InvalidSwitchRequest('position must be a non-negative integer')
        if isinstance(self.episode, bool) or not isinstance(self.episode, int) or self.episode < 0:
            raise InvalidSwitchRequest('episode must be a non-negative integer')
        if self.policy is not None:
            if not isinstance(self.policy, Policy):
                raise InvalidSwitchRequest('policy must be a Policy')
            if self.version is not None and self.version != self.policy.version:
                raise InvalidSwitchRequest('policy version and explicit version disagree')
            object.__setattr__(self, 'version', self.policy.version)
        elif self.version is None or isinstance(self.version, bool) or self.version < 0:
            raise InvalidSwitchRequest('either policy or a non-negative version is required')


@dataclass(frozen=True)
class SwitchReceipt:
    request_id: str
    seq: int
    position: int
    episode: int
    status: str


@dataclass(frozen=True)
class SwitchEvent:
    request_id: str
    seq: int
    position: int
    episode: int
    previous_version: int
    policy_version: int
    entry_hidden: float
    prefix_observations: int


@dataclass(frozen=True)
class PolicySegment:
    policy_version: int
    request_id: str
    start_position: int
    end_position: Optional[int]
    entry_hidden: float
    theta: Tuple[float, ...]


@dataclass(frozen=True)
class StepOutcome:
    status: str
    position: int
    row: Optional[Transition] = None
    event: Optional[SwitchEvent] = None
    request_id: Optional[str] = None
    policy_version: Optional[int] = None
    message: Optional[str] = None


@dataclass(frozen=True)
class SwitchTrajectory:
    """A complete switched episode and the provenance of every emitted row."""

    actor: int
    episode: int
    seed: int
    rows: Tuple[Transition, ...]
    segments: Tuple[PolicySegment, ...]
    events: Tuple[SwitchEvent, ...]
    max_steps: int

    def __post_init__(self) -> None:
        object.__setattr__(self, 'rows', tuple(self.rows))
        object.__setattr__(self, 'segments', tuple(self.segments))
        object.__setattr__(self, 'events', tuple(self.events))
        if not self.rows:
            raise ValueError('switch trajectory must contain at least one row')
        if self.max_steps < len(self.rows):
            raise ValueError('trajectory exceeds max_steps')

    def as_fragment(self, version: Optional[int] = None) -> Fragment:
        """Return one learner-compatible fragment rooted at episode hidden zero.

        The per-row ``behavior_logp`` values retain the actual source policy.
        The fragment's single ``version`` is only the training-policy contract
        marker; pass the target learner policy version when calling update.
        """
        marker = max(r.behavior_version for r in self.rows) if version is None else version
        return Fragment(self.actor, self.episode, 0, marker, 0.0, self.rows)

    def behavior_logps(self) -> Tuple[float, ...]:
        return tuple(r.behavior_logp for r in self.rows)

    def source_versions(self) -> Tuple[int, ...]:
        return tuple(r.behavior_version for r in self.rows)

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            'actor': self.actor,
            'episode': self.episode,
            'seed': self.seed,
            'max_steps': self.max_steps,
            'events': [asdict(e) for e in self.events],
            'segments': [asdict(s) for s in self.segments],
            'rows': [asdict(r) for r in self.rows],
        }


class PolicyRegistry:
    """Small version -> Policy provider with explicit availability gates."""

    def __init__(self, policies: Sequence[Policy] = ()):
        self._policies: Dict[int, Policy] = {}
        self._available: set[int] = set()
        for policy in policies:
            self.publish(policy)

    def publish(self, policy: Policy, available: bool = True) -> Policy:
        if not isinstance(policy, Policy):
            raise InvalidSwitchRequest('registry only stores Policy objects')
        self._policies[policy.version] = policy
        if available:
            self._available.add(policy.version)
        return policy

    def set_available(self, version: int, available: bool) -> None:
        if version not in self._policies:
            raise KeyError(version)
        if available:
            self._available.add(version)
        else:
            self._available.discard(version)

    def disable(self, version: int) -> None:
        self.set_available(version, False)

    def enable(self, version: int) -> None:
        self.set_available(version, True)

    def get(self, version: int) -> Policy:
        if version not in self._available or version not in self._policies:
            raise PolicyUnavailable(f'policy version {version} is not available', None)
        return self._policies[version]

    def __contains__(self, version: object) -> bool:
        return version in self._available and version in self._policies


@dataclass
class _RequestRecord:
    request: SwitchRequest
    order: int
    status: str = REQUESTED
    policy: Optional[Policy] = None
    message: Optional[str] = None


class SwitchBoard:
    """Thread-safe request identity, sequence, cancellation and due selection."""

    def __init__(self, actor_id: int = 0, provider: Optional[PolicyProvider] = None):
        self.actor_id = actor_id
        self.provider = provider
        self._records: Dict[str, _RequestRecord] = {}
        self._by_position: Dict[int, list[_RequestRecord]] = {}
        self._order = 0
        self._last_seq = -1
        self._lock = threading.RLock()

    def submit(self, request: SwitchRequest) -> SwitchReceipt:
        if not isinstance(request, SwitchRequest):
            raise InvalidSwitchRequest('expected SwitchRequest')
        with self._lock:
            existing = self._records.get(request.request_id)
            if existing is not None:
                if existing.request != request:
                    raise DuplicateSwitchRequest(
                        f'request_id {request.request_id!r} was reused with a different payload')
                return self._receipt(existing)
            if request.seq <= self._last_seq:
                raise StaleSwitchSequence(
                    f'seq {request.seq} is not greater than high-water mark {self._last_seq}')
            self._last_seq = request.seq
            record = _RequestRecord(request=request, order=self._order)
            self._order += 1
            if request.policy is not None:
                record.policy = request.policy
                record.status = READY
            self._records[request.request_id] = record
            self._by_position.setdefault(request.position, []).append(record)
            return self._receipt(record)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            record = self._require(request_id)
            if record.status == EFFECTIVE:
                raise SwitchAlreadyEffective(f'request {request_id!r} is already effective')
            if record.status == CANCELLED:
                return False
            record.status = CANCELLED
            return True

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._by_position.clear()
            self._order = 0
            self._last_seq = -1

    def get(self, request_id: str) -> SwitchReceipt:
        with self._lock:
            return self._receipt(self._require(request_id))

    def _require(self, request_id: str) -> _RequestRecord:
        try:
            return self._records[request_id]
        except KeyError:
            raise KeyError(f'unknown switch request {request_id!r}') from None

    def _receipt(self, record: _RequestRecord) -> SwitchReceipt:
        req = record.request
        return SwitchReceipt(req.request_id, req.seq, req.position, req.episode, record.status)

    def resolve(self, record: _RequestRecord) -> Policy:
        if record.policy is not None:
            return record.policy
        req = record.request
        provider = self.provider
        if provider is None:
            raise PolicyUnavailable(f'no policy provider for request {req.request_id!r}', req)
        try:
            if isinstance(provider, PolicyRegistry):
                policy = provider.get(req.version if req.version is not None else -1)
            elif callable(provider):
                policy = provider(req)
            elif isinstance(provider, Mapping):
                if req.version is None:
                    raise PolicyUnavailable('mapping provider requires a version', req)
                try:
                    policy = provider[req.version]
                except KeyError:
                    raise PolicyUnavailable(
                        f'policy version {req.version} is unavailable', req) from None
            else:
                raise TypeError('provider must be callable, a mapping, or PolicyRegistry')
        except PolicyUnavailable as exc:
            if exc.request is None:
                raise PolicyUnavailable(str(exc), req) from exc
            raise
        if not isinstance(policy, Policy):
            raise InvalidSwitchRequest('policy provider returned a non-Policy object')
        if req.version is not None and policy.version != req.version:
            raise InvalidSwitchRequest(
                f'provider returned version {policy.version}, expected {req.version}')
        record.policy = policy
        record.status = READY
        record.message = None
        return policy

    def select_due(self, position: int) -> Optional[_RequestRecord]:
        """Select the highest-sequence live request at ``position``.

        A policy-resolution failure leaves the selected request in WAITING and
        raises PolicyUnavailable.  It does not select an older request behind
        the authoritative latest one.
        """
        with self._lock:
            candidates = [
                record for record in self._by_position.get(position, ())
                if record.status not in (EFFECTIVE, CANCELLED)
            ]
            if not candidates:
                return None
            chosen = max(candidates, key=lambda r: (r.request.seq, r.order))
            try:
                self.resolve(chosen)
            except PolicyUnavailable as exc:
                chosen.status = WAITING
                chosen.message = str(exc)
                raise
            return chosen

    def mark_effective(self, record: _RequestRecord) -> None:
        with self._lock:
            if record.status == CANCELLED:
                raise SwitchError('cannot activate a cancelled switch request')
            record.status = EFFECTIVE


PolicyProvider = Callable[[SwitchRequest], Policy]


def reconstruct_prefix_hidden(policy: Policy, observations: Sequence[float],
                             initial_hidden: float = 0.0) -> float:
    """Run the policy recurrence over an already observed prefix.

    Only pure policy arithmetic is used; the environment and action RNG are not
    touched.  The returned value is the recurrent state after the last prefix
    observation and therefore the correct input hidden for the next action.
    """
    hidden = initial_hidden
    for observation in observations:
        hidden = policy.forward(float(observation), hidden)[0]
    return hidden


class SwitchingActor:
    """One deterministic sampling endpoint with request-driven in-episode switches."""

    def __init__(
        self,
        actor: int = 0,
        seed: int = 24,
        initial_policy: Optional[Policy] = None,
        provider: Optional[PolicyProvider] = None,
        horizon: int = 128,
        state_flip_probability: float = 0.18,
        termination_probability: float = 0.035,
        observation_accuracy: float = 0.8,
    ):
        if min(actor, seed, horizon) < 0 or horizon < 1:
            raise ValueError('invalid switching actor configuration')
        self.actor = actor
        self.seed = seed
        self.max_steps = horizon
        self._episode_max_steps = horizon
        self.env = Process(
            seed + actor,
            horizon=horizon,
            state_flip_probability=state_flip_probability,
            termination_probability=termination_probability,
            observation_accuracy=observation_accuracy,
        )
        # Keep the historical Actor stream layout: environment seed+actor and
        # action seed+1000+actor.
        self.action_rng = random.Random(seed + 1000 + actor)
        self.initial_policy = initial_policy or Policy(version=0)
        self.policy = self.initial_policy
        self.provider = provider
        self.board = SwitchBoard(actor, provider)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.position = 0
        self.episode = 0
        self._episode_id = 0
        self.done = False
        self.active_request_id = INITIAL_REQUEST_ID
        self._lock = threading.RLock()
        self._rows: list[Transition] = []
        self._observations: list[float] = []
        self._events: list[SwitchEvent] = []
        self._segments: list[PolicySegment] = []
        self._segment_start = 0
        self._segment_policy = self.policy
        self._segment_request = INITIAL_REQUEST_ID
        self._segment_entry_hidden = 0.0
        self._open_initial_segment()

    def _open_initial_segment(self) -> None:
        self._segments.append(PolicySegment(
            policy_version=self._segment_policy.version,
            request_id=self._segment_request,
            start_position=self._segment_start,
            end_position=None,  # type: ignore[arg-type]
            entry_hidden=self._segment_entry_hidden,
            theta=tuple(self._segment_policy.theta),
        ))

    def _close_segment(self, end_position: int) -> None:
        if not self._segments:
            return
        current = self._segments[-1]
        self._segments[-1] = PolicySegment(
            policy_version=current.policy_version,
            request_id=current.request_id,
            start_position=current.start_position,
            end_position=end_position,
            entry_hidden=current.entry_hidden,
            theta=current.theta,
        )

    @property
    def rows(self) -> Tuple[Transition, ...]:
        """Immutable snapshot of rows emitted in the current episode."""
        with self._lock:
            return tuple(self._rows)

    @property
    def observations(self) -> Tuple[float, ...]:
        """Immutable snapshot of observations used as action inputs."""
        with self._lock:
            return tuple(self._observations)

    def submit(self, request: SwitchRequest) -> SwitchReceipt:
        with self._lock:
            if request.episode != self._episode_id:
                raise SwitchPositionPassed(
                    f'request episode {request.episode} does not match current episode {self._episode_id}')
            if request.position < self.position:
                raise SwitchPositionPassed(
                    f'position {request.position} has already passed (next position {self.position})')
            return self.board.submit(request)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            return self.board.cancel(request_id)

    def receipt(self, request_id: str) -> SwitchReceipt:
        with self._lock:
            return self.board.get(request_id)

    def begin_episode(self, reset_environment: bool = False) -> None:
        """Clear episode collection and optionally draw a fresh environment reset."""
        with self._lock:
            if reset_environment:
                self.observation = self.env.reset()
            self._episode_id = self.episode
            self.position = 0
            self.hidden = 0.0
            self.done = False
            self.active_request_id = INITIAL_REQUEST_ID
            self._rows.clear()
            self._observations.clear()
            self._events.clear()
            self._segments.clear()
            self._segment_start = 0
            self._segment_policy = self.policy
            self._segment_request = INITIAL_REQUEST_ID
            self._segment_entry_hidden = 0.0
            self.board.clear()
            self._open_initial_segment()

    def step(self) -> StepOutcome:
        """Generate exactly the next action, applying a due switch first."""
        with self._lock:
            if self.done:
                return StepOutcome(DONE, self.position)

            action_position = self.position
            try:
                record = self.board.select_due(action_position)
            except PolicyUnavailable as exc:
                return StepOutcome(
                    WAITING_STATUS, action_position,
                    request_id=exc.request.request_id if exc.request is not None else None,
                    policy_version=self.policy.version,
                    message=str(exc),
                )

            event: Optional[SwitchEvent] = None
            if record is not None:
                request = record.request
                new_policy = record.policy
                assert new_policy is not None
                # Pure prefix replay.  This is the reference hidden state for the
                # incoming policy after all observations emitted so far.
                entry_hidden = reconstruct_prefix_hidden(new_policy, self._observations)
                self.board.mark_effective(record)
                event = SwitchEvent(
                    request_id=request.request_id,
                    seq=request.seq,
                    position=action_position,
                    episode=self._episode_id,
                    previous_version=self.policy.version,
                    policy_version=new_policy.version,
                    entry_hidden=entry_hidden,
                    prefix_observations=len(self._observations),
                )
                self._events.append(event)
                self._close_segment(action_position)
                self.policy = new_policy
                self.hidden = entry_hidden
                self.active_request_id = request.request_id
                self._segment_start = action_position
                self._segment_policy = new_policy
                self._segment_request = request.request_id
                self._segment_entry_hidden = entry_hidden
                self._open_initial_segment()

            observation = self.observation
            input_hidden = self.hidden
            # The two model calls preserve the historical sampler's call order.
            # The first supplies the Bernoulli probability; logp repeats the same
            # deterministic forward pass and supplies the stored behavior LP.
            post_hidden, probability, _value = self.policy.forward(observation, input_hidden)
            action = int(self.action_rng.random() < probability)
            # Reuse the deterministic recurrent state from the forward pass;
            # logp_from_hidden performs exactly the same arithmetic as Policy.logp.
            behavior_logp = self.policy.logp_from_hidden(post_hidden, action)

            next_observation, reward, terminated, truncated = self.env.step(action)
            delivered = self.env.reset() if terminated or truncated else next_observation
            row = Transition(
                observation=observation,
                action=action,
                reward=reward,
                next_observation=delivered,
                terminated=terminated,
                truncated=truncated,
                behavior_logp=behavior_logp,
                behavior_version=self.policy.version,
                source_request_id=self.active_request_id,
            )
            self._rows.append(row)
            self._observations.append(observation)
            self.position = action_position + 1
            self.observation = delivered
            self.hidden = post_hidden

            status = ACTION
            if terminated or truncated:
                status = EPISODE_END
                self.done = True
                self.episode += 1
                # Episode recurrent memory is owned by the next episode.
                self.hidden = 0.0

            return StepOutcome(
                status, action_position, row=row, event=event,
                request_id=self.active_request_id,
                policy_version=self.policy.version,
            )

    def run_episode(
        self,
        requests: Sequence[SwitchRequest] = (),
        max_steps: int = 128,
        wait_handler: Optional[Callable[[StepOutcome, 'SwitchingActor'], str]] = None,
    ) -> SwitchTrajectory:
        if max_steps < 1:
            raise ValueError('max_steps must be positive')
        self.begin_episode()
        self._episode_max_steps = max_steps
        for request in requests:
            self.submit(request)
        while not self.done and len(self._rows) < max_steps:
            outcome = self.step()
            if outcome.status == WAITING_STATUS:
                if wait_handler is None:
                    raise PolicyUnavailable(outcome.message or 'policy unavailable', None)
                decision = wait_handler(outcome, self)
                if decision == 'cancel':
                    if outcome.request_id is not None:
                        self.cancel(outcome.request_id)
                elif decision != 'retry':
                    raise SwitchError(f'unknown wait decision {decision!r}')
            elif outcome.status == DONE:
                break
        return self.trajectory()

    def trajectory(self) -> SwitchTrajectory:
        with self._lock:
            segments = list(self._segments)
            if segments and segments[-1].end_position is None:
                self._close_segment(len(self._rows))
                segments = list(self._segments)
            return SwitchTrajectory(
                actor=self.actor,
                episode=self._episode_id,
                seed=self.seed,
                rows=tuple(self._rows),
                segments=tuple(segments),
                events=tuple(self._events),
                max_steps=self._episode_max_steps,
            )


def direct_reference_episode(
    actor: int,
    requests: Sequence[SwitchRequest],
    initial_policy: Optional[Policy] = None,
    seed: int = 24,
    max_steps: int = 128,
    state_flip_probability: float = 0.18,
    termination_probability: float = 0.035,
    observation_accuracy: float = 0.8,
    cancelled_ids: Sequence[str] = (),
    policies: Optional[Mapping[int, Policy]] = None,
) -> SwitchTrajectory:
    """Naive oracle: at every effective switch reread the complete prefix.

    This is the direct reference used by the acceptance and benchmark scripts.
    It intentionally uses :func:`arl.fragments.replay`, which materializes the
    prefix recurrence states/log-probs/values.  It shares the exact environment
    and action-RNG stream layout with :class:`SwitchingActor`.
    """
    cancelled = set(cancelled_ids)
    initial = initial_policy or Policy(version=0)
    env = Process(
        seed + actor,
        horizon=max_steps,
        state_flip_probability=state_flip_probability,
        termination_probability=termination_probability,
        observation_accuracy=observation_accuracy,
    )
    action_rng = random.Random(seed + 1000 + actor)
    observation = env.reset()
    hidden = 0.0
    rows: list[Transition] = []
    observations: list[float] = []
    events: list[SwitchEvent] = []
    segments: list[PolicySegment] = []

    def segment_for(policy: Policy, request_id: str, start: int, entry_hidden: float) -> PolicySegment:
        return PolicySegment(policy.version, request_id, start, None, entry_hidden, tuple(policy.theta))  # type: ignore[arg-type]

    current_policy = initial
    current_request = INITIAL_REQUEST_ID
    segment_start = 0
    segment_entry = 0.0
    current_segment = segment_for(initial, INITIAL_REQUEST_ID, 0, 0.0)
    segments.append(current_segment)
    last_seq_by_position: Dict[int, SwitchRequest] = {}
    for request in requests:
        if request.request_id in cancelled:
            continue
        old = last_seq_by_position.get(request.position)
        if old is None or request.seq > old.seq:
            last_seq_by_position[request.position] = request

    for position in range(max_steps):
        request = last_seq_by_position.get(position)
        if request is not None and request.request_id not in cancelled:
            new_policy = request.policy
            if new_policy is None:
                if policies is None or request.version not in policies:
                    raise InvalidSwitchRequest(
                        'direct reference needs an embedded policy or policies mapping')
                new_policy = policies[request.version]
            if rows:
                prefix = Fragment(actor, 0, position, new_policy.version, 0.0, tuple(rows))
                prefix_states, _prev, _lp, _values, _bootstrap = replay(new_policy, prefix)
                entry_hidden = prefix_states[-1]
            else:
                entry_hidden = 0.0
            events.append(SwitchEvent(
                request.request_id, request.seq, position, request.episode,
                current_policy.version, new_policy.version, entry_hidden, len(rows)))
            segments[-1] = PolicySegment(
                current_segment.policy_version, current_segment.request_id,
                current_segment.start_position, position,
                current_segment.entry_hidden, current_segment.theta)
            current_policy = new_policy
            current_request = request.request_id
            segment_start = position
            segment_entry = entry_hidden
            current_segment = segment_for(new_policy, current_request, position, entry_hidden)
            segments.append(current_segment)
            hidden = entry_hidden

        post_hidden, probability, _value = current_policy.forward(observation, hidden)
        action = int(action_rng.random() < probability)
        _post, behavior_logp, _value = current_policy.logp(observation, hidden, action)
        next_observation, reward, terminated, truncated = env.step(action)
        delivered = env.reset() if terminated or truncated else next_observation
        row = Transition(
            observation, action, reward, delivered, terminated, truncated, behavior_logp,
            behavior_version=current_policy.version, source_request_id=current_request)
        rows.append(row)
        observations.append(observation)
        observation = delivered
        hidden = post_hidden
        if terminated or truncated:
            hidden = 0.0
            break

    segments[-1] = PolicySegment(
        current_segment.policy_version, current_segment.request_id,
        current_segment.start_position, len(rows),
        current_segment.entry_hidden, current_segment.theta)
    return SwitchTrajectory(
        actor=actor, episode=0, seed=seed, rows=tuple(rows),
        segments=tuple(segments), events=tuple(events), max_steps=max_steps)


def verify_behavior_provenance(
    trajectory: SwitchTrajectory,
    policies: Mapping[int, Policy],
) -> Tuple[float, Tuple[float, ...]]:
    """Replay every source policy over its assigned switch segment.

    Returns ``(max_abs_logp_error, errors_by_row)``.  At each switch the
    incoming policy's entry hidden is independently reconstructed from all
    earlier observations, so this also verifies hidden-state transfer.
    """
    max_error = 0.0
    errors = []
    by_start: Dict[int, SwitchEvent] = {event.position: event for event in trajectory.events}
    current_version = trajectory.segments[0].policy_version if trajectory.segments else None
    hidden = 0.0
    for index, row in enumerate(trajectory.rows):
        if index in by_start:
            event = by_start[index]
            policy = policies[event.policy_version]
            hidden = reconstruct_prefix_hidden(policy, tuple(r.observation for r in trajectory.rows[:index]))
            current_version = event.policy_version
            expected_hidden = event.entry_hidden
            max_error = max(max_error, abs(hidden - expected_hidden))
        policy = policies[row.behavior_version]
        if policy.version != current_version:
            raise AssertionError('row source version disagrees with segment')
        expected_hidden_after, expected_logp, _value = policy.logp(row.observation, hidden, row.action)
        error = abs(expected_logp - row.behavior_logp)
        errors.append(error)
        max_error = max(max_error, error)
        hidden = expected_hidden_after
    return max_error, tuple(errors)
