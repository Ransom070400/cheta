"""Debounced arrival/departure detection from a stream of per-frame recognitions."""

from __future__ import annotations

from dataclasses import dataclass

from cheta.person import Person

ARRIVE_FRAMES = 2  # consecutive recognitions of the same person before "arrived"
ABSENCE_SECONDS = 3.0  # time without seeing the person before "left"


@dataclass
class PresenceTracker:
    """Turns noisy recognitions into arrived/left events. Time is passed in for testability."""

    arrive_frames: int = ARRIVE_FRAMES
    absence_seconds: float = ABSENCE_SECONDS
    current: Person | None = None
    _last_seen: float = 0.0
    _candidate: str | None = None
    _count: int = 0

    def update(self, person: Person | None, now: float) -> list[tuple[str, Person]]:
        """Feed one observation (None = nobody known); returns new (kind, person) events."""
        out: list[tuple[str, Person]] = []
        if person is not None:
            if self.current is not None and person.id == self.current.id:
                self._last_seen = now
                self.current = person
                self._candidate, self._count = None, 0
            else:
                if self._candidate == person.id:
                    self._count += 1
                else:
                    self._candidate, self._count = person.id, 1
                if self._count >= self.arrive_frames:
                    if self.current is not None:
                        out.append(("left", self.current))
                    out.append(("arrived", person))
                    self.current, self._last_seen = person, now
                    self._candidate, self._count = None, 0
        else:
            self._candidate, self._count = None, 0
            if self.current is not None and now - self._last_seen > self.absence_seconds:
                out.append(("left", self.current))
                self.current = None
        return out


class GroupTracker:
    """Arrived/left events for several people at once, with one ``PresenceTracker`` each."""

    def __init__(
        self, arrive_frames: int = ARRIVE_FRAMES, absence_seconds: float = ABSENCE_SECONDS
    ) -> None:
        self._arrive_frames = arrive_frames
        self._absence_seconds = absence_seconds
        self._trackers: dict[str, PresenceTracker] = {}

    @property
    def current(self) -> list[Person]:
        """Everyone who has arrived and not left."""
        return [t.current for t in self._trackers.values() if t.current is not None]

    @property
    def undecided(self) -> bool:
        """Whether someone was recognised who needs another look to count as arrived."""
        return any(t.current is None for t in self._trackers.values())

    def update(self, people: list[Person], now: float) -> list[tuple[str, Person]]:
        """Feed everyone recognised in one look; returns new (kind, person) events."""
        seen = {person.id: person for person in people}
        for person_id in seen:
            if person_id not in self._trackers:
                self._trackers[person_id] = PresenceTracker(
                    self._arrive_frames, self._absence_seconds
                )
        events = [
            event
            for person_id, tracker in self._trackers.items()
            for event in tracker.update(seen.get(person_id), now)
        ]
        self._trackers = {
            person_id: tracker
            for person_id, tracker in self._trackers.items()
            if person_id in seen or tracker.current is not None
        }
        return events
