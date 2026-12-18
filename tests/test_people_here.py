"""Recognising several people at once, which needs no head turn."""

import threading
import time

import pytest

import cheta.identity as identity_mod
from cheta.face.capture import Frame
from cheta.face.embedder import FaceObservation
from cheta.identity import Identity
from cheta.storage import Store
from tests.conftest import FakeSource, rand_emb

ANN, BOB, STRANGER = rand_emb(1), rand_emb(2), rand_emb(3)


class CrowdEmbedder:
    """Reports whichever faces the test puts in view."""

    def __init__(self, *faces: FaceObservation) -> None:
        self.faces = list(faces)

    def observe(self, frame: Frame) -> FaceObservation | None:
        return self.faces[0] if len(self.faces) == 1 else None

    def observe_all(self, frame: Frame) -> list[FaceObservation]:
        return self.faces


@pytest.fixture
def crowd(store: Store, monkeypatch: pytest.MonkeyPatch) -> tuple[Identity, CrowdEmbedder]:
    monkeypatch.setattr(identity_mod, "SNAPSHOT_FRESH_LOOK_S", 0.05)
    for name, embedding in (("Ann", ANN), ("Bob", BOB)):
        store.add_face_embeddings(store.add_person(name, consent=True).id, [embedding])
    embedder = CrowdEmbedder()
    identity = Identity(
        "test",
        store=store,
        face_embedder=embedder,
        frame_source=FakeSource(),
        recognize_liveness=False,
        interval_s=0.01,
    )
    return identity, embedder


def test_people_here_names_everyone_known(crowd: tuple[Identity, CrowdEmbedder]) -> None:
    identity, embedder = crowd
    embedder.faces = [FaceObservation(e, 0.0) for e in (BOB, STRANGER, ANN)]

    assert [p.name for p in identity.people_here()] == ["Bob", "Ann"]
    who = identity.who_is_here()
    assert who is not None and who.name == "Bob"

    embedder.faces = [FaceObservation(STRANGER, 0.0)]
    assert identity.people_here() == []


def test_everyone_arrives_in_the_background(crowd: tuple[Identity, CrowdEmbedder]) -> None:
    identity, embedder = crowd
    embedder.faces = [FaceObservation(ANN, 0.0), FaceObservation(BOB, 0.0)]
    arrived: list[str] = []
    identity.on_person_arrived(lambda person: arrived.append(person.name))
    identity.start()
    try:
        deadline = time.monotonic() + 3
        while len(arrived) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sorted(arrived) == ["Ann", "Bob"]
    finally:
        identity.stop()


@pytest.mark.parametrize(
    ("faces", "facing"),
    [
        ([FaceObservation(ANN, 0.05)], "Ann"),
        ([FaceObservation(ANN, 0.4)], None),
        ([FaceObservation(STRANGER, 0.0)], None),
        ([FaceObservation(ANN, 0.0), FaceObservation(STRANGER, 0.0)], None),
    ],
)
def test_facing_means_alone_known_and_looking(
    crowd: tuple[Identity, CrowdEmbedder], faces: list[FaceObservation], facing: str | None
) -> None:
    identity, embedder = crowd
    embedder.faces = faces
    identity.start()
    try:
        time.sleep(0.2)
        person = identity.facing()
        assert (person.name if person else None) == facing
    finally:
        identity.stop()
    assert identity.facing() is None


def test_second_look_comes_at_once(crowd: tuple[Identity, CrowdEmbedder]) -> None:
    identity, embedder = crowd
    identity._interval_s = 30.0
    embedder.faces = [FaceObservation(ANN, 0.0)]
    arrived = threading.Event()
    identity.on_person_arrived(lambda _person: arrived.set())
    identity.start()
    try:
        assert arrived.wait(3)
    finally:
        identity.stop()
