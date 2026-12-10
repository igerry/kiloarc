"""The batch worker's decode rosters: fixed groups of at most four, run when all members are queued."""
from collections import deque
from threading import Condition

import pytest

from qwen4_batch import BatchWorker


class Session:
    pass


def worker(sessions=()):
    # The scheduling state only: no engine and no serving thread.
    w = BatchWorker.__new__(BatchWorker)
    w.condition, w.pending, w.prefills = Condition(), deque(), deque()
    w.prefill_next, w.active, w.closed = True, 0, False
    w.decoders, w.groups = [], {}
    with w.condition:
        w.decoders.extend(sessions)
        w._regroup()
    return w


def queue(w, *sessions):
    for session in sessions:
        w.pending.append((session, 0, None, None))


@pytest.mark.parametrize("count,sizes", [(1, [1]), (2, [2]), (4, [4]), (5, [4, 1]), (6, [4, 2]), (7, [4, 3]),
                                         (8, [4, 4]), (9, [4, 4, 1])])
def test_groups_are_fours_in_start_order(count, sizes):
    sessions = [Session() for _ in range(count)]
    w = worker(sessions)
    assert [list(w.groups.values()).count(g) for g in sorted(set(w.groups.values()))] == sizes
    assert [w.groups[id(s)] for s in sessions] == sorted(w.groups[id(s)] for s in sessions)


def test_a_group_runs_only_when_all_its_members_are_queued():
    sessions = [Session() for _ in range(4)]
    w = worker(sessions)
    queue(w, *sessions[:3])
    assert w._roster() is None
    queue(w, sessions[3])
    assert [task[0] for task in w._roster()] == sessions


def test_the_first_complete_group_runs():
    sessions = [Session() for _ in range(5)]
    w = worker(sessions)
    queue(w, sessions[0], sessions[4])
    assert [task[0] for task in w._roster()] == [sessions[4]]


def test_an_unregistered_session_runs_alone():
    sessions = [Session() for _ in range(2)]
    w = worker(sessions)
    stranger = Session()
    queue(w, sessions[0], stranger)
    assert [task[0] for task in w._roster()] == [stranger]
    w.pending.clear()
    queue(w, stranger, sessions[0])
    assert [task[0] for task in w._roster()] == [stranger]


def test_a_late_member_does_not_hold_the_others():
    sessions = [Session() for _ in range(4)]
    w = worker(sessions)
    w.roster_wait = 0.01
    queue(w, *sessions[:3])
    prefill, tasks = w._ready()
    assert not prefill and [task[0] for task in tasks] == sessions[:3] and not w.pending


def test_leaving_regroups():
    sessions = [Session() for _ in range(5)]
    w = worker(sessions)
    with w.condition:
        w.decoders.remove(sessions[4])
        w._regroup()
    assert set(w.groups.values()) == {0} and len(w.groups) == 4
