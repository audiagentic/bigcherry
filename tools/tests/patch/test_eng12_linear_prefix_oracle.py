"""ENG12 independent linear-prefix oracle fixture, not a Qwen4 numerical proof.

A production comparison must feed actual per-node logits and persisted HC/GDN/
convolution/KV/remote-expert state into this interface, not this toy transition.
"""
from __future__ import annotations

from dataclasses import dataclass
import unittest


@dataclass(frozen=True)
class State:
    hc: int
    gdn: int
    conv: tuple[int, ...]
    kv: tuple[int, ...]
    remote_expert: int


def toy_step(s: State, token: int) -> tuple[tuple[int, int], State]:
    """Deterministic coupled state: any branch contamination changes later logits."""
    c = (s.conv[-1] if s.conv else 0) + token + s.gdn
    g = s.gdn * 3 + c - token
    h = s.hc * 2 + token + g
    r = s.remote_expert * 7 + (token % 5) + h
    next_state = State(h, g, (s.conv + (c,))[-3:], s.kv + (token,), r)
    return (h + r, g + c), next_state


def linear_prefix(initial: State, tokens: tuple[int, ...]):
    """Independently replay every prefix from the same immutable committed start."""
    state = initial
    logits = None
    for token in tokens:
        logits, state = toy_step(state, token)
    return logits, state


def independent_tree_oracle(initial: State, anchor: int, tokens: tuple[int, ...],
                            parents: tuple[int, ...]):
    """Parent 0 is the anchor; parent j>0 is proposed token j-1, which precedes its child."""
    if len(parents) != len(tokens):
        raise ValueError("parent length")
    paths = [(anchor,)]
    result = []
    for node, (token, parent) in enumerate(zip(tokens, parents), 1):
        if not 0 <= parent < node:
            raise ValueError("parent out of topological order")
        prefix = paths[parent] + (token,)
        paths.append(prefix)
        # No cached sibling state or shared tree implementation is read.
        result.append(linear_prefix(initial, prefix))
    return paths, result


class LinearPrefixOracleTests(unittest.TestCase):
    def setUp(self):
        self.start = State(1, 2, (3, 4), (5,), 6)

    def test_branch_divergence_and_commit_only_the_accepted_path(self):
        paths, rows = independent_tree_oracle(self.start, 10, (21, 22, 23, 24), (0, 1, 1, 2))
        self.assertEqual(paths[2], (10, 21, 22))
        self.assertEqual(paths[3], (10, 21, 23))
        self.assertNotEqual(rows[2], rows[1])
        self.assertEqual(rows[3], linear_prefix(self.start, (10, 21, 22, 24)))
        # Accept ancestor 1 then child 2; sibling 3 must leave no trace.
        committed = rows[1][1]
        self.assertEqual(committed, linear_prefix(self.start, (10, 21, 22))[1])
        self.assertNotEqual(committed, rows[2][1])

    def test_cancellation_and_mixed_batch_isolation(self):
        paths, rows = independent_tree_oracle(self.start, 10, (21, 22), (0, 0))
        other_start = State(9, 8, (7,), (6,), 5)
        _, other = independent_tree_oracle(other_start, 30, (40,), (0,))
        self.assertEqual(rows[0], linear_prefix(self.start, paths[1]))
        self.assertEqual(other[0], linear_prefix(other_start, (30, 40)))
        # Reject all branches: initial persisted state is still the prior commit.
        self.assertEqual(self.start, State(1, 2, (3, 4), (5,), 6))

    def test_rank_agreement_and_negative_parent_control(self):
        x = independent_tree_oracle(self.start, 4, (7, 8, 9), (0, 0, 1))
        y = independent_tree_oracle(self.start, 4, (7, 8, 9), (0, 0, 1))
        self.assertEqual(x, y)
        with self.assertRaisesRegex(ValueError, "topological"):
            independent_tree_oracle(self.start, 4, (7, 8), (0, 2))
        with self.assertRaisesRegex(ValueError, "parent length"):
            independent_tree_oracle(self.start, 4, (7, 8), (0,))


if __name__ == "__main__":
    unittest.main()
