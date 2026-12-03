import unittest

import numpy as np

from .identity import IdentitySession, link_bodies
from .vision import Box, Face, PersonBox


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.session = IdentitySession()
        self.a, self.b, self.guest = np.eye(3)

    def update(self, features, tracks, links, now):
        return self.session.update(features, tracks, links, set(links.values()), now)

    def test_seat_change_guest_and_return_after_absence(self):
        ids, bodies = self.update([self.a, self.b, self.guest], [11, 12, 13], {0: 0, 1: 1, 2: 2}, 0)
        self.assertEqual(ids, bodies)
        first, second, guest = ids
        self.session.assign_player(1, first)
        self.session.assign_player(2, second)
        with self.assertRaises(ValueError):
            self.session.assign_player(2, first)
        # Der Gast sitzt nun auf dem früheren Körper-Track des ersten Spielers.
        self.assertEqual(self.update([self.guest], [11], {0: 0}, 1), ([guest], [guest]))
        self.assertNotIn(first, self.session.visible_faces)
        self.update([], [], {}, 65)
        ids, bodies = self.update([self.b, self.a], [44, 45], {0: 0, 1: 1}, 70)
        self.assertEqual(ids, [second, first])
        self.assertEqual(ids, bodies)
        self.assertEqual(self.session.slots, {1: first, 2: second})
        self.assertNotIn(guest, self.session.profiles)

    def test_ambiguous_faces_cannot_inherit_or_duplicate_a_player(self):
        ids, _ = self.update([self.a, self.b], [], {}, 0)
        self.session.assign_player(1, ids[0])
        ambiguous = (self.a + self.b) / np.sqrt(2)
        self.assertEqual(self.update([ambiguous], [], {}, 1)[0], [None])
        self.assertEqual(self.update([self.a, self.a], [], {}, 2)[0], [None, None])
        self.assertEqual(self.session.slots[1], ids[0])
        with self.assertRaises(ValueError):
            self.session.assign_player(2, ids[1])  # Gesicht zurzeit unsichtbar.

    def test_body_only_continuity_and_enrollment(self):
        _, bodies = self.update([], [92], {}, 0)
        pid = bodies[0]
        with self.assertRaises(ValueError):
            self.session.assign_player(1, pid)
        self.assertEqual(self.update([self.a], [92], {0: 0}, 1), ([pid], [pid]))
        self.session.assign_player(1, pid)
        self.assertEqual(self.update([], [92], {}, 2), ([], [pid]))
        self.assertNotIn(pid, self.session.visible_faces)
        self.session.assign_player(1, None)
        self.assertIsNone(self.session.slots[1])

    def test_overlapping_bodies_do_not_steal_a_face(self):
        face = Face(Box(90, 40, 130, 80), 0.95, None, None, None)
        bodies = [PersonBox(10, 0, 210, 280, 0.9), PersonBox(15, 0, 215, 280, 0.9)]
        links, possible = link_bodies([face], bodies)
        self.assertEqual(links, {})
        self.assertEqual(possible, {0, 1})
        face_ids, body_ids = self.session.update([self.a], [4, 5], links, possible, 0)
        self.assertIsNotNone(face_ids[0])
        self.assertEqual(body_ids, [None, None])
