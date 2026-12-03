import unittest

import numpy as np

from .gestures import GestureSignup, gesture_body_links, raised_arms
from .identity import IdentitySession, link_bodies
from .palms import Palm, add_palm_evidence
from .vision import Box, Face, PersonBox


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.session = IdentitySession()
        ids, _ = self.session.update(np.eye(3), [], {}, set(), 0)
        self.a, self.b, self.c = [(pid, "links") for pid in ids]
        self.gestures = GestureSignup()

    def step(self, now, *up):
        return self.gestures.update(self.session, dict.fromkeys(up, True), now)

    def test_holds_are_per_person_and_require_continuous_evidence(self):
        self.step(0, self.a)
        self.step(0.7, self.b)
        self.step(1.3, self.a)
        self.step(3, self.a)  # Auch eine längere Lücke ohne Bilder unterbricht.
        self.step(3.7, self.a)
        self.assertEqual(self.session.slots, {1: None, 2: None})
        self.step(4.3, self.a)
        self.assertEqual(self.session.slots, {1: self.a[0], 2: None})

    def test_simultaneous_holds_keep_reserved_seats_and_active_turn(self):
        self.session.assign_player(2, self.c[0])
        for t in (0, 0.7, 1.3):
            self.step(t, self.b, self.a)
        self.assertEqual(self.session.slots, {1: self.a[0], 2: self.c[0]})
        self.assertEqual(self.session.active_slot, 2)
        self.session.assign_player(1, None)
        for t in (2, 2.7, 3.3):
            self.step(t, self.b, self.a)
        self.assertIsNone(self.session.slots[1])
        self.gestures.update(self.session, {self.b: False}, 4)
        for t in (5, 5.7, 6.3):
            self.step(t, self.b)
        self.assertEqual(self.session.slots[1], self.b[0])

    def test_two_free_slots_and_two_hands(self):
        other_hand = (self.a[0], "rechts")
        for t in (0, 0.6, 1.3):
            self.step(t, self.a, other_hand, self.b)
        self.assertEqual(self.session.slots, {1: self.a[0], 2: self.b[0]})

    def test_face_assignment_and_pose_quality(self):
        faces = [Face(Box(x, 80, x + 40, 130), 0.96, None, None, None) for x in (60, 100)]
        bodies = [PersonBox(0, 0, 200, 280, 0.9)] * 2
        poses = np.zeros((2, 17, 3))
        poses[:, :, 2] = 0.95
        # Umgekehrte Körperreihenfolge, beide Körperboxen überlappen vollständig.
        poses[0, 0, :2] = (120, 105)
        poses[1, 0, :2] = (80, 105)
        links, _ = link_bodies(faces, bodies, poses)
        self.assertEqual(links, {0: 1, 1: 0})
        p = poses[1]
        p[[5, 7, 9], :2] = [(55, 150), (25, 117), (30, 70)]
        p[[6, 8, 10], :2] = [(104, 150), (120, 180), (110, 205)]
        self.assertEqual(dict(raised_arms(p, faces[0].box)), {"links": True, "rechts": False})
        p[9, :2] = (78, 100)  # Hand liegt am Gesicht.
        self.assertFalse(dict(raised_arms(p, faces[0].box))["links"])
        p[9, 2] = 0.15
        self.assertIsNone(dict(raised_arms(p, faces[0].box))["links"])
        poses[0, 0] = poses[1, 0]
        self.assertEqual(link_bodies(faces, bodies, poses)[0], {})

    def test_raised_wrist_with_partially_visible_arm(self):
        face = Box(100, 100, 160, 170)
        pose = np.zeros((17, 3))
        pose[9] = (187, 135, 0.8)
        self.assertIsNone(dict(raised_arms(pose, face))["links"])
        for joint in (5, 7):
            with self.subTest(joint=joint):
                pose[joint] = (180, 205, 0.8)
                self.assertTrue(dict(raised_arms(pose, face))["links"])
                pose[joint] = 0

    def test_head_keypoint_confirms_body_assignment_in_a_group(self):
        faces = [Face(Box(x, 100, x + 60, 170), 0.9, None, None, None) for x in (100, 300)]
        bodies = [PersonBox(50, 65, 380, 400, 0.9)]
        poses = np.zeros((1, 17, 3))
        poses[0, 1] = (320, 130, 0.8)
        self.assertEqual(gesture_body_links(faces, bodies, poses, {0: 0}), {})
        self.assertEqual(gesture_body_links(faces, bodies, poses, {1: 0}), {1: 0})


class PalmSignupTests(unittest.TestCase):
    def setUp(self):
        self.faces = [Face(Box(x, 100, x + 60, 170), 0.95, None, None, None) for x in (100, 380)]
        self.ids = [7, 9]
        self.palm = Palm(195, 110, 36, 192, 126, 0.95)

    def observe(self, palm=None, poses=None, links=None, bodies=()):
        states = {}
        hands = add_palm_evidence([palm or self.palm], self.faces, self.ids, poses,
                                  links or {}, bodies, states)
        return hands[0], states

    def test_hand_beside_one_face_counts_without_body_or_elbow(self):
        hand, states = self.observe()
        self.assertEqual(hand.person_id, 7)
        self.assertTrue(hand.raised)
        self.assertEqual(states, {(7, "links"): True})

    def test_ambiguous_hand_or_unidentified_face_cannot_enroll(self):
        self.faces[1] = Face(Box(230, 100, 290, 170), 0.9, None, None, None)
        self.assertEqual(self.observe(), (self.palm, {}))
        self.ids[0] = None
        self.faces.pop()
        self.assertEqual(self.observe(), (self.palm, {}))

    def test_unlinked_bystander_body_prevents_guessing(self):
        bodies = [PersonBox(150, 90, 280, 360, 0.9)]
        self.assertEqual(self.observe(bodies=bodies), (self.palm, {}))

    def test_matching_wrist_resolves_between_people_but_a_tie_does_not(self):
        self.faces[1] = Face(Box(230, 100, 290, 170), 0.9, None, None, None)
        bodies = [PersonBox(50, 80, 235, 350, 0.9), PersonBox(160, 70, 340, 365, 0.9)]
        poses = np.zeros((2, 17, 3))
        poses[1, 10] = (192, 126, 0.42)
        links = {0: 0, 1: 1}
        _, states = self.observe(poses=poses, links=links, bodies=bodies)
        self.assertEqual(states, {(9, "rechts"): True})
        self.assertEqual(self.observe(poses=poses, links={0: 0}, bodies=bodies), (self.palm, {}))
        poses[0, 9] = (195, 126, 0.65)
        self.assertEqual(self.observe(poses=poses, links=links, bodies=bodies), (self.palm, {}))

    def test_hands_at_table_or_in_front_of_face_do_not_enroll(self):
        for x, y in ((195, 245), (132, 140)):
            with self.subTest(x=x, y=y):
                hand, states = self.observe(Palm(x, y, 36, x, y + 16, 0.95))
                self.assertFalse(hand.raised)
                self.assertNotIn(True, states.values())
