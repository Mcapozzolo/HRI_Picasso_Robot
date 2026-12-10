"""Hardwarefreie Regressionstests für Zeichenbahn, Gesten und Rundenende."""

from contextlib import redirect_stdout
import importlib
import io
import math
import unittest
from unittest.mock import Mock, patch

import picasso_config as cfg
import shapes
from game_gestures import DrawingRound, RoundEvents, draw_points, gesture_anchor, home_gesture, split_guess
from game_motion import Move, controller_program

drawing = importlib.import_module('02_zeichnen')
pickup = importlib.import_module('01_grab_pen')
ANCHOR = tuple(cfg.NULLPUNKT_JOINTS)
GROUPS = [[[(0, 0), (0.04, 0)], [(0.01, 0.02), (0.03, 0.02)]]]


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.events = RoundEvents()
        self.moves = []
        self.game = DrawingRound(self.send, self.events, ANCHOR, cfg.DRAW_DZ)
        self.on_move = lambda op, args: None
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def send(self, op, *args):
        self.moves.append((op, args))
        self.on_move(op, args)

    def play(self):
        return self.game.play(GROUPS, 0)

    def inject(self, op, command, side):
        def on_move(current, args):
            if current == op:
                self.on_move = lambda *_: None
                self.events.accept(command, side)
        self.on_move = on_move

    def test_wrong_guess_resumes_same_segment_both_sides(self):
        self.assertEqual(self.play(), 'finished')
        expected = [move for move in self.moves if move[0] == Move.POINT]
        for side, sign in [('links', 1), ('rechts', -1)]:
            with self.subTest(side=side):
                self.events = self.game.events = RoundEvents()
                self.moves.clear()
                def tip(op, args):
                    if op == Move.POINT and args[0] > 0 and args[2] == self.game.down:
                        self.events.accept('FALSE', side)
                        self.on_move = lambda *_: None
                self.on_move = tip
                self.assertEqual(self.play(), 'finished')
                ops = [op for op, _ in self.moves]
                i, j = ops.index(Move.SAVE_AND_LIFT), ops.index(Move.RESTORE)
                self.assertEqual(ops[j-2:j+1], [Move.BACK_TO_WAIT, Move.ABOVE_SAVED, Move.RESTORE])
                self.assertEqual(ops[i-1], Move.POINT)
                self.assertEqual(self.moves[i-1][1][2], self.game.down)
                self.assertEqual(self.moves[i+3], (Move.JOINTS, ANCHOR))
                gaze = self.moves[i+4][1]
                self.assertAlmostEqual(gaze[0], ANCHOR[0] + sign * math.radians(cfg.LOOK_DEG))
                self.assertEqual(self.moves[i+5][1][4], gaze[4] + math.radians(cfg.SHAKE_DEG))
                remaining_points = [m for m in self.moves[:i] + self.moves[j+1:] if m[0] == Move.POINT]
                self.assertEqual(remaining_points, expected)

    def test_wrong_between_strokes_starts_next_stroke_with_pen_up(self):
        def at_lift(op, args):
            if op == Move.POINT and args[:3] == (0.04, 0, self.game.up):
                self.events.accept('FALSE', 'links')
        self.on_move = at_lift
        self.assertEqual(self.play(), 'finished')
        ops = [op for op, _ in self.moves]
        self.assertNotIn(Move.RESTORE, ops)
        self.assertEqual(self.moves[ops.index(Move.BACK_TO_WAIT) + 1][1][:3], (0.01, 0.02, self.game.up))

    def test_correct_both_sides_and_group(self):
        for side in ('links', 'rechts', None):
            with self.subTest(side=side):
                self.events = self.game.events = RoundEvents()
                self.moves.clear()
                self.inject(Move.POINT, 'TRUE', side)
                self.assertEqual(self.play(), 'guessed')
                ops = [op for op, _ in self.moves]
                self.assertNotIn(Move.RESTORE, ops)
                self.assertEqual(ops.count(Move.SAVE_VICTORY), int(side is None))
                if side:
                    self.assertTrue(any(op == Move.JOINTS and q[3] > ANCHOR[3] for op, q in self.moves))
                self.assertEqual(ops[-1], Move.BACK_TO_WAIT)

    def test_unassigned_wrong_guess_continues(self):
        self.inject(Move.POINT, 'FALSE', None)
        self.assertEqual(self.play(), 'finished')
        self.assertTrue(all(op == Move.POINT for op, _ in self.moves))

    def test_stop_and_hit_during_wrong_gesture(self):
        for command, outcome in [('STOP', 'stopped'), ('TRUE', 'guessed')]:
            with self.subTest(command=command):
                self.events = self.game.events = RoundEvents()
                self.moves.clear()
                self.events.accept('FALSE', 'links')
                self.inject(Move.JOINTS, command, 'rechts')
                self.assertEqual(self.play(), outcome)
                self.assertNotIn(Move.RESTORE, [op for op, _ in self.moves])
                self.assertEqual(self.moves[-1][0], Move.BACK_TO_WAIT)

    def test_manual_stop_and_clean_finish(self):
        self.inject(Move.POINT, 'STOP', None)
        self.assertEqual(self.play(), 'stopped')
        self.assertEqual([op for op, _ in self.moves], [Move.POINT, Move.SAVE_AND_LIFT, Move.POINT])
        self.events = self.game.events = RoundEvents()
        self.moves.clear()
        self.assertEqual(self.play(), 'finished')
        self.assertEqual(self.moves[-1][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
        self.assertFalse(self.events.accept('TRUE', 'links'))

    def test_all_shape_endpoints_and_section_lengths(self):
        for name in shapes.SHAPES:
            for stroke in shapes.get(name):
                points = [drawing.to_offset(*p) for p in stroke]
                actual = [points[0], *draw_points(points)]
                self.assertEqual(actual[-1], points[-1])
                self.assertTrue(set(points).issubset(actual))
                self.assertTrue(all(math.dist(p, q) <= cfg.DRAW_SEGMENT + 1e-10
                                    for p, q in zip(actual, actual[1:])))

    def test_group_victory_and_legacy_guesses(self):
        self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ)
        self.events.accept('TRUE', None)
        self.assertEqual(self.play(), 'guessed')
        self.assertEqual([op for op, _ in self.moves[:3]], [Move.SAVE_AND_LIFT, Move.POINT, Move.SAVE_VICTORY])
        self.assertEqual(self.moves[-1], (Move.VICTORY, (0,)))
        self.assertEqual(split_guess('LINKS'), (None, 'LINKS'))
        self.assertEqual(split_guess('@rechts HAUS'), ('rechts', 'HAUS'))

    def test_explicit_config_selects_fixed_gesture_joints(self):
        degrees = [22, -60, 66, -87, -88, 110]
        with patch.object(cfg, 'GESTURE_JOINTS_DEG', degrees):
            self.game = DrawingRound(self.send, self.events, gesture_anchor(), cfg.DRAW_DZ)
        self.events.accept('TRUE', 'links')
        self.assertEqual(self.play(), 'guessed')
        self.assertIn((Move.JOINTS, tuple(map(math.radians, degrees))), self.moves)
        self.assertNotIn(Move.WAIT_OFFSET, [op for op, _ in self.moves])

    def test_measured_wait_gestures_use_offsets_after_parking(self):
        for command in ('FALSE', 'TRUE'):
            for side, sign in [('links', 1), ('rechts', -1)]:
                with self.subTest(command=command, side=side):
                    self.moves.clear()
                    self.events = RoundEvents()
                    self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ)
                    self.inject(Move.POINT, command, side)
                    self.assertEqual(self.play(), 'finished' if command == 'FALSE' else 'guessed')
                    ops = [op for op, _ in self.moves]
                    start = ops.index(Move.SAVE_WAIT)
                    self.assertEqual(ops[start-2:start], [Move.SAVE_AND_LIFT, Move.POINT])
                    self.assertEqual(self.moves[start-1][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
                    self.assertEqual(self.moves[start+1], (Move.WAIT_OFFSET, (sign * math.radians(cfg.LOOK_DEG), 0, 0, 0, 0, 0)))
                    self.assertNotIn(Move.JOINTS, ops)
                    self.assertNotIn(Move.VICTORY, ops)
                    self.assertEqual(ops.count(Move.RESTORE), int(command == 'FALSE'))
                    self.assertIn(Move.BACK_TO_WAIT, ops)

    def test_controller_checks_offsets_from_the_same_measured_joints_it_moves_from(self):
        checks = drawing.measured_gesture_checks()
        script = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ, checks)
        capture = script.index(f'  elif op == {Move.SAVE_WAIT.value}:')
        self.assertEqual(script[capture+1], '    wait_q = get_actual_joint_positions()')
        self.assertEqual(script[capture+2:capture+2+len(checks)], ['    ' + line for line in checks])
        self.assertTrue(any('is_within_safety_limits([wait_q[0]' in line for line in checks))
        calc = script[script.index(f'    if op == {Move.WAIT_OFFSET.value}:') + 1]
        for i in range(6):
            self.assertIn(f'wait_q[{i}] + cmd[{i+2}]', calc)

    def test_wait_position_and_gesture_targets_are_checked_before_ready(self):
        checks = drawing.preflight_checks(GROUPS, cfg.DRAW_DZ, ANCHOR)
        program = controller_program('127.0.0.1', 5000, 'test', checks, drawing.victory_checks(), cfg.DRAW_DZ)
        for line in checks:
            self.assertIn(line, program[:program.index('socket_send_line("READY", "game")')])
        self.assertIn('    saved = get_actual_tcp_pose()', program)
        self.assertIn(f'    checked_linear(saved, 0.3, {cfg.SPEED_APPROACH})', program)

    def test_home_gestures_use_original_checked_pose_runners(self):
        robot = Mock(dry_run=False)
        robot.socket_ur.getpeername.return_value = ('192.0.2.1', 30002)
        for greeting, module in [(True, 'gruss'), (False, 'winken')]:
            with patch(f'game_gestures.{module}.ausfuehren') as run:
                home_gesture(robot, greeting)
                run.assert_called_once_with('192.0.2.1', cfg.HOME_JOINTS)

    def test_greeting_precedes_each_pickup_and_farewell_follows_home(self):
        for manual, where in [(False, 'grundstellung'), (True, 'grundstellung'), (True, 'zeichnung')]:
            with patch.object(pickup, 'PEN_FROM_HAND', manual), patch.object(pickup, 'HANDOVER_AT', where):
                with patch('sys.argv', ['01_grab_pen.py', '--dry-run']), redirect_stdout(io.StringIO()) as stream:
                    pickup.main()
                log = stream.getvalue()
                self.assertEqual(log.count('Künstlergruß'), 1)
                self.assertLess(log.index('Künstlergruß'), log.index('SET POS 0'))
        robot = Mock(dry_run=True)
        with patch.object(drawing, 'choose_shape', return_value=None), patch.object(drawing, 'home_gesture') as wave:
            drawing.draw_loop(robot, cfg.DRAW_DZ)
        robot.move_joints.assert_called_with(cfg.HOME_JOINTS, v=cfg.SPEED_TRAVEL)
        wave.assert_called_once_with(robot, greeting=False)


if __name__ == '__main__':
    unittest.main()
