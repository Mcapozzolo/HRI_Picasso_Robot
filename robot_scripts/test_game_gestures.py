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
from robot_poses import richtig_links, richtig_rechts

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
                    entry = Move.LEFT_ENTER if side == 'links' else Move.RIGHT_ENTER
                    self.assertEqual(ops[-5:], [entry, *([Move.TAUGHT_NOD] * 3), Move.TAUGHT_LEAVE])
                else:
                    self.assertEqual(ops[-1], Move.BACK_TO_WAIT)
                self.assertNotIn(Move.NOD, ops)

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
                self.assertEqual(self.moves[-1][0], Move.RIGHT_LEAVE if command == 'TRUE' else Move.BACK_TO_WAIT)

    def test_manual_stop_and_clean_finish(self):
        self.inject(Move.POINT, 'STOP', None)
        self.assertEqual(self.play(), 'stopped')
        self.assertEqual([op for op, _ in self.moves], [Move.POINT, Move.SAVE_AND_LIFT, Move.POINT])
        self.events = self.game.events = RoundEvents()
        self.moves.clear()
        self.assertEqual(self.play(), 'finished')
        self.assertEqual(self.moves[-1][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
        self.assertFalse(self.events.accept('TRUE', 'links'))

    def test_stop_between_nods_cancels_remaining_repetitions(self):
        for side in ('rechts', 'links'):
            with self.subTest(side=side):
                self.events = self.game.events = RoundEvents()
                self.moves.clear()
                self.events.accept('TRUE', side)
                self.inject(Move.TAUGHT_NOD, 'STOP', None)
                self.assertEqual(self.play(), 'stopped')
                self.assertEqual([op for op, _ in self.moves].count(Move.TAUGHT_NOD), 1)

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
        self.events.accept('FALSE', 'links')
        self.assertEqual(self.play(), 'finished')
        self.assertIn((Move.JOINTS, tuple(map(math.radians, degrees))), self.moves)
        self.assertNotIn(Move.WAIT_OFFSET, [op for op, _ in self.moves])

    def test_measured_wait_gestures_use_offsets_after_parking(self):
        for command in ('FALSE', 'TRUE'):
            for side, sign in [('links', 1), ('rechts', -1)]:
                with self.subTest(command=command, side=side):
                    self.moves.clear()
                    self.events = RoundEvents()
                    self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ, from_wait=True)
                    self.inject(Move.POINT, command, side)
                    self.assertEqual(self.play(), 'finished' if command == 'FALSE' else 'guessed')
                    ops = [op for op, _ in self.moves]
                    if command == 'TRUE':
                        entry = Move.LEFT_ENTER if side == 'links' else Move.RIGHT_ENTER
                        self.assertEqual(ops[-7:], [Move.SAVE_AND_LIFT, Move.POINT, entry,
                                                    *([Move.TAUGHT_NOD] * 3), Move.TAUGHT_LEAVE])
                        continue
                    start = ops.index(Move.SAVE_WAIT)
                    self.assertEqual(ops[start-2:start], [Move.SAVE_AND_LIFT, Move.POINT])
                    self.assertEqual(self.moves[start-1][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
                    self.assertEqual(self.moves[start+1], (Move.WAIT_OFFSET, (sign * math.radians(cfg.LOOK_DEG), 0, 0, 0, 0, 0)))
                    self.assertNotIn(Move.JOINTS, ops)
                    self.assertNotIn(Move.VICTORY, ops)
                    self.assertNotIn(Move.NOD, ops)
                    self.assertEqual(ops.count(Move.RESTORE), 1)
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

    def test_local_reactions_start_at_contact_and_only_park_after_a_hit(self):
        for side, sign in [('links', 1), ('rechts', -1)]:
            for command in ('TRUE', 'FALSE'):
                with self.subTest(command=command, side=side):
                    self.moves.clear()
                    self.events = RoundEvents()
                    self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ)
                    def on_contact(op, args):
                        if op == Move.POINT and args[2] == self.game.down:
                            self.events.accept(command, side)
                            self.on_move = lambda *_: None
                    self.on_move = on_contact
                    self.assertEqual(self.play(), 'guessed' if command == 'TRUE' else 'finished')
                    ops = [op for op, _ in self.moves]
                    start = ops.index(Move.LOCAL_LIFT)
                    look = math.radians(sign * cfg.LOOK_DEG)
                    shake = math.radians(sign * cfg.SHAKE_DEG)
                    if command == 'TRUE':
                        entry = Move.LEFT_ENTER if side == 'links' else Move.RIGHT_ENTER
                        expected = [(Move.LOCAL_LIFT, ()), (entry, ()),
                                    *([(Move.TAUGHT_NOD, ())] * 3), (Move.TAUGHT_LEAVE, ())]
                    else:
                        expected = [(Move.LOCAL_LIFT, ()), (Move.LOCAL_TURN, (look,))]
                        expected += [(Move.LOCAL_TURN, (a,)) for a in (look+shake, look-shake, look)]
                        expected.append((Move.LOCAL_TURN, (0,)))
                    self.assertEqual(self.moves[start:start+len(expected)], expected)
                    self.assertEqual(self.moves[start-1][1][2], self.game.down)
                    after = start + len(expected)
                    if command == 'TRUE':
                        self.assertEqual(self.moves[after][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
                        self.assertNotIn(Move.RESTORE, ops)
                    else:
                        self.assertEqual(ops[after], Move.RESTORE)
                        self.assertNotIn(Move.ABOVE_SAVED, ops)

    def test_stop_or_group_hit_during_local_shake_returns_pen_up(self):
        for command in ('TRUE', 'STOP'):
            with self.subTest(command=command):
                self.moves.clear()
                self.events = RoundEvents()
                self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ)
                self.events.accept('FALSE', 'links')
                self.inject(Move.LOCAL_TURN, command, None)
                self.assertEqual(self.play(), 'guessed' if command == 'TRUE' else 'stopped')
                self.assertEqual(self.moves[2], (Move.LOCAL_TURN, (0,)))
                self.assertEqual(self.moves[3][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
                ops = [op for op, _ in self.moves]
                self.assertEqual(ops.count(Move.SAVE_VICTORY), int(command == 'TRUE'))
                self.assertNotIn(Move.RESTORE, ops)

    def test_local_turn_holds_xyz_above_pen_clearance(self):
        self.assertGreaterEqual(cfg.REACTION_LIFT, cfg.PEN_LIFT)
        self.assertLess(cfg.REACTION_LIFT, cfg.WAIT_LIFT)
        program = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ)
        self.assertIn(f'      lift_z = base[2] + {cfg.DRAW_DZ + cfg.REACTION_LIFT:.6f}', program)
        self.assertIn('    rotated = pose_trans(p[0, 0, 0, 0, 0, cmd[2]], local_top)', program)
        self.assertIn('    target = p[local_top[0], local_top[1], local_top[2], rotated[3], rotated[4], rotated[5]]', program)

    def test_invalid_local_clearance_fails_before_first_robot_move(self):
        robot = Mock()
        with patch.object(cfg, 'REACTION_LIFT', cfg.PEN_LIFT / 2):
            with self.assertRaisesRegex(ValueError, 'Reaktionshöhe'):
                drawing.draw_loop(robot, cfg.DRAW_DZ)
        self.assertEqual(robot.mock_calls, [])

    def test_nod_uses_only_base_z_and_returns_to_measured_gaze(self):
        script = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ)
        start = script.index(f'  elif op == {Move.NOD.value}:') + 1
        end = script.index(f'  elif op == {Move.BACK_TO_WAIT.value}:')
        nod = [line.strip() for line in script[start:end]]
        self.assertEqual(script[start-2].strip(), 'gaze = get_actual_tcp_pose()')
        self.assertIn('bottom = pose_add(gaze, p[0, 0, -drop, 0, 0, 0])', nod)
        self.assertFalse(any(step.startswith('sleep(') for step in nod))
        self.assertEqual([step for step in nod if step.startswith('checked_linear')], [
            f'checked_linear(bottom, 0.5, {cfg.SPEED_PEN_UP})',
            f'checked_linear(gaze, 0.5, {cfg.SPEED_PEN_UP})'])

    def test_left_rotates_both_measured_poses_about_the_base(self):
        start, nick = richtig_rechts.messpunkte()
        script = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ)
        self.assertAlmostEqual(richtig_rechts.LINKS_BASISVERSATZ, math.radians(48))
        self.assertIn(f'rl_drehung = p[0, 0, 0, 0, 0, {math.radians(48):.12f}]', script)
        for point, key in ((start, 'start'), (nick, 'nick')):
            q = richtig_rechts.zielgelenke(point, True)
            self.assertEqual(q[1:], point.q[1:])
            self.assertAlmostEqual(q[0] - point.q[0], math.radians(48))
            self.assertIn(f'rl_{key} = pose_trans(rl_drehung, rr_{key})', script)
            self.assertIn(f'rl_{key}_q = {list(q)}', script)
        with patch.object(richtig_rechts, 'ausfuehren') as run:
            richtig_links.ausfuehren('192.0.2.1', nur_pruefen=True)
            run.assert_called_once_with('192.0.2.1', None, nur_pruefen=True, links=True)

    def test_right_uses_both_measured_poses_in_order(self):
        start, nick = richtig_rechts.messpunkte()
        self.assertEqual(richtig_rechts.nickziele(start, nick), (nick, start) * 3)
        script = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ)
        self.assertIn('rr_start = p[' + ', '.join(f'{v:.12f}' for v in start.tcp) + ']', script)
        self.assertIn('rr_nick = p[' + ', '.join(f'{v:.12f}' for v in nick.tcp) + ']', script)
        i = script.index(f'  elif op == {Move.TAUGHT_NOD.value}:')
        nod = f'{richtig_rechts.A}, {richtig_rechts.V}'
        transit = f'{richtig_rechts.ANFAHRT_A}, {richtig_rechts.ANFAHRT_V}'
        self.assertEqual(script[i+1:i+4], ['    rr_require(rr_am_ziel(nod_start, nod_start_q))',
                                           f'    rr_move(nod_tip, nod_tip_q, {nod})',
                                           f'    rr_move(nod_start, nod_start_q, {nod})'])
        self.assertLess(richtig_rechts.ANFAHRT_V, richtig_rechts.V)
        self.assertEqual(sum(line.startswith('    rr_move(') and line.endswith(f', {transit})')
                             for line in script), 6)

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
