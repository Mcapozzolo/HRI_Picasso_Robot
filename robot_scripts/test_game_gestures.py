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
from robot_poses import falsch_links, falsch_rechts, richtig_links, richtig_rechts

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
        for side, entry in [('links', Move.LEFT_ENTER), ('rechts', Move.RIGHT_ENTER)]:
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
                self.assertEqual(ops[j-2:j+1], [Move.TAUGHT_LEAVE, Move.ABOVE_SAVED, Move.RESTORE])
                self.assertEqual(ops[i-1], Move.POINT)
                self.assertEqual(self.moves[i-1][1][2], self.game.down)
                self.assertEqual(self.moves[i+2], (entry, (1,)))
                self.assertEqual(self.moves[i+3:j-2], [(Move.TAUGHT_SHAKE, (d,)) for d in (1,-1,1,-1,1,-1,0)])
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
        self.assertEqual(self.moves[ops.index(Move.TAUGHT_LEAVE) + 1][1][:3], (0.01, 0.02, self.game.up))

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

    def test_accepted_wrong_guess_survives_other_guesses_until_next_waypoint(self):
        self.assertTrue(self.events.accept('FALSE', 'links'))
        self.assertTrue(self.events.accept('FALSE', None))
        self.assertFalse(self.events.accept('FALSE', 'rechts'))
        self.assertEqual(self.events.take(), ('FALSE', 'links'))
        self.assertTrue(self.events.accept('FALSE', 'rechts'))
        self.assertTrue(self.events.accept('STOP', None))
        self.assertEqual(self.events.take(), ('STOP', None))

    def test_stop_and_hit_during_wrong_gesture(self):
        for command, outcome in [('STOP', 'stopped'), ('TRUE', 'guessed')]:
            with self.subTest(command=command):
                self.events = self.game.events = RoundEvents()
                self.moves.clear()
                self.events.accept('FALSE', 'links')
                self.inject(Move.TAUGHT_SHAKE, command, 'rechts')
                self.assertEqual(self.play(), outcome)
                self.assertNotIn(Move.RESTORE, [op for op, _ in self.moves])
                self.assertEqual(self.moves[-1][0], Move.TAUGHT_LEAVE)
                self.assertEqual([args for op,args in self.moves if op == Move.TAUGHT_SHAKE], [(1,), (0,)])
                self.assertEqual([op for op,_ in self.moves].count(Move.RIGHT_ENTER), int(command == 'TRUE'))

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
        self.events.accept('TRUE', None)
        self.assertEqual(self.play(), 'guessed')
        self.assertIn((Move.JOINTS, tuple(map(math.radians, degrees))), self.moves)
        self.assertNotIn(Move.WAIT_OFFSET, [op for op, _ in self.moves])

    def test_both_gestures_use_player_pose_after_parking_in_wait_mode(self):
        for command in ('FALSE', 'TRUE'):
            for side, entry in [('links', Move.LEFT_ENTER), ('rechts', Move.RIGHT_ENTER)]:
                with self.subTest(command=command, side=side):
                    self.moves.clear()
                    self.events = RoundEvents()
                    self.game = DrawingRound(self.send, self.events, None, cfg.DRAW_DZ, from_wait=True)
                    self.inject(Move.POINT, command, side)
                    self.assertEqual(self.play(), 'finished' if command == 'FALSE' else 'guessed')
                    ops = [op for op, _ in self.moves]
                    if command == 'TRUE':
                        self.assertEqual(ops[-7:], [Move.SAVE_AND_LIFT, Move.POINT, entry,
                                                    *([Move.TAUGHT_NOD] * 3), Move.TAUGHT_LEAVE])
                        continue
                    start = ops.index(entry)
                    self.assertEqual(ops[start-2:start], [Move.SAVE_AND_LIFT, Move.POINT])
                    self.assertEqual(self.moves[start-1][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
                    self.assertEqual(self.moves[start], (entry, (1,)))
                    self.assertEqual(ops[start+1:start+9], [Move.TAUGHT_SHAKE] * 7 + [Move.TAUGHT_LEAVE])
                    self.assertNotIn(Move.JOINTS, ops)
                    self.assertNotIn(Move.VICTORY, ops)
                    self.assertNotIn(Move.NOD, ops)
                    self.assertEqual(ops.count(Move.RESTORE), 1)
                    self.assertEqual(ops[ops.index(Move.RESTORE)-1], Move.ABOVE_SAVED)

    def test_shake_checks_both_extremes_and_returns_with_the_nod_motion_profile(self):
        script = controller_program('127.0.0.1', 5000, 'test', [], [], cfg.DRAW_DZ)
        check = script.index('      rr_require(shake_prepare(nod_start, nod_start_q, outward))')
        first_move = next(i for i,s in enumerate(script) if s.startswith('    rr_move(rr_above_origin'))
        self.assertLess(check, first_move)
        self.assertIn('  return p[center[0],center[1],center[2],rotated[3],rotated[4],rotated[5]]', script)
        self.assertIn(f'  movel(target, a={richtig_rechts.A}, v={richtig_rechts.V}, r=0)', falsch_rechts.bewegungsfunktion())
        paths = '\n'.join(falsch_rechts.bahndefinition())
        for source,target in [('center','shake_outer'), ('shake_outer','shake_inner'), ('shake_inner','shake_outer'),
                              ('shake_inner','center'), ('shake_outer','center')]:
            self.assertIn(f'rr_bahn_ok({source}, {source}_q, {target}, {target}_q)', paths)
        with patch.object(falsch_rechts, 'ausfuehren') as run:
            falsch_links.ausfuehren('192.0.2.1', nur_pruefen=True)
            run.assert_called_once_with('192.0.2.1', None, nur_pruefen=True, links=True)

    def test_local_reactions_start_at_contact_and_only_park_after_a_hit(self):
        for side, entry in [('links', Move.LEFT_ENTER), ('rechts', Move.RIGHT_ENTER)]:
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
                    if command == 'TRUE':
                        expected = [(Move.LOCAL_LIFT, ()), (entry, ()),
                                    *([(Move.TAUGHT_NOD, ())] * 3), (Move.TAUGHT_LEAVE, ())]
                    else:
                        expected = [(Move.LOCAL_LIFT, ()), (entry, (1,))]
                        expected += [(Move.TAUGHT_SHAKE, (d,)) for d in (1,-1,1,-1,1,-1,0)]
                        expected.append((Move.TAUGHT_LEAVE, ()))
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
                self.inject(Move.TAUGHT_SHAKE, command, None)
                self.assertEqual(self.play(), 'guessed' if command == 'TRUE' else 'stopped')
                self.assertEqual(self.moves[2:5], [(Move.TAUGHT_SHAKE, (1,)), (Move.TAUGHT_SHAKE, (0,)),
                                                  (Move.TAUGHT_LEAVE, ())])
                self.assertEqual(self.moves[5][1][:3], (*cfg.DRAW_SHIFT, self.game.wait))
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
        self.assertEqual(script[i+1:i+4], ['    rr_require(not shaking and rr_am_ziel(nod_start, nod_start_q))',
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
