"""Bestätigte Einzelbewegungen innerhalb eines zusammenhängenden Zeichenprogramms."""

from contextlib import ExitStack, contextmanager
from enum import IntEnum
import math
import socket
import time
import uuid

import picasso_config as cfg
from robot_poses import falsch_rechts, richtig_rechts


class Move(IntEnum):
    POINT = 1          # x, y, z relativ zum Nullpunkt, Geschwindigkeit und Beschleunigung
    SAVE_AND_LIFT = 2  # tatsächliche TCP-Pose merken und senkrecht anheben
    SAVE_WAIT = 3      # Gelenkstellung in der Warteposition für den Rückweg merken
    JOINTS = 4         # sechs absolute Gelenkwinkel
    BACK_TO_WAIT = 5
    ABOVE_SAVED = 6
    RESTORE = 7
    VICTORY = 8
    END = 9
    SAVE_VICTORY = 10
    WAIT_OFFSET = 11   # sechs Gelenkwinkel relativ zur gemessenen Wartehaltung
    NOD = 12           # ab der Blickpose senkrecht absenken und wieder anheben
    LOCAL_LIFT = 13    # aktuellen Zeichenpunkt merken und direkt darüber abheben
    LOCAL_TURN = 14    # Drehung um die vertikale Achse durch den angehobenen TCP
    RIGHT_ENTER = 15   # zur rechten Blickpose, Parameter 0 für Nicken, 1 für Kopfschütteln
    TAUGHT_NOD = 16    # vollständiger Hub für die bei der Anfahrt gewählte Seite
    TAUGHT_LEAVE = 17  # über dieselben Wegpunkte zum angehobenen Zeichenpunkt zurück
    LEFT_ENTER = 18    # gleiche Auswahl an der um die Sockelachse gedrehten linken Blickpose
    TAUGHT_SHAKE = 19  # 1 nach außen, -1 nach innen, 0 zurück zur Spielerblickrichtung
    RIGHT_NOD = TAUGHT_NOD
    RIGHT_LEAVE = TAUGHT_LEAVE


def controller_program(address, port, token, preflight, victory, draw_dz, wait_checks=()):
    """Der Controller quittiert jeden Schritt erst nach der Bewegung (Blendradius 0)."""
    joints = ', '.join(map(str, cfg.NULLPUNKT_JOINTS))
    start, nick = richtig_rechts.messpunkte()
    transit = f'{richtig_rechts.ANFAHRT_A}, {richtig_rechts.ANFAHRT_V}'
    nod = f'{richtig_rechts.A}, {richtig_rechts.V}'
    lines = [
        f'if not socket_open("{address}", {port}, "game"):',
        '  halt',
        'end',
        f'socket_send_line("{token}", "game")',
        f'base = get_forward_kin([{joints}])',
        *preflight,
        f'z_wait = base[2] + {draw_dz + cfg.WAIT_LIFT:.6f}',
        'saved = get_actual_tcp_pose()',
        'wait_q = get_actual_joint_positions()',
        'victory_q = wait_q',
        'def checked_linear(target, accel, speed):',
        '  if not is_within_safety_limits(target):',
        '    socket_send_line("LIMIT", "game")',
        '    halt',
        '  end',
        '  movel(target, a=accel, v=speed, r=0)',
        'end',
        *richtig_rechts.bahndefinition(start, nick),
        *richtig_rechts.linke_bahndefinition(start, nick),
        *falsch_rechts.bahndefinition(),
        *falsch_rechts.bewegungsfunktion(),
        'def rr_require(ok):',
        '  if not ok:',
        '    socket_send_line("GESTURE_POSE_LIMIT", "game")',
        '    halt',
        '  end',
        'end',
        'def rr_move(target, q, accel, speed):',
        '  movel(target, a=accel, v=speed, r=0)',
        '  rr_require(rr_am_ziel(target, q))',
        'end',
        'socket_send_line("READY", "game")',
        'while True:',
        '  cmd = socket_read_ascii_float(7, "game", 15)',
        '  if cmd[0] != 7:',
        '    halt',
        '  end',
        '  op = cmd[1]',
        f'  if op == {Move.END.value}:',
        '    break',
        f'  elif op == {Move.POINT.value}:',
        '    target = pose_add(base, p[cmd[2], cmd[3], cmd[4], 0, 0, 0])',
        '    checked_linear(target, cmd[6], cmd[5])',
        f'  elif op == {Move.SAVE_AND_LIFT.value} or op == {Move.LOCAL_LIFT.value}:',
        '    saved = get_actual_tcp_pose()',
        '    above = get_actual_tcp_pose()',
        '    lift_z = z_wait',
        f'    if op == {Move.LOCAL_LIFT.value}:',
        f'      lift_z = base[2] + {draw_dz + cfg.REACTION_LIFT:.6f}',
        '    end',
        '    if above[2] < lift_z:',
        '      above[2] = lift_z',
        f'      checked_linear(above, 0.5, {cfg.SPEED_PEN_UP})',
        '    end',
        '    local_top = get_actual_tcp_pose()',
        f'  elif op == {Move.SAVE_WAIT.value}:',
        '    wait_q = get_actual_joint_positions()',
        *['    ' + line for line in wait_checks],
        f'  elif op == {Move.JOINTS.value} or op == {Move.WAIT_OFFSET.value}:',
        '    target_q = [cmd[2], cmd[3], cmd[4], cmd[5], cmd[6], cmd[7]]',
        f'    if op == {Move.WAIT_OFFSET.value}:',
        '      target_q = [' + ', '.join(f'wait_q[{i}] + cmd[{i+2}]' for i in range(6)) + ']',
        '    end',
        '    if not is_within_safety_limits(target_q):',
        '      socket_send_line("LIMIT", "game")',
        '      halt',
        '    end',
        f'    movej(target_q, a=0.4, v={cfg.SPEED_TRAVEL}, r=0)',
        '    gaze = get_actual_tcp_pose()',
        f'  elif op == {Move.LOCAL_TURN.value}:',
        '    rotated = pose_trans(p[0, 0, 0, 0, 0, cmd[2]], local_top)',
        '    target = p[local_top[0], local_top[1], local_top[2], rotated[3], rotated[4], rotated[5]]',
        f'    checked_linear(target, 0.5, {cfg.SPEED_PEN_UP})',
        '    gaze = get_actual_tcp_pose()',
        f'  elif op == {Move.NOD.value}:',
        '    drop = cmd[2]',
        '    if drop == 0:',
        f'      drop = {cfg.NOD_DROP}',
        '    end',
        '    bottom = pose_add(gaze, p[0, 0, -drop, 0, 0, 0])',
        f'    if bottom[2] < base[2] + {draw_dz + cfg.PEN_LIFT:.6f}:',
        '      socket_send_line("LIMIT", "game")',
        '      halt',
        '    end',
        f'    checked_linear(bottom, 0.5, {cfg.SPEED_PEN_UP})',
        f'    checked_linear(gaze, 0.5, {cfg.SPEED_PEN_UP})',
        f'  elif op == {Move.BACK_TO_WAIT.value}:',
        f'    movej(wait_q, a=0.4, v={cfg.SPEED_TRAVEL}, r=0)',
        f'  elif op == {Move.ABOVE_SAVED.value}:',
        '    above = pose_add(saved, p[0, 0, 0, 0, 0, 0])',
        '    if above[2] < z_wait:',
        '      above[2] = z_wait',
        '    end',
        f'    checked_linear(above, 0.5, {cfg.SPEED_PEN_UP})',
        f'  elif op == {Move.RESTORE.value}:',
        f'    checked_linear(saved, 0.3, {cfg.SPEED_APPROACH})',
        f'  elif op == {Move.RIGHT_ENTER.value} or op == {Move.LEFT_ENTER.value}:',
        '    rr_require(cmd[2] == 0 or cmd[2] == 1)',
        '    shaking = cmd[2] == 1',
        f'    if op == {Move.LEFT_ENTER.value}:',
        '      outward = 1',
        '      nod_start = rl_start',
        '      nod_start_q = rl_start_q',
        '      nod_tip = rl_nick',
        '      nod_tip_q = rl_nick_q',
        '    else:',
        '      outward = -1',
        '      nod_start = rr_start',
        '      nod_start_q = rr_start_q',
        '      nod_tip = rr_nick',
        '      nod_tip_q = rr_nick_q',
        '    end',
        '    rr_origin = get_actual_tcp_pose()',
        '    rr_origin_q = get_actual_joint_positions()',
        '    rr_z = z_wait',
        '    if rr_z < rr_origin[2]:',
        '      rr_z = rr_origin[2]',
        '    end',
        '    if rr_z < nod_start[2]:',
        '      rr_z = nod_start[2]',
        '    end',
        '    rr_above_origin = pose_add(rr_origin, p[0,0,rr_z-rr_origin[2],0,0,0])',
        '    rr_above_start = pose_add(nod_start, p[0,0,rr_z-nod_start[2],0,0,0])',
        '    rr_require(get_inverse_kin_has_solution(rr_above_origin, rr_origin_q))',
        '    rr_require(get_inverse_kin_has_solution(rr_above_start, nod_start_q))',
        '    rr_q1 = get_inverse_kin(rr_above_origin, rr_origin_q)',
        '    rr_q2 = get_inverse_kin(rr_above_start, nod_start_q)',
        '    rr_require(rr_bahn_ok(rr_origin, rr_origin_q, rr_above_origin, rr_q1))',
        '    rr_require(rr_bahn_ok(rr_above_origin, rr_q1, rr_above_start, rr_q2))',
        '    rr_require(rr_bahn_ok(rr_above_start, rr_q2, nod_start, nod_start_q))',
        '    if shaking:',
        '      rr_require(shake_prepare(nod_start, nod_start_q, outward))',
        '    else:',
        '      rr_require(rr_bahn_ok(nod_start, nod_start_q, nod_tip, nod_tip_q))',
        '      rr_require(rr_bahn_ok(nod_tip, nod_tip_q, nod_start, nod_start_q))',
        '    end',
        f'    rr_move(rr_above_origin, rr_q1, {transit})',
        f'    rr_move(rr_above_start, rr_q2, {transit})',
        f'    rr_move(nod_start, nod_start_q, {transit})',
        f'  elif op == {Move.TAUGHT_NOD.value}:',
        '    rr_require(not shaking and rr_am_ziel(nod_start, nod_start_q))',
        f'    rr_move(nod_tip, nod_tip_q, {nod})',
        f'    rr_move(nod_start, nod_start_q, {nod})',
        f'  elif op == {Move.TAUGHT_SHAKE.value}:',
        '    rr_require(shaking)',
        '    rr_require(shake_to(cmd[2]))',
        f'  elif op == {Move.TAUGHT_LEAVE.value}:',
        '    rr_require(rr_am_ziel(nod_start, nod_start_q))',
        '    rr_require(rr_bahn_ok(nod_start, nod_start_q, rr_above_start, rr_q2))',
        '    rr_require(rr_bahn_ok(rr_above_start, rr_q2, rr_above_origin, rr_q1))',
        '    rr_require(rr_bahn_ok(rr_above_origin, rr_q1, rr_origin, rr_origin_q))',
        f'    rr_move(rr_above_start, rr_q2, {transit})',
        f'    rr_move(rr_above_origin, rr_q1, {transit})',
        f'    rr_move(rr_origin, rr_origin_q, {transit})',
        f'  elif op == {Move.SAVE_VICTORY.value}:',
        *['    ' + line for line in victory],
        f'  elif op == {Move.VICTORY.value}:',
        '    target_q = [victory_q[0], victory_q[1], victory_q[2], victory_q[3] + cmd[2], victory_q[4], victory_q[5]]',
        f'    movej(target_q, a=2.0, v={cfg.GESTURE_SPEED}, r=0)',
        '  else:',
        '    halt',
        '  end',
        '  socket_send_line("OK", "game")',
        'end',
        'socket_send_line("DONE", "game")',
        'socket_close("game")',
    ]
    return lines


@contextmanager
def drawing_motion(robot, preflight, victory, draw_dz, interactive, wait_checks=()):
    """Liefert einen synchronen Bewegungsbefehl für die echte oder simulierte Runde."""
    if robot.dry_run:
        def simulate(op, *args):
            print('[DRY-RUN]', op.name, *(round(v, 5) for v in args))
            if interactive:
                time.sleep(0.12)
        yield simulate
        return

    with ExitStack() as stack:
        server = stack.enter_context(socket.socket())
        address = robot.socket_ur.getsockname()[0]
        peer = robot.socket_ur.getpeername()[0]
        token = uuid.uuid4().hex
        server.bind((address, 0))
        server.listen(1)
        server.settimeout(15)
        script = controller_program(address, server.getsockname()[1], token, preflight, victory, draw_dz, wait_checks)
        try:
            robot.run_program(script, name='picasso_runde', wait=False)
            connection, sender = server.accept()
            stack.enter_context(connection)
            if sender[0] != peer:
                raise ConnectionError('Unerwarteter Absender der Bewegungsbestätigung.')
            connection.settimeout(60)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            reader = stack.enter_context(connection.makefile('rb'))

            def expect(value):
                actual = reader.readline(128).strip()
                if actual != value:
                    raise RuntimeError(f'Roboter meldet {actual!r}, erwartet wurde {value!r}.')

            expect(token.encode('ascii'))
            expect(b'READY')

            def send(op, *args):
                if len(args) > 6 or not all(map(math.isfinite, args)):
                    raise ValueError('Ungültige Bewegungsparameter.')
                values = [op.value, *args, *([0] * (6 - len(args)))]
                packet = '(' + ','.join(format(v, '.9f') for v in values) + ')\n'
                connection.sendall(packet.encode('ascii'))
                expect(b'DONE' if op == Move.END else b'OK')

            yield send
            send(Move.END)
        except BaseException:
            # Keine automatische Rückfahrt aus einer unbestätigten Stellung.
            robot.stop()
            raise
