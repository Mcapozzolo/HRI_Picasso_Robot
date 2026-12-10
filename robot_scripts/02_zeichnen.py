#! /usr/bin/env python3
"""
PicassoBot - Script 2: Zeichnen mit Live-Sprachstopp & Siegespose

Starten:
    cd /root/catkin_ws/src/ur-lab/src
    python3 02_zeichnen.py --karte          # wartet auf picasso_web.py (Port 5005)
    python3 02_zeichnen.py --karte --dry-run

Spielerseite im Web-Interface auswählen. Standardmäßig reagiert der Controller
über dem aktuellen Zeichenpunkt. Für einen rechten Treffer fährt er die eingelernten
Posen an. --gesten-ab-warteposition wählt die Zeichenmitte als Ausgangspunkt.
Alternativ ist eine feste Gestenhaltung über picasso_config.GESTURE_JOINTS_DEG möglich.
Der Roboter verbindet sich für Wegpunktbestätigungen zurück zum Zeichenrechner
(dynamischer TCP-Port; im ROS-Container ein vom Roboter erreichbares Netz verwenden).
"""

import argparse
import math
import select
import socket
import sys

import picasso_config as cfg
import shapes
from picasso_robot import PicassoRobot
from game_gestures import (DrawingRound, gaze_joints, gesture_anchor, home_gesture, reaction_joints,
                           receive_events, split_guess, victory_offsets)
from game_motion import drawing_motion

HOEHE_START = 0.08
HOEHE_MAX_STEP = 20


def _fmt(*values):
    return ', '.join('{:.5f}'.format(v) for v in values)


def _q():
    return '[{}]'.format(_fmt(*cfg.NULLPUNKT_JOINTS))


def to_offset(x, y):
    dx = cfg.DRAW_SHIFT[0] + (x - 50.0) / 100.0 * cfg.DRAW_SIZE
    dy = cfg.DRAW_SHIFT[1] + (y - 50.0) / 100.0 * cfg.DRAW_SIZE
    return dx, dy


def pose_expr(dx, dy, dz):
    return 'pose_add(base, p[{}, 0, 0, 0])'.format(_fmt(dx, dy, dz))


# ---------------------------------------------------------------------- #
# Reichweite prüfen
# ---------------------------------------------------------------------- #

def ur3e_flange_xy(joints):
    d = [0.15185, 0, 0, 0.13105, 0.08535, 0.0921]
    a = [0, -0.24355, -0.2132, 0, 0, 0]
    alpha = [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]
    T = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    for i in range(6):
        ct, st = math.cos(joints[i]), math.sin(joints[i])
        ca, sa = math.cos(alpha[i]), math.sin(alpha[i])
        A = [[ct, -st * ca, st * sa, a[i] * ct],
             [st, ct * ca, -ct * sa, a[i] * st],
             [0, sa, ca, d[i]],
             [0, 0, 0, 1]]
        T = [[sum(T[r][k] * A[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
    return T[0][3], T[1][3]


NULL_X, NULL_Y = ur3e_flange_xy(cfg.NULLPUNKT_JOINTS)


def radius_of(dx, dy):
    return math.hypot(NULL_X + dx, NULL_Y + dy)


def check_reach(strokes, shift=None):
    shift = shift or cfg.DRAW_SHIFT
    radii = []
    for s in strokes:
        for x, y in s:
            dx = shift[0] + (x - 50.0) / 100.0 * cfg.DRAW_SIZE
            dy = shift[1] + (y - 50.0) / 100.0 * cfg.DRAW_SIZE
            radii.append(radius_of(dx, dy))
    return min(radii), max(radii)


def fits(strokes, shift=None):
    r_min, r_max = check_reach(strokes, shift)
    return (r_max <= cfg.REACH_MAX_RADIUS - cfg.REACH_MARGIN and
            r_min >= cfg.REACH_MIN_RADIUS + cfg.REACH_MARGIN)


def suggest_shift(strokes):
    for step in range(0, 41):
        shift = (cfg.DRAW_SHIFT[0], cfg.DRAW_SHIFT[1] + step * 0.005)
        if fits(strokes, shift):
            return shift
    return None


def reach_report(name, strokes):
    r_min, r_max = check_reach(strokes)
    if fits(strokes):
        return True
    limit_max = cfg.REACH_MAX_RADIUS - cfg.REACH_MARGIN
    limit_min = cfg.REACH_MIN_RADIUS + cfg.REACH_MARGIN
    print('  "{}" liegt ausserhalb des Arbeitsbereichs:'.format(name))
    if r_max > limit_max:
        print('    weitester Punkt {:.0f} mm vom Sockel, erlaubt {:.0f} mm'
              .format(r_max * 1000, limit_max * 1000))
    if r_min < limit_min:
        print('    nächster Punkt {:.0f} mm vom Sockel, erlaubt ab {:.0f} mm'
              .format(r_min * 1000, limit_min * 1000))
    shift = suggest_shift(strokes)
    if shift:
        print('    Passt mit:  DRAW_SHIFT = ({:.3f}, {:.3f})'.format(*shift))
    return False


def field_report():
    field = [[(0, 0), (100, 0), (100, 100), (0, 100)]]
    r_min, r_max = check_reach(field)
    print('Zeichenfeld {:.0f} x {:.0f} mm, Abstand zum Sockel {:.0f}-{:.0f} mm'
          .format(cfg.DRAW_SIZE * 1000, cfg.DRAW_SIZE * 1000, r_min * 1000, r_max * 1000))


def stroke_pause():
    return (bool(getattr(cfg, 'STROKE_PAUSE', False)),
            float(getattr(cfg, 'STROKE_PAUSE_SEC', 2.0)))


# ---------------------------------------------------------------------- #
# URScript-Programme (Zeichnen, Sicheres Abheben, Siegespose)
# ---------------------------------------------------------------------- #

def check_targets(targets):
    lines = []
    for target in targets:
        lines.extend([f'if not is_within_safety_limits({target}):',
                      '  socket_send_line("LIMIT", "game")', '  halt', 'end'])
    return lines


def gesture_targets(anchor):
    return sorted({tuple(q) for side in ('links', 'rechts') for command in ('TRUE', 'FALSE')
                   for q in reaction_joints(anchor, command, side)})


def nod_checks(gaze_q):
    """Prüft die untere Nickpose relativ zur Blickhaltung der gewählten Seite."""
    return [f'gaze_q = {gaze_q}',
            f'bottom = pose_add(get_forward_kin(gaze_q), p[0, 0, -{cfg.NOD_DROP}, 0, 0, 0])',
            'if not get_inverse_kin_has_solution(bottom, gaze_q):',
            '  socket_send_line("LIMIT", "game")', '  halt', 'end',
            'if not is_within_safety_limits(get_inverse_kin(bottom, gaze_q)):',
            '  socket_send_line("LIMIT", "game")', '  halt', 'end']


def measured_gesture_checks():
    """Bei jeder Geste alle Zielwinkel ab der gerade gemessenen Wartehaltung prüfen."""
    def relative_q(offsets):
        joints = [f'wait_q[{i}] + ({delta:.9f})' for i, delta in enumerate(offsets)]
        return '[' + ', '.join(joints) + ']'

    zero = (0.,) * 6
    checks = check_targets([relative_q(offsets) for offsets in gesture_targets(zero)])
    checks.extend(nod_checks(relative_q(gaze_joints(zero, 'links'))))
    return checks


def preflight_checks(groups, draw_dz, anchor):
    """Prüft Zeichenpunkte und lokale Gestenziele im Controller vor dem ersten Strich."""
    points = {point for group in groups for stroke in group for point in stroke}
    targets = [pose_expr(x, y, z) for x, y in sorted(points)
               for z in (draw_dz - cfg.PEN_PRESS, draw_dz + cfg.PEN_LIFT)]
    targets.append(pose_expr(*cfg.DRAW_SHIFT, draw_dz + cfg.WAIT_LIFT))
    if anchor is not None:
        for q in [anchor, *gesture_targets(anchor)]:
            targets.append('[{}]'.format(_fmt(*q)))
    wait_pose = pose_expr(*cfg.DRAW_SHIFT, draw_dz + cfg.WAIT_LIFT)
    lines = [f'if pose_dist(get_actual_tcp_pose(), {wait_pose}) > 0.003:',
             '  socket_send_line("NOT_AT_WAIT", "game")', '  halt', 'end']
    lines.extend(check_targets(targets))
    if anchor is not None:
        gaze = gaze_joints(anchor, 'links')
        lines.extend(nod_checks('[{}]'.format(_fmt(*gaze))))
    return lines


def victory_checks():
    """Alle Handgelenkziele der Publikumsgeste relativ zur gemessenen Stellung prüfen."""
    lines = ['victory_q = get_actual_joint_positions()']
    for offset in dict.fromkeys(victory_offsets()):
        target = f'[victory_q[0], victory_q[1], victory_q[2], victory_q[3] + d2r({offset}), victory_q[4], victory_q[5]]'
        lines.extend([f'if not is_within_safety_limits({target}):',
                      '  socket_send_line("LIMIT", "game")', '  halt', 'end'])
    return lines


# ---------------------------------------------------------------------- #
# TCP-Empfänger (wartet vor UND während des Zeichnens)
# ---------------------------------------------------------------------- #

class KartenEmpfang:
    def __init__(self, port, host='0.0.0.0'):
        self.port = port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(5)

    def close(self):
        self.server.close()

    def _read_tcp(self):
        conn, addr = self.server.accept()
        conn.settimeout(3.0)
        try:
            with conn.makefile('rb') as reader:
                raw = reader.readline(256).decode('utf-8', 'replace').strip()
            return conn, addr, raw
        except OSError:
            conn.close()
            return None, None, ''

    def wait_for_start(self):
        """Wartet auf START <form> (oder <form>) vom Laptop oder Tastatur."""
        names = sorted(shapes.SHAPES)
        print('\nWarte auf Karte vom Web-Interface (Port {}) ... oder eintippen:'.format(self.port))
        print('  q = beenden')
        quellen = [self.server, sys.stdin]
        while True:
            ready, _, _ = select.select(quellen, [], [])
            if sys.stdin in ready:
                zeile = sys.stdin.readline()
                if zeile == '':
                    quellen = [self.server]
                    continue
                answer = zeile.strip().lower()
                if answer in ('q', 'quit', 'exit'):
                    return None
                if answer.isdigit() and 1 <= int(answer) <= len(names):
                    return names[int(answer) - 1]
                if answer in shapes.SHAPES:
                    return answer
                print('  Unbekannt, bitte nochmal.')
                continue

            conn, addr, raw = self._read_tcp()
            if not conn:
                continue
            try:
                parts = raw.split(None, 1)
                cmd = parts[0].upper() if parts else ''
                arg = parts[1].strip().lower() if len(parts) > 1 else ''

                if cmd in ('STATUS', 'TRUE', 'FALSE', 'STOP'):
                    conn.sendall(b'IDLE\n')
                    continue

                word = arg if cmd == 'START' else raw.lower()
                if word in shapes.SHAPES:
                    conn.sendall('OK {}\n'.format(word).encode())
                    print('\nStarte Karte vom Laptop ({}): {}'.format(addr[0], word))
                    return word
                conn.sendall('ERR unbekannte Form: {}\n'.format(word).encode())
            finally:
                conn.close()

    def poll_during_drawing(self, accept, timeout=0.05):
        ready, _, _ = select.select([self.server], [], [], timeout)
        if not ready:
            return
        conn, _, raw = self._read_tcp()
        if conn is None:
            return
        with conn:
            parts = raw.split(None, 1)
            cmd = parts[0].upper() if parts else ''
            if cmd == 'STATUS':
                reply = 'BUSY'
            elif cmd in ('TRUE', 'FALSE', 'STOP'):
                side, word = split_guess(parts[1] if len(parts) > 1 else '')
                accepted = accept(cmd, side)
                print('Spielereignis:', cmd, side or 'Gruppe', word, flush=True)
                reply = 'OK ' + cmd if accepted else 'ERR Runde endet'
            else:
                reply = 'ERR BUSY'
            try:
                conn.sendall((reply + '\n').encode('ascii'))
            except OSError:
                pass  # Ein verlorener Client beendet die laufende Zeichnung nicht.


def choose_shape():
    names = sorted(shapes.SHAPES)
    print('\nWas soll PicassoBot zeichnen?')
    for i, name in enumerate(names, 1):
        print('  {:2d}) {}'.format(i, name))
    print('   q) beenden')
    while True:
        answer = input('Nummer oder Name: ').strip().lower()
        if answer in ('q', 'quit', 'exit'):
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        if answer in shapes.SHAPES:
            return answer
        print('  Unbekannt, bitte nochmal.')


def go_to_wait(robot, draw_dz):
    print('Fahre zur Warteposition über dem Nullpunkt ...')
    robot.move_joints(cfg.HOME_JOINTS, v=cfg.SPEED_TRAVEL)
    robot.move_joints_offset(cfg.NULLPUNKT_JOINTS, dx=cfg.DRAW_SHIFT[0], dy=cfg.DRAW_SHIFT[1],
                             dz=draw_dz + cfg.WAIT_LIFT, linear=False, v=cfg.SPEED_TRAVEL)


def draw_loop(robot, draw_dz, preset=None, karte=None, from_wait=False):
    anchor = None if from_wait else gesture_anchor()
    wait_checks = measured_gesture_checks() if from_wait else ()
    if from_wait:
        print('Gestenbasis: gemessene Gelenkstellung über der Zeichenmitte.')
    elif anchor is None:
        if not (math.isfinite(cfg.REACTION_LIFT) and 0 < cfg.LOCAL_NOD_DROP < cfg.REACTION_LIFT - cfg.PEN_LIFT):
            raise ValueError('Der lokale Nickhub muss positiv sein und die Stiftspitze über PEN_LIFT halten.')
        print(f'Spielergesten ab {cfg.REACTION_LIFT * 1000:g} mm über dem Papier. Rechter Treffer: eingelernte Posen.')
    field_report()
    go_to_wait(robot, draw_dz)
    while True:
        name = preset or (karte.wait_for_start() if karte else choose_shape())
        preset = None
        if name is None:
            break
        strokes = shapes.get(name)
        if not reach_report(name, strokes):
            if robot.dry_run:
                break
            continue

        length_m = shapes.stroke_length(strokes) / 100.0 * cfg.DRAW_SIZE
        print('Zeichne "{}" ({} Striche, ca. {:.0f} cm Linie) ...'.format(
            name, len(strokes), length_m * 100))

        groups = [[[to_offset(x, y) for x, y in stroke] for stroke in group]
                  for group in shapes.groups(name)]
        checks = preflight_checks(groups, draw_dz, anchor)
        pause_on, pause_s = stroke_pause()
        with receive_events(karte) as events:
            with drawing_motion(robot, checks, victory_checks(), draw_dz, bool(karte), wait_checks) as send:
                game = DrawingRound(send, events, anchor, draw_dz, from_wait=True if from_wait else None)
                result = game.play(groups, pause_s if pause_on else 0)
        print({'guessed': 'Richtig geraten.', 'finished': 'Fertig gezeichnet.',
               'stopped': 'Runde abgebrochen.'}[result])

        if robot.dry_run and not karte:
            break

    print('Zurück in die Grundstellung.')
    robot.move_joints(cfg.HOME_JOINTS, v=cfg.SPEED_TRAVEL)
    home_gesture(robot, greeting=False)


def calibrate_height(robot):
    print('Höhen-Kalibrierung')
    if not robot.dry_run:
        input('  Enter = losfahren (Ctrl+C = abbrechen) ')
    dz = HOEHE_START
    robot.move_joints(cfg.HOME_JOINTS, v=cfg.SPEED_TRAVEL)
    robot.move_joints_offset(cfg.NULLPUNKT_JOINTS, dz=dz, linear=False, v=cfg.SPEED_TRAVEL)
    if robot.dry_run:
        return
    while True:
        answer = input('  Höhe {:+.1f} mm > '.format(dz * 1000)).strip().lower()
        if answer == 'ok':
            break
        try:
            step = float(answer.replace(',', '.'))
        except ValueError:
            continue
        if abs(step) > HOEHE_MAX_STEP:
            continue
        dz -= step / 1000.0
        robot.move_joints_offset(cfg.NULLPUNKT_JOINTS, dz=dz, linear=True, v=cfg.SPEED_APPROACH)
    robot.move_joints_offset(cfg.NULLPUNKT_JOINTS, dz=dz + cfg.WAIT_LIFT, linear=True, v=cfg.SPEED_APPROACH)
    print('\n    DRAW_DZ = {:.4f}\n'.format(dz))


def main():
    parser = argparse.ArgumentParser(description='PicassoBot: zeichnen')
    parser.add_argument('shape', nargs='?', help='Form direkt angeben')
    parser.add_argument('--hoehe', action='store_true', help='Zeichenhöhe bestimmen')
    parser.add_argument('--ip', help='Roboter-IP')
    parser.add_argument('--dry-run', action='store_true', help='Befehle nur anzeigen')
    parser.add_argument('--gesten-ab-warteposition', action='store_true',
                        help='gemessene Wartehaltung auch bei konfigurierter fester Gestenhaltung verwenden')
    parser.add_argument('--list', action='store_true', help='Formen auflisten')
    parser.add_argument('--karte', nargs='?', const=5005, type=int, metavar='PORT',
                        help='Auf picasso_web.py hören (Standard-Port 5005)')
    try:
        import rospy
        argv = rospy.myargv()[1:]
    except ImportError:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)

    if args.list:
        field_report()
        for name in sorted(shapes.SHAPES):
            r_min, r_max = check_reach(shapes.get(name))
            print('  {:14s} {:3.0f}-{:3.0f} mm  {}'.format(
                name, r_min * 1000, r_max * 1000, 'ok' if fits(shapes.get(name)) else 'ZU WEIT'))
        return

    draw_dz = cfg.DRAW_DZ
    if draw_dz is None and not args.hoehe:
        if args.dry_run:
            draw_dz = 0.03
        else:
            sys.exit('Zuerst DRAW_DZ kalibrieren: python3 02_zeichnen.py --hoehe')

    with PicassoRobot(robot_ip=args.ip, dry_run=args.dry_run, node_name='zeichnen',
                      use_gripper=False) as robot:
        if args.hoehe:
            calibrate_height(robot)
        else:
            karte = KartenEmpfang(args.karte) if args.karte else None
            try:
                draw_loop(robot, draw_dz, preset=args.shape and args.shape.lower(), karte=karte,
                          from_wait=args.gesten_ab_warteposition)
            finally:
                if karte:
                    karte.close()


if __name__ == '__main__':
    main()
