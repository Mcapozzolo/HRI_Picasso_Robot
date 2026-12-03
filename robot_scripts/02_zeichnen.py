#! /usr/bin/env python3
"""
PicassoBot - Script 2: Zeichnen mit Live-Sprachstopp & Siegespose

Starten:
    cd /root/catkin_ws/src/ur-lab/src
    python3 02_zeichnen.py --karte          # wartet auf picasso_web.py (Port 5005)
    python3 02_zeichnen.py --karte --dry-run
"""

import argparse
import math
import select
import socket
import sys
import time

import picasso_config as cfg
import shapes
from picasso_robot import PicassoRobot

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

def build_draw_program(groups, draw_dz):
    strokes = [s for g in groups for s in g]
    z_down = draw_dz - cfg.PEN_PRESS
    z_lift = draw_dz + cfg.PEN_LIFT
    z_wait = draw_dz + cfg.WAIT_LIFT

    points = [to_offset(x, y) for s in strokes for x, y in s]
    lines = ['base = get_forward_kin({})'.format(_q())]

    checked = set()
    for dx, dy in points:
        for z in (z_down, z_lift):
            key = (round(dx, 4), round(dy, 4), round(z, 4))
            if key in checked:
                continue
            checked.add(key)
            lines += [
                'if not is_within_safety_limits({}):'.format(pose_expr(dx, dy, z)),
                '  popup("Nicht erreichbar: x={:+.0f} y={:+.0f} z={:+.0f} mm", "PicassoBot", False, True)'
                .format(dx * 1000, dy * 1000, z * 1000),
                '  halt',
                'end'
            ]

    a_draw = 0.3
    pause_on, pause_s = stroke_pause()
    for gi, group in enumerate(groups):
        if pause_on and gi > 0:
            lines.append('sleep({})'.format(pause_s))
        for stroke in group:
            lines += _stroke_lines(stroke, z_down, z_lift, a_draw)

    lines.append('movel({}, a=0.5, v={})'.format(pose_expr(*cfg.DRAW_SHIFT, z_wait), cfg.SPEED_PEN_UP))
    return lines


def _stroke_lines(stroke, z_down, z_lift, a_draw):
    pts = [to_offset(x, y) for x, y in stroke]
    sx, sy = pts[0]
    ex, ey = pts[-1]
    lines = [
        'movel({}, a=0.5, v={})'.format(pose_expr(sx, sy, z_lift), cfg.SPEED_PEN_UP),
        'movel({}, a={}, v={})'.format(pose_expr(sx, sy, z_down), a_draw, cfg.SPEED_APPROACH)
    ]
    for dx, dy in pts[1:]:
        lines.append('movel({}, a={}, v={})'.format(pose_expr(dx, dy, z_down), a_draw, cfg.SPEED_DRAW))
    lines.append('movel({}, a=0.5, v={})'.format(pose_expr(ex, ey, z_lift), cfg.SPEED_APPROACH))
    return lines


def build_safe_lift_program(draw_dz):
    """Hebt den Stift nach einem Stopp erst senkrecht vom Papier ab
    und fährt danach sicher zur Warteposition."""
    z_wait = draw_dz + cfg.WAIT_LIFT
    return [
        'base = get_forward_kin({})'.format(_q()),
        'p_up = get_actual_tcp_pose()',
        'z_target = base[2] + {:.5f}'.format(z_wait),
        'if p_up[2] < z_target:',
        '  p_up[2] = z_target',
        'end',
        'movel(p_up, a=0.5, v={})'.format(cfg.SPEED_PEN_UP),
        'movel({}, a=0.5, v={})'.format(pose_expr(*cfg.DRAW_SHIFT, z_wait), cfg.SPEED_PEN_UP),
    ]


def build_victory_program():
    """Italienische Geste: Greifer kippt Richtung Zuschauer und nickt hoch/runter.
    Nur Wrist 1 bewegt sich, darum gibt es keine Reichweitenprobleme."""
    point = cfg.GESTURE_POINT_DEG
    nod = cfg.GESTURE_NOD_DEG
    v, a = cfg.GESTURE_SPEED, 2.0
    lines = ['q = get_actual_joint_positions()']

    def wrist1(deg_offset):
        return ('movej([q[0], q[1], q[2], q[3] + d2r({}), q[4], q[5]], a={}, v={})'
                .format(deg_offset, a, v))

    lines.append(wrist1(point))
    for _ in range(cfg.GESTURE_REPEAT):
        lines.append(wrist1(point - nod))   # Schnabel hoch
        lines.append(wrist1(point + nod))   # Schnabel runter
    lines.append(wrist1(point))
    lines.append('movej(q, a={}, v={})'.format(a, v))  # zurück
    return lines


# ---------------------------------------------------------------------- #
# TCP-Empfänger (wartet vor UND während des Zeichnens)
# ---------------------------------------------------------------------- #

class KartenEmpfang:
    def __init__(self, port):
        self.port = port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('0.0.0.0', port))
        self.server.listen(5)

    def close(self):
        self.server.close()

    def _read_tcp(self):
        conn, addr = self.server.accept()
        conn.settimeout(3.0)
        try:
            raw = conn.recv(256).decode('utf-8', 'replace').strip()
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

                # Alte TRUE/FALSE/STOP-Nachrichten im Leerlauf abweisen -> Laptop geht auf IDLE
                if cmd in ('TRUE', 'FALSE', 'STOP'):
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

    def poll_during_drawing(self, timeout=0.05):
        """Nicht-blockierend prüfen, ob TRUE / FALSE / STOP eingegangen ist."""
        ready, _, _ = select.select([self.server], [], [], timeout)
        if not ready:
            return None, ''
        conn, addr, raw = self._read_tcp()
        if not conn:
            return None, ''
        try:
            parts = raw.split(None, 1)
            cmd = parts[0].upper() if parts else ''
            arg = parts[1].strip() if len(parts) > 1 else ''

            if cmd == 'TRUE':
                conn.sendall(b'OK TRUE\n')
                return 'TRUE', arg
            if cmd == 'FALSE':
                conn.sendall(b'OK FALSE\n')
                return 'FALSE', arg
            if cmd == 'STOP':
                conn.sendall(b'OK STOP\n')
                return 'STOP', arg
            conn.sendall(b'ERR BUSY\n')
            return None, ''
        finally:
            conn.close()


# ---------------------------------------------------------------------- #
# Zeichnen + Live-Überwachung (TRUE/FALSE)
# ---------------------------------------------------------------------- #

def monitor_drawing(robot, karte, timeout=600.0, start_timeout=5.0, settle=1.0, tolerance=2e-4):
    """Überwacht gleichzeitig Roboterbewegung und eingehende TRUE/FALSE-Nachrichten.
    Rückgabe: 'guessed', 'stopped', 'finished', 'no_move', 'timeout'."""
    t0 = time.monotonic()

    if robot.dry_run:
        print('  [DRY-RUN] Simuliere Zeichnen (15 s) – warte auf TRUE/FALSE ...')
        while time.monotonic() - t0 < 15.0:
            if karte:
                cmd, word = karte.poll_during_drawing(timeout=0.1)
                if cmd == 'TRUE':
                    print('  [DRY-RUN] TRUE erhalten ("{}") -> STOPP!'.format(word))
                    return 'guessed'
                if cmd == 'FALSE':
                    print('  [DRY-RUN] FALSE erhalten ("{}") -> zeichne weiter.'.format(word))
                if cmd == 'STOP':
                    print('  [DRY-RUN] STOP erhalten.')
                    return 'stopped'
            else:
                time.sleep(0.1)
        return 'finished'

    def max_diff(a, b):
        return max(abs(x - y) for x, y in zip(a, b))

    reference = list(robot._joints) if robot._joints else None
    started = False
    last = reference
    still_since = time.monotonic()

    while time.monotonic() - t0 < timeout:
        # 1) Auf TRUE / FALSE / STOP vom Web-Interface hören
        if karte:
            cmd, word = karte.poll_during_drawing(timeout=0.05)
            if cmd == 'TRUE':
                print('  >>> RICHTIG ERRATEN (TRUE: "{}")! Stoppe Zeichnung ...'.format(word))
                robot.stop(deceleration=2.0)
                time.sleep(0.4)
                return 'guessed'
            if cmd == 'FALSE':
                print('  ... Falsch geraten (FALSE: "{}") -> zeichne weiter.'.format(word))
            if cmd == 'STOP':
                print('  >>> Manuell gestoppt (STOP).')
                robot.stop(deceleration=2.0)
                time.sleep(0.4)
                return 'stopped'
        else:
            time.sleep(0.05)

        # 2) Roboterbewegung über /joint_states prüfen
        if robot._joints is None:
            continue
        current = list(robot._joints)
        if not started:
            if reference is None:
                reference = current
            elif max_diff(current, reference) > tolerance:
                started = True
                last = current
                still_since = time.monotonic()
            elif time.monotonic() - t0 > start_timeout:
                return 'no_move'
        else:
            if max_diff(current, last) > tolerance:
                last = current
                still_since = time.monotonic()
            elif time.monotonic() - still_since >= settle:
                return 'finished'

    return 'timeout'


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


def draw_loop(robot, draw_dz, preset=None, karte=None):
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

        pause_on, pause_s = stroke_pause()
        settle = pause_s + 1.0 if pause_on else 1.0

        # Programm NICHT-BLOCKIEREND starten, damit wir auf TRUE/FALSE hören können
        robot.run_program(build_draw_program(shapes.groups(name), draw_dz),
                          name='zeichne', wait=False)

        outcome = monitor_drawing(robot, karte, timeout=600.0, settle=settle)

        if outcome == 'guessed':
            print('Hebe Stift sicher ab und starte Siegespose ...')
            robot.run_program(build_safe_lift_program(draw_dz), name='abheben', timeout=30)
            robot.run_program(build_victory_program(), name='siegespose', timeout=60)
        elif outcome == 'stopped':
            print('Hebe Stift ab und kehre zur Warteposition zurück.')
            robot.run_program(build_safe_lift_program(draw_dz), name='abheben', timeout=30)
        elif outcome == 'finished':
            print('Fertig gezeichnet (kein TRUE während der Zeichnung).')
        elif outcome == 'no_move':
            print('  Roboter hat sich nicht bewegt. Meldung auf dem Pendant prüfen.')
        else:
            print('  Timeout beim Zeichnen.')

        if robot.dry_run and not karte:
            break

    print('Zurück in die Grundstellung.')
    robot.move_joints(cfg.HOME_JOINTS, v=cfg.SPEED_TRAVEL)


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
                draw_loop(robot, draw_dz, preset=args.shape and args.shape.lower(), karte=karte)
            finally:
                if karte:
                    karte.close()


if __name__ == '__main__':
    main()