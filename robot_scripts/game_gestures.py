"""Spielereignisse, kurze Zeichenabschnitte und die Rückkehr vom Spieler zum Papier."""

from contextlib import contextmanager
import math
import threading
import time

import picasso_config as cfg
from game_motion import Move
from robot_poses import gruss, richtig_rechts, winken


def home_gesture(robot, greeting):
    pose = gruss if greeting else winken
    if robot.dry_run:
        print('[DRY-RUN]', pose.NAME, '·', ' → '.join(s.name for s in pose.SCHRITTE))
    else:
        pose.ausfuehren(robot.socket_ur.getpeername()[0], cfg.HOME_JOINTS)


def gesture_anchor():
    degrees = cfg.GESTURE_JOINTS_DEG
    if degrees is None:
        return None
    if len(degrees) != 6 or not all(map(math.isfinite, degrees)):
        raise ValueError('GESTURE_JOINTS_DEG braucht sechs endliche Gelenkwinkel in Grad.')
    return tuple(math.radians(value) for value in degrees)


def victory_offsets():
    point, nod = cfg.GESTURE_POINT_DEG, cfg.GESTURE_NOD_DEG
    return [point] + [point - nod, point + nod] * cfg.GESTURE_REPEAT + [point]


def gaze_joints(anchor, side):
    gaze = list(anchor)
    gaze[0] += math.radians(cfg.LOOK_DEG) * (1 if side == 'links' else -1)
    return gaze


def reaction_joints(anchor, command, side):
    gaze = gaze_joints(anchor, side)
    yield gaze
    if command == 'FALSE':
        for angle in (cfg.SHAKE_DEG, -cfg.SHAKE_DEG):
            shake = gaze.copy()
            shake[4] += math.radians(angle)
            yield shake
        yield gaze


def split_guess(argument):
    """Die optionale Seitenmarkierung ist auch bei einem geratenen Wort 'links' eindeutig."""
    marker, _, word = argument.partition(' ')
    if marker in ('@links', '@rechts'):
        return marker[1:], word
    return None, argument


class RoundEvents:
    """Ein ausstehender falscher Tipp; Treffer und Abbruch haben Vorrang."""
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.ending = False
        self.closed = False
        self.error = None

    def accept(self, command, side):
        with self.condition:
            if self.closed or (self.ending and command != 'STOP'):
                return False
            self.ending = command in ('TRUE', 'STOP')
            self.pending = (command, side)
            self.condition.notify_all()
            return True

    def take(self, timeout=0, close_if_empty=False):
        with self.condition:
            self.condition.wait_for(lambda: self.pending or self.error or self.closed, timeout)
            if self.error:
                raise self.error
            event, self.pending = self.pending, None
            if close_if_empty and event is None:
                self.closed = True
            return event

    def terminal_waiting(self):
        with self.condition:
            return self.pending is not None and self.pending[0] in ('TRUE', 'STOP')


@contextmanager
def receive_events(karte):
    events = RoundEvents()
    done = threading.Event()

    def read():
        try:
            while not done.is_set():
                karte.poll_during_drawing(events.accept, timeout=0.05)
        except Exception as error:
            with events.condition:
                events.error = error
                events.condition.notify_all()

    thread = None
    if karte:
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
    try:
        yield events
    finally:
        with events.condition:
            events.closed = True
        done.set()
        if thread:
            thread.join()


def draw_points(points):
    """Teilt auch lange gerade Linien; der letzte Punkt bleibt exakt der Motivpunkt."""
    for start, end in zip(points, points[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        count = max(1, math.ceil(math.hypot(dx, dy) / cfg.DRAW_SEGMENT))
        for index in range(1, count):
            yield start[0] + dx * index / count, start[1] + dy * index / count
        yield end


class DrawingRound:
    def __init__(self, send, events, anchor, draw_dz, from_wait=None):
        self.send = send
        self.events = events
        self.local_reactions = anchor is None and from_wait is None
        self.from_wait = bool(from_wait)
        self.anchor = None if self.from_wait else anchor
        self.down = draw_dz - cfg.PEN_PRESS
        self.up = draw_dz + cfg.PEN_LIFT
        self.wait = draw_dz + cfg.WAIT_LIFT

    def park(self):
        self.send(Move.POINT, *cfg.DRAW_SHIFT, self.wait, cfg.SPEED_PEN_UP, 0.5)

    def has_directed_gesture(self, side):
        return side is not None and (self.local_reactions or self.from_wait or self.anchor is not None)

    def nod(self, drop):
        for _ in range(cfg.NOD_REPEAT):
            if self.events.terminal_waiting():
                break
            self.send(Move.NOD, drop)

    def taught_right_gesture(self):
        if self.events.terminal_waiting():
            return
        self.send(Move.RIGHT_ENTER)
        for _ in range(richtig_rechts.NICKANZAHL):
            if self.events.terminal_waiting():
                break
            self.send(Move.RIGHT_NOD)
        self.send(Move.RIGHT_LEAVE)

    def local_gesture(self, command, side):
        if self.events.terminal_waiting():
            return
        direction = 1 if side == 'links' else -1
        look = direction * math.radians(cfg.LOOK_DEG)
        self.send(Move.LOCAL_TURN, look)
        if command == 'TRUE':
            self.nod(cfg.LOCAL_NOD_DROP)
        else:
            shake = direction * math.radians(cfg.SHAKE_DEG)
            for angle in (look + shake, look - shake, look):
                if self.events.terminal_waiting():
                    break
                self.send(Move.LOCAL_TURN, angle)
        self.send(Move.LOCAL_TURN, 0)

    def gesture(self, command, side):
        if self.events.terminal_waiting():
            return
        directed = self.has_directed_gesture(side)
        save_wait = directed or self.anchor is not None
        if save_wait:
            self.send(Move.SAVE_WAIT)
        if self.anchor is not None:
            self.send(Move.JOINTS, *self.anchor)
        if not self.events.terminal_waiting():
            if command == 'TRUE' and not directed:
                print('Siegesgeste zum Publikum.')
                self.send(Move.SAVE_VICTORY)
                for offset in victory_offsets():
                    if self.events.terminal_waiting():
                        break
                    self.send(Move.VICTORY, math.radians(offset))
                self.send(Move.VICTORY, 0)
            else:
                print('Nicken' if command == 'TRUE' else 'Kopfschütteln', 'zum Spieler', side)
                op = Move.WAIT_OFFSET if self.from_wait else Move.JOINTS
                reference = (0.,) * 6 if self.from_wait else self.anchor
                for target in reaction_joints(reference, command, side):
                    if self.events.terminal_waiting():
                        break
                    self.send(op, *target)
                if command == 'TRUE':
                    self.nod(cfg.NOD_DROP)
                if self.anchor is not None:
                    self.send(Move.JOINTS, *self.anchor)
        if save_wait:
            self.send(Move.BACK_TO_WAIT)

    def react(self, event, resume):
        """Reagiert an einem bestätigten Wegpunkt. Nach TRUE/STOP endet die Bahn."""
        if not event:
            return None
        command, side = event
        if command == 'FALSE' and not self.has_directed_gesture(side):
            return None

        local = self.local_reactions and side is not None and command != 'STOP'
        self.send(Move.LOCAL_LIFT if local else Move.SAVE_AND_LIFT)
        if not local:
            self.park()
        while True:
            command, side = event
            if local and (command == 'STOP' or (command == 'TRUE' and side is None)):
                self.park()
                local = False
            if command == 'STOP':
                return 'stopped'
            if command == 'TRUE' and side == 'rechts' and self.has_directed_gesture(side):
                self.taught_right_gesture()
            elif local and side is not None:
                self.local_gesture(command, side)
            elif command == 'TRUE' or self.has_directed_gesture(side):
                self.gesture(command, side)
            if command == 'TRUE':
                if local:
                    self.park()
                return 'stopped' if self.events.terminal_waiting() else 'guessed'
            event = self.events.take()
            if event:
                continue
            if resume:
                if not local:
                    self.send(Move.ABOVE_SAVED)
                    event = self.events.take()
                    if event:
                        self.park()
                        continue
                self.send(Move.RESTORE)
            return None

    def play(self, groups, pause):
        for gi, group in enumerate(groups):
            if gi and pause:
                until = time.monotonic() + pause
                while time.monotonic() < until:
                    outcome = self.react(self.events.take(timeout=max(0, until - time.monotonic())), False)
                    if outcome:
                        return outcome
            for points in group:
                outcome = self.react(self.events.take(), False)
                if outcome:
                    return outcome
                self.send(Move.POINT, *points[0], self.up, cfg.SPEED_PEN_UP, 0.5)
                outcome = self.react(self.events.take(), True)
                if outcome:
                    return outcome
                self.send(Move.POINT, *points[0], self.down, cfg.SPEED_APPROACH, 0.3)
                for xy in draw_points(points):
                    outcome = self.react(self.events.take(), True)
                    if outcome:
                        return outcome
                    self.send(Move.POINT, *xy, self.down, cfg.SPEED_DRAW, 0.3)
                self.send(Move.POINT, *points[-1], self.up, cfg.SPEED_APPROACH, 0.5)
        while True:
            event = self.events.take(close_if_empty=True)
            if not event:
                break
            outcome = self.react(event, False)
            if outcome:
                return outcome
        self.park()
        return 'finished'
