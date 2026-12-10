#!/usr/bin/env python3
"""Richtig geraten rechts: drei lineare Hübe zwischen den eingelernten Werkzeugposen."""
import argparse
from dataclasses import dataclass
import fcntl
import ipaddress
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import uuid


NAME = "Du hast’s! · Spieler rechts"
NAME_LINKS = "Du hast’s! · Spieler links"
NICKANZAHL = 3
V = 0.25  # m/s beim Nicken
A = 1.2   # m/s² beim Nicken
ANFAHRT_V = 0.125  # m/s zwischen Zeichenpunkt und Startpose
ANFAHRT_A = 0.6    # m/s² für Anfahrt und Rückweg
# Die beobachtete Spielermitte liegt 24° links von der eingelernten rechten Blickrichtung.
LINKS_BASISVERSATZ = math.radians(48)


@dataclass(frozen=True)
class Messpunkt:
    name: str
    tcp: tuple
    q: tuple


def messpunkte():
    pfad = Path(__file__).with_name("richtig_rechts_messpunkte.json")
    # get_data liest dieselbe Ressource auch beim Start aus einem Python-Ziparchiv.
    raw = __loader__.get_data(str(pfad)) if hasattr(__loader__, "get_data") else pfad.read_bytes()
    daten = json.loads(raw)
    if daten["bezug"] != "Roboterbasis" or daten["tcp_format"] != ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad"]:
        raise ValueError("Unerwartetes Koordinatensystem oder Poseformat der Messpunkte.")
    return tuple(Messpunkt(k, tuple(finite_six(daten[k]["tcp_pose_m_rad"], k)),
                           tuple(finite_six(daten[k]["gelenke_rad"], k))) for k in ("start", "nickpunkt"))


def bahndefinition(start, nick):
    """URScript für Werkzeugabgleich, stetige IK und Rückmeldung an den Endpunkten."""
    def vector(values):
        return "[" + ", ".join(f"{v:.12f}" for v in values) + "]"

    return [
        f"rr_start = p{vector(start.tcp)}", f"rr_start_q = {vector(start.q)}",
        f"rr_nick = p{vector(nick.tcp)}", f"rr_nick_q = {vector(nick.q)}",
        "def rr_pose_ok(ist, soll):",
        "  local delta = pose_trans(pose_inv(soll), ist)",
        "  return point_dist(ist, soll) < 0.001 and norm([delta[3], delta[4], delta[5]]) < 0.01",
        "end",
        "def rr_am_ziel(pose, q):",
        "  return rr_pose_ok(get_actual_tcp_pose(), pose) and norm(get_actual_joint_positions() - q) < 0.01",
        "end",
        "def rr_bahn_ok(von, q_von, nach, q_nach):",
        "  if not rr_pose_ok(get_forward_kin(q_von), von) or not rr_pose_ok(get_forward_kin(q_nach), nach):",
        "    return False",
        "  end",
        "  local delta = pose_trans(pose_inv(von), nach)",
        "  local n = 1 + ceil(point_dist(von, nach)/0.01 + norm([delta[3],delta[4],delta[5]])/0.1)",
        "  local q = q_von",
        "  local i = 1",
        "  while i <= n:",
        "    local p_i = interpolate_pose(von, nach, i/n)",
        "    if not get_inverse_kin_has_solution(p_i, q):",
        "      return False",
        "    end",
        "    local q_i = get_inverse_kin(p_i, q)",
        "    if not is_within_safety_limits(q_i) or norm(q_i - q) > 0.35:",
        "      return False",
        "    end",
        "    q = q_i",
        "    i = i + 1",
        "    sync()",
        "  end",
        "  return norm(q - q_nach) < 0.01",
        "end",
    ]


def nickziele(start, nick):
    return (nick, start) * NICKANZAHL


def zielgelenke(punkt, links):
    if links:
        return (punkt.q[0] + LINKS_BASISVERSATZ, *punkt.q[1:])
    return punkt.q


def linke_bahndefinition(start, nick):
    """Dreht Position und Orientierung des Werkzeugs gemeinsam um die Sockelachse."""
    return [
        f"rl_drehung = p[0, 0, 0, 0, 0, {LINKS_BASISVERSATZ:.12f}]",
        "rl_start = pose_trans(rl_drehung, rr_start)",
        f"rl_start_q = {list(zielgelenke(start, True))}",
        "rl_nick = pose_trans(rl_drehung, rr_nick)",
        f"rl_nick_q = {list(zielgelenke(nick, True))}",
    ]


def ausfuehren(roboter_ip=None, home_rad=None, *, nur_pruefen=False, links=False):
    """Startet aus einer der beiden Zielposen der gewählten Seite und endet am Startpunkt."""
    ip = roboter_ip or os.environ.get("HRI_ROBOT_IP")
    if not ip:
        raise ValueError("Roboter-IP über --roboter-ip oder HRI_ROBOT_IP angeben.")
    start, nick = messpunkte()
    seite = "links" if links else "rechts"
    name = NAME_LINKS if links else NAME
    ziel = "rl" if links else "rr"
    with tempfile.TemporaryDirectory(prefix="hri-nicken-") as tmp, Controller(ip, allow_motion=not nur_pruefen) as c:
        dashboard(ip)
        state = c.snapshot()
        healthy(state)
        for punkt in (start, nick):
            validate_limits(zielgelenke(punkt, links), state)
        quelle = next((punkt for punkt in (start, nick) if at_target(state, zielgelenke(punkt, links))), None)
        if quelle is None:
            raise RuntimeError(f"Der Arm muss in der Startpose oder am Nickpunkt für {seite} stillstehen.")
        if nur_pruefen:
            print(f"Stillstand bestätigt: {quelle.name}.")
            return
        lauf = Path(tmp)
        (lauf / "linear").touch()
        with MotionLink(c) as link:
            ziele = ((start,) if quelle == nick else ()) + nickziele(start, nick)
            befehle = []
            for nr, punkt in enumerate(ziele):
                var = f"{ziel}_start" if punkt == start else f"{ziel}_nick"
                befehle.extend([f"movel({var}, a={A}, v={V}, r=0)",
                                f"if not rr_am_ziel({var}, {var}_q):",
                                f'  socket_send_line("{link.token}:ZIELFEHLER", "hri_control")',
                                "  halt", "end",
                                f'socket_send_line("{link.token}:P{nr}", "hri_control")'])
            var = f"{ziel}_start" if quelle == start else f"{ziel}_nick"
            guard = (f"rr_am_ziel({var}, {var}_q)"
                     f" and rr_bahn_ok({ziel}_start, {ziel}_start_q, {ziel}_nick, {ziel}_nick_q)"
                     f" and rr_bahn_ok({ziel}_nick, {ziel}_nick_q, {ziel}_start, {ziel}_start_q)")
            setup = bahndefinition(start, nick)
            if links:
                setup.extend(linke_bahndefinition(start, nick))
            script = monitored_program(f"hri_nicken_{seite}", befehle, f"stopl({A})", link.address, link.port,
                                       link.token, guard=guard, setup=setup)
            def senden():
                send_joint_program(c, lauf, script)
                print("Ausgangsstellung:", quelle.name, "·", " → ".join(p.name for p in ziele), flush=True)
            run_joint_program(c, zielgelenke(start, links), lauf, senden, name, f"Startpose {seite}", 90, link=link)
            if link.wegpunkte != [f"P{i}" for i in range(len(ziele))]:
                raise RuntimeError("Die vollständige Wegpunktfolge wurde nicht bestätigt.")
            print("Drei Nickpunkte und drei Rückwege zur Startpose bestätigt.", flush=True)


def main(argv=None, *, links=False):
    name = NAME_LINKS if links else NAME
    parser = argparse.ArgumentParser(description=name + " · drei Nickbewegungen zwischen Start und Nickpunkt.")
    modus = parser.add_mutually_exclusive_group()
    modus.add_argument("--dry-run", action="store_true", help="Gespeicherte Bahn anzeigen")
    modus.add_argument("--ausfuehren", action="store_true", help="Geste fahren (Standard)")
    modus.add_argument("--start-pruefen", "--home-pruefen", action="store_true", help="Ausgangsstellung lesend prüfen")
    parser.add_argument("--roboter-ip")
    parser.add_argument("--home-rad", nargs=6, type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dry_run:
        start, nick = messpunkte()
        print(name)
        if links:
            print(f"Basisdrehung gegenüber rechts: {math.degrees(LINKS_BASISVERSATZ):g}°")
        print(" → ".join(p.name for p in (start,) + nickziele(start, nick)))
        return 0
    vorher = signal.signal(signal.SIGTERM, abbrechen)
    try:
        ausfuehren(args.roboter_ip, nur_pruefen=args.start_pruefen, links=links)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"{name} abgebrochen: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, vorher)
    return 0


# Mitgelieferte HRI-Connect-Gelenksteuerung für den eigenständigen Skriptaufruf.
NAMES = ("Basis (Base)", "Schulter", "Ellbogen", "Handgelenk 1", "Handgelenk 2", "Handgelenk 3")
HEADER = struct.Struct(">IB")
JOINT = struct.Struct(">dddffffB")
RESULT = "HRI_POSITION "
SPEED = 0.2  # rad/s; independent of the pendant's additional speed scaling.
ACCELERATION = 0.4  # rad/s²
TOLERANCE = 0.002  # rad, measured joint positions; no modulo-2pi comparison.


def number(value, label, low=None, high=None):
    if isinstance(value, bool):
        raise ValueError(label + ": ungültige Zahl.")
    value = float(value)
    if not math.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(label + ": Wert ausserhalb des erlaubten Bereichs.")
    return value


def options(data):
    if not isinstance(data, dict) or not isinstance(data.get("joints"), (list, tuple)) or len(data["joints"]) != 6:
        raise ValueError("Genau sechs Gelenkziele erforderlich.")
    result = {**data, "joints": [number(value, name) for name, value in zip(NAMES, data["joints"])]}
    for name, default in (("check_ros", True), ("check_change", True)):
        result[name] = data.get(name, default)
        if type(result[name]) is not bool:
            raise ValueError("Ungültiger Schalter: " + name)
    for name, default, low, high in (("speed_deg_s", 10, 0.1, 30), ("acceleration_deg_s2", 20, 1, 60),
                                    ("timeout_s", 120, 5, 600)):
        result[name] = number(data.get(name, default), name, low, high)
    if result["check_change"]:
        result["max_change_deg"] = number(data.get("max_change_deg", 180), "Maximale Gelenkänderung", 0.1, 720)
    return result


def validate_limits(target, state, label="Gelenkziel"):
    limits = state.get("joint_limits")
    if not isinstance(limits, list) or len(limits) != 6:
        raise RuntimeError("Gelenkgrenzen konnten nicht ausgelesen werden; keine Fahrt.")
    result = options({"joints": target})["joints"]
    for name, value, bounds in zip(NAMES, result, limits):
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise RuntimeError("Ungültige Controller-Gelenkgrenzen.")
        low, high = [number(bound, "Gelenkgrenze") for bound in bounds]
        if not low < high or not low <= value <= high:
            raise ValueError("{} für {} liegt ausserhalb der Controller-Grenzen ({:.2f}° bis {:.2f}°)."
                             .format(label, name, math.degrees(low), math.degrees(high)))
    return result


def target_for(data, state):
    result = options(data)
    result["joints"] = validate_limits(result["joints"], state)
    current = options({"joints": state["joint_positions"]})["joints"]
    if result["check_change"]:
        for name, actual, target in zip(NAMES, current, result["joints"]):
            if abs(math.degrees(target - actual)) > result["max_change_deg"] + 1e-6:
                raise ValueError("Gelenkänderung für {} überschreitet {:.1f}°.".format(name, result["max_change_deg"]))
    return result


def finite_six(values, label):
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError(label + " benötigt genau sechs Werte.")
    if any(isinstance(value, bool) for value in values):
        raise ValueError(label + " enthält ungültige Werte.")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(label + " enthält ungültige Werte.")
    return result


class PacketReader:
    """Keep partial headers/bodies across receive timeouts on the same socket."""
    def __init__(self):
        self.buffer = bytearray()

    def receive(self, connection):
        while True:
            needed = HEADER.size
            if len(self.buffer) >= HEADER.size:
                needed, _ = HEADER.unpack_from(self.buffer)
                if not HEADER.size <= needed <= 1024 * 1024:
                    raise ValueError("Ungültige Zustands-Paketgrösse.")
                if len(self.buffer) >= needed:
                    result = bytes(self.buffer[:needed])
                    del self.buffer[:needed]
                    return result
            chunk = connection.recv(needed - len(self.buffer))
            if not chunk:
                raise ConnectionError("Roboter-Zustandsverbindung geschlossen.")
            self.buffer.extend(chunk)


def parse_state(packet):
    if len(packet) < HEADER.size:
        raise ValueError("Unvollständiger Zustands-Header.")
    size, kind = HEADER.unpack_from(packet)
    if size != len(packet):
        raise ValueError("Ungültige Zustands-Paketlänge.")
    if kind != 16:
        return None
    state = {}
    offset = HEADER.size
    while offset < size:
        if size - offset < HEADER.size:
            raise ValueError("Unvollständiges Zustands-Teilpaket.")
        length, category = HEADER.unpack_from(packet, offset)
        if length < HEADER.size or offset + length > size:
            raise ValueError("Ungültiges Zustands-Teilpaket.")
        body = packet[offset + HEADER.size:offset + length]
        if category == 1:
            if len(body) < JOINT.size * 6:
                raise ValueError("Unvollständige Gelenkdaten.")
            joints = [JOINT.unpack_from(body, index * JOINT.size) for index in range(6)]
            state["joint_positions"] = finite_six([joint[0] for joint in joints], "Gelenkwinkel")
            state["joint_velocities"] = finite_six([joint[2] for joint in joints], "Gelenkgeschwindigkeiten")
        elif category == 4:
            if len(body) < 48:
                raise ValueError("Unvollständige TCP-Daten.")
            state["tcp_pose"] = finite_six(struct.unpack_from(">6d", body), "TCP-Pose")
        elif category == 0:
            if len(body) < 17:
                raise ValueError("Unvollständiger Roboterstatus.")
            flags = struct.unpack_from(">7?BB", body, 8)
            state.update(zip(["connected", "enabled", "power_on", "emergency_stop", "protective_stop",
                              "program_running", "program_paused", "robot_mode", "control_mode"], flags))
        elif category == 3 and len(body) >= 61:
            state["safety_mode"] = body[60]
        elif category == 6:
            if len(body) < 96:
                raise ValueError("Unvollständige Gelenkgrenzen.")
            state["joint_limits"] = [list(struct.unpack_from(">dd", body, index * 16)) for index in range(6)]
        offset += length
    return state


def at_target(state, target):
    return (max(abs(actual - desired) for actual, desired in zip(state["joint_positions"], target)) <= TOLERANCE
            and max(abs(speed) for speed in state["joint_velocities"]) < 0.005
            and not state.get("program_running", True) and not state.get("program_paused", True))


def healthy(state):
    if (state.get("emergency_stop", True) or state.get("protective_stop", True)
            or state.get("safety_mode") not in {1, 2} or not state.get("power_on", False)
            or not state.get("enabled", False) or state.get("robot_mode") != 7):
        raise RuntimeError("Roboter nicht fahrbereit oder Sicherheitsstopp aktiv. Zustand am Teach Pendant prüfen.")


def validate_target(target, state):
    target = finite_six(target, "Home-Position")
    limits = state.get("joint_limits")
    if not limits or len(limits) != 6:
        raise RuntimeError("Gelenkgrenzen konnten nicht ausgelesen werden; keine Home-Fahrt.")
    for index, (value, bounds) in enumerate(zip(target, limits)):
        low, high = bounds
        if not all(math.isfinite(bound) for bound in bounds) or not low < high or not low <= value <= high:
            raise ValueError("Home-Winkel für Gelenk {} liegt ausserhalb der Controller-Grenzen.".format(index + 1))
    return target


def dashboard(robot):
    answers = []
    with socket.create_connection((robot, 29999), timeout=3) as connection:
        connection.settimeout(3)
        with connection.makefile("rwb") as stream:
            if not stream.readline(4096):
                raise ConnectionError("Keine Dashboard-Antwort.")
            for request in ["is in remote control", "robotmode", "safetystatus", "running"]:
                stream.write((request + "\n").encode("ascii"))
                stream.flush()
                answer = stream.readline(4096)
                if not answer:
                    raise ConnectionError("Dashboard-Verbindung geschlossen.")
                answers.append(answer.decode(errors="replace").strip().lower())
    if answers[0] != "true":
        raise RuntimeError("Fernsteuerung am Teach Pendant ist nicht aktiv.")
    if answers[1] != "robotmode: running" or answers[2] not in {"safetystatus: normal", "safetystatus: reduced"}:
        raise RuntimeError("Roboter am Teach Pendant einschalten/freigeben und Sicherheitszustand prüfen.")
    if answers[3] != "program running: false":
        raise RuntimeError("Es läuft bereits ein Roboterprogramm. Die Home-Fahrt wird nicht gestartet.")


class Controller:
    def __init__(self, robot, allow_motion=False):
        self.robot = robot
        self.allow_motion = allow_motion
        self.connection = None
        self.metadata = {}
        self.reader = PacketReader()

    def __enter__(self):
        self.connection = socket.create_connection((self.robot, 30001), timeout=3)
        self.connection.settimeout(0.8)
        return self

    def __exit__(self, *_):
        if self.connection:
            self.connection.close()

    def snapshot(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = parse_state(self.reader.receive(self.connection))
            if state is None:
                continue
            if "joint_limits" in state:
                self.metadata["joint_limits"] = state["joint_limits"]
            if {"joint_positions", "joint_velocities", "tcp_pose", "program_running"}.issubset(state):
                return {**self.metadata, **state, "captured_at": time.time(), "coordinate_frame": "robot_base"}
        raise RuntimeError("Keine vollständigen aktuellen Gelenk- und TCP-Daten empfangen.")

    def send(self, program):
        if not self.allow_motion:
            raise RuntimeError("Nur-Lese-Verbindung: Bewegungsbefehle sind gesperrt.")
        with socket.create_connection((self.robot, 30002), timeout=3) as connection:
            connection.sendall(program.encode("ascii"))


def cancel_motion(robot, directory, controller=None):
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "send.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / "cancelled").touch()
        active = (directory / "started").exists() and not (directory / "finished").exists()
        if active and not (directory / "stop_sent").exists():
            command = f"stopl({A}, 1.0)\n" if (directory / "linear").exists() else "stopj(2.0)\n"
            if controller is not None:
                controller.send(command)
            else:
                with socket.create_connection((robot, 30002), timeout=3) as connection:
                    connection.sendall(command.encode("ascii"))
            (directory / "stop_sent").touch()
    return active


def start_motion(controller, target, directory, speed=SPEED, acceleration=ACCELERATION):
    values = ", ".join("{:.9f}".format(value) for value in target)
    program = "def hri_move_joints():\n  movej([{}], a={}, v={}, r=0)\nend\n".format(values, acceleration, speed)
    send_joint_program(controller, directory, program)


def send_joint_program(controller, directory, program):
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "send.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "cancelled").exists():
            raise RuntimeError("Gelenkfahrt vor dem Start abgebrochen.")
        (directory / "started").touch()
        controller.send(program)


def move_home(controller, target, directory, check_only=False, timeout=120):
    return move_joint_target(controller, target, directory, check_only=check_only, timeout=timeout)


def move_joint_target(controller, target, directory, check_only=False, timeout=120, parameters=None):
    home = parameters is None
    motion = "Home-Fahrt" if home else "Gelenkfahrt"
    position = "Home-Position" if home else "Gelenkziel"
    speed, acceleration = SPEED, ACCELERATION
    if not home:
        parameters = options(parameters)
        timeout = parameters["timeout_s"]
        speed = math.radians(parameters["speed_deg_s"])
        acceleration = math.radians(parameters["acceleration_deg_s2"])

    def validate(state):
        return validate_target(target, state) if home else target_for(parameters, state)["joints"]

    def success(state, already):
        return ({**state, "home_reached": True, "already_home": already} if home else
                {**state, "joints_reached": True, "already_at_target": already, "target_joints": target})

    directory = Path(directory)
    dashboard(controller.robot)
    state = controller.snapshot()
    target = validate(state)
    healthy(state)
    if state["program_running"] or state["program_paused"] or max(map(abs, state["joint_velocities"])) >= 0.01:
        raise RuntimeError("Der Roboter steht nicht still oder ein Programm läuft. Keine Fahrt gestartet.")
    # Confirm multiple fresh stable samples even if the arm is already at Home.
    if at_target(state, target):
        since = time.monotonic()
        while time.monotonic() - since < 0.4:
            state = controller.snapshot()
            healthy(state)
            print(RESULT + json.dumps(state), flush=True)
            if not at_target(state, target):
                break
        else:
            print(position + " bereits erreicht und Stillstand bestätigt.", flush=True)
            return success(state, True)
    if check_only:
        raise RuntimeError("Nur-Lese-Prüfung: Roboter steht nicht an Home; es wird keine Bewegung gesendet.")
    state = controller.snapshot()
    target = validate(state)
    healthy(state)
    if state["program_running"] or state["program_paused"] or max(map(abs, state["joint_velocities"])) >= 0.01:
        raise RuntimeError("Der Roboter hat zwischenzeitlich eine Bewegung begonnen. Keine neue Fahrt gestartet.")
    dashboard(controller.robot)
    def start():
        start_motion(controller, target, directory, speed, acceleration)
        print(motion + " gestartet ({:.1f}°/s).".format(math.degrees(speed)), flush=True)

    state = run_joint_program(controller, target, directory, start, motion, position, timeout)
    return success(state, False)


def run_joint_program(controller, target, directory, start, motion, position, timeout, link=None):
    """Confirm measured rest at the target. A round trip must also report its own DONE."""
    started = time.monotonic()
    stable_since = None
    ended_since = None
    next_log = started
    seen_running = False
    try:
        start()
        while time.monotonic() - started < timeout:
            if (directory / "cancelled").exists():
                raise RuntimeError(motion + " abgebrochen.")
            state = controller.snapshot()
            healthy(state)
            if link is not None:
                link.check()
            else:
                print(RESULT + json.dumps(state), flush=True)
            if state["program_paused"]:
                raise RuntimeError("Roboterprogramm wurde pausiert; Ziel nicht bestätigt.")
            now = time.monotonic()
            running = state["program_running"]
            seen_running = seen_running or running
            done = link is None or "DONE" in link.status
            reached = at_target(state, target)
            if reached and done:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= 0.4:
                    (directory / "finished").touch()
                    print(position + " erreicht und Stillstand bestätigt.", flush=True)
                    return state
            else:
                stable_since = None
            # The controller can clear program_running before q_actual and qd_actual
            # settle. Keep checking fresh samples, including pause/safety/STOP.
            if running:
                ended_since = None
            elif seen_running or (link is not None and done):
                if ended_since is None:
                    ended_since = now
                if now - ended_since >= 1.5 and not (reached and done):
                    errors = [abs(math.degrees(a - b)) for a, b in zip(state["joint_positions"], target)]
                    index = errors.index(max(errors))
                    vmax = math.degrees(max(map(abs, state["joint_velocities"])))
                    detail = "" if done else " Abschlussmeldung fehlt."
                    raise RuntimeError("{} nach Programmende nicht bestätigt. Gelenk {}: {:.3f}° Zielabweichung, "
                                       "maximales Resttempo {:.3f}°/s.{}".format(position, index + 1, errors[index], vmax, detail))
            if link is None and not seen_running and now - started > 3 and not reached:
                raise RuntimeError(motion + " wurde vom Controller nicht gestartet.")
            if link is None and now >= next_log:
                error = math.degrees(max(abs(a - b) for a, b in zip(state["joint_positions"], target)))
                print(motion + " läuft · grösste verbleibende Gelenkabweichung {:.2f}°".format(error), flush=True)
                next_log = now + 1
        raise RuntimeError("Zeitlimit überschritten; Gelenkziel nicht bestätigt.")
    except BaseException as exc:
        try:
            cancel_motion(controller.robot, directory, controller)
        except Exception as stop_error:
            raise RuntimeError("Fahrt nicht bestätigt und Netzwerk-Stopp nicht bestätigt. Zustand vor Ort prüfen. "
                               + str(stop_error)) from exc
        raise


def monitored_program(name, instructions, stop, address, port, token, guard="True", setup=()):
    """The worker owns the trajectory; the main UR thread independently supervises its heartbeat."""
    address = str(ipaddress.IPv4Address(address))
    token = uuid.UUID(token).hex
    return '''def %s():
  %s
  global hri_motion_done = False
  thread hri_motion():
    %s
    global hri_motion_done = True
  end
  if socket_open("%s", %d, "hri_control"):
    socket_send_line("%s:READY", "hri_control")
    if %s:
      socket_send_line("%s:MOVING", "hri_control")
      hri_move_thread = run hri_motion()
      hri_link_ok = True
      while (not hri_motion_done) and hri_link_ok:
        hri_heartbeat = socket_read_byte_list(1, "hri_control", timeout=0.6)
        if hri_heartbeat[0] != 1:
          hri_link_ok = False
        elif hri_heartbeat[1] != 80:
          hri_link_ok = False
        end
      end
      if not hri_link_ok:
        kill hri_move_thread
        %s
        socket_send_line("%s:STOPPED", "hri_control")
      else:
        socket_send_line("%s:DONE", "hri_control")
      end
    else:
      socket_send_line("%s:REJECT_IK", "hri_control")
    end
    socket_close("hri_control")
  end
end
''' % (name, '\n  '.join(setup), "\n    ".join(instructions), address, int(port), token, guard, token, stop, token, token, token)


class MotionLink:
    """Token-bound, robot-initiated status link; heartbeat is independent of state reads."""
    def __init__(self, controller):
        self.robot = controller.robot
        self.address = controller.connection.getsockname()[0]
        self.token = uuid.uuid4().hex
        self.status = set()
        self.wegpunkte = []
        self.error = None
        self.stopped = threading.Event()
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.server.bind((self.address, 0))
            self.port = self.server.getsockname()[1]
            self.server.listen(2)
            self.server.settimeout(0.1)
        except BaseException:
            self.server.close()
            raise
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=1)
        self.server.close()

    def _run(self):
        connection = None
        try:
            deadline = time.monotonic() + 4
            while not self.stopped.is_set():
                try:
                    candidate, peer = self.server.accept()
                    if peer[0] != self.robot:
                        candidate.close()
                        continue
                    connection = candidate
                    break
                except socket.timeout:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Controller hat den Fahrbefehl nicht bestätigt. Teach Pendant prüfen.")
            if connection is None:
                return
            connection.settimeout(0.1)
            pending = b""
            while not self.stopped.is_set():
                connection.sendall(b"P")
                try:
                    chunk = connection.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    if self.status & {"DONE", "REJECT_IK", "STOPPED"}:
                        return
                    raise ConnectionError("Steuerverbindung zum Roboter verloren.")
                pending += chunk
                if len(pending) > 4096:
                    raise ValueError("Ungültige Bewegungsrückmeldung.")
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    prefix, state = line.decode("ascii").strip().split(":", 1)
                    if prefix != self.token:
                        raise ValueError("Fremde Bewegungsrückmeldung.")
                    if state in {f"P{i}" for i in range(2 * NICKANZAHL + 1)}:
                        self.wegpunkte.append(state)
                        continue
                    if state not in {"READY", "MOVING", "DONE", "REJECT_IK", "STOPPED", "ZIELFEHLER"}:
                        raise ValueError("Fremde oder ungültige Bewegungsrückmeldung.")
                    self.status.add(state)
                if self.status & {"DONE", "REJECT_IK", "STOPPED"}:
                    return
        except Exception as exc:
            if not self.stopped.is_set():
                self.error = exc
        finally:
            if connection is not None:
                connection.close()

    def check(self):
        if self.error:
            raise self.error
        if "ZIELFEHLER" in self.status:
            raise RuntimeError("Gemessene Werkzeug- oder Gelenkpose weicht vom eingelernten Ziel ab.")
        if "REJECT_IK" in self.status:
            raise RuntimeError("Zielpose mit dieser Werkzeugausrichtung nicht erreichbar. Keine Bewegung gestartet.")
        if "STOPPED" in self.status:
            raise RuntimeError("Steuerverbindung unterbrochen; Roboter hat die Fahrt gestoppt.")


def abbrechen(signum, frame):
    # SIGTERM vom Editor geht beim laufenden Gelenkschritt durch den Stopp-Pfad.
    signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())
