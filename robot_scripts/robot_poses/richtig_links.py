#!/usr/bin/env python3
"""Du hast’s! · Spieler links ab der bestätigten Home-Pose. Direkter Aufruf startet die Geste."""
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


@dataclass(frozen=True)
class Gelenkschritt:
    name: str
    winkel_ab_home_grad: tuple  # Basis, Schulter, Ellbogen, Handgelenke 1–3
    tempo_grad_s: int
    beschleunigung_grad_s2: int
    halten_s: float = 0
    blend_mm: float = 0  # Überschleifradius an diesem Ziel, in Millimetern
    nickhub_m: float = 0  # senkrecht ab der erreichten Blickpose und wieder zurück


NAME = "Du hast’s! · Spieler links"
MAX_SCHRITT_GRAD = 25
NICKANZAHL = 3
SCHRITTE = (
    # Schulter, Ellbogen und Handgelenk 1 gleichen die Neigung beim Zuwenden aus.
    # Handgelenk 2 steht für die anschließende Linearbahn außerhalb der Strecklage.
    Gelenkschritt("Nach links zum Spieler schauen und dreimal senkrecht nicken",
                  (24, -8, 24, -16, 12, 0), 24, 48, nickhub_m=0.025),
    Gelenkschritt("Zurück nach Home",
                  (0, 0, 0, 0, 0, 0), 24, 48),
)


def ausfuehren(roboter_ip=None, home_rad=None, *, nur_pruefen=False):
    """Blockiert bis zum bestätigten Stillstand in Home. Fehler gehen an den Aufrufer."""
    if roboter_ip is None:
        roboter_ip = os.environ.get("HRI_ROBOT_IP")
    if not roboter_ip:
        raise ValueError("Roboter-IP über --roboter-ip oder HRI_ROBOT_IP angeben.")
    if home_rad is None:
        wert = os.environ.get("HRI_HOME_JOINTS_RAD")
        if not wert:
            raise ValueError("Gespeicherte Home-Gelenkwinkel über --home-rad oder HRI_HOME_JOINTS_RAD angeben.")
        home_rad = json.loads(wert)
    fahre_ab_home(NAME, roboter_ip, home_rad, SCHRITTE, MAX_SCHRITT_GRAD, nur_pruefen=nur_pruefen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modus = parser.add_mutually_exclusive_group()
    modus.add_argument("--ausfuehren", action="store_true", help="Geste fahren (Standard beim Skriptaufruf)")
    modus.add_argument("--dry-run", action="store_true", help="Nur die Schritte anzeigen")
    modus.add_argument("--home-pruefen", action="store_true", help="Home und Gelenkziele am Roboter lesend prüfen")
    parser.add_argument("--roboter-ip", help="IP-Adresse des Roboters (sonst HRI_ROBOT_IP)")
    parser.add_argument("--home-rad", nargs=6, type=float, help="Sechs gespeicherte Home-Gelenkwinkel in Radiant")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(NAME + " · Vorschau ab Home")
        for schritt in SCHRITTE:
            print(f"{schritt.name} · {schritt.tempo_grad_s}°/s · {schritt.winkel_ab_home_grad}° ab Home")
            if schritt.nickhub_m:
                print(f"  {NICKANZAHL} × {schritt.nickhub_m * 1000:g} mm senkrecht abwärts und zurück, Blickrichtung fest")
        return 0

    vorher = signal.signal(signal.SIGTERM, abbrechen)
    try:
        ausfuehren(args.roboter_ip, args.home_rad, nur_pruefen=args.home_pruefen)
    except KeyboardInterrupt:
        print(NAME + " abgebrochen.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as fehler:
        print(f"{NAME} abgebrochen: {fehler}", file=sys.stderr)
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
            command = "stopl(0.5, 1.0)\n" if (directory / "linear").exists() else "stopj(2.0)\n"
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


def monitored_program(name, instructions, stop, address, port, token, guard="True"):
    """The worker owns the trajectory; the main UR thread independently supervises its heartbeat."""
    address = str(ipaddress.IPv4Address(address))
    token = uuid.UUID(token).hex
    return '''def %s():
  def nickweg_erlaubt(blick_q, hub, max_delta):
    local oben = get_forward_kin(blick_q)
    local q = blick_q
    local i = 1
    while i <= 5:
      local ziel = pose_add(oben, p[0, 0, -hub*i/5, 0, 0, 0])
      if not get_inverse_kin_has_solution(ziel, q):
        return False
      end
      q = get_inverse_kin(ziel, q)
      if not is_within_safety_limits(q):
        return False
      end
      local j = 0
      while j < 6:
        if norm(q[j] - blick_q[j]) > max_delta:
          return False
        end
        j = j + 1
      end
      i = i + 1
    end
    return True
  end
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
''' % (name, "\n    ".join(instructions), address, int(port), token, guard, token, stop, token, token, token)


class MotionLink:
    """Token-bound, robot-initiated status link; heartbeat is independent of state reads."""
    def __init__(self, controller):
        self.robot = controller.robot
        self.address = controller.connection.getsockname()[0]
        self.token = uuid.uuid4().hex
        self.status = set()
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
                    if prefix != self.token or state not in {"READY", "MOVING", "DONE", "REJECT_IK", "STOPPED"}:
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
        if "REJECT_IK" in self.status:
            raise RuntimeError("Zielpose mit dieser Werkzeugausrichtung nicht erreichbar. Keine Bewegung gestartet.")
        if "STOPPED" in self.status:
            raise RuntimeError("Steuerverbindung unterbrochen; Roboter hat die Fahrt gestoppt.")


def pruefe_ziele(auftraege, zustand):
    vorher = zustand["joint_positions"]
    for auftrag in auftraege:
        target_for(auftrag, {**zustand, "joint_positions": vorher})
        vorher = auftrag["joints"]


def nickbefehle(hub_m):
    """Den Kopf dreimal zwischen denselben beiden Höhen absenken und anheben."""
    return [
        "blick = get_actual_tcp_pose()",
        f"unten = pose_add(blick, p[0, 0, -{hub_m}, 0, 0, 0])",
    ] + [
        "movel(unten, a=0.5, v=0.05, r=0)",
        "movel(blick, a=0.5, v=0.05, r=0)",
    ] * NICKANZAHL


def zusammenhaengende_fahrt(name, ip, home, schritte, auftraege, lauf):

    befehle = []
    pruefungen = []
    for schritt, auftrag in zip(schritte, auftraege):
        winkel = ", ".join("{:.9f}".format(q) for q in auftrag["joints"])
        befehle.append("movej([{}], a={:.9f}, v={:.9f}, r={:.6f})".format(
            winkel, math.radians(auftrag["acceleration_deg_s2"]), math.radians(auftrag["speed_deg_s"]),
            schritt.blend_mm / 1000))
        pruefungen.append(f"is_within_safety_limits([{winkel}])")
        if schritt.nickhub_m:
            max_delta = math.radians(auftrag["max_change_deg"])
            pruefungen.append(f"nickweg_erlaubt([{winkel}], {schritt.nickhub_m}, {max_delta:.9f})")
            befehle.extend(nickbefehle(schritt.nickhub_m))
        if schritt.halten_s:
            befehle.append("sleep({:.3f})".format(schritt.halten_s))

    with Controller(ip, allow_motion=True) as steuerung:
        dashboard(ip)
        with MotionLink(steuerung) as link:
            programm = monitored_program("hri_geste", befehle, "stopj(2.0)", link.address, link.port, link.token,
                                         guard=" and ".join(pruefungen))
            zustand = steuerung.snapshot()
            healthy(zustand)
            if not at_target(zustand, home):
                raise RuntimeError("Der Arm hat die bestätigte Home-Pose verlassen.")
            pruefe_ziele(auftraege, zustand)

            def starten():
                send_joint_program(steuerung, lauf, programm)
                print(name + " · " + " → ".join(s.name for s in schritte), flush=True)

            run_joint_program(steuerung, home, lauf, starten, name, "Home-Pose", 120, link=link)


def fahre_ab_home(name, ip, home, schritte, max_schritt_grad, *, nur_pruefen=False):

    home = finite_six(home, "Home-Pose")
    auftraege = []
    for schritt in schritte:
        delta = finite_six(schritt.winkel_ab_home_grad, schritt.name)
        ziel = [q + math.radians(d) for q, d in zip(home, delta)]
        if (not math.isfinite(schritt.nickhub_m) or schritt.nickhub_m < 0
                or (schritt.nickhub_m and schritt.blend_mm)):
            raise ValueError("Ungültiger Nickhub oder Überschleifradius für " + schritt.name)
        if not math.isfinite(schritt.halten_s) or schritt.halten_s < 0:
            raise ValueError("Ungültige Haltezeit für " + schritt.name)
        if not math.isfinite(schritt.blend_mm) or schritt.blend_mm < 0 or (schritt.blend_mm and schritt.halten_s):
            raise ValueError("Überschleifradius und Haltezeit prüfen: " + schritt.name)
        auftraege.append({"joints": ziel, "speed_deg_s": schritt.tempo_grad_s,
                          "acceleration_deg_s2": schritt.beschleunigung_grad_s2,
                          "max_change_deg": max_schritt_grad})
    if not auftraege or auftraege[-1]["joints"] != home or schritte[-1].blend_mm:
        raise ValueError("Der letzte Gestenschritt muss in Home mit Stillstand enden.")

    with tempfile.TemporaryDirectory(prefix="hri-geste-") as lauf:
        with Controller(ip) as leser:
            print("Prüfe die Home-Pose. Bei Abweichung zuerst MOVE TO HOME POSITION verwenden.", flush=True)
            start = move_home(leser, home, lauf, check_only=True)
            pruefe_ziele(auftraege, start)

        if nur_pruefen:
            print("Home-Pose und Stillstand bestätigt. Gelenkziele geprüft. "
                  "Der Controller prüft die lineare Nickbahn unmittelbar vor der Fahrt.", flush=True)
            return

        if any(s.blend_mm or s.nickhub_m for s in schritte):
            zusammenhaengende_fahrt(name, ip, home, schritte, auftraege, Path(lauf))
        else:
            vorher = home
            for nr, (schritt, auftrag) in enumerate(zip(schritte, auftraege), 1):
                print("Schritt {}/{} · {}".format(nr, len(auftraege), schritt.name), flush=True)
                ziel = auftrag["joints"]
                with Controller(ip, allow_motion=True) as steuerung:
                    if not at_target(steuerung.snapshot(), vorher):
                        raise RuntimeError("Der Arm hat die bestätigte Ausgangsposition verlassen.")
                    move_joint_target(steuerung, ziel, Path(lauf) / str(nr), parameters=auftrag)
                vorher = ziel
                if schritt.halten_s:
                    time.sleep(schritt.halten_s)
    print(name + " beendet · Home und Stillstand bestätigt.", flush=True)


def abbrechen(signum, frame):
    # SIGTERM vom Editor geht beim laufenden Gelenkschritt durch den Stopp-Pfad.
    signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())
