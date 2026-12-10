#!/usr/bin/env python3
"""Kopfschütteln ab der eingelernten Spielerblickpose, mit Rückkehr zu dieser Pose."""
import argparse
import math
import os
from pathlib import Path
import signal
import sys
import tempfile

if __package__ or "." in __name__:
    from . import richtig_rechts as blick
else:
    import richtig_rechts as blick


NAME = "Kopfschütteln · Spieler rechts"
NAME_LINKS = "Kopfschütteln · Spieler links"
AUSSCHLAG = math.radians(10.5)
# Drei volle Wechsel zwischen außen und innen. Auf dem Weg dazwischen wird die Mitte durchfahren.
SCHWENKS = (1, -1) * 3


def bahndefinition():
    """URScript zur Prüfung der horizontalen Drehungen um den festen Werkzeugmittelpunkt."""
    return [
        "def shake_pose(center, angle):",
        "  local rotated = pose_trans(p[0,0,0,0,0,angle], center)",
        "  return p[center[0],center[1],center[2],rotated[3],rotated[4],rotated[5]]",
        "end",
        "def shake_prepare(center, center_q, direction):",
        "  global shake_center = center",
        "  global shake_center_q = center_q",
        f"  global shake_outer = shake_pose(center, direction * {AUSSCHLAG:.12f})",
        f"  global shake_inner = shake_pose(center, -direction * {AUSSCHLAG:.12f})",
        "  if not get_inverse_kin_has_solution(shake_outer, center_q) or not get_inverse_kin_has_solution(shake_inner, center_q):",
        "    return False",
        "  end",
        "  global shake_outer_q = get_inverse_kin(shake_outer, center_q)",
        "  global shake_inner_q = get_inverse_kin(shake_inner, center_q)",
        "  global shake_last = center",
        "  global shake_last_q = center_q",
        "  return rr_bahn_ok(center, center_q, shake_outer, shake_outer_q)"
        " and rr_bahn_ok(shake_outer, shake_outer_q, shake_inner, shake_inner_q)"
        " and rr_bahn_ok(shake_inner, shake_inner_q, shake_outer, shake_outer_q)"
        " and rr_bahn_ok(shake_inner, shake_inner_q, center, center_q)"
        " and rr_bahn_ok(shake_outer, shake_outer_q, center, center_q)",
        "end",
    ]


def bewegungsfunktion():
    return [
        "def shake_to(side):",
        "  if not rr_am_ziel(shake_last, shake_last_q):",
        "    return False",
        "  end",
        "  local target = shake_center",
        "  local target_q = shake_center_q",
        "  if side == 1:",
        "    target = shake_outer",
        "    target_q = shake_outer_q",
        "  elif side == -1:",
        "    target = shake_inner",
        "    target_q = shake_inner_q",
        "  elif side != 0:",
        "    return False",
        "  end",
        f"  movel(target, a={blick.A}, v={blick.V}, r=0)",
        "  if not rr_am_ziel(target, target_q):",
        "    return False",
        "  end",
        "  global shake_last = target",
        "  global shake_last_q = target_q",
        "  return True",
        "end",
    ]


def ausfuehren(roboter_ip=None, home_rad=None, *, nur_pruefen=False, links=False):
    ip = roboter_ip or os.environ.get("HRI_ROBOT_IP")
    if not ip:
        raise ValueError("Roboter-IP über --roboter-ip oder HRI_ROBOT_IP angeben.")
    start, nick = blick.messpunkte()
    q = blick.zielgelenke(start, links)
    seite = "links" if links else "rechts"
    ziel = "rl_start" if links else "rr_start"
    with blick.Controller(ip, allow_motion=not nur_pruefen) as controller:
        blick.dashboard(ip)
        state = controller.snapshot()
        blick.healthy(state)
        blick.validate_limits(q, state)
        if not blick.at_target(state, q):
            raise RuntimeError(f"Der Arm muss in der eingelernten Blickpose für {seite} stillstehen.")
        if nur_pruefen:
            print(f"Stillstand in der Blickpose für {seite} bestätigt.")
            return
        setup = blick.bahndefinition(start, nick)
        if links:
            setup.extend(blick.linke_bahndefinition(start, nick))
        setup.extend(bahndefinition())
        setup.extend(bewegungsfunktion())
        guard = (f"rr_am_ziel({ziel}, {ziel}_q)"
                 f" and shake_prepare({ziel}, {ziel}_q, {1 if links else -1})")
        with tempfile.TemporaryDirectory(prefix="hri-schuetteln-") as tmp, blick.MotionLink(controller) as link:
            lauf = Path(tmp)
            (lauf / "linear").touch()
            ziele = (*SCHWENKS, 0)
            befehle = []
            for i, richtung in enumerate(ziele):
                befehle.extend([f"if not shake_to({richtung}):",
                                f'  socket_send_line("{link.token}:ZIELFEHLER", "hri_control")', "  halt", "end",
                                f'socket_send_line("{link.token}:P{i}", "hri_control")'])
            programm = blick.monitored_program(f"hri_schuetteln_{seite}", befehle, f"stopl({blick.A})",
                                               link.address, link.port, link.token, guard=guard, setup=setup)
            blick.run_joint_program(controller, q, lauf, lambda: blick.send_joint_program(controller, lauf, programm),
                                    NAME_LINKS if links else NAME, f"Blickpose {seite}", 90, link=link)
            if link.wegpunkte != [f"P{i}" for i in range(len(ziele))]:
                raise RuntimeError("Unvollständige Rückmeldung der Schüttelbahn.")
            print(f"Dreimal Kopfschütteln und Rückkehr zur Blickpose für {seite} bestätigt.")


def main(argv=None, *, links=False):
    name = NAME_LINKS if links else NAME
    parser = argparse.ArgumentParser(description=name)
    modus = parser.add_mutually_exclusive_group()
    modus.add_argument("--ausfuehren", action="store_true", help="Geste fahren (Standard)")
    modus.add_argument("--dry-run", action="store_true", help="Gespeicherte Bahn anzeigen")
    modus.add_argument("--start-pruefen", "--home-pruefen", action="store_true", help="Blickpose lesend prüfen")
    parser.add_argument("--roboter-ip")
    parser.add_argument("--home-rad", nargs=6, type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dry_run:
        print(f"{name} · dreimal ±{math.degrees(AUSSCHLAG):g}° um die Hochachse durch den Werkzeugmittelpunkt.")
        return 0
    vorher = signal.signal(signal.SIGTERM, blick.abbrechen)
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


if __name__ == "__main__":
    sys.exit(main())
