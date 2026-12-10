#!/usr/bin/env python3
"""Kopfschütteln an der eingelernten Blickpose für den linken Spieler."""
import sys

if __package__ or "." in __name__:
    from . import falsch_rechts as schuetteln
else:
    import falsch_rechts as schuetteln


NAME = schuetteln.NAME_LINKS


def ausfuehren(roboter_ip=None, home_rad=None, *, nur_pruefen=False):
    return schuetteln.ausfuehren(roboter_ip, home_rad, nur_pruefen=nur_pruefen, links=True)


def main(argv=None):
    return schuetteln.main(argv, links=True)


if __name__ == "__main__":
    sys.exit(main())
