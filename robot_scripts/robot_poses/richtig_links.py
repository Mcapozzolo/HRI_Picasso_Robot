#!/usr/bin/env python3
"""Richtig geraten links mit der um die Sockelachse gedrehten, eingelernten Nickbahn."""
import sys

if __package__:
    from . import richtig_rechts as nickbahn
else:
    import richtig_rechts as nickbahn


NAME = nickbahn.NAME_LINKS
NICKANZAHL = nickbahn.NICKANZAHL


def ausfuehren(roboter_ip=None, home_rad=None, *, nur_pruefen=False):
    return nickbahn.ausfuehren(roboter_ip, home_rad, nur_pruefen=nur_pruefen, links=True)


def main(argv=None):
    return nickbahn.main(argv, links=True)


if __name__ == "__main__":
    sys.exit(main())
