"""Integration über Loopback. Benötigt requirements_laptop.txt, keine Roboterhardware."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import importlib
import json
import os
import re
import socket
import threading
import unittest
from unittest.mock import Mock, patch

import picasso_config as cfg
import picasso_web as web
from game_motion import Move, drawing_motion
from simple_websocket import Client
from werkzeug.serving import make_server

drawing = importlib.import_module('02_zeichnen')


class LocalController:
    """Spricht das Bestätigungsprotokoll; TCP und Gelenke werden nur im Speicher simuliert."""
    dry_run = False

    def __init__(self, pool):
        self.pool = pool
        self.socket_ur = Mock()
        self.socket_ur.getsockname.return_value = self.socket_ur.getpeername.return_value = ('127.0.0.1', 0)
        self.moves = []
        self.stop = Mock()
        self.move_joints = Mock()
        self.move_joints_offset = Mock()
        self.contact = threading.Event()
        self.allow_contact = threading.Event()
        self.restored = threading.Event()
        self.allow_restore = threading.Event()
        self.drop_ack = False

    def run_program(self, lines, name, wait):
        script = '\n'.join(lines)
        port = int(re.search(r'socket_open\("127.0.0.1", (\d+)', script)[1])
        token = re.search(r'socket_send_line\("([a-f0-9]{32})"', script)[1]
        self.worker = self.pool.submit(self.serve, port, token)

    def serve(self, port, token):
        saved = position = None
        with socket.create_connection(('127.0.0.1', port), 4) as link, link.makefile('rb') as reader:
            link.sendall((token + '\nREADY\n').encode())
            for line in reader:
                values = [float(v) for v in line.decode().strip()[1:-1].split(',')]
                assert len(values) == 7
                op = Move(values[0])
                self.moves.append((op, values[1:]))
                if self.drop_ack:
                    return
                if op == Move.POINT:
                    position = tuple(values[1:4])
                    if not self.contact.is_set() and abs(position[2] - (cfg.DRAW_DZ - cfg.PEN_PRESS)) < 1e-8:
                        self.contact.set()
                        assert self.allow_contact.wait(5)
                elif op in (Move.SAVE_AND_LIFT, Move.LOCAL_LIFT):
                    saved = position
                elif op == Move.RESTORE:
                    assert saved is not None
                    position = saved
                    self.restored.set()
                    assert self.allow_restore.wait(5)
                elif op == Move.END:
                    link.sendall(b'DONE\n')
                    return
                link.sendall(b'OK\n')


class ScriptedSpeech:
    """Liefert pro Testpaket das angegebene Zwischen- oder Endergebnis."""
    def Reset(self):
        pass

    def AcceptWaveform(self, data):
        kind, self.word = data.decode().split(':', 1)
        return kind == 'final'

    def PartialResult(self):
        return json.dumps({'partial': self.word})

    def Result(self):
        return json.dumps({'text': self.word})


class IntegrationTests(unittest.TestCase):
    def test_web_to_controller_wrong_resume_correct_next_round(self):
        for side in ('links', 'rechts'):
            with self.subTest(side=side):
                self.check_wrong_resume_correct(side)

    def check_wrong_resume_correct(self, side):
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
            controller = LocalController(pool)
            stack.callback(controller.allow_restore.set)
            stack.callback(controller.allow_contact.set)
            cards = drawing.KartenEmpfang(0, host='127.0.0.1')
            stack.callback(cards.close)
            read_fd, write_fd = os.pipe()
            stdin = stack.enter_context(os.fdopen(read_fd))
            finish = stack.enter_context(os.fdopen(write_fd, 'w', buffering=1))
            stack.enter_context(patch('sys.stdin', stdin))
            stack.enter_context(patch.object(drawing, 'home_gesture'))
            stack.enter_context(patch.object(cfg, 'GESTURE_JOINTS_DEG', None))
            stack.enter_context(patch.dict(web.CONFIG, roboter='127.0.0.1', port=cards.server.getsockname()[1],
                                          nicht_senden=False))
            stack.enter_context(patch.dict(web.GAME_STATE))
            stack.enter_context(patch.object(web, 'ALL_NORM_KEYWORDS', set(web.vokabular())))
            stack.enter_context(patch.object(web.vosk, 'KaldiRecognizer', return_value=ScriptedSpeech()))
            http = web.app.test_client()
            stack.enter_context(patch('sys.argv', ['02_zeichnen.py', '--karte']))
            stack.enter_context(patch.object(drawing, 'PicassoRobot', return_value=nullcontext(controller)))
            stack.enter_context(patch.object(drawing, 'KartenEmpfang', return_value=cards))
            game = pool.submit(drawing.main)
            stack.callback(lambda: finish.write('q\n'))

            server = make_server('127.0.0.1', 0, web.app, threaded=True)
            pool.submit(server.serve_forever)
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
            ws = Client.connect(f'ws://127.0.0.1:{server.server_port}/audio?rate=16000')
            stack.callback(ws.close)

            self.assertIn(b'playerSide', http.get('/').data)
            self.assertTrue(http.post('/start_word', json={'form': 'quadrat'}).json['started'])
            self.assertTrue(controller.contact.wait(4))
            self.assertEqual(http.get('/round_status').json['robot'], 'BUSY')
            ws.send(f'SEITE {side}')
            for packet, preview in [(b'partial:ich bin', 'ich bin'), (b'partial:', ''),
                                    (b'partial:ich bin', 'ich bin'), (b'final:ich bin', '')]:
                ws.send(packet)
                self.assertEqual(json.loads(ws.receive(timeout=3)), {'status': 'PARTIAL', 'partial': preview})
            ws.send(b'final:hausaufgaben')
            ws.send(b'final:eine katze')
            guess = json.loads(ws.receive(timeout=3))
            self.assertEqual((guess['status'], guess['word']), ('FALSE', 'eine katze'))
            self.assertEqual(guess['robot'], f'OK FALSE {side} vorgemerkt')
            ws.send('SEITE gruppe')
            ws.send(b'final:haus')
            self.assertEqual(json.loads(ws.receive(timeout=3))['robot'], 'OK FALSE ohne Spielerseite')
            controller.allow_contact.set()
            self.assertTrue(controller.restored.wait(4))
            self.assertEqual(http.get('/round_status').json,
                             {'robot': 'BUSY', 'gesture': f'Kopfschütteln {side}: ausgeführt'})

            ws.send('SEITE rechts')
            ws.send(b'final:quadrat')
            self.assertEqual(json.loads(ws.receive(timeout=3))['status'], 'TRUE')
            controller.allow_restore.set()
            controller.worker.result(timeout=5)
            ops = [op for op, _ in controller.moves]
            self.assertEqual(ops.count(Move.RESTORE), 1)
            self.assertEqual(ops.count(Move.LOCAL_LIFT), 2)
            self.assertNotIn(Move.SAVE_WAIT, ops)
            self.assertNotIn(Move.JOINTS, ops)
            start = ops.index(Move.LEFT_ENTER if side == 'links' else Move.RIGHT_ENTER)
            self.assertEqual(ops[start+1:start+10], [Move.TAUGHT_SHAKE] * 7 + [Move.TAUGHT_LEAVE, Move.RESTORE])
            self.assertEqual(ops[-7:], [Move.RIGHT_ENTER, *([Move.RIGHT_NOD] * 3),
                                        Move.RIGHT_LEAVE, Move.POINT, Move.END])
            self.assertNotIn(Move.VICTORY, ops)

            # Zweite Karte und manueller Abbruch über denselben Empfänger.
            for _ in range(20):
                if http.get('/round_status').json['robot'] == 'IDLE':
                    break
                threading.Event().wait(0.05)
            self.assertTrue(http.post('/start_word', json={'form': 'haus'}).json['started'])
            self.assertEqual(http.post('/stop').json['robot'], 'OK STOP')
            finish.write('q\n')
            game.result(timeout=5)
            controller.stop.assert_not_called()

    def test_lost_ack_aborts_without_further_motion(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            robot = LocalController(pool)
            robot.drop_ack = True
            with self.assertRaises(RuntimeError):
                with drawing_motion(robot, [], [], cfg.DRAW_DZ, False) as send:
                    send(Move.SAVE_AND_LIFT)
                    send(Move.RESTORE)
            self.assertEqual([op for op, _ in robot.moves], [Move.SAVE_AND_LIFT])
            robot.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
