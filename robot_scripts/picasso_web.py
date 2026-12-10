#!/usr/bin/env python3
"""
PicassoBot - Kombiniertes Web-Interface (Karte lesen + Spracherkennung)
Läuft auf dem LAPTOP.

Starten:
    python picasso_web.py                       # mit Roboter (192.168.1.122:5005)
    python picasso_web.py --nicht-senden        # Testmodus ohne Roboter
    python picasso_web.py --lokal --nicht-senden  # Test direkt im Browser am Laptop
    python picasso_web.py --vorbereiten         # TrOCR-Modell einmalig herunterladen
"""

import argparse
import base64
import datetime
import difflib
import json
import os
import socket
import sys
import threading
import unicodedata

import cv2
import numpy as np
import vosk
from flask import Flask, jsonify, render_template_string, request
from flask_sock import Sock

import shapes

vosk.SetLogLevel(-1)

# ---------------------------------------------------------------------- #
# Einstellungen
# ---------------------------------------------------------------------- #
ROBOTER_IP = '192.168.1.122'
ROBOTER_PORT = 5005
SKRIPT_ORDNER = os.path.dirname(os.path.abspath(__file__))
VOSK_ORDNER = os.path.join(SKRIPT_ORDNER, 'model')
MODELL_NAME = 'microsoft/trocr-small-handwritten'
MODELL_ORDNER = os.path.join(SKRIPT_ORDNER, 'trocr_modell')
SCHWELLE = 0.80
ABSTAND = 0.08
RAHMEN = (0.15, 0.30, 0.85, 0.70)  # (links, oben, rechts, unten)

SYNONYME = {
    'GLUEHLAMPE': 'gluehbirne', 'LAMPE': 'gluehbirne',
    'PILZ': 'fliegenpilz',
    'GLACE': 'eis', 'GLACECORNET': 'eis', 'EISCREME': 'eis',
    'WOLKE': 'gewitter', 'REGEN': 'gewitter', 'BLITZ': 'gewitter',
    'FAHNE': 'schweiz', 'FLAGGE': 'schweiz', 'SCHWEIZERFAHNE': 'schweiz', 'SCHWEIZERKREUZ': 'schweiz',
    'BERG': 'matterhorn',
    'KAFFEE': 'tasse', 'KAFFEETASSE': 'tasse',
    'WEIN': 'weinglas',
    'GESICHT': 'smiley',
    'SCHIFF': 'boot', 'SEGELBOOT': 'boot',
    'BROT': 'baguette',
    'TURM': 'eiffelturm',
    'MONDSICHEL': 'mond',
    'SCHIRM': 'regenschirm',
}

# Zusätzliche Wörter für das Vosk-Feedback (optional)
EXTRA_KEYWORDS = [
    "krokodil", "schmetterling", "schildkröte", "papagei", "fledermaus",
    "hubschrauber", "taschenlampe", "teleskop", "briefkasten", "gießkanne", "rucksack",
    "regenbogen", "ritterburg", "leuchtturm", "windmühle",
    "zuckerwatte", "spiegelei", "kaffeemaschine", "kaffeetasse"
]

# ---------------------------------------------------------------------- #
# Hilfsfunktionen (Normalisierung, Abgleich, Bildausschnitt)
# ---------------------------------------------------------------------- #

def normalisieren(text):
    t = text.upper().replace('Ä', 'AE').replace('Ö', 'OE').replace('Ü', 'UE').replace('ß', 'SS')
    t = unicodedata.normalize('NFKD', t)
    return ''.join(c for c in t if 'A' <= c <= 'Z')


def vokabular():
    voc = {normalisieren(k): k for k in shapes.SHAPES}
    for wort, form in SYNONYME.items():
        if form in shapes.SHAPES:
            voc[normalisieren(wort)] = form
    return voc


def ziel_schluesselwoerter(form, voc):
    """Alle normalisierten Wörter, die als TREFFER für 'form' gelten."""
    treffer = {normalisieren(form)}
    for schreibweise, f in voc.items():
        if f == form:
            treffer.add(schreibweise)
    return treffer


def text_enthaelt_wort(roh_text, ziel_menge):
    """Prüft sicher auf Treffer (vermeidet kurze Teilwort-Fehlalarme wie 'eis' in 'weiss')."""
    woerter = [normalisieren(w) for w in roh_text.split() if normalisieren(w)]
    zusammen = ''.join(woerter)
    for kw in ziel_menge:
        if kw in woerter:
            return True
        if len(kw) >= 4 and kw in zusammen:
            return True
    return False


def abgleichen(kandidaten, voc):
    best = {}
    for text, gewicht in kandidaten:
        t = normalisieren(text)
        if not t:
            continue
        for schreibweise, form in voc.items():
            r = difflib.SequenceMatcher(None, t, schreibweise).ratio()
            score = r * (0.85 + 0.15 * gewicht)
            if score > best.get(form, 0.0):
                best[form] = score
    return sorted(best.items(), key=lambda x: -x[1])


def rahmen_px(shape):
    h, w = shape[:2]
    l, o, r, u = RAHMEN
    return int(l * w), int(o * h), int(r * w), int(u * h)


def schrift_ausschneiden(bild_bgr):
    x0, y0, x1, y1 = rahmen_px(bild_bgr.shape)
    roi = bild_bgr[y0:y1, x0:x1]
    grau = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    maske = cv2.adaptiveThreshold(
        cv2.GaussianBlur(grau, (5, 5), 0), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    _, hell = cv2.threshold(grau, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    konturen, _ = cv2.findContours(hell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if konturen:
        karte = max(konturen, key=cv2.contourArea)
        if cv2.contourArea(karte) > 0.15 * grau.size:
            innen = np.zeros_like(grau)
            cv2.drawContours(innen, [cv2.convexHull(karte)], -1, 255, -1)
            k = max(3, int(0.04 * min(grau.shape)))
            innen = cv2.erode(innen, np.ones((k, k), np.uint8))
            maske = cv2.bitwise_and(maske, innen)

    rand = int(0.03 * min(maske.shape))
    maske[:rand, :] = maske[-rand:, :] = 0
    maske[:, :rand] = maske[:, -rand:] = 0
    ys, xs = np.nonzero(maske)
    if len(xs) > 50:
        a, b = np.percentile(xs, [1, 99]).astype(int)
        c, d = np.percentile(ys, [1, 99]).astype(int)
        m = int(0.15 * max(b - a, d - c))
        roi = roi[max(0, c - m):d + m, max(0, a - m):b + m]
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)


def speichern(bild, text):
    os.makedirs('aufnahmen', exist_ok=True)
    stempel = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    name = '{}_{}.jpg'.format(stempel, normalisieren(text)[:20] or 'leer')
    cv2.imwrite(os.path.join('aufnahmen', name), bild)


# ---------------------------------------------------------------------- #
# TrOCR Leser
# ---------------------------------------------------------------------- #

class Leser:
    def __init__(self, ordner=MODELL_ORDNER):
        if not os.path.isdir(ordner):
            sys.exit(f'TrOCR-Modell nicht gefunden ({ordner}). Zuerst ausführen:\n'
                     '    python picasso_web.py --vorbereiten')
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        print(f'Lade TrOCR-Modell aus {ordner} ...')
        self.proc = TrOCRProcessor.from_pretrained(ordner)
        self.model = VisionEncoderDecoderModel.from_pretrained(ordner)
        self.model.eval()
        self.lock = threading.Lock()

    def lesen(self, bild_rgb, n=5):
        import torch
        from PIL import Image
        with self.lock:
            pix = self.proc(images=Image.fromarray(bild_rgb), return_tensors='pt').pixel_values
            with torch.no_grad():
                out = self.model.generate(
                    pix, num_beams=n, num_return_sequences=n, max_new_tokens=24,
                    output_scores=True, return_dict_in_generate=True
                )
            texte = self.proc.batch_decode(out.sequences, skip_special_tokens=True)
            logp = out.sequences_scores.tolist()
            top = max(logp)
            gewichte = [pow(2.718281828, lp - top) for lp in logp]
            return list(zip(texte, gewichte))


def vorbereiten():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    print(f'Lade {MODELL_NAME} herunter ...')
    TrOCRProcessor.from_pretrained(MODELL_NAME).save_pretrained(MODELL_ORDNER)
    VisionEncoderDecoderModel.from_pretrained(MODELL_NAME).save_pretrained(MODELL_ORDNER)
    print(f'Fertig: Modell liegt in {MODELL_ORDNER}')


# ---------------------------------------------------------------------- #
# Kommunikation mit dem Roboter (TCP)
# ---------------------------------------------------------------------- #

def sende_an_roboter(nachricht):
    """Sendet einen Befehl (START <form>, TRUE <wort>, FALSE <wort>, STOP) an 02_zeichnen.py."""
    if CONFIG['nicht_senden']:
        print(f'  [TESTMODUS -> Roboter] {nachricht}')
        return 'OK TEST'
    try:
        with socket.create_connection((CONFIG['roboter'], CONFIG['port']), timeout=3.0) as s:
            s.sendall((nachricht + '\n').encode('utf-8'))
            s.settimeout(3.0)
            with s.makefile('rb') as reader:
                antwort = reader.readline(256).decode('utf-8', 'replace').strip()
            if nachricht != 'STATUS GESTE':
                print(f'  [Roboter] {nachricht} -> {antwort}')
            return antwort
    except OSError as e:
        print(f'  [Roboter-Fehler] {nachricht}: {e}')
        return f'ERR {e}'


# ---------------------------------------------------------------------- #
# Spielzustand & Flask-Server
# ---------------------------------------------------------------------- #

app = Flask(__name__)
sock = Sock(app)

CONFIG = {'roboter': ROBOTER_IP, 'port': ROBOTER_PORT, 'nicht_senden': False}
VOC = {}
ALL_NORM_KEYWORDS = set()
LESER = None
VOSK_MODEL = None

STATE_LOCK = threading.Lock()
GAME_STATE = {
    'round_id': 0,
    'mode': 'IDLE',          # 'IDLE' | 'DRAWING'
    'target_form': None,     # z. B. 'gluehbirne'
    'target_words': set(),   # z. B. {'GLUEHBIRNE', 'GLUEHLAMPE', 'LAMPE'}
}


def starte_runde(form):
    """Sendet START <form> an den Roboter und aktiviert die Spracherkennung."""
    with STATE_LOCK:
        antwort = sende_an_roboter(f'START {form}')
        if antwort.startswith('OK'):
            GAME_STATE['round_id'] += 1
            GAME_STATE['mode'] = 'DRAWING'
            GAME_STATE['target_form'] = form
            GAME_STATE['target_words'] = ziel_schluesselwoerter(form, VOC)
            return True, antwort
        return False, antwort


HTML_PAGE = """
<!DOCTYPE html>
<html lang="de">
<head>
    <meta charset="UTF-8">
    <title>PicassoBot – Karte & Sprache</title>
    <style>
        body { font-family: system-ui, sans-serif; background: #181a1f; color: #f0f0f0; margin: 0; padding: 20px; text-align: center; }
        h1 { margin-bottom: 6px; }
        .badge { display: inline-block; padding: 6px 14px; border-radius: 20px; font-weight: bold; margin-bottom: 18px; }
        .badge-idle { background: #374151; color: #e5e7eb; }
        .badge-drawing { background: #065f46; color: #a7f3d0; }
        .badge-win { background: #b45309; color: #fef3c7; }

        .layout { display: flex; flex-wrap: wrap; justify-content: center; gap: 24px; max-width: 1100px; margin: 0 auto; }
        .card { background: #232730; border-radius: 12px; padding: 20px; flex: 1 1 420px; box-shadow: 0 6px 18px rgba(0,0,0,0.35); }

        .video-wrap { position: relative; width: 100%; aspect-ratio: 4/3; background: #000; border-radius: 8px; overflow: hidden; }
        video { width: 100%; height: 100%; object-fit: fill; }
        .roi-box {
            position: absolute; left: 15%; top: 30%; width: 70%; height: 40%;
            border: 3px solid #22c55e; box-sizing: border-box; pointer-events: none;
            box-shadow: 0 0 0 9999px rgba(0,0,0,0.35);
        }

        .controls { margin-top: 14px; display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
        button { padding: 12px 20px; font-size: 16px; font-weight: 600; border: none; border-radius: 8px; cursor: pointer; background: #2563eb; color: white; }
        button:hover:not(:disabled) { background: #1d4ed8; }
        button:disabled { opacity: 0.45; cursor: not-allowed; }
        .btn-green { background: #16a34a; }
        .btn-green:hover:not(:disabled) { background: #15803d; }
        .btn-red { background: #dc2626; }
        .btn-red:hover:not(:disabled) { background: #b91c1c; }

        select { padding: 10px; font-size: 15px; border-radius: 8px; background: #181a1f; color: white; border: 1px solid #4b5563; }

        #ocrInfo, #voiceStatus { margin-top: 14px; font-size: 16px; color: #cbd5e1; min-height: 24px; }
        #candidates { margin-top: 12px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
        #voiceResult { margin-top: 20px; font-size: 28px; font-weight: bold; min-height: 44px; }
        .true-msg { color: #4ade80; }
        .false-msg { color: #f87171; }
        .log { margin-top: 16px; text-align: left; background: #111318; padding: 10px; border-radius: 8px; height: 150px; overflow-y: auto; font-family: monospace; font-size: 13px; color: #9ca3af; }
    </style>
</head>
<body>
    <h1>PicassoBot – Montagsmaler</h1>
    <div id="stateBadge" class="badge badge-idle">Phase 1: Bereit für Karte</div>

    <div class="layout">
        <!-- Linke Karte: Kamera & Texterkennung -->
        <div class="card">
            <h2>1. Karte lesen (Zeichnung starten)</h2>
            <div class="video-wrap">
                <video id="video" autoplay playsinline muted></video>
                <div class="roi-box"></div>
            </div>
            <canvas id="canvas" style="display:none;"></canvas>

            <div class="controls">
                <button id="initBtn" class="btn-green" onclick="initDevices()">Kamera & Mikrofon starten</button>
                <button id="scanBtn" onclick="scanCard()" disabled>Karte lesen (Leertaste)</button>
            </div>

            <div class="controls">
                <select id="manualSelect">
                    {% for s in shapes_list %}
                    <option value="{{ s }}">{{ s }}</option>
                    {% endfor %}
                </select>
                <button id="manualBtn" onclick="startManual()" disabled>Manuell starten</button>
            </div>

            <div id="ocrInfo">Zuerst Kamera & Mikrofon freigeben.</div>
            <div id="candidates"></div>
        </div>

        <!-- Rechte Karte: Spracherkennung -->
        <div class="card">
            <h2>2. Spracherkennung (während Zeichnung)</h2>
            <label for="playerSide">Wer rät?</label>
            <select id="playerSide" onchange="sendPlayerSide()">
                <option value="gruppe">Gruppe / unbekannt</option>
                <option value="links">Spieler links</option>
                <option value="rechts">Spieler rechts</option>
            </select>
            <div id="voiceStatus">Mikrofon wartet auf Start der Zeichnung ...</div>
            <div id="voiceResult"></div>

            <div class="controls">
                <button id="stopBtn" class="btn-red" onclick="abortRound()" disabled>Zeichnung abbrechen / Reset</button>
            </div>

            <div id="log" class="log"></div>
        </div>
    </div>

    <script>
        let ws = null;
        let devicesReady = false;
        let isDrawing = false;
        let phaseVersion = 0;
        let lastGesture = '';

        async function waitForIdle(version) {
            while (version === phaseVersion) {
                await new Promise(resolve => setTimeout(resolve, 800));
                if (version !== phaseVersion) return;
                try {
                    const response = await fetch('/round_status', {cache: 'no-store'});
                    const {robot, gesture} = await response.json();
                    if (version !== phaseVersion) return;
                    if (gesture && gesture !== lastGesture) {
                        addLog(gesture);
                        lastGesture = gesture;
                    }
                    if (robot === 'IDLE' || (robot === 'OK TEST' && !isDrawing)) {
                        setPhase('IDLE', 'Bereit für die nächste Karte');
                    } else if (robot.startsWith('ERR ')) {
                        document.getElementById('voiceStatus').innerText = 'Zeichensteuerung: ' + robot;
                    }
                } catch (error) {
                    if (version === phaseVersion) document.getElementById('voiceStatus').innerText = 'Warte auf Roboterstatus …';
                }
            }
        }

        function sendPlayerSide() {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send('SEITE ' + document.getElementById('playerSide').value);
            }
        }

        function addLog(msg) {
            const log = document.getElementById('log');
            const ts = new Date().toLocaleTimeString();
            log.prepend(document.createTextNode(`[${ts}] ${msg}`), document.createElement('br'));
        }

        function setPhase(phase, text) {
            document.querySelector('#voiceResult output')?.remove();
            phaseVersion++;
            const badge = document.getElementById('stateBadge');
            const scanBtn = document.getElementById('scanBtn');
            const manualBtn = document.getElementById('manualBtn');
            const stopBtn = document.getElementById('stopBtn');
            const voiceStatus = document.getElementById('voiceStatus');

            if (phase === 'DRAWING') {
                lastGesture = '';
                sendPlayerSide();
                isDrawing = true;
                badge.className = 'badge badge-drawing';
                badge.innerText = text || 'Phase 2: Roboter zeichnet – Mikrofon hört zu!';
                scanBtn.disabled = true;
                manualBtn.disabled = true;
                stopBtn.disabled = false;
                voiceStatus.innerText = '🎙️ Mikrofon AKTIV – Rate das gezeichnete Wort!';
            } else if (phase === 'WIN' || phase === 'STOPPING') {
                isDrawing = false;
                badge.className = 'badge badge-win';
                badge.innerText = text || 'Erraten! Roboter macht Siegespose!';
                scanBtn.disabled = true;
                manualBtn.disabled = true;
                stopBtn.disabled = phase === 'STOPPING';
                voiceStatus.innerText = 'Mikrofon pausiert. Warte auf die Warteposition.';
            } else {
                isDrawing = false;
                badge.className = 'badge badge-idle';
                badge.innerText = text || 'Phase 1: Bereit für Karte';
                scanBtn.disabled = !devicesReady;
                manualBtn.disabled = !devicesReady;
                stopBtn.disabled = true;
                voiceStatus.innerText = 'Mikrofon pausiert (startet automatisch beim Zeichnen).';
            }
            if (phase !== 'IDLE') waitForIdle(phaseVersion);
        }

        async function initDevices() {
            document.getElementById('initBtn').disabled = true;
            document.getElementById('ocrInfo').innerText = 'Initialisiere Kamera & Mikrofon ...';
            try {
                // 1) Kamera starten
                const videoStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
                document.getElementById('video').srcObject = videoStream;

                // 2) Mikrofon + WebSocket starten
                const audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
                const actualRate = Math.round(audioCtx.sampleRate);

                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                ws = new WebSocket(`${protocol}//${window.location.host}/audio?rate=${actualRate}`);

                ws.onopen = () => {
                    sendPlayerSide();
                    const source = audioCtx.createMediaStreamSource(audioStream);
                    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
                    source.connect(processor);
                    processor.connect(audioCtx.destination);

                    processor.onaudioprocess = (e) => {
                        // Audio NUR während des Zeichnens an Vosk senden
                        if (isDrawing && ws.readyState === WebSocket.OPEN) {
                            const inputData = e.inputBuffer.getChannelData(0);
                            const pcmData = new Int16Array(inputData.length);
                            for (let i = 0; i < inputData.length; i++) {
                                pcmData[i] = Math.max(-1, Math.min(1, inputData[i])) * 0x7FFF;
                            }
                            ws.send(pcmData.buffer);
                        }
                    };

                    devicesReady = true;
                    document.getElementById('initBtn').innerText = 'Geräte aktiv';
                    document.getElementById('ocrInfo').innerText = 'Karte in den grünen Rahmen halten und "Karte lesen" drücken.';
                    setPhase('IDLE');
                    addLog(`Kamera & Mikrofon bereit (${actualRate} Hz).`);
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    const resDiv = document.getElementById('voiceResult');
                    if (data.status === 'TRUE') {
                        resDiv.innerHTML = `<span class="true-msg">TRUE: ${data.word.toUpperCase()}! (Siegespose)</span>`;
                        addLog(`TRUE gesendet ("${data.word}") -> Roboter: ${data.robot}`);
                        setPhase('WIN', `Erraten: ${data.target.toUpperCase()}! Siegespose läuft.`);
                    } else if (data.status === 'FALSE') {
                        resDiv.innerHTML = `<span class="false-msg">FALSE: "${data.word}"</span>`;
                        addLog(`FALSE gesendet ("${data.word}") -> Roboter: ${data.robot}`);
                    } else if (data.status === 'ROBOT_IDLE') {
                        resDiv.innerText = 'Roboter ist bereits fertig.';
                        addLog('Roboter meldete IDLE (Zeichnung war schon beendet).');
                        setPhase('IDLE');
                    } else if (data.status === 'ERROR') {
                        resDiv.innerText = 'Roboter: ' + data.robot;
                        addLog(resDiv.innerText);
                    } else if (data.status === 'PARTIAL' && isDrawing) {
                        const preview = document.createElement('output');
                        preview.textContent = data.partial ? `Höre: ${data.partial}...` : '';
                        resDiv.replaceChildren(preview);
                        setTimeout(() => preview.remove(), 2000);
                    }
                };
            } catch (err) {
                alert('Fehler bei Kamera/Mikrofon: ' + err);
                document.getElementById('initBtn').disabled = false;
            }
        }

        async function scanCard() {
            if (!devicesReady || isDrawing) return;
            const video = document.getElementById('video');
            const canvas = document.getElementById('canvas');
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

            document.getElementById('ocrInfo').innerText = 'Lese Handschrift mit TrOCR ...';
            document.getElementById('candidates').innerHTML = '';
            document.getElementById('voiceResult').innerText = '';

            const res = await fetch('/scan_card', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: canvas.toDataURL('image/jpeg', 0.9) })
            });
            const data = await res.json();
            handleCardResult(data);
        }

        function handleCardResult(data) {
            const info = document.getElementById('ocrInfo');
            const candDiv = document.getElementById('candidates');
            candDiv.innerHTML = '';

            if (data.started) {
                info.innerText = `Sicher erkannt: "${data.form}" (gelesen: ${data.raw}). Zeichnung gestartet!`;
                addLog(`START ${data.form} -> Roboter: ${data.robot}`);
                setPhase('DRAWING', 'Phase 2: Roboter zeichnet – Mikrofon hört zu!');
            } else if (data.candidates && data.candidates.length > 0) {
                info.innerText = `Unsicher (gelesen: ${data.raw}). Bitte richtiges Wort wählen:`;
                data.candidates.forEach(c => {
                    const btn = document.createElement('button');
                    btn.innerText = `${c.form} (${Math.round(c.score * 100)}%)`;
                    btn.onclick = () => confirmWord(c.form);
                    candDiv.appendChild(btn);
                });
            } else {
                info.innerText = data.error || 'Kein Wort erkannt. Bitte nochmal versuchen.';
            }
        }

        async function confirmWord(form) {
            document.getElementById('candidates').innerHTML = '';
            document.getElementById('ocrInfo').innerText = `Sende "${form}" an Roboter ...`;
            const res = await fetch('/start_word', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ form })
            });
            const data = await res.json();
            if (data.started) {
                document.getElementById('ocrInfo').innerText = `Zeichnung gestartet: "${form}"`;
                addLog(`START ${form} -> Roboter: ${data.robot}`);
                setPhase('DRAWING', 'Phase 2: Roboter zeichnet – Mikrofon hört zu!');
            } else {
                document.getElementById('ocrInfo').innerText = `Roboter-Fehler: ${data.robot}`;
            }
        }

        function startManual() {
            const form = document.getElementById('manualSelect').value;
            confirmWord(form);
        }

        async function abortRound() {
            const res = await fetch('/stop', { method: 'POST' });
            const data = await res.json();
            addLog(`STOP gesendet -> Roboter: ${data.robot}`);
            if (data.robot.startsWith('OK')) {
                setPhase('STOPPING', 'Abbruch – Roboter kehrt zur Warteposition zurück');
            } else if (data.robot === 'IDLE') {
                setPhase('IDLE');
            } else {
                document.getElementById('voiceStatus').innerText = 'Abbruch ausstehend: ' + data.robot;
            }
        }

        // Leertaste zum Scannen (wenn bereit)
        window.addEventListener('keydown', (e) => {
            if (e.code === 'Space' && !document.getElementById('scanBtn').disabled && document.activeElement.tagName !== 'SELECT') {
                e.preventDefault();
                scanCard();
            }
        });
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_PAGE, shapes_list=sorted(shapes.SHAPES))


@app.route('/scan_card', methods=['POST'])
def scan_card():
    payload = request.get_json(force=True)
    data_url = payload.get('image', '')
    if ',' not in data_url:
        return jsonify({'started': False, 'error': 'Ungültiges Bild.'})

    img_bytes = base64.b64decode(data_url.split(',', 1)[1])
    bild_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bild_bgr is None:
        return jsonify({'started': False, 'error': 'Bild konnte nicht dekodiert werden.'})

    kandidaten = LESER.lesen(schrift_ausschneiden(bild_bgr))
    speichern(bild_bgr, kandidaten[0][0] if kandidaten else '')
    treffer = abgleichen(kandidaten, VOC)
    raw_str = ', '.join(f'"{t}"' for t, _ in kandidaten[:3]) or '(nichts)'

    if not treffer:
        return jsonify({'started': False, 'raw': raw_str, 'error': 'Keine passende Form gefunden.'})

    top = treffer[:3]
    bester, sicher = top[0]
    zweiter = top[1][1] if len(top) > 1 else 0.0

    if sicher >= SCHWELLE and (sicher - zweiter) >= ABSTAND:
        ok, robot_reply = starte_runde(bester)
        return jsonify({
            'started': ok,
            'form': bester,
            'raw': raw_str,
            'robot': robot_reply,
            'error': None if ok else f'Roboter nicht bereit: {robot_reply}'
        })

    return jsonify({
        'started': False,
        'raw': raw_str,
        'candidates': [{'form': f, 'score': s} for f, s in top]
    })


@app.route('/start_word', methods=['POST'])
def start_word():
    form = request.get_json(force=True).get('form', '').strip().lower()
    if form not in shapes.SHAPES:
        return jsonify({'started': False, 'robot': 'Unbekannte Form'})
    ok, robot_reply = starte_runde(form)
    return jsonify({'started': ok, 'form': form, 'robot': robot_reply})


@app.route('/stop', methods=['POST'])
def stop_round():
    with STATE_LOCK:
        reply = sende_an_roboter('STOP')
        if reply == 'IDLE' or reply.startswith('OK'):
            GAME_STATE['mode'] = 'IDLE'
            GAME_STATE['target_form'] = None
            GAME_STATE['target_words'] = set()
    return jsonify({'robot': reply})


@app.route('/round_status')
def round_status():
    with STATE_LOCK:
        reply, _, gesture = sende_an_roboter('STATUS GESTE').partition('\t')
        if reply == 'IDLE':
            GAME_STATE['mode'] = 'IDLE'
            GAME_STATE['target_form'] = None
            GAME_STATE['target_words'] = set()
    return jsonify({'robot': reply, 'gesture': gesture})


@sock.route('/audio')
def audio_stream(ws):
    rate = int(request.args.get('rate', 16000))
    recognizer = vosk.KaldiRecognizer(VOSK_MODEL, rate)
    side = None
    audio_round = None
    print(f'Audio-WebSocket verbunden ({rate} Hz).')

    while True:
        data = ws.receive()
        if data is None:
            break
        if isinstance(data, str):
            if data in ('SEITE gruppe', 'SEITE links', 'SEITE rechts'):
                side = {'SEITE links': 'links', 'SEITE rechts': 'rechts'}.get(data)
                recognizer.Reset()
            continue

        with STATE_LOCK:
            round_id = GAME_STATE['round_id']
            aktiv = (GAME_STATE['mode'] == 'DRAWING')
            ziel_form = GAME_STATE['target_form']
            ziel_woerter = set(GAME_STATE['target_words'])

        if not aktiv:
            continue

        if audio_round != round_id:
            recognizer.Reset()
            audio_round = round_id
            last_partial = ''
        is_final = recognizer.AcceptWaveform(data)
        if is_final:
            text = json.loads(recognizer.Result()).get('text', '').strip()
        else:
            text = json.loads(recognizer.PartialResult()).get('partial', '').strip()

        correct = text_enthaelt_wort(text, ziel_woerter)
        listed_guess = is_final and any(normalisieren(w) in ALL_NORM_KEYWORDS for w in text.split())
        if not correct and not listed_guess:
            partial = '' if is_final else text
            if partial != last_partial:
                ws.send(json.dumps({'status': 'PARTIAL', 'partial': partial}))
                last_partial = partial
            continue

        last_partial = ''
        command = 'TRUE' if correct else 'FALSE'
        guess = normalisieren(text)
        if side:
            guess = f'@{side} {guess}'
        with STATE_LOCK:
            if GAME_STATE['mode'] != 'DRAWING' or GAME_STATE['round_id'] != round_id:
                continue
            reply = sende_an_roboter(f'{command} {guess}')
            if reply == 'IDLE' or (correct and reply.startswith('OK')):
                GAME_STATE['mode'] = 'IDLE'
                GAME_STATE['target_form'] = None
                GAME_STATE['target_words'] = set()
                recognizer.Reset()
        if reply == 'IDLE':
            ws.send(json.dumps({'status': 'ROBOT_IDLE'}))
        elif reply.startswith('OK'):
            ws.send(json.dumps({'status': command, 'word': text, 'target': ziel_form, 'robot': reply}))
        else:
            ws.send(json.dumps({'status': 'ERROR', 'robot': reply}))


def main():
    global VOC, ALL_NORM_KEYWORDS, LESER, VOSK_MODEL
    ap = argparse.ArgumentParser(description='PicassoBot: Web-Server (Karte + Sprache)')
    ap.add_argument('--vorbereiten', action='store_true', help='TrOCR-Modell herunterladen')
    ap.add_argument('--roboter', default=ROBOTER_IP)
    ap.add_argument('--port', type=int, default=ROBOTER_PORT)
    ap.add_argument('--web-port', type=int, default=5000)
    ap.add_argument('--lokal', action='store_true', help='Webinterface nur auf diesem Laptop über HTTP öffnen')
    ap.add_argument('--nicht-senden', action='store_true', help='Testmodus ohne Roboter')
    args = ap.parse_args()

    if args.vorbereiten:
        vorbereiten()
        return

    CONFIG['roboter'] = args.roboter
    CONFIG['port'] = args.port
    CONFIG['nicht_senden'] = args.nicht_senden

    VOC = vokabular()
    ALL_NORM_KEYWORDS = set(VOC.keys()) | {normalisieren(k) for k in EXTRA_KEYWORDS}

    print('Lade Vosk-Modell ...')
    VOSK_MODEL = vosk.Model(VOSK_ORDNER)
    LESER = Leser()

    host = '127.0.0.1' if args.lokal else '0.0.0.0'
    protokoll = 'http' if args.lokal else 'https'
    print(f'Im Browser öffnen: {protokoll}://localhost:{args.web_port}')
    app.run(host=host, port=args.web_port, ssl_context=None if args.lokal else 'adhoc', threaded=True)


if __name__ == '__main__':
    main()
