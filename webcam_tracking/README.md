# Personen- und Gesichtserkennung für den Roboterkopf

## Laptop

Im Projektordner `HRI` startet dieser Befehl die eingebaute Webcam mit der bereits eingerichteten Python-Umgebung.

```bash
webcam_tracking/.venv/bin/python -m webcam_tracking
```

Blau markiert erkannte Körper, ein grünes Kreuz das Gesicht des aktiven Spielers. Die Prozentzahl am blauen Rahmen ist der Score der Personenerkennung. Die Personen-ID verbindet das Gesicht mit seinen Werten rechts im Fenster. Dort siehst du die Scores für Gesicht, Altersspanne, Geschlechtslabel und Mimik. Mit **Q** oder **Esc** schließt du die Vorschau. Falls eine andere Webcam verwendet wird, wähle sie mit `--camera 1`.

Auf einem neuen Laptop legst du die Umgebung einmal an.

```bash
python3 -m venv webcam_tracking/.venv
webcam_tracking/.venv/bin/python -m pip install -r webcam_tracking/requirements.txt
```

Ein Foto kannst du ohne Kamera und ohne Fenster auswerten.

```bash
webcam_tracking/.venv/bin/python -m webcam_tracking --image foto.jpg --headless
```

## Spieler am Tisch auswählen

1. Wer mitspielen möchte, schaut in Richtung Kamera und hält eine offene Hand **etwa 1,2 Sekunden neben oder über dem Kopf**. Halte Gesicht und Hand im Bild. Bei engem Laptop-Ausschnitt kann auch ein verdeckter Ellbogen oder eine abgeschnittene Schulter ausgeglichen werden.
2. Ein gelber Kreis markiert eine erkannte Handfläche. Sobald sie einer Personen-ID als gehoben zugeordnet ist, wird der Kreis grün. Die Prozentzahl am Kreis ist der Modellwert der Handerkennung. **Hand halten** rechts beim Gesicht zeigt den zeitlichen Fortschritt, auch wenn die Geste allein an den Armgelenken erkannt wird.
3. Die erste bestätigte Meldung bekommt den ersten freien Spielerplatz. Sollen die Nummern einer bestimmten Reihenfolge entsprechen, melden sich die Spieler nacheinander. Alternativ drückst du **1** oder **2** und klickst auf das gewünschte Gesicht bzw. den zugehörigen Eintrag rechts.
4. Wechsle mit **1** oder **2** zum Spieler am Zug. Die gewählte Nummer bestimmt das Ziel für die Steuerung. Alle weiteren erkannten Gesichter erscheinen als **Gast**.
5. Mit **X** gibst du den gewählten Platz frei. Um ihn neu zu besetzen, klicke bei gewähltem Platz auf das neue Gesicht. Für mehr Mitspieler starte z. B. mit `--players 4`. Die Vorschau unterstützt ein bis neun Plätze.

Personen-ID und Spielernummer haben unterschiedliche Aufgaben. Die ID bezeichnet eine Person während dieser Kamerasitzung. Die Spielernummer vergibst du für die Partie. So kann Spieler 1 beispielsweise die ID 4 haben und seinen Platz am Tisch wechseln. Solange das Modul sein Gesicht nicht eindeutig zuordnet, bleibt sein Spielerplatz reserviert und das Ziel leer. Beim Start sind alle Spielerplätze frei.

Das Programm ordnet eine Hand bevorzugt über das sichtbare Handgelenk der Körperpose zu. Fehlt der Arm im Bild, kann es eine Hand auch über ihre Größe und Lage neben einem einzelnen Gesicht zuordnen. Kommen mehrere Personen dafür infrage, bleibt die Zuordnung offen. Die Gestenanmeldung belegt ausschließlich freie Plätze. Ein weiter gehaltener Arm löst die Anmeldung einmal aus. Nach manueller Freigabe senkt die Person den Arm für eine neue Meldung zunächst wieder ab. Mit `--no-gesture` schaltest du auf die reine Mausauswahl um. Bei `--image` ist die Anmeldung per Klick möglich.

Die Wiedererkennung verwendet lokal berechnete Gesichtsmerkmale. Der Körper-Tracker kann eine ID bei kurzer Verdeckung weiterführen. Eine Körperbox allein reicht für die Ausrichtung auf einen Spieler nicht aus. Sehr kleine, stark abgewandte oder einander ähnliche Gesichter können unklar bleiben. Zeigt die Vorschau dauerhaft eine falsche Zuordnung, wähle den Platz und weise bei guter Sicht das richtige Gesicht zu. Gesichtsmerkmale und Spielerzuordnung liegen im Arbeitsspeicher. Spieler bleiben bis zur Freigabe oder zum Programmende reserviert. Für Gäste verfällt das Profil nach 60 Sekunden ohne Beobachtung. Nach dem Neustart beginnt eine neue Sitzung.

## Raspberry Pi Camera

Kopiere den Ordner `webcam_tracking` einschließlich `models/` und `yolo26n.pt` auf den Pi. Lege die Python-Umgebung auf dem Pi neu an. Die folgenden Befehle gehen von einem 64-Bit-Raspberry-Pi-OS mit dem aktuellen Kamerastack aus. Führe sie im **Elternordner** von `webcam_tracking` aus. Die Option `--system-site-packages` macht die Kamerabindings des Betriebssystems in der Umgebung verfügbar. [Picamera2-Handbuch](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)

```bash
sudo apt install python3-picamera2 python3-venv
python3 -m venv --system-site-packages .venv-pi
.venv-pi/bin/python -m pip install -r webcam_tracking/requirements.txt
.venv-pi/bin/python -m webcam_tracking --picamera --headless
```

Mit `--headless` erscheint pro Kamerabild eine JSON-Zeile. Strg+C beendet das Programm. Für die Vorschau am Pi lasse `--headless` weg. Falls die Analyse auf deinem Pi zu langsam ist, kannst du mit `--no-attributes` die beiden Modelle für Alter und Geschlechtslabel abschalten. Person, Gesicht, Mimik und Zielposition werden weiterhin ausgewertet.

## Später an die Steuerung anschließen

`Vision.analyze(frame)` akzeptiert auch Bilder aus einer eigenen Quelle. Erwartet wird ein ungespiegeltes BGR-Bild als NumPy-Array mit drei uint8-Kanälen. Erzeuge pro Kamera einmal eine `Vision`-Instanz, damit die Modelle über alle Bilder geladen bleiben.

```python
from webcam_tracking.cameras import camera_frames
from webcam_tracking.vision import Vision

vision = Vision(attributes=False)
with camera_frames() as frames:  # Auf dem Pi: camera_frames(pi=True)
    for frame in frames:
        observation = vision.analyze(frame)
        # Alternativ zur Gestenanmeldung, nach einer Auswahl in deiner Bedienoberfläche:
        # vision.session.assign_player(1, angeklickte_personen_id)
        # vision.session.focus_player(1)
        # Die Auswahl gilt ab der nächsten Beobachtung.
        if observation.target is None:
            print("Kein Zielgesicht", "Person sichtbar:", observation.person_present)
            continue
        print(observation.target.dx, observation.target.dy)
```

| Feld | Bedeutung |
| --- | --- |
| `person_present` | Wahr, sobald ein Körper oder ein Gesicht erkannt wird. Eine Person mit verdecktem Gesicht kann also ebenfalls gemeldet werden. |
| `people`, `faces` | Körperboxen und Gesichter in Pixelkoordinaten des Originalbildes. Die Listen können unterschiedlich lang sein. |
| `faces[i].person_id`, `people[i].person_id` | Sitzungs-ID oder `None` bei unklarer Zuordnung. Bei eindeutiger Zuordnung haben Körper und Gesicht dieselbe ID. |
| `faces[i].signup_progress` | Haltefortschritt einer laufenden Gestenanmeldung zwischen 0 und 1, sonst `None`. |
| `palms` | Erkannte Handflächen mit Mittelpunkt und Handgelenk in Bildpixeln, `detection_score` zwischen 0 und 1, zugeordneter `person_id` oder `None` sowie dem Gestenstatus `raised`. |
| `players`, `active_slot` | Belegung der Spielerplätze und Nummer des aktiven Platzes. Jeder Platz enthält `slot`, `person_id` und `face_index`. Ein belegter Platz mit `face_index=None` wartet auf die Wiedererkennung. |
| `target` | Zielgesicht des aktiven Spielers mit `person_id`, `player_slot` und aktuellem Index in `faces`. Bei freiem Platz oder fehlendem Gesicht lautet der Wert `None` (JSON `null`). |
| `target.dx`, `target.dy` | Abweichung von der Bildmitte zwischen −1 und +1. Positive Werte bedeuten rechts bzw. unten. In der Mitte sind beide Werte null. |
| `timestamp` | Monotone Zeit in Sekunden zu Beginn der Bildanalyse. Damit kann eine Steuerung im selben System veraltete Ergebnisse erkennen. |

Die eigene Steuerung vergibt Plätze mit `vision.session.assign_player(slot, person_id)`, gibt sie mit `vision.session.assign_player(slot, None)` frei und wählt den aktiven Spieler mit `vision.session.focus_player(slot)`. Dieselbe Personen-ID kann nur einen Spielerplatz belegen. Über `Vision(player_count=4)` lässt sich die Anzahl einstellen. Die Gestenanmeldung funktioniert auch mit `--headless` und lässt sich in Python mit `Vision(gesture_signup=False)` abschalten. Für die bisherige freie Gesichtsnachführung gibt es `--free-target` bzw. `Vision(players_only=False)`. Sie greift nur, solange alle Plätze frei sind.

Die Zuordnung verwendet BoT-SORT für Körper und SFace für Gesichter. Neue Gesichtsmerkmale werden mit den Profilen der laufenden Sitzung verglichen. Eine Zuordnung erfordert ausreichende Ähnlichkeit und Abstand zu konkurrierenden Treffern. Alter, Geschlechtslabel und Mimik fließen dabei nicht ein. [OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

Für die Gestenanmeldung liefert YOLO26n-Pose Körperboxen und Gelenkpunkte. Zusätzlich erkennt das MediaPipe-Handflächenmodell aus dem OpenCV Zoo Hände direkt im Kamerabild. Beide Modelle liegen lokal in `models/`. [Ultralytics Pose Estimation](https://docs.ultralytics.com/tasks/pose/) · [YOLO-Modellgewichte](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [OpenCV-Handflächenmodell](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/palm_detection_mediapipe)

## Gesichtsausdruck und Schätzwerte

- `expression` enthält die im Bild am stärksten vertretene Ausdrucksklasse und ihren Softmax-Score. Das Modell unterscheidet Wut, Ekel, Angst, Freude, Neutral, Trauer und Staunen. Diese Labels beschreiben den sichtbaren Gesichtsausdruck. Das bisherige Feld `smile_detected` bleibt für Anwendungen verfügbar, die gezielt nach einem Lächelmuster suchen.
- `age_group` enthält eine Spanne um das geschätzte Alter. Das Modell wertet 81 Altersstufen bis 80 Jahre aus. Aus deren gewichteten Mittelwert bildet das Programm ein gerundetes Alter und zeigt einen Bereich von fünf Jahren auf jeder Seite, begrenzt auf 0 bis 80. Der Score ist die Summe der Modellwahrscheinlichkeiten innerhalb des angezeigten Bereichs. Angaben für Personen über 80 liegen außerhalb des Modellbereichs.
- `gender_estimate` enthält eines der vom Modell gelernten Labels `weiblich` oder `maennlich` und den zugehörigen Score.
- In der Vorschau bedeutet etwa `unklar (42%)`, dass ein Modell einen Wert geliefert hat, dieser aber unter der Anzeigeschwelle liegt. Die Schwelle beträgt 50 % für Alter und Mimik sowie 80 % für das Geschlechtslabel. Zwei Striche zeigen eine fehlende Auswertung an, etwa bei einem Gesicht unter 64 Pixeln Breite oder Höhe.
- In Python und JSON liegen Scores zwischen 0 und 1. `age_score` und `gender_score` sind auch dann auslesbar, wenn das zugehörige Label unter der Schwelle liegt und deshalb entfällt. `expression` enthält bei vorliegender Auswertung auch unter der Anzeigeschwelle den besten Kandidaten. Alle Scores sind unkalibrierte Modellwerte.

Die Bildanalyse läuft lokal. Personen werden mit YOLO, Gesichter mit YuNet erkannt. Die Mimik klassifiziert Progressive Teacher mit MobileFaceNet. Für das Alter verwendet das Modul das Cydral-Modell im ONNX-Format und richtet das Gesicht nach Augen und Nase aus. Das Geschlechtsmodell stammt von Gil Levi und Tal Hassner. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Mimikmodell](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) · [Altersmodell](https://github.com/mowshon/age-and-gender) · [Geschlechtsmodell](https://github.com/GilLevi/AgeGenderDeepLearning)
