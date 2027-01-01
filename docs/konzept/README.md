# Konzept: mems-sim

mems-sim führt einen Parametersatz durch die ganze Kette: Layout, Masken, Prozess, FEM, Wandler, Sensor, Yield. Jedes Glied ist einzeln nutzbar und spricht Standardformate. Nach jeder Ausbaustufe gibt es ein fertiges Beispiel mit Notebooks.

**Stand:** Die Stufen 0 bis 7 sind gebaut, siehe [README](../../README.md) und [Notebooks](../../notebooks/README.md). Abweichungen vom ursprünglichen Plan stehen jeweils als Nachtrag dabei.

Inhalt: [Ausbaustufen](#1-ausbaustufen) · [Architektur](#2-architektur) · [Schnittstellen](#3-modular-und-offen-für-andere-tools) · [Elemente](#4-elementbibliothek) · [Prozess](#5-prozessmodell) · [FEM](#6-fem) · [Wandler](#7-wandler) · [Yield](#8-monte-carlo-yield-und-einflussstärken) · [Beispiele](#9-beispiel-designs) · [Lernmaterial](#10-notebooks-und-begleitbüchlein) · [Risiken](#11-risiken)

## 1. Ausbaustufen

![Ausbaustufen 0 bis 7](bilder/01_ausbaustufen.png)

| Stufe | Inhalt | Fertig, wenn |
|---|---|---|
| **0 Fundament** | Paket, CI, Doku-Gerüst, Datentypen, Materialdaten mit Quellen | Beispiel-Layout und Schichtplan lassen sich laden und speichern |
| **1 Durchstich** | erste Elemente, GDSII, extrudiertes 3D-Netz, statische FEM, Eigenmoden mit Eigenspannung | FEM trifft die Balkentheorie auf 1 %, auch unter Eigenspannung |
| **2 Prozess und Masken** | Abscheiden, Ätzen, Freiätzen, Kantenverlust, Design-Regeln, kompletter Maskensatz | Maskensatz öffnet fehlerfrei in KLayout, Querschnitte stimmen mit dem Schichtplan |
| **3 Elektrostatik** | Kapazität, Kammantrieb, Pull-in, Gasdämpfung, thermisches Rauschen, reduziertes Modell | Beschleunigungssensor: Empfindlichkeit, Bandbreite und Rauschen aus einem Parametersatz |
| **4 Toleranzen und Yield** | Verteilungen, Korrelation auf dem Wafer, Ersatzmodelle, Einflussstärken | Yield mit Vertrauensbereich und Rangliste der Ursachen |
| **5 Piezo-Effekte** | Piezowiderstände, Wheatstone-Brücke, gekoppelte Piezo-FEM, Platten | Drucksensor und AlN-Spiegel gegen veröffentlichte Werte geprüft |
| **5b Festigkeit und Stabilität** (Nachtrag) | Hauptspannungen, Vergleichsspannung, Festigkeitswerte mit Quellen, Bruchwahrscheinlichkeit, Knicken | Berstdruck einer Siliziummembran gegen veröffentlichte Messwerte geprüft, Sicherheitsabstand als Karte und als Größe im Yield |
| **6 Drehrate** | Coriolis-Kopplung, Modenabstand, Quadratur, Anisotropie | Quadratur aus Fertigungsfehlern gegen veröffentlichte Messwerte geprüft |
| **7 Ausbau** | große Auslenkung für beliebige Körper, Kontakt, Optimierung, weitere Designs, Büchlein | nach Bedarf einzeln |

Stufe 1 enthält schon eine kleine Streuungsrechnung. Der volle Umfang folgt in Stufe 4, sobald es mit dem Beschleunigungssensor ein Bauteil gibt, dessen Yield etwas aussagt. Stufe 5b kam auf Wunsch nachträglich dazu und baut auf den Platten aus Stufe 5 auf. Die Stufen 5 und 6 sind voneinander unabhängig und lassen sich tauschen.

## 2. Architektur

![Kette vom Design bis zum Yield](bilder/02_architektur.png)

So sieht der Aufruf heute aus:

```python
from mems_sim import devices, process

pdk = process.load("surface_poly")                 # Schichtplan, Regeln, Streuung
res = devices.FoldedBeamResonator(plate=(100, 90), length=150, width=2)

res.layout.write("resonator.gds", pdk.layermap)    # Maske
res.solid(pdk).write_step("resonator.step")        # Prozess: 3D-Geometrie
res.fem(pdk).modes(4)                              # Eigenfrequenzen mit Eigenspannung
```

Festlegungen:

- **Einheiten:** µm, µN, MPa, kg, s. Diese Einheiten passen ohne Umrechnungsfaktor zusammen.
- **Python ab 3.11**, weil das aktuelle scikit-fem 13.1 das verlangt.
- **Code, Docstrings und Notebooks auf Englisch**, wie in pyoptics.
- **Lizenz: BSD-3-Clause**, wie pyoptics.

## 3. Modular und offen für andere Tools

![Datentypen, Formate und Gegenstellen](bilder/10_schnittstellen.png)

Drei Regeln sichern das ab:

1. **Module kennen nur Datentypen, nicht einander.** Wer nur Masken braucht, installiert nur das Layout. Wer ein fertiges GDS hat, steigt beim Prozess ein.
2. **Löser sind austauschbar.** Eingebaut ist scikit-fem. Andere Löser wie CalculiX oder NGSolve hängen sich über dieselbe kleine Schnittstelle ein.
3. **Jedes Format hat einen Rundlauftest in der CI:** schreiben, mit dem fremden Tool lesen, vergleichen.

Schon ausprobiert: GDSII und OASIS aus gdstk liest KLayout maßhaltig. Ein Hexaedernetz übersteht den Weg über VTU, INP und MSH. 

Nachtrag zu den Stufen 0 bis 3: STEP (OpenCascade), die CalculiX-Eingabe und SPICE (ngspice) sind jetzt gebaut und haben Rundlauftests. Verilog-A und FMU bleiben geplant. Seit 0.8.0 entstehen aus Masken und Schichtaufbau auch Ersatzschaltbilder mit Parasiten (`circuit`).

| Aufgabe | Wahl | Lizenz laut PyPI | Rolle |
|---|---|---|---|
| Layout | [gdstk](https://pypi.org/project/gdstk/) | BSL-1.0 | Kern |
| FEM | [scikit-fem](https://pypi.org/project/scikit-fem/) | BSD | Kern, in pyoptics schon im Einsatz |
| Formate | [meshio](https://pypi.org/project/meshio/) | MIT | optional, letzte Version von Januar 2024 |
| CAD | [build123d](https://pypi.org/project/build123d/) | Apache-2.0 | optional |
| Sensitivität | [SALib](https://pypi.org/project/SALib/) | MIT | optional |
| Vernetzer | [Gmsh](https://pypi.org/project/gmsh/) | AGPLv3+ | nur optional |
| Design-Regeln | [KLayout](https://pypi.org/project/klayout/) | GPL-3.0+ | nur optional |
| Topografie | [ViennaPS](https://pypi.org/project/ViennaPS/) | GPL | nur optional |
| Zweiter Löser | [NGSolve](https://pypi.org/project/ngsolve/) | LGPL-2.1 | optional |

Der Kern bleibt damit frei von GPL und AGPL. Für rechtwinklige Strukturen genügt ein eigener Hexaeder-Vernetzer, runde Formen brauchen Gmsh oder NGSolve.

## 4. Elementbibliothek

![Zwölf Elemente in der Draufsicht](bilder/06_elemente.png)

Jedes Element liefert dreierlei: die **Polygone** je Maskenebene, eine **analytische Näherung** (zum Beispiel die Federsteifigkeit) und seine **Anschlusspunkte**. So lässt sich ein Sensor zusammenstecken und überschlagen, bevor die FEM läuft. Die Näherung dient zugleich als Test der FEM.

## 5. Prozessmodell

![Sechs Prozessschritte im Querschnitt](bilder/03_prozess.png)

Das Bild stammt aus einem kleinen Prozess-Emulator mit den typischen Schichtdicken des MUMPs-Prozesses. Die konforme Abscheidung über Kanten ist bereits geometrisch gerechnet.

- **Zwei generische Startprozesse:** Oberflächen-Mikromechanik mit Polysilizium und SOI mit Tiefenätzen. Piezo-Schichten kommen in Stufe 5 dazu.
- **Streuung gehört zum Prozess:** Schichtdicke, Linienbreite, Flankenwinkel, Eigenspannung und Justierfehler tragen je eine Verteilung, getrennt nach Los, Wafer und Chip.
- **Zahlenbasis:** Das [MUMPs-Handbuch, Rev. 6.0 (2001)](https://www2.seas.gwu.edu/~mems/ece215/reference/MUMPs.pdf) nennt für Poly1 1,85 bis 2,15 µm Dicke und 0 bis −20 MPa Eigenspannung. Für eine echte Fertigung gelten die aktuellen Regeln der Foundry.

## 6. FEM

![Maske, Eigenmoden und statische Verformung](bilder/04_fem.png)

Das ist eine echte Rechnung mit scikit-fem: 5121 Freiheitsgrade, unter zwei Sekunden auf vier Kernen. Die Eigenfrequenz in der Ebene liegt 0,1 % neben der Balkentheorie. Die Spitzenspannung an der Einspannung ist mit diesem groben Netz noch nicht auskonvergiert.

Eigenspannung muss von Anfang an mitgerechnet werden:

![Frequenz über Eigenspannung und Yield](bilder/05_yield.png)

Bei geraden, beidseitig eingespannten Balken senken −20 MPa die Frequenz von 39,8 auf 15,5 kHz. Im unteren Bild fällt der Yield dadurch auf 54 %. Die blaue Kurve steht für eine ideal spannungsfreie Aufhängung, der eine gefaltete Feder nahekommt.

> **Nachtrag aus Stufe 1:** Das Bild und die Probe setzen die volle Schichtspannung im Balken an. Ein schmaler, freigelegter Balken behält aber nur den Anteil (1 − ν), bei Polysilizium 78 %. Eine Platte zwischen den Balken erhöht ihn wieder, weil sie sich mit ausdehnt. Beides hebt sich bei diesem Beispiel fast auf, deshalb passte die einfache Rechnung. Das Paket rechnet beide Effekte richtig, geprüft gegen CalculiX.

### Festigkeit und Stabilität (Stufe 5b)

Die Frage lautet: Wie weit ist ein Bauteil vom Versagen entfernt, und an welcher Stelle?

| Baustein | Stand |
|---|---|
| Vergleichsspannung nach von Mises | vorhanden (`fem.von_mises`) |
| Knicken unter Eigenspannung | vorhanden (`ElasticModel.buckling`), geprüft gegen Euler und CalculiX |
| Hauptspannungen mit Richtung, als Karte und als Pfeile | gebaut (`strength.principal`) |
| Festigkeit in den Materialdaten: Streckgrenze für Metalle, Bruchfestigkeit für Silizium, Oxid, Nitrid und AlN, jeweils mit Quelle und Streuung | gebaut (`Material.strength`), sieben Werkstoffe |
| Sicherheitsabstand je Schicht, mit dem passenden Kriterium | gebaut (`strength.check`) |
| Bruchwahrscheinlichkeit nach Weibull, als Größe für `yields` | gebaut (`strength.failure_probability`) |
| Durchschlagen und Knicken unter Last, mit großer Auslenkung | für Platten gebaut (`Plate.large`), für beliebige Körper seit Stufe 7 (`nonlinear`) |

Das Kriterium hängt vom Werkstoff ab. Metalle fließen, dafür gilt die Vergleichsspannung nach von Mises und die Streckgrenze. Silizium, Oxid und Nitrid brechen bei Raumtemperatur spröde, dort zählt die größte Hauptspannung. Ihre Festigkeit streut stark und hängt von Oberfläche, Ätzung und Größe ab, deshalb gehört sie als Verteilung in die Yield-Rechnung und nicht als fester Grenzwert.

An scharfen Ecken wächst die berechnete Spannung mit jedem feineren Netz. Ausrundungen gehören deshalb in Layout und Netz, sonst ist ein Sicherheitsabstand dort ohne Aussage. Zur Kontrolle dienen Formeln: Biegespannung im Balken und in der Platte, Kerbfaktoren, Euler.

> **Nachtrag aus Stufe 5b:** Die Mechanik stimmt, die Festigkeitswerte sind die Schwachstelle.
>
> - **Rechnung:** Große Auslenkung trifft die Tabelle von Levy auf 0,6 %, das Beulen die Plattentheorie auf 0,1 %, die Spannung am Loch die Formel von Heywood auf 2 %.
> - **Größeneffekt:** Aus glatten Zugproben aus Siliziumkarbid folgt die Festigkeit von Proben mit Löchern, 11 und 7 % unter der Messung.
> - **Berstdruck:** Eine Membran von 5,5 mm × 19 µm hielt 7,8 bar mit runder und 3,2 bar mit scharfer Kante ([Ngo et al. 2008](https://warwick.ac.uk/fac/sci/eng/research/grouplist/sensorsanddevices/mbl/database/ieeesensors08/PDFs/Papers/402_6274.pdf)). Mit Literaturwerten aus Biegeversuchen ergeben sich nur 1,1 bar. Die Randdehnung passt zur Rechnung der Autoren, also liegt es an der Festigkeit: Sie gehört zur Oberfläche, nicht nur zum Werkstoff. Für einen zugesagten Berstdruck braucht es eigene Bruchversuche.
> - **Kein Grenzwert je Chip:** Die Bruchwahrscheinlichkeit wird über alle Chips gemittelt. Ein Grenzwert für einen einzelnen Chip hätte keine Aussage.

## 7. Wandler

![Elektrostatisch, piezoresistiv, piezoelektrisch, Pull-in](bilder/08_wandler.png)

Jeder Wandler bekommt zwei Modelle: eine schnelle Formel für Entwurf und Monte Carlo und eine Feldrechnung zur Kontrolle. Später passen thermische und resonante Wandler in dasselbe Schema.

> **Nachtrag aus Stufe 5:** Piezowiderstände, Brücke, Platten aus Schichtstapeln und gekoppelte Piezo-FEM sind gebaut (`piezoresistive`, `plates`, `piezo`).
>
> - **Drucksensor:** Die Randspannung trifft eine veröffentlichte Simulation (140 statt 138 MPa). Das Ausgangssignal des Motorola MPX100 liegt mit 43 mV unter dem Datenblatt (60 mV), ohne Dotierungsverlust mit 69 mV darüber. Die Dotierung ist die größte Unsicherheit.
> - **Abweichung vom Plan:** Die ursprünglich vorgesehene Druckreferenz (Tran et al. 2018, [PMC6069098](https://pmc.ncbi.nlm.nih.gov/articles/PMC6069098/)) passt nicht: 5,21 µm dort gegen 7,6 µm nach linearer Plattentheorie. Große Auslenkung erklärt nur etwa 10 % (Stufe 5b), der Rest ist offen. Deshalb dienen andere Veröffentlichungen als Vergleich.
> - **AlN-Spiegel:** Meinel et al. 2020 nennen die Maße von Aktoren und Federn nicht. Drei Maße sind an Design 1 angepasst, Design 2 folgt daraus mit höchstens 2 % Fehler in fünf Frequenzen. Der Aktor bewegt sich mit 40 statt gemessenen 29 nm/V zu stark, der Spiegelrand passt (10 gegen 10,6 nm/V).

> **Nachtrag aus Stufe 6:** Coriolis-Kopplung, Modenabstand, Quadratur und Rauschen sind gebaut (`gyro`), dazu ein entkoppelter Kreisel nach dem Vorbild der METU (`devices.Gyroscope`).
>
> - **Rauschen:** Mit den Massen der METU ergeben sich die veröffentlichten 1,71 °/h/√Hz bei einer Güte von 2260. Veröffentlicht ist „einige Tausend“.
> - **Quadratur, L-Federn:** 24 vermessene Sensoren zeigen 1210 °/s ([PMC9144994](https://pmc.ncbi.nlm.nih.gov/articles/PMC9144994/)). Das Modell gibt 730 bis 3600 °/s für 3 bis 15 kHz. Die Frequenz ist nicht veröffentlicht, deshalb ist nur die Größenordnung geprüft.
> - **Quadratur, gefaltete Federn:** METU nennt 438 °/s für 0,4 µm Breitenfehler, aber weder Länge noch Form der Federn. Im eigenen Entwurf sind es 2080 °/s bei ungleichen und 47 °/s bei gleich langen Schenkeln. Grund: Die Momente beider Balken heben sich am Umkehrpunkt nur bei gleicher Länge auf, und zwar unabhängig von der Breite.
> - **Anisotropie:** Ein um 1° verdrehter Kristall gibt 13 °/s (FEM).
> - **Offen:** schräge Seitenwände, Querkräfte der Antriebskämme, Elektroden zum Ausgleich der Quadratur, Stimmgabel aus zwei Massen.

## 8. Monte Carlo, Yield und Einflussstärken

Die Einflussstärken-Analyse wird ein Kernbaustein von Stufe 4. Sie beantwortet, welche Streuung den Yield kostet:

![Varianzanteile und Yield bei halbierter Streuung](bilder/09_einflussstaerken.png)

Beim geraden Balken verursacht die Eigenspannung 82 % der Varianz. Halbiert man ihre Streuung, steigt der Yield von 54 auf 76 %. Eine doppelt so genaue Lithografie brächte nur 57 %. Mit spannungsfreier Aufhängung dreht sich das Bild, dann zählt fast nur die Linienbreite.

Der Ablauf:

1. **Sensitivität:** Ableitung mal Streuung, aus wenigen FEM-Läufen.
2. **Ersatzmodell:** hier 15 Läufe, größter Fehler 0,15 % in der Frequenz.
3. **Monte Carlo** auf dem Ersatzmodell, hier mit 200 000 Chips.
4. **Einflussstärken:** Anteil jeder Größe an der Gesamtvarianz, mit Wechselwirkungen (Sobol-Indizes). Die Anteile können sich deshalb zu etwas mehr als 100 % addieren.
5. **Maßnahme:** Yield-Gewinn, wenn eine Streuung kleiner wird oder das Design sich ändert.

> **Nachtrag aus Stufe 4:** Der Ablauf ist so gebaut (`variation`, `surrogate`, `yields`). Dazu gekommen sind die Ebenen Los, Wafer und Chip: Chips eines Loses ähneln sich, deshalb stammt der Vertrauensbereich des Yields aus der Streuung zwischen den Losen. Die voreingestellte Aufteilung stützt sich auf eine veröffentlichte Messung an einem Oxidationsofen ([NIST/SEMATECH](https://itl.nist.gov/div898/handbook/ppc/section5/ppc514.htm)), der Rest ist angenommen. Korrelierte Größen zählen als eine Gruppe. Das Beispiel mit dem Beschleunigungssensor steht in Notebook [502 (yield of the accelerometer)](../../notebooks/502_yield_of_the_accelerometer.ipynb).

Zum Verfahren bei Bosch: Unter dem Namen „Einflussstärken-Analyse“ war keine öffentliche Beschreibung zu finden. Der Abschnitt deutet den Begriff als Varianzanteil je Parameter. Verwandt ist das [Bosch-Heft Nr. 5, Statistische Tolerierung](https://assets.bosch.com/media/global/bosch_group/purchasing_and_logistics/information_for_business_partners/downloads/quality_docs/general_regulations/bosch_publications/booklet-no05-statistische-tolerierung_de.pdf): Es beschreibt Empfindlichkeiten, die Addition der Varianzen, Monte Carlo und eine „Pareto-Analyse für Beitragsleister“.

Annahmen der Beispielrechnung: Linienbreite 2 ± 0,15 µm, Eigenspannung −10 ± 10 MPa, E-Modul 160 GPa ± 6 %, jeweils 3σ, normalverteilt und unabhängig. Nur die Spanne der Eigenspannung stammt aus dem Handbuch, die anderen Streuungen sind angenommen.

## 9. Beispiel-Designs

![Prinzipskizzen der vier Referenzdesigns](bilder/07_beispiele.png)

| Design | Quelle | Woran wir uns messen |
|---|---|---|
| Beschleunigung | [US 5,345,824](https://patents.google.com/patent/US5345824), Analog Devices; [MIT 6.777, Vorlesung 24](https://ocw.mit.edu/courses/6-777j-design-and-fabrication-of-microelectromechanical-devices-spring-2007/ac239b93c513076d77e12cb8b50d6b27_07lecture24.pdf) zum ADXL50 | 56 Zellen mit rund 0,1 pF im Patent; rund 5,6 N/m in der Vorlesung |
| Drehrate | [US 5,349,855](https://patents.google.com/patent/US5349855), Draper; [Tatar et al. 2012](https://users.metu.edu.tr/tayfuna/papers/akin_j36_JMEMS_gyro.pdf) | Quadratur bis etwa 450 °/s bei 0,4 µm Unterschied der Federbreiten |
| Druck | [Tran et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6069098) | Membran 2900 µm breit, 16 µm dick, 0 bis 5 kPa; Vergleich mit deren Simulation |
| Spiegel, piezoelektrisch | [Meinel et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7698969) | Kippmode gemessen 14 066 Hz, dort simuliert 14 139 Hz |
| Spiegel, elektrostatisch | [US 5,061,049](https://patents.google.com/patent/US5061049), DMD | 12,5 µm Spiegel, Torsionsbalken 4,6 × 1,8 µm |

Google Patents führt die drei Patente als abgelaufen, was keine Rechtsauskunft ist. Patente nennen selten alle Maße. Fehlende Werte werden im Notebook als Annahme gekennzeichnet.

Der Mikrospiegel verbindet beide Projekte: mems-sim liefert die Verformung, pyoptics daraus die Wellenfront und den Scan.

## 10. Notebooks und Begleitbüchlein

Das Muster von pyoptics wird übernommen: dreistellige Nummern in Lesereihenfolge, `toc.json` und `names.json`, ein erzeugter Index, Doku mit Sphinx und Tests gegen analytische Ergebnisse.

| Teil | Thema | Beispiele | Stufe |
|---|---|---|---|
| 0 | Einstieg | Einheiten, Skalierung, Materialien | 0 |
| 1 | Mechanik | Balken, Federn, Eigenmoden, Eigenspannung | 1 |
| 2 | Prozess und Masken | Schichtplan, Ätzen, Design-Regeln, Teststrukturen | 2 |
| 3 | Wandler | Kammantrieb, Pull-in, Dämpfung, Piezo-Effekte | 3, 5 |
| 4 | Streuung | Monte Carlo, Einflussstärken, Yield | 4 |
| 5 | Bauteile | Beschleunigung, Druck, Spiegel, Drehrate | 3 bis 7 |

Jedes Notebook beginnt mit einem Bild des Bauteils und zeigt das Ergebnis als Abbildung, wo möglich mit Reglern für die Parameter.

Das **Begleitbüchlein** lohnt sich nach Stufe 4, wenn ein Sensor vollständig durchgerechnet ist. Es erzählt dann dieses eine Bauteil von der Idee bis zum Yield und nutzt die Abbildungen der Notebooks.

> **Nachtrag aus Stufe 7:** Das [Büchlein](../booklet.md) ist da. Es folgt dem kapazitiven Beschleunigungssensor auf elf Seiten und ist wie die Notebooks auf Englisch. Die Abbildungen zieht `scripts/make_booklet.py` direkt aus den Notebooks.
>
> **Nachtrag aus 0.11.0:** Daraus ist ein Lehrbuch zum Selbststudium geworden, [*A Guided Tour of MEMS and MEMS Design*](../_static/mems-book.pdf) mit [Lösungen](../_static/mems-book-solutions.pdf), nach dem Vorbild von *A Guided Tour of Modern Optics*. Der Quelltext liegt in [`book/`](../../book/README.md). Das kurze Büchlein bleibt als Einstieg auf der Webseite.
>
> **Große Auslenkung und Kontakt** (`nonlinear`): beliebige Körper, auch mit Eigenspannung und Elektroden. Geprüft gegen die Elastica (0,6 %), veröffentlichte Pull-in-Spannungen (1,2 %), die Balkentheorie mit Anschlag (2 %) und die Formeln von Qiu, Lang und Slocum für bistabile Balken (3 % bei der größten Kraft, 12 % bei der Haltekraft). Wände sind eben, starr und reibungsfrei.
>
> **Optimierung:** Die Suche `study.optimize()` nimmt mit `study.Robust` auch Yield, Abstand zu den Grenzen oder Streuung als Ziel.
>
> **Neue Designs:** bistabiler Balken, elektrostatischer Schalter, Resonator mit ausgeglichener Linienbreite nach US 6,744,174. Ein Mikrofon stand ebenfalls zur Wahl, schied aber aus: Die veröffentlichten Messwerte passen nicht zu den veröffentlichten Maßen.
>
> **Korrektur am Balkenmodell:** Gelochte Platten verlieren jetzt Masse, wenn die Linien schmaler werden. Vorher blieb die Platte wie gezeichnet.

## 11. Risiken

| Risiko | Umgang |
|---|---|
| Dünne Schichten machen 3D-Netze groß | quadratische Elemente, Balken- und Plattenmodelle, Ersatzmodelle für Monte Carlo |
| Gekoppelte Piezo-FEM ist noch nicht erprobt | kleiner Machbarkeitstest zu Beginn von Stufe 5 |
| Streuungsdaten echter Prozesse sind selten öffentlich | generische Prozesse, Annahmen sichtbar, eigene Daten per Datei |
| Gasdämpfung ist schwer genau vorherzusagen | Formeln mit Gültigkeitsbereich, Güte auch als Messwert einsetzbar |
| Umfang wächst zu schnell | jede Stufe endet mit einem fertigen Beispiel |

## Abbildungen neu erzeugen

```bash
cd docs/konzept
pip install numpy scipy scikit-fem gdstk matplotlib
python probe.py          # FEM-Läufe, etwa eine Minute
python abbildungen.py    # schreibt bilder/
```
