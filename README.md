# Street Cleaning (CLIPP): zgjidhës determinist

Python, pa asnjë numër të rastit: e njëjta instancë jep të njëjtën zgjidhje në çdo ekzekutim, pavarësisht numrit të fijeve.

## Si ekzekutohet

```bash
python street_cleaning.py instances/ -o solutions          # krejt dosja
python street_cleaning.py instance.txt --effort 8 -v       # kërkim më i gjatë, me hapat e shfaqur
python street_cleaning.py --check instance.txt zgjidhja.txt
```

Ndërtimi (hapat 1–3) përdor vetëm Python standard (3.10+). Kërkimi (hapat 4–6) kërkon `pip install numba`.
Herën e parë numba kompajlon kodin (rreth gjysmë minute), pastaj e mban të gatshëm.

### Dita e garës

```bash
python street_cleaning.py instances/ -o gara --race 55
```

Shkruan menjëherë një zgjidhje për çdo instancë, pastaj i përmirëson me radhë ato që s'janë ende optimale të vërtetuara, deri sa
të mbarojë koha. Skedari në disk zëvendësohet vetëm nga një zgjidhje e kontrolluar dhe jo më e dobët. Mund të ndalet me Ctrl+C;
me të njëjtën dosje `-o` vazhdon aty ku ka mbetur. Koha cakton vetëm ku ndalet kërkimi, jo çka provohet: për rezultat krejtësisht
të përsëritshëm (buxhet fiks) përdoret komanda pa `--race`.

## Ideja

Rezultati ndahet sipas rrugëve:

    Score = (1 - α) + Σ δ(rruga, kapaciteti)
    δ = α·L/Lmax - (1-α)·(q - R)·L / (1000·Wmax)

Pra rëndësi ka vetëm **cila rrugë u pastrua nga cila klasë kamioni**. Nga kjo del tavani: secila rrugë e detyrueshme,
plus secila opsionale me δ > 0, e pastruar nga kamioni më i vogël që e mban. Asnjë algoritëm s'mund ta kalojë.
Kur zgjidhja e arrin tavanin, ajo është optimale e vërtetuar dhe programi ndalet (`OPTIMALE`).

| Hapi | Çka bëhet | Pjesa në skript | Teknika nga lënda |
|---|---|---|---|
| 1 | Detyrat, δ, tavani dhe kufiri me kohë totale C·T | Instanca, detyrat dhe kufiri | Knapsack i pjesshëm = relaksim linear (lig. 9–11) |
| 2 | Tur gjigant me fqinjin më të afërt, 8 variante | Ndërtimi i parë | Dijkstra, greedy |
| 3 | Turi pritet në rrugë ≤ T; prerja më e gjatë jep numrin minimal të kamionëve për atë tur | Ndërtimi i parë | Greedy me provë optimaliteti |
| 4 | LNS: prish një zonë, rindërtoje, prano ose kthe mbrapa | Bërthama LNS | Greedy, memoization me tabelë hash (lig. 4–7) |
| 5 | Popullatë planesh: kryqëzim rrugësh + LNS, disa "ishuj" | Popullata planesh | Bashkësi hash për ngjashmërinë |
| 6 | Për rrjete shumë të mëdha: nënprobleme me pak kamionë | Divide and conquer | Divide and conquer |

Krejt kodi është në `street_cleaning.py`; kolona "Skedari" tregon pjesën përkatëse brenda tij. Hapat 4–6 ekzekutohen vetëm kur hapi 3 s'e arrin tavanin.

### Pse prerja greedy është minimale për turin e dhënë

Distancat janë rrugë më të shkurta, pra vlen mosbarazimi i trekëndëshit: nëse një segment i turit futet në T, futet edhe
çdo nën-segment i tij. Prandaj zgjatja maksimale e secilit segment nuk e vonon kurrë fillimin e segmentit tjetër,
dhe numri i segmenteve del minimal (argumenti "greedy stays ahead").

### Si zëvendësohet rastësia

- Zona që prishet zgjidhet me hap fiks bashkë-të-thjeshtë me numrin e detyrave, prandaj vizitohen të gjitha.
- Madhësia, forma e prishjes dhe rregulla e rindërtimit ndërrohen me numërues ciklikë.
- Pranimi i një plani pak më të dobët bëhet me prag që zbret në zero (threshold accepting), jo me probabilitet.
- Rrugët e detyrueshme që mbeten jashtë marrin peshë gjithnjë e më të madhe, derisa zgjidhen.
- Ndalimi bëhet me numër iteracionesh, jo me orë.

### Çmimi i kohës

Nëse pas një ishulli të vlefshëm një kamion rri kot (nën 90% të T) ndërsa një tjetër është plot, koha nis të ketë çmim sipas
ngarkesës: `0.02 + 0.98·(t/T)^8`. Kështu punët e lehta kalojnë te kamioni i lirë dhe kamioni i rrallë (p.sh. L) mbetet për rrugët
që veç ai i bën. Te instanca g kjo e ngriti rezultatin nga 0.9549761292691884 në 0.9607622311992492. Kur asnjë kamion s'rri kot, rregulla s'ndizet.

## Kompleksiteti

| Pjesa | Koha | Hapësira |
|---|---|---|
| Dijkstra nga/te depoja | O(M log N) | O(N + M) |
| Turi gjigant | K kërkime lokale; në praktikë afër O(K log K), në rastin më të keq O(K·M log N) | O(N + M) |
| Prerja e turit | O(K) | O(K) |
| Matrica e distancave (vetëm për kërkimin) | O(N·M log N) | O(N²) |
| Një iteracion LNS | O(k'·r·n): k' ≤ 30 kandidatë, r kamionë të prekur, n detyra për kamion | O(K·C) |

K = detyra, C = kamionë.

## Lidhja me repo-n e grupit

Kopjo `street_cleaning.py` pranë `main.py` dhe shto:

```python
from street_cleaning import group_solve
ALGORITHMS["islands-lns"] = group_solve
```

pastaj `python main.py <instance.txt> --algorithm islands-lns`.

## Rezultatet

Të gjitha rezultatet më poshtë u pranuan nga validatori zyrtar (kodi C++ i organizatës CLIPP; për qytetet mbi 10,000 nyje
u hoqën vetëm kufijtë e madhësisë). Makina e testimit: 2 bërthama në 2.1 GHz.

**100 instancat e reja** (`solutions/test_100`): 100/100 valide dhe optimale të vërtetuara, shuma 48.160376234176695, 109 s gjithsej.

**10 qytetet "hardened"**: 10/10 optimale, 63 s gjithsej.

**Instancat ku koha vërtet kufizon** (`instances_hard/`, `solutions/hard/`). A–E janë ato origjinale, me T para përgjysmimit:

| Instanca | Score |
|---|---:|
| Gara CLIPP, C | 0.8215618408454708 |
| Gara CLIPP, O | 0.8053245115370671 |
| Gara CLIPP, E | 0.8470210038989273 |
| A | 0.9178796113613521 |
| B | 1.0 |
| C | 0.9572149516131075 |
| D | 0.9094969115226073 |
| E | 0.7924898480045476 |
| E hardened | 0.44477082070787766 |
| Presheva realistic | 0.9280299053679877 |
| Ulqini realistic | 0.916943743568637 |

Presheva u ekzekutua me `--effort 2`, Ulqini me `--effort 1 --threads 1` (15 min), tjerat me `--effort 8` (3 s deri 10 min).

**13 instancat e punimit "The Climate-Integrated Street Cleaning Problem"** (`instances_paper/`, `solutions/paper_13/`),
me `--effort 8`:

| Instanca | Score |
|---|---:|
| a | 0.7046322984864973 |
| b | 0.9677375207087805 |
| c | 0.8215618408454708 |
| d | e pamundur (provë) |
| e | 0.8470210038989273 |
| f | 0.8248050432896002 |
| g | 0.9607622311992492 |
| i | e pamundur (provë) |
| j | 0.8497562262043798 |
| k | 0.8474739192472983 |
| m | 0.8018498940485981 |
| n | 0.9472492291765129 |
| o | 0.8053245115370671 |

Për d dhe i zgjidhja valide s'ekziston: kamionëve që guxojnë t'i bëjnë rrugët e detyrueshme u mungon koha edhe në rastin ideal.

**Test qëndrueshmërie**: 10 nga 100 instancat, me 1 deri 4 kamionë më pak. 8/10 valide, që të 8-tat optimale.
Për dy të tjerat s'u gjet plan valid.

### Instancat e reja: flotë e përzier S/M/L dhe qytete shumë të mëdha

Validimi është bërë me validatorin zyrtar C++ (`CLIPP-Optimization-Competition/solution-validator`), me kufijtë e madhësisë
të hequr (nyje ≤ 10 000, rrugë ≤ 100 000, T ≤ 1 000 000, kamionë ≤ 100), sepse versioni origjinal i refuzon këto instanca
para se ta lexojë zgjidhjen. Të gjitha rregullat e tjera dhe formula e score-it janë kodi origjinal. Tabela e plotë:
`solutions/validimi_zyrtar.csv`.

| Dosja | Instanca | Nyje | Rrugë | Kamionë | T (s) | Statusi | Score | Kufiri |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `new_3` | BR-Brasilia | 20 816 | 27 615 | 47 | 40 000 | VALID | 1.0 | 1.0 |
| `new_3` | CN-Chongqing | 76 836 | 105 081 | 221 | 100 000 | VALID | 1.0 | 1.0 |
| `new_3` | VN-Hanoi | 114 001 | 140 174 | 106 | 80 000 | VALID | 1.0 | 1.0 |
| `new_3_full_T` | BR-Brasilia | 20 816 | 27 615 | 47 | 86 259 | VALID | 1.0 | 1.0 |
| `new_3_full_T` | CN-Chongqing | 76 836 | 105 081 | 221 | 211 014 | VALID | 1.0 | 1.0 |
| `new_3_full_T` | VN-Hanoi | 114 001 | 140 174 | 106 | 276 492 | VALID | 1.0 | 1.0 |
| `test_100` | DE-Dortmund | 54 353 | 60 904 | 44 | 166 467 | VALID | 0.4838277874515676 | 0.4838277874515641 |
| `test_100` | KR-Gimhae | 14 628 | 19 161 | 40 | 67 741 | VALID | 0.4813311027526447 | 0.4813311027526366 |
| `test_100` | ZA-Pretoria | 139 090 | 182 475 | 117 | 316 853 | VALID | 0.4834991092767631 | 0.48349910927691464 |

- `new_3` (instancat në `instances_new/`) dhe `new_3_full_T` (në `instances_new_full_T/`) janë të njëjtat qytete me kohë të
  ndryshme `T`. Me flotë të përzier S/M/L çdo rrugë pastrohet nga klasa që i përshtatet saktë, prandaj humbja e ujit është 0
  dhe score-i arrin maksimumin absolut 1.0 (Coverage = Efficiency = 1).
- Score dhe kufiri janë me të gjitha shifrat e `double`; dallimi në shifrën e 15-të te `test_100` vjen nga radha e mbledhjes, jo nga zgjidhja.
- Ekzekutimi i dytë i solverit i riprodhon zgjidhjet bit për bit (determinizëm). Koha: 1–37 s për instancë.

## Kufizimet

- Kur koha ose flota s'mjafton, zgjidhja është heuristike: e mirë, por pa provë optimaliteti.
- Nëse një rrugë e detyrueshme s'arrihet brenda T, instanca s'ka zgjidhje valide dhe programi e thotë.
- Kur kërkimi s'gjen plan valid, kjo s'është provë që s'ekziston. Provo `--effort` më të madh.
- Për rrjete me 10,000 nyje matrica e distancave zë rreth 0.8 GB; mbi këtë kufi përdoret hapi 6, i provuar vetëm në dy qytete me flotë të zvogëluar.
