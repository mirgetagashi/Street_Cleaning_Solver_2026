# Street Cleaning (CLIPP): zgjidhës determinist

Python, pa asnjë numër të rastit: e njëjta instancë jep të njëjtën zgjidhje në çdo ekzekutim, pavarësisht numrit të fijeve.

## Si ekzekutohet

```bash
python solve.py instances/ -o solutions          # krejt dosja
python solve.py instance.txt --effort 8 -v       # kërkim më i gjatë, me hapat e shfaqur
python solve.py --check instance.txt zgjidhja.txt
python -m unittest discover tests
```

Ndërtimi (hapat 1–3) përdor vetëm Python standard (3.10+). Kërkimi (hapat 4–6) kërkon `pip install numba`.
Herën e parë numba kompajlon kodin (rreth gjysmë minute), pastaj e mban të gatshëm.

### Dita e garës

```bash
python race.py instances/ -o gara --minutes 55
```

Shkruan menjëherë një zgjidhje për çdo instancë, pastaj i përmirëson me radhë ato që s'janë ende optimale të vërtetuara, deri sa
të mbarojë koha. Skedari në disk zëvendësohet vetëm nga një zgjidhje e kontrolluar dhe jo më e dobët. Mund të ndalet me Ctrl+C;
me të njëjtën dosje `-o` vazhdon aty ku ka mbetur. Koha cakton vetëm ku ndalet kërkimi, jo çka provohet: për rezultat krejtësisht
të përsëritshëm (buxhet fiks) përdoret `solve.py`.

### Krahasim me PyVRP 0.14.1

PyVRP u modelua me të njëjtin problem, 2 ekzekutime nga 180 s (1 fije), kundër zgjidhjeve tona të dorëzuara:

| Instanca | PyVRP, më e mira | Kjo zgjidhje |
|---|---:|---:|
| e | 0.8330 | 0.8470 |
| g | 0.9558 | 0.9608 |
| j | 0.8272 | 0.8498 |
| k | 0.8381 (1 ekzekutim) | 0.8475 |
| m | 0.7664 | 0.8018 |
| hard_E | 0.4434 | 0.4448 |
| syn_C | 0.9450 | 0.9572 |
| syn_D | 0.8877 | 0.9095 |

Koha e llogaritjes s'ishte e barabartë për të dy, prandaj tabela tregon cilësinë e zgjidhjeve, jo shpejtësinë.

## Ideja

Rezultati ndahet sipas rrugëve:

    Score = (1 - α) + Σ δ(rruga, kapaciteti)
    δ = α·L/Lmax - (1-α)·(q - R)·L / (1000·Wmax)

Pra rëndësi ka vetëm **cila rrugë u pastrua nga cila klasë kamioni**. Nga kjo del tavani: secila rrugë e detyrueshme,
plus secila opsionale me δ > 0, e pastruar nga kamioni më i vogël që e mban. Asnjë algoritëm s'mund ta kalojë.
Kur zgjidhja e arrin tavanin, ajo është optimale e vërtetuar dhe programi ndalet (`OPTIMALE`).

| Hapi | Çka bëhet | Skedari | Teknika nga lënda |
|---|---|---|---|
| 1 | Detyrat, δ, tavani dhe kufiri me kohë totale C·T | `model.py` | Knapsack i pjesshëm = relaksim linear (lig. 9–11) |
| 2 | Tur gjigant me fqinjin më të afërt, 8 variante | `construct.py` | Dijkstra, greedy |
| 3 | Turi pritet në rrugë ≤ T; prerja më e gjatë jep numrin minimal të kamionëve për atë tur | `construct.py` | Greedy me provë optimaliteti |
| 4 | LNS: prish një zonë, rindërtoje, prano ose kthe mbrapa | `kernel.py` | Greedy, memoization me tabelë hash (lig. 4–7) |
| 5 | Popullatë planesh: kryqëzim rrugësh + LNS, disa "ishuj" | `population.py` | Bashkësi hash për ngjashmërinë |
| 6 | Për rrjete shumë të mëdha: nënprobleme me pak kamionë | `divide.py` | Divide and conquer |

Hapat 4–6 ekzekutohen vetëm kur hapi 3 s'e arrin tavanin.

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
që veç ai i bën. Te instanca g kjo e ngriti rezultatin nga 0.9550 në 0.9608. Kur asnjë kamion s'rri kot, rregulla s'ndizet.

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

Kopjo dosjen `optimizer/` pranë `main.py` dhe shto:

```python
from optimizer import adapter as islands_lns
ALGORITHMS["islands-lns"] = islands_lns.solve
```

pastaj `python main.py <instance.txt> --algorithm islands-lns`.

## Rezultatet

Të gjitha rezultatet më poshtë u pranuan nga validatori zyrtar (kodi C++ i organizatës CLIPP; për qytetet mbi 10,000 nyje
u hoqën vetëm kufijtë e madhësisë). Makina e testimit: 2 bërthama në 2.1 GHz.

**100 instancat e reja** (`solutions/test_100`): 100/100 valide dhe optimale të vërtetuara, shuma 48.160376234, 109 s gjithsej.
Nga algoritmet e grupit, vetëm `dp-memo` e arrin tavanin në të 100-tat (677 s sipas CSV-së së dataset-it, makinë tjetër).

**10 qytetet "hardened"**: 10/10 optimale, 63 s gjithsej.

**Instancat ku koha vërtet kufizon** (`instances_hard/`, `solutions/hard/`). A–E janë ato origjinale, me T para përgjysmimit:

| Instanca | Ky zgjidhës | Më i miri i mëparshëm | Burimi i krahasimit |
|---|---:|---:|---|
| Gara CLIPP, C | 0.8216 | 0.822 | modeli ILP dhe ekipi i parë |
| Gara CLIPP, O | 0.8053 | 0.805 | modeli ILP dhe ekipi i parë |
| Gara CLIPP, E | **0.8470** | 0.802 | ekipi i parë |
| A | **0.9179** | 0.9096 | CP-SAT, 1 orë |
| B | 1.0000 | 1.0000 | docs/dynamic-programming.md |
| C | **0.9572** | 0.9056 | dp-memo-ls |
| D | **0.9095** | 0.8564 | docs/dynamic-programming.md |
| E | **0.7925** | 0.7161 | docs/dynamic-programming.md |
| E hardened | **0.4448** | 0.4403 | dp-memo-ls |
| Presheva realistic | **0.9280** | 0.9011 | dp-memo-ls |
| Ulqini realistic | **0.9169** | 0.7889 | dp-memo |

Presheva u ekzekutua me `--effort 2`, Ulqini me `--effort 1 --threads 1` (15 min), tjerat me `--effort 8` (3 s deri 10 min).

**13 instancat e punimit "The Climate-Integrated Street Cleaning Problem"** (`instances_paper/`, `solutions/paper_13/`),
me `--effort 8`, krahasuar me Tabelën 5 të punimit:

| Instanca | Ky zgjidhës | MILP | Heuristika më e mirë |
|---|---:|---:|---:|
| a | 0.7046 | 0.7046 | 0.6116 |
| b | 0.9677 | 0.9677 | 0.9393 |
| c | 0.8216 | 0.8216 | 0.8086 |
| d | e pamundur (provë) | N/A | N/A |
| e | **0.8470** | N/A | 0.6917 |
| f | **0.8248** | N/A | 0.7137 |
| g | 0.9608 | **0.9657** | 0.8885 |
| i | e pamundur (provë) | N/A | N/A |
| j | **0.8498** | N/A | N/A |
| k | **0.8475** | N/A | N/A |
| m | **0.8018** | N/A | 0.7042 |
| n | 0.9472 | 0.9472 | 0.9242 |
| o | 0.8053 | 0.8053 | 0.7879 |

Punimi i lë d, i, j, k si të pazgjidhura. Për j dhe k këtu ka zgjidhje valide. Për d dhe i, `prove_infeasible.py` vërteton
se zgjidhja valide s'ekziston: kamionëve që guxojnë t'i bëjnë rrugët e detyrueshme u mungon koha edhe në rastin ideal.

**Test qëndrueshmërie**: 10 nga 100 instancat, me 1 deri 4 kamionë më pak. Ky zgjidhës: 8/10 valide, që të 8-tat optimale.
`dp-memo` dhe `dp-memo-ls`: 4/10 valide. Dy instancat e mbetura s'i zgjidhi askush.

## Kufizimet

- Kur koha ose flota s'mjafton, zgjidhja është heuristike: e mirë, por pa provë optimaliteti.
- Nëse një rrugë e detyrueshme s'arrihet brenda T, instanca s'ka zgjidhje valide dhe programi e thotë.
- Kur kërkimi s'gjen plan valid, kjo s'është provë që s'ekziston. Provo `--effort` më të madh.
- Për rrjete me 10,000 nyje matrica e distancave zë rreth 0.8 GB; mbi këtë kufi përdoret hapi 6, i provuar vetëm në dy qytete me flotë të zvogëluar.
