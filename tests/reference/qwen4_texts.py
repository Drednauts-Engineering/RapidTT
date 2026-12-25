"""The texts for which tests/reference/qwen4_answers.py computes the answers of Qwen4: eight short ones and a long one."""
from importlib import import_module
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
NAMES = 'english', 'japanese', 'chinese', 'python', 'mathematics', 'json', 'german and french', 'conversation', 'long'
TEXTS = ["""The canal that joins the two lakes was dug by hand between 1818 and 1825. More than three thousand labourers worked on it, most of them farmers who had lost their harvest to the cold summer of 1816, and they were paid in flour as often as in coin. The engineer, Margaret Ellery's father, had never built a lock before. He had read about them in a French handbook, and for the first one he made a wooden model that he kept filled with water in the kitchen until his wife asked him to choose between the model and dinner.

When the canal opened, the price of carrying a ton of grain from the northern shore to the harbour fell from ninety cents to eight. Within ten years the villages along the towpath had doubled in size. There were inns every six miles, because that was how far a tired horse would walk before it had to be changed, and each inn had a stable, a blacksmith and a small shop that sold rope, lamp oil and tobacco. The railway arrived in 1853 and followed almost the same route. Freight moved to the trains first, then the passengers, and by the end of the century only a few boats with coal and gravel were left. Today the towpath is a cycle route. Visitors can still see the old locks, and at the museum in the former toll house there is a wooden model, a little warped, which according to the label""",
         """明治の初め、横浜の港に近い坂の上に、小さな写真館があった。主人の佐吉は、もとは浮世絵の彫師だったが、外国人の居留地で初めて写真機を見て、その日のうちに彫刻刀を質に入れたという。硝子の板に薬を塗り、暗い箱の中で光を当てると、人の顔がそのまま残る。彼にはそれが、版木を何十枚も彫るよりずっと正直な仕事に思えた。

客の多くは、国へ帰る前に記念の一枚を望む船乗りや商人だった。当時の写真は、撮るのに十秒以上かかったので、客は首の後ろを鉄の支えで固定され、瞬きもこらえて座っていなければならない。だから、古い写真の人はみな少し怒ったような顔をしている。佐吉は、待っている間に客が笑いそうになると、必ず「もう一枚分の代金をいただきます」と言った。

やがて安い写真機が出回ると、町には写真館が増え、値段は三分の一になった。それでも佐吉の店に客が絶えなかったのは、出来上がった写真に彼の妻が手で色を付けたからである。着物の柄や唇の赤、庭の松の緑まで、細い筆で一枚ずつ塗っていく。この「横浜写真」は海を渡り、今でもヨーロッパの美術館に残っている。震災で店が焼けたあと、孫の一人が瓦礫の中から見つけたのは、""",
         """茶叶的种类很多，但它们大多来自同一种植物。绿茶、白茶、乌龙茶、红茶和黑茶之间的区别，主要在于采摘以后的加工方法，尤其是氧化的程度。绿茶在采摘后很快就用高温杀青，使叶子里的酶失去活性，所以茶汤清绿，保留了较多的鲜味。红茶则要经过萎凋、揉捻和充分的氧化，颜色变深，味道也更加醇厚。乌龙茶介于两者之间，制作工序最复杂，好的师傅要根据当天的温度和湿度随时调整。

泡茶的水温同样重要。一般来说，嫩芽做的绿茶适合用八十度左右的水，水太热会使茶汤发苦；而乌龙茶和黑茶需要用刚烧开的水，才能把香气完全激发出来。第一泡的时间不宜太长，以后每一泡可以适当延长。有些老茶客还会先用热水把茶壶和茶杯烫一遍，这样做既可以清洁茶具，又能避免冷的瓷器让水温下降得太快。

在福建和广东的一些地方，喝茶不仅是一种习惯，也是待客的礼节。客人来了，主人先不谈正事，而是坐下来慢慢地泡上一壶茶。杯子很小，一口就能喝完，主人会不停地为客人添茶。客人如果用手指在桌面上轻轻敲几下，意思就是""",
         """import heapq
from collections import defaultdict


class Graph:
    \"\"\"A directed graph with non-negative weights.\"\"\"

    def __init__(self):
        self.edges = defaultdict(list)

    def add_edge(self, source, target, weight):
        if weight < 0:
            raise ValueError(f"negative weight: {weight}")
        self.edges[source].append((target, weight))

    def shortest_paths(self, start):
        \"\"\"Return the distance from start to every node that can be reached, and the previous node on the way.\"\"\"
        distance = {start: 0}
        previous = {}
        queue = [(0, start)]
        while queue:
            d, node = heapq.heappop(queue)
            if d > distance[node]:
                continue  # an outdated entry
            for neighbour, weight in self.edges[node]:
                candidate = d + weight
                if candidate < distance.get(neighbour, float("inf")):
                    distance[neighbour] = candidate
                    previous[neighbour] = node
                    heapq.heappush(queue, (candidate, neighbour))
        return distance, previous

    def path(self, start, end):
        \"\"\"Return the nodes on the shortest path from start to end, or None if there is no path.\"\"\"
        distance, previous = self.shortest_paths(start)
        if end not in distance:
            return None
        nodes = [end]
        while nodes[-1] != start:
            nodes.append(previous[nodes[-1]])
        return nodes[::-1]


def test_path():
    graph = Graph()
    for source, target, weight in [("a", "b", 4), ("a", "c", 1), ("c", "b", 2), ("b", "d", 5)]:
        graph.add_edge(source, target, weight)
    assert graph.path("a", "d") == ["a", "c",""",
         """**Problem.** A fair coin is tossed until two heads appear in a row. What is the expected number of tosses?

**Solution.** Let $E$ be the expected number of tosses from the start, and let $H$ be the expected number of further tosses when the last toss was a head. From the start, one toss is made. With probability $\\frac12$ it is a tail and we are back at the start; with probability $\\frac12$ it is a head. Hence

$$E = 1 + \\tfrac12 E + \\tfrac12 H.$$

If the last toss was a head, one more toss either finishes the game or throws us back to the start:

$$H = 1 + \\tfrac12 \\cdot 0 + \\tfrac12 E.$$

Substituting the second equation into the first gives $E = 1 + \\tfrac12 E + \\tfrac12 + \\tfrac14 E$, so $\\tfrac14 E = \\tfrac32$ and therefore $E = 6$.

**Generalisation.** Let $E_n$ be the expected number of tosses until $n$ heads appear in a row. To get $n$ heads in a row we first need $n-1$ of them, which takes $E_{n-1}$ tosses on average. Then one more toss is made: with probability $\\frac12$ we are done, and with probability $\\frac12$ we have to start again. So $E_n = E_{n-1} + 1 + \\frac12 E_n$, that is, $E_n = 2E_{n-1} + 2$. With $E_0 = 0$ we obtain $E_1 = 2$, $E_2 = 6$, $E_3 = 14$, and in general $E_n =""",
         """{
  "station": {"id": "KX-0417", "name": "Harbour North", "location": {"lat": 57.7072, "lon": 11.9668}, "height_m": 12.5},
  "sensors": [
    {"type": "temperature", "unit": "celsius", "accuracy": 0.2},
    {"type": "humidity", "unit": "percent", "accuracy": 2.0},
    {"type": "wind", "unit": "m/s", "accuracy": 0.5}
  ],
  "readings": [
    {"time": "2026-11-03T06:00:00Z", "temperature": 6.4, "humidity": 81, "wind": {"speed": 7.2, "direction": "WSW"}},
    {"time": "2026-11-03T07:00:00Z", "temperature": 6.6, "humidity": 80, "wind": {"speed": 7.9, "direction": "WSW"}},
    {"time": "2026-11-03T08:00:00Z", "temperature": 7.1, "humidity": 78, "wind": {"speed": 8.4, "direction": "W"}},
    {"time": "2026-11-03T09:00:00Z", "temperature": 7.9, "humidity": 74, "wind": {"speed": 8.8, "direction": "W"}},
    {"time":""",
         """Der alte Uhrmacher in der Lindenstraße öffnete seinen Laden jeden Morgen um Punkt acht, obwohl seit Jahren kaum noch jemand eine Uhr zur Reparatur brachte. Auf der Werkbank lagen Zahnräder, Federn und winzige Schrauben, nach Größe geordnet, und an der Wand tickten siebzehn Pendeluhren, von denen keine zwei dieselbe Zeit anzeigten. Wenn man ihn danach fragte, sagte er, die Zeit sei ohnehin nur eine Verabredung. Im Winter kamen die Kinder aus der Schule herein, um sich aufzuwärmen, und er zeigte ihnen, wie man mit einer Pinzette ein Rad einsetzt, ohne den Atem anzuhalten.

Le marché du samedi commence avant l'aube. Les maraîchers arrivent les premiers, déchargent leurs cageots de salades, de poireaux et de pommes de terre, et boivent un café debout près de la fontaine. Vers huit heures, les allées se remplissent : on goûte un morceau de fromage, on discute du prix des cerises, on demande des nouvelles de la voisine. À midi, il ne reste presque plus rien sur les étals, et les vendeurs crient plus fort pour écouler les dernières tomates. Quand la place se vide enfin, les pigeons""",
         # Special tokens are recognised here.
         """<|im_start|>system
You are a helpful travel assistant. Answer briefly and ask when something is unclear.<|im_end|>
<|im_start|>user
I have three days in Lisbon in March with my mother, who can't walk far. What should we see?<|im_end|>
<|im_start|>assistant
<think>
The user wants a three-day plan for Lisbon in March. The mother has limited mobility, so I should avoid steep hills and long walks, and use trams, taxis and lifts. March can be rainy, so I should include indoor options.
</think>

Lisbon is hilly, so I would plan one area per day and use taxis in between:

- **Day 1, Belém:** flat and by the river. Jerónimos Monastery, the Coach Museum and custard tarts at Pastéis de Belém.
- **Day 2, Baixa and Chiado:** the lower town is level. Take the Santa Justa lift instead of the stairs, and have coffee at A Brasileira.
- **Day 3, Parque das Nações:** wide, flat promenades, the Oceanarium and a cable car along the water. It is also good in the rain.

Does your mother use a wheelchair, or is it mainly stairs and slopes that are difficult?<|im_end|>
<|im_start|>user
No wheelchair, just the slopes. Is tram 28 a good idea for her?<|im_end|>
<|im_start|>assistant
<think>
Tram 28 is"""]
LONG = 'README.md', 'docs/engine.md', 'docs/spec.md'
LONG_ROWS = 5000


def tokenizer(folder):
    """The one of the release. AutoTokenizer would ask for a package that only the servers need."""
    package = types.ModuleType('qwen4_release')
    package.__path__ = [str(folder)]
    sys.modules[package.__name__] = package
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True         # the release is only read
    try:
        return import_module(package.__name__+'.tokenization_qwen4').Qwen4Tokenizer.from_pretrained(folder)
    finally:
        sys.dont_write_bytecode = before


def texts(folder):
    """The tokens of all texts, by the tokenizer of the release in `folder`."""
    encode = tokenizer(folder).encode
    long = '\n\n'.join((ROOT/name).read_text() for name in LONG)
    return [encode(t) for t in TEXTS]+[encode(long)[:LONG_ROWS]]
