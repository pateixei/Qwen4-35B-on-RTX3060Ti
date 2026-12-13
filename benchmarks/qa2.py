import json, re, sys, time, itertools, math
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from qa import run_code, last_num, ask

Q = []
def add(cat, prompt, check, ref=None): Q.append((cat, prompt, check, ref))
def num(n): return lambda t: last_num(t) == str(n)

# ---------- math / number theory / combinatorics (computed references) ----------
a1 = sum(1 for n in range(1, 1001) if n % 2 and n % 3 and n % 5)
add("math", "Quantos inteiros positivos de 1 a 1000 não são divisíveis por 2, nem por 3, nem por 5? Responda só com o número.", num(a1))
a2 = pow(7, 2025, 100)
add("math", "Quais são os dois últimos dígitos de 7^2025? Responda só com o número de dois dígitos.", lambda t: re.search(r'(?<!\d)%02d(?!\d)' % a2, t) is not None)
fib = [1, 1]
for _ in range(10): fib.append(fib[-1] + fib[-2])
a3 = fib[10]
add("math", "De quantas maneiras é possível cobrir um tabuleiro 2x10 com dominós 1x2 (sem sobreposição, cobrindo tudo)? Responda só com o número.", num(a3))
a4 = sum(d for d in range(1, 361) if 360 % d == 0)
add("math", "Qual a soma de todos os divisores positivos de 360? Responda só com o número.", num(a4))
a5 = next(n for n in range(1, 200) if math.factorial(n) % 10**12 == 0)
add("math", "Qual o menor inteiro positivo n tal que n! é divisível por 10^12? Responda só com o número.", num(a5))
a6 = math.comb(16, 8) // 9
add("math", "Quantos caminhos existem de (0,0) a (8,8) em uma grade, com passos unitários para a direita ou para cima, que nunca passam acima da reta y = x? Responda só com o número.", num(a6))
a7 = sum(1 for x in range(0, 11) for y in range(0, 11) for z in range(0, 11) if x + y + z == 20)
add("math", "Quantas soluções inteiras não negativas existem para x + y + z = 20 com x, y, z todos menores ou iguais a 10? Responda só com o número.", num(a7))
a9 = sum(1 for n in range(1000, 10000) if sum(map(int, str(n))) == 10)
add("math", "Quantos números de 4 dígitos (de 1000 a 9999) têm soma dos dígitos igual a 10? Responda só com o número.", num(a9))
a10 = sum((-1) ** k * math.factorial(6) // math.factorial(k) for k in range(7))
add("math", "Quantas permutações de 6 elementos não deixam nenhum elemento na sua posição original (desarranjos de 6)? Responda só com o número.", num(a10))
a11 = sum(map(int, str(2 ** 100)))
add("math", "Qual a soma dos dígitos de 2^100? Responda só com o número.", num(a11))
a12 = math.gcd(2 ** 48 - 1, 2 ** 36 - 1)
add("math", "Qual o máximo divisor comum de 2^48 - 1 e 2^36 - 1? Responda só com o número.", num(a12))
a13 = sum(1 for n in range(1, 100000) if n % 7 == 3 and n % 11 == 5)
add("math", "Quantos inteiros positivos menores que 100000 deixam resto 3 na divisão por 7 e resto 5 na divisão por 11? Responda só com o número.", num(a13))

# ---------- logic puzzles (brute-forced) ----------
add("logic", "Numa ilha, cavaleiros sempre dizem a verdade e patifes sempre mentem. A diz: 'B é um patife'. B diz: 'A e eu somos do mesmo tipo'. Quem é cavaleiro? Responda exatamente 'A', 'B', 'ambos' ou 'nenhum'.",
    lambda t: t.strip().strip('.*').lower() in ("a", "só a", "apenas a", "somente a"))
people = ["Ana", "Bruno", "Carla", "Davi", "Eva"]
sols = []
for perm in itertools.permutations(range(1, 6)):
    p = dict(zip(people, perm))
    if p["Ana"] != 1: continue
    if p["Bruno"] != p["Carla"] + 1: continue
    if abs(p["Davi"] - p["Ana"]) == 1: continue
    if not (min(p["Bruno"], p["Davi"]) < p["Eva"] < max(p["Bruno"], p["Davi"])): continue
    sols.append(p)
assert len(sols) >= 1
mid = {s_["Ana"] and [k for k, v in s_.items() if v == 3][0] for s_ in sols}
assert len(mid) == 1, sols
mid = mid.pop()
add("logic", "Cinco pessoas (Ana, Bruno, Carla, Davi, Eva) sentam em fila nas posições 1 a 5. Ana está na posição 1. Bruno está imediatamente à direita de Carla (posição de Bruno = posição de Carla + 1). Davi não senta ao lado de Ana. Eva está em algum ponto entre Bruno e Davi (em posição estritamente intermediária). Quem está na posição 3? Responda só com o nome.",
    lambda t: mid.lower() in t.lower() and sum(n.lower() in t.lower() for n in people) == 1)
from collections import deque
def jug():
    start = (0, 0); seen = {start: 0}; dq = deque([start])
    while dq:
        a, b = dq.popleft()
        if b == 4 or a == 4: return seen[(a, b)]
        nxt = {(3, b), (a, 5), (0, b), (a, 0)}
        t = min(a, 5 - b); nxt.add((a - t, b + t))
        t = min(b, 3 - a); nxt.add((a + t, b - t))
        for s_ in nxt:
            if s_ not in seen: seen[s_] = seen[(a, b)] + 1; dq.append(s_)
a_jug = jug()
add("logic", "Você tem um jarro de 3 litros e um de 5 litros, sem marcações, e água à vontade. Cada passo é: encher um jarro, esvaziar um jarro, ou despejar de um jarro em outro até esvaziar o origem ou encher o destino. Qual o número mínimo de passos para ter exatamente 4 litros em algum jarro? Responda só com o número.", num(a_jug))
add("logic", "Jogo das portas: há 100 portas, 1 tem um prêmio. Você escolhe uma porta; o apresentador, que sabe onde está o prêmio, abre 98 das outras portas vazias, deixando só a sua e mais uma fechada. Se você trocar de porta, qual a probabilidade de ganhar? Responda como fração.", lambda t: "99/100" in t.replace(" ", "") or re.search(r'frac\{99\}\{100\}', t.replace(" ", "")) is not None)
b23 = next(n for n in range(1, 366) if 1 - math.prod((365 - i) / 365 for i in range(n)) > 0.5)
add("logic", "Supondo 365 dias por ano e aniversários uniformemente distribuídos, qual o menor número de pessoas para que a probabilidade de duas ou mais fazerem aniversário no mesmo dia seja maior que 50%? Responda só com o número.", num(b23))
ang = abs(((3 * 30 + 40 * 0.5) - 40 * 6))
ang = min(ang, 360 - ang)
add("logic", "Qual o menor ângulo, em graus, entre os ponteiros de um relógio analógico às 3h40? Responda só com o número.", lambda t: last_num(t) in (str(int(ang)), str(ang)))

# ---------- harder code with tests ----------
C = lambda prompt, tests: add("code", prompt + " Apenas o código em um bloco Python.", lambda t, tests=tests: run_code(t, tests))
C("Escreva em Python a função length_of_lis(nums) que retorna o tamanho da maior subsequência estritamente crescente.",
  "assert length_of_lis([10,9,2,5,3,7,101,18])==4\nassert length_of_lis([0,1,0,3,2,3])==4\nassert length_of_lis([7,7,7])==1\nassert length_of_lis([])==0\nimport random\nrandom.seed(1)\nassert length_of_lis(random.sample(range(10**5), 3000))>0")
C("Escreva em Python a função edit_distance(a, b) (distância de Levenshtein com inserção, remoção e substituição).",
  "assert edit_distance('kitten','sitting')==3\nassert edit_distance('','abc')==3\nassert edit_distance('intention','execution')==5\nassert edit_distance('abc','abc')==0")
C("Escreva em Python a função eval_expr(s) que avalia uma expressão aritmética com inteiros, + - * /, parênteses, espaços e menos unário (ex.: '-3+5'), respeitando a precedência, e retorna float ou int; a divisão é real.",
  "ok=lambda a,b: abs(a-b)<1e-9\nassert ok(eval_expr('2+3*4'),14)\nassert ok(eval_expr('(1+2)*(3+4)'),21)\nassert ok(eval_expr('10/4'),2.5)\nassert ok(eval_expr('-3+5'),2)\nassert ok(eval_expr('2*(3+(4-1))*2'),24)\nassert ok(eval_expr(' 7 - 2 - 1 '),4)\nassert ok(eval_expr('-(2+3)*2'),-10)\nassert ok(eval_expr('8/2/2'),2)")
C("Escreva em Python a função coin_change(coins, amount) que retorna o menor número de moedas para formar amount, ou -1 se impossível.",
  "assert coin_change([1,2,5],11)==3\nassert coin_change([2],3)==-1\nassert coin_change([1],0)==0\nassert coin_change([186,419,83,408],6249)==20")
C("Escreva em Python a função n_queens(n) que retorna o número de soluções do problema das n rainhas.",
  "assert n_queens(1)==1\nassert n_queens(4)==2\nassert n_queens(6)==4\nassert n_queens(8)==92")
C("Escreva em Python a função word_break(s, words) que diz (bool) se s pode ser segmentada em palavras do dicionário words (reuso permitido).",
  "assert word_break('leetcode',['leet','code'])\nassert not word_break('catsandog',['cats','dog','sand','and','cat'])\nassert word_break('aaaaaaa',['aaaa','aaa'])\nassert not word_break('aaaaaab',['a','aa','aaa'])")
C("Escreva em Python a função max_product_subarray(nums) que retorna o maior produto de um subarray contíguo não vazio.",
  "assert max_product_subarray([2,3,-2,4])==6\nassert max_product_subarray([-2,0,-1])==0\nassert max_product_subarray([-2,3,-4])==24\nassert max_product_subarray([-3])==-3")
C("Escreva em Python a função spiral_order(matrix) que retorna os elementos de uma matriz (lista de listas, possivelmente não quadrada) em ordem espiral horária a partir do canto superior esquerdo.",
  "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]])==[1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([[1]])==[1]\nassert spiral_order([[1,2],[3,4]])==[1,2,4,3]\nassert spiral_order([[1],[2],[3]])==[1,2,3]")
C("Escreva em Python a classe LRUCache com __init__(self, capacity), get(self, key) (retorna -1 se ausente) e put(self, key, value), descartando o item menos recentemente usado quando exceder a capacidade; get e put contam como uso.",
  "c=LRUCache(2)\nc.put(1,1)\nc.put(2,2)\nassert c.get(1)==1\nc.put(3,3)\nassert c.get(2)==-1\nc.put(4,4)\nassert c.get(1)==-1\nassert c.get(3)==3\nassert c.get(4)==4\nc.put(3,30)\nassert c.get(3)==30")
C("Escreva em Python a função trap(height) que calcula quanta água de chuva fica retida entre barras de alturas dadas.",
  "assert trap([0,1,0,2,1,0,1,3,2,1,2,1])==6\nassert trap([4,2,0,3,2,5])==9\nassert trap([])==0\nassert trap([3,0,3])==3")

# ---------- reasoning traps ----------
add("reason", "Um exame detecta uma doença com sensibilidade de 99% e especificidade de 95%. A prevalência na população é 1%. Dado um resultado positivo, qual a probabilidade, em porcentagem, de a pessoa estar doente? Responda só com o número em porcentagem, com uma casa decimal.",
    lambda t: re.search(r'16[.,][67]|1/6|0[.,]16', t) is not None)
add("reason", "Um taco e uma bola custam juntos R$ 1,10. O taco custa R$ 1,00 a mais que a bola. Quantos centavos custa a bola? Responda só com o número.", num(5))
add("reason", "Vou de A até B a 60 km/h e volto de B até A a 40 km/h, pelo mesmo caminho. Qual a velocidade média da viagem inteira, em km/h? Responda só com o número.", num(48))
add("reason", "Ana faz um serviço sozinha em 6 dias e Bia faz o mesmo serviço sozinha em 12 dias. Trabalhando juntas, em quantos dias terminam? Responda só com o número.", num(4))
add("reason", "A idade de um pai é 4 vezes a do filho. Daqui a 20 anos, será o dobro da do filho. Qual a idade atual do pai? Responda só com o número.", num(40))
add("reason", "Qual o próximo número da sequência 2, 6, 12, 20, 30, ...? Responda só com o número.", num(42))
add("reason", "Em um torneio eliminatório simples (quem perde está fora) com 37 jogadores, quantas partidas são jogadas até haver um campeão? Responda só com o número.", num(36))

# ---------- constrained instructions ----------
def seven_no_e(t):
    s = t.strip().strip('"').rstrip('.!?')
    w = s.split()
    return len(w) == 7 and 'e' not in s.lower() and 'e' not in t.lower().replace("\n", "")
add("instr", "Write one sentence of exactly 7 words that contains no letter 'e' anywhere (uppercase or lowercase). Output only the sentence.", seven_no_e)
add("instr", "Responda SOMENTE com um array JSON contendo, em ordem, os quadrados dos 5 primeiros números primos. Sem texto adicional.",
    lambda t: (lambda m: m is not None and json.loads(m.group(0)) == [4, 9, 25, 49, 121])(re.search(r'\[.*\]', t, re.S)))
add("instr", "Ordene alfabeticamente e responda só com as palavras separadas por vírgula e espaço: manga, uva, caju, pera, abacate.", lambda t: t.strip().strip('.').lower() == "abacate, caju, manga, pera, uva")
add("instr", "Quantas vezes a letra 'r' aparece na palavra 'strawberry'? Responda só com o número.", num(3))

if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        for i, (cat, p, chk, ref) in enumerate(Q): pass
        print(len(Q), "questions;", [a1, a2, a3, a4, a5, a6, a7, a9, a10, a11, a12, a13, a_jug, b23, ang, mid])
        sys.exit(0)
    label, url, out = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    rows = []
    for i, (cat, prompt, check, ref) in enumerate(Q):
        try:
            text, u, dt, fr = ask(url, prompt, extra, 8000, 1500)
            ok = bool(check(text))
            rows.append(dict(i=i, cat=cat, ok=ok, tokens=u["completion_tokens"], secs=round(dt, 1), finish=fr, answer=text[-300:]))
        except Exception as e:
            rows.append(dict(i=i, cat=cat, ok=False, tokens=0, secs=0, finish="error:" + str(e)[:80], answer=""))
        print(label, i, cat, rows[-1]["ok"], rows[-1]["tokens"], rows[-1]["secs"], flush=True)
        json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
