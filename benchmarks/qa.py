import json, re, subprocess, sys, time, urllib.request, os, tempfile

def num_in(text, n):
    return re.search(r'(?<![\d.,])' + re.escape(str(n)) + r'(?![\d])', text.replace(',', '').replace('.', '') if n >= 1000 else text) is not None

def last_num(text):
    nums = re.findall(r'-?\d+(?:[.,]\d+)?', text)
    return nums[-1].replace(',', '.') if nums else None

def code_of(text):
    m = re.findall(r'```(?:python)?\n(.*?)```', text, re.S)
    return m[-1] if m else text

def run_code(text, tests):
    code = code_of(text) + "\n" + tests
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code)
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, timeout=10, cwd=d)
            return r.returncode == 0
        except Exception:
            return False

def final(text):
    return text.strip()

Q = []
def add(cat, prompt, check): Q.append((cat, prompt, check))

add("math", "Quanto é 17*23+48? Responda só com o número final.", lambda t: last_num(t) == "439")
add("math", "Um trem anda a 60 km/h por 2,5 horas e depois a 80 km/h por 1,5 hora. Qual a distância total em km? Responda só com o número.", lambda t: last_num(t) in ("270", "270.0"))
add("math", "Qual a soma dos inteiros de 1 a 100 que são divisíveis por 3 ou por 5? Responda só com o número.", lambda t: last_num(t) == "2418")
add("math", "De quantas maneiras distintas podemos arrumar as letras da palavra BANANA? Responda só com o número.", lambda t: last_num(t) == "60")
add("math", "Resolva para x: 3x + 7 = 2x - 5. Responda só com o valor de x.", lambda t: last_num(t) == "-12")
add("math", "Ao lançar dois dados honestos de 6 faces, qual a probabilidade de a soma ser 8? Responda como fração irredutível.", lambda t: re.search(r"5/36|frac\{5\}\{36\}", t.replace(" ", "")) is not None)
add("logic", "Alice é mais alta que Bob, Bob é mais alto que Carol, e Dave é mais baixo que Carol. Quem é a pessoa mais baixa? Responda só com o nome.", lambda t: "dave" in t.lower())
add("logic", "Um fazendeiro tem 17 ovelhas e todas, menos 9, morrem. Quantas sobram? Responda só com o número.", lambda t: last_num(t) == "9")
add("logic", "Se anteontem foi domingo, que dia da semana será amanhã? Responda só com o dia.", lambda t: re.search(r'quarta', t.lower()) is not None)
add("logic", "Em uma corrida você ultrapassa o corredor que está em segundo lugar. Em que posição você fica? Responda só com a posição.", lambda t: re.search(r'segund|2', t.lower()) is not None)
add("code", "Escreva em Python uma função is_palindrome(s) que ignora maiúsculas/minúsculas e caracteres não alfanuméricos. Apenas o código.",
    lambda t: run_code(t, "assert is_palindrome('A man, a plan, a canal: Panama')\nassert not is_palindrome('hello')\nassert is_palindrome('')\nassert is_palindrome('Ana')"))
add("code", "Escreva em Python uma função roman_to_int(s) que converte numeral romano em inteiro (ex.: 'MCMXCIV' -> 1994). Apenas o código.",
    lambda t: run_code(t, "assert roman_to_int('MCMXCIV')==1994\nassert roman_to_int('IX')==9\nassert roman_to_int('LVIII')==58"))
add("code", "Escreva em Python uma função merge_intervals(intervals) que recebe lista de [inicio, fim] e retorna a lista de intervalos mesclados e ordenada. Apenas o código.",
    lambda t: run_code(t, "r=merge_intervals([[1,3],[2,6],[8,10],[15,18]])\nassert [list(x) for x in r]==[[1,6],[8,10],[15,18]]\nassert [list(x) for x in merge_intervals([[1,4],[4,5]])]==[[1,5]]\nassert merge_intervals([])==[]"))
add("code", "Escreva em Python uma função two_sum(nums, target) que retorna uma tupla com os índices (i, j), i<j, de dois números que somam target. Apenas o código.",
    lambda t: run_code(t, "assert tuple(sorted(two_sum([2,7,11,15],9)))==(0,1)\nassert tuple(sorted(two_sum([3,2,4],6)))==(1,2)"))
add("code", "O que imprime este código Python? print(sum(i*i for i in range(5) if i%2==0)). Responda só com o valor.", lambda t: last_num(t) == "20")
add("know", "Qual a capital da Austrália? Responda só com o nome da cidade.", lambda t: "canberra" in t.lower())
add("know", "Qual o símbolo químico do tungstênio? Responda só com o símbolo.", lambda t: re.search(r'\bW\b', t) is not None)
add("know", "Qual o plural de 'cidadão'? Responda só com a palavra.", lambda t: "cidadãos" in t.lower())
add("know", "Traduza para o francês: 'The cat is on the table.' Apenas a tradução.", lambda t: "chat" in t.lower() and "table" in t.lower())
add("instr", "Liste exatamente 3 frutas, em minúsculas, separadas por vírgula, sem nenhum outro texto.", lambda t: re.fullmatch(r'\s*[a-zçãáéíóúâêô]+\s*,\s*[a-zçãáéíóúâêô]+\s*,\s*[a-zçãáéíóúâêô]+\s*\.?\s*', t.strip()) is not None)
def _json(t):
    m = re.search(r'\{.*\}', t, re.S)
    try:
        d = json.loads(m.group(0))
        return d == {"name": "Marta", "age": 34} and t.strip().startswith(("{", "```"))
    except Exception:
        return False
add("instr", 'Responda SOMENTE com um objeto JSON válido com as chaves "name" (string "Marta") e "age" (número 34), sem texto adicional.', _json)
add("instr", "Quantas letras tem a palavra 'paralelepípedo'? Responda só com o número.", lambda t: last_num(t) == "14")
add("reason", "Se 5 máquinas fazem 5 peças em 5 minutos, quantos minutos 100 máquinas levam para fazer 100 peças? Responda só com o número.", lambda t: last_num(t) == "5")
add("reason", "Um lago é coberto por vitórias-régias cuja área dobra todo dia. Se leva 48 dias para cobrir o lago inteiro, em que dia metade do lago estava coberta? Responda só com o número.", lambda t: last_num(t) == "47")

def ask(url, prompt, extra, max_tokens, timeout):
    body = {"model": "qwen4-35b-a3b-compact", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    body.update(extra)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    dt = time.time() - t0
    m = d["choices"][0]["message"]
    return m.get("content") or "", d["usage"], dt, d["choices"][0].get("finish_reason")

if __name__ == "__main__":
    label, url, out = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    rows = []
    for i, (cat, prompt, check) in enumerate(Q):
        try:
            text, u, dt, fr = ask(url, prompt, extra, 6000, 900)
            ok = bool(check(text))
            rows.append(dict(i=i, cat=cat, ok=ok, tokens=u["completion_tokens"], secs=round(dt, 1), finish=fr, answer=text[-300:]))
        except Exception as e:
            rows.append(dict(i=i, cat=cat, ok=False, tokens=0, secs=0, finish="error:" + str(e)[:80], answer=""))
        print(label, i, cat, rows[-1]["ok"], rows[-1]["tokens"], rows[-1]["secs"], flush=True)
        json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
