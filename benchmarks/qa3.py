import json, sys, math, itertools
from functools import lru_cache
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from qa import last_num, ask
Q=[]
def add(p,a): Q.append((p+" Responda no final só com o número.", str(a)))
def v(n,p):
    t=0
    while n: n//=p; t+=n
    return t
add("Quantos zeros no final tem 1000! quando escrito na base 12?", min(v(1000,2)//2, v(1000,3)))
col=sum(1 for c in itertools.product(range(4),repeat=6) if all(c[i]!=c[(i+1)%6] for i in range(6)))
add("De quantas maneiras se pode colorir os 6 vértices de um hexágono (vértices rotulados) com 4 cores de modo que vértices vizinhos tenham cores diferentes?", col)
add("Quantas sequências binárias de comprimento 12 não contêm três 1s consecutivos?", sum('111' not in format(i,'012b') for i in range(4096)))
def nd(n): return sum(2 if d*d!=n else 1 for d in range(1,math.isqrt(n)+1) if n%d==0)
add("Qual o menor inteiro positivo com exatamente 36 divisores positivos?", next(n for n in range(1,100000) if nd(n)==36))
phi=lambda n: sum(math.gcd(i,n)==1 for i in range(1,n+1))
add("Qual a soma de todos os inteiros positivos n tais que a função totiente de Euler phi(n) é igual a 24?", sum(n for n in range(1,500) if phi(n)==24))
add("Quantas árvores geradoras tem o grafo bipartido completo K(4,5)?", 4**4*5**3)
def eflip(pat):
    return sum(2**k for k in range(1,len(pat)+1) if pat[:k]==pat[-k:])
add("Lançando uma moeda honesta repetidamente, qual o número esperado de lançamentos até aparecer pela primeira vez a sequência cara-coroa-cara-coroa?", eflip("HTHT"))
@lru_cache(None)
def dp(n,m): return 1 if n==0 else sum(dp(n-k,k-1) for k in range(1,min(n,m)+1))
add("De quantas maneiras o número 30 pode ser escrito como soma de inteiros positivos distintos (a ordem não importa)?", dp(30,30))
def cyc(p):
    seen=set();c=0
    for i in range(len(p)):
        if i not in seen:
            c+=1
            while i not in seen: seen.add(i); i=p[i]
    return c
add("Quantas permutações de 8 elementos têm exatamente 3 ciclos?", sum(cyc(p)==3 for p in itertools.permutations(range(8))))
e=3
e=pow(3,pow(3,27,100),1000)
assert pow(3,100,1000)==1
add("Quais são os três últimos dígitos de 3 elevado a (3 elevado a (3 elevado a 3))?", e)
add("Quantos pontos de coordenadas inteiras estão dentro ou sobre o círculo de raio 15 centrado na origem?", sum(x*x+y*y<=225 for x in range(-15,16) for y in range(-15,16)))
dom={}
@lru_cache(None)
def tile(col,mask,h,w):
    if col==w: return mask==0
    def fill(r,nm):
        if r==h: return tile(col+1,nm,h,w)
        if mask>>r&1: return fill(r+1,nm)
        t=fill(r+1,nm|1<<r)
        if r+1<h and not mask>>(r+1)&1: t+=fill(r+2,nm)
        return t
    return fill(0,0)
add("De quantas maneiras se pode cobrir um tabuleiro 4x6 com dominós 1x2?", tile(0,0,4,6))
add("Quantos inteiros de 1 a 100000 são livres de quadrados (não divisíveis por nenhum quadrado perfeito maior que 1)?", sum(all(n%(p*p) for p in range(2,math.isqrt(n)+1)) for n in range(1,100001)))
@lru_cache(None)
def jos(n,k): return 0 if n==1 else (jos(n-1,k)+k)%n
add("No problema de Josephus com 100 pessoas em círculo, numeradas de 1 a 100, contando a partir da pessoa 1 e eliminando cada sétima pessoa, qual o número da pessoa que sobra?", jos(100,7)+1)
if __name__=="__main__":
    if sys.argv[1]=="selftest": print(len(Q),[a for _,a in Q]); sys.exit()
    label,url,out=sys.argv[1:4]; rows=[]
    for i,(p,a) in enumerate(Q):
        try:
            text,u,dt,fr=ask(url,p,{},10000,1500)
            got=last_num(text.replace('\\,','').replace('{,}',''))
            rows.append(dict(i=i,cat="xhard",ok=got==a or got==a.zfill(3),tokens=u["completion_tokens"],secs=round(dt,1),finish=fr,answer=text[-300:]))
        except Exception as ex:
            rows.append(dict(i=i,cat="xhard",ok=False,tokens=0,secs=0,finish="error:"+str(ex)[:80],answer=""))
        print(label,i,rows[-1]["ok"],rows[-1]["tokens"],rows[-1]["secs"],flush=True)
        json.dump(rows,open(out,"w"),ensure_ascii=False,indent=1)
