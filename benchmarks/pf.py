import json,random,urllib.request,time
words="relatorio sistema cliente projeto equipe prazo custo servidor dados analise reuniao contrato entrega teste versao".split()
for n,seeds in ((260,(11,12,13)),(1850,(21,22))):
    for s in seeds:
        random.seed(s)
        lines=[f"Registro {s}-{i}: "+" ".join(random.choice(words) for _ in range(18))+"." for i in range(n)]
        lines.insert(len(lines)//10,"Nota importante: o codigo secreto do cofre azul e 74913.")
        # the seed goes first so that no prompt reuses the conversation cache
        body={"model":"x","temperature":0,"max_tokens":1500,"messages":[{"role":"user","content":f"Documento {s}.\n"+"\n".join(lines)+"\n\nQual e o codigo secreto do cofre azul? Responda so com o numero."}]}
        t=time.time()
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900))
        tm=r.get("timings",{})
        print(r["usage"]["prompt_tokens"],"cache",tm.get("cache_n"),"prefill_s",round(tm.get("prompt_ms",0)/1000,1),"prefill_tok/s",round(tm.get("prompt_per_second",0)),"total_s",round(time.time()-t,1),"ok","74913" in r["choices"][0]["message"]["content"])
