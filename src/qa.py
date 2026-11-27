import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
UMBRAL=-1.0

def build_qa(path):
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering
    docs=pd.read_csv(path,dtype=str).fillna('').reset_index(drop=True)
    vec=TfidfVectorizer(ngram_range=(1,2),strip_accents='unicode',lowercase=True)
    M=vec.fit_transform(docs.texto)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    nombre='deepset/xlm-roberta-base-squad2'
    tok=AutoTokenizer.from_pretrained(nombre,use_fast=True)
    mdl=AutoModelForQuestionAnswering.from_pretrained(nombre).to(device).eval()
    def recuperar(q,k=3):
        sims=cosine_similarity(vec.transform([q]),M)[0]
        return [(int(i),float(sims[i])) for i in np.argsort(-sims,kind='stable')[:k] if sims[i]>0]

    def lector(q,contexto,max_resp=30):
        enc=tok(q,contexto,return_tensors='pt',truncation='only_second',max_length=384,return_offsets_mapping=True)
        offs=enc.pop('offset_mapping')[0].tolist(); seq=enc.sequence_ids(0)
        with torch.inference_mode():
            o=mdl(**{k:v.to(device) for k,v in enc.items()})
        s=o.start_logits[0].cpu().numpy(); e=o.end_logits[0].cpu().numpy()
        nulo=float(s[0]+e[0]); ids=[i for i,x in enumerate(seq) if x==1 and offs[i][1]>offs[i][0]]
        if not ids: return '',-float('inf'),nulo
        mejor,i,j=max((float(s[i]+e[j]),i,j) for i in ids for j in ids if i<=j<i+max_resp)
        a,b=offs[i][0],offs[j][1]; resp=contexto[a:b].strip()
        # Extender un tramo numérico a su unidad porcentual contigua, si existe en el documento.
        if re.fullmatch(r'\d+(?:[.,]\d+)?',resp):
            unidad=re.match(r'\s*%',contexto[b:])
            if unidad: resp=contexto[a:b+unidad.end()].strip()
        return resp,mejor,nulo

    @lru_cache(maxsize=512)
    def candidatos_qa(q):
        result=[]
        for i,sim in recuperar(q):
            d=docs.iloc[i]; resp,mejor,nulo=lector(q,d.texto)
            result.append(dict(fuente=d.doc_id,respuesta=resp,sim=sim,margen=mejor-nulo,dif=nulo-mejor))
        return result

    def preguntar(q,umbral=UMBRAL):
        candidatos=candidatos_qa(str(q))
        if not candidatos: return dict(respuesta='',fuente='',margen=float('-inf'),dif=float('inf'),abstencion=True,top3=[],sim=0.)
        best=max(candidatos,key=lambda d:d['margen'])
        abst=best['dif']>umbral or not best['respuesta']
        return {**best,'respuesta':'' if abst else best['respuesta'],'abstencion':abst,
                'top3':[d['fuente'] for d in candidatos]}


    return preguntar
