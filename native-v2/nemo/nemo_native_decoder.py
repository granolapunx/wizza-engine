"""Standalone Wizza NemoChonk decoder. Run from the wizza-engine root."""
from pathlib import Path
import ctypes as c,sys,struct,os,time,math,json
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'server'))
import wizza_nemo as pack
here=Path(__file__).resolve().parent
def tokenizer(header,fields):
    def strings(key):
        _,start,end=fields["tokenizer.ggml."+key]
        p=start+12
        while p<end:
            n=struct.unpack_from("<Q",header,p)[0]
            p+=8
            yield header[p:p+n].decode("utf8")
            p+=n
    vocab={v:i for i,v in enumerate(strings("tokens"))}
    merges=[tuple(s.split(' ',1)) for s in strings('merges')]
    pat=r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    # Byte-level BPE, using the vocabulary and merge order in the target GGUF.
    # The embedded Wizza Python already ships regex and numpy.
    import regex
    split=regex.compile(pat)
    bytechars=list(range(33,127))+list(range(161,173))+list(range(174,256))
    alphabet={b:chr(b) for b in bytechars}
    for j,b in enumerate(i for i in range(256) if i not in alphabet):
        alphabet[b]=chr(256+j)
    reverse={v:k for k,v in alphabet.items()}
    ranks={p:i for i,p in enumerate(merges)}
    chars=list(vocab)
    if len(chars)!=262144:raise ValueError('Invalid Nemo vocabulary')
    class BPE:
        def encode(self,text):
            result=[]
            for part in split.finditer(text):
                w=''.join(alphabet[i] for i in part.group().encode())
                if w in vocab and vocab[w]>=1000:
                    result.append(vocab[w])
                    continue
                seq=list(w)
                while len(seq)>1:
                    pair=min(zip(seq,seq[1:]),key=lambda p:ranks.get(p,1<<31))
                    if pair not in ranks:break
                    cur=[];i=0
                    while i<len(seq):
                        if seq[i]==pair[0] and i+1<len(seq) and seq[i+1]==pair[1]:
                            cur.append(pair[0]+pair[1]);i+=2
                        else:cur.append(seq[i]);i+=1
                    seq=cur
                result.extend(vocab[s] for s in seq)
            return result
        def piece(self,i):
            if i<1000:return chars[i].encode()
            return bytes(reverse[b] for b in chars[i])
        def decode(self,ids):
            return b''.join(self.piece(i) for i in ids).decode('utf8','replace')
    return BPE(),vocab
def validate(parts,draft=False):
    layouts=json.loads((here/'layout.json').read_bytes())
    expected={}
    for spec,layers in layouts[int(draft)].items():
        k,dims=spec.split()
        for i in layers:
            expected[k.replace('blk.',f'blk.{i}.')]=list(map(int,dims.split(',')))
    for _,weights in parts:
        for k,w in weights.items():
            shape=w['shape'][:]
            while len(shape)>1 and shape[-1]==1:shape.pop()
            if expected.pop(k,None)!=shape:
                raise ValueError(f'Unexpected tensor or size {k} {shape}')
            if '_mix.weight' in k and w['type']!=1:
                raise ValueError('HC mixing requires FP16')
            if (len(shape)==1 or 'conv1d' in k or 'conv_base' in k) and w['type'] not in (0,1,30):
                raise ValueError(f'Unsupported norm or convolution {k}')
    if expected:raise ValueError('Missing '+next(iter(expected)))

def verify_architecture(header,fields):
    # This graph is specialized for the Nano HC3 / latent-MoE checkpoint.
    # Reject a different routing or recurrent equation even if shapes match.
    expected={
        'attention.head_count':16, 'attention.key_length':256, 'attention.value_length':256,
        'attention.layer_norm_rms_epsilon':1e-5, 'attention.layer_norm_epsilon':1e-6,
        'expert_weights_scale':3.16, 'expert_weights_norm':True, 'expert_gating_func':2,
        'moe_latent_size':768, 'hyper_connection.count':3, 'attention.indexer.top_k':2048,
        'attention.indexer.head_count':4, 'attention.indexer.key_length':128,
        'ssm.conv_kernel':4, 'ssm.group_count':24, 'ssm.state_size':128,
        'ssm.time_step_rank':24, 'ssm.inner_size':1536, 'vocab_size':262144,
    }
    for name,value in expected.items():
        key='nemochonk.'+name
        if key not in fields:continue
        ty,offset,_=fields[key]
        if ty not in (0,1,2,3,4,5,6,7,10,11,12):
            raise ValueError('Invalid GGUF field '+key)
        got=struct.unpack_from('<'+'BbHhIif?xxQqd'[ty],header,offset)[0]
        if not math.isclose(got,value,rel_tol=1e-6):
            raise ValueError('Incompatible Nemo graph field '+key)
    bias=fields.get('nemochonk.router_bias_space')
    if bias and header[bias[1]+8:bias[2]]!=b'score':
        raise ValueError('Unsupported Nemo router bias space')


def pack_offsets(folder,parts):
    """Read verified absolute shard offsets. No expert payload lives in the pack."""
    import hashlib
    meta=json.loads((folder/'wizza_pack_meta.json').read_bytes())
    raw=(folder/'experts.ncidx').read_bytes()
    rows=struct.Struct('<IIIIQQ')
    if (len(raw)!=40+56*rows.size or raw[:8]!=b'WZNCIDX1' or
            raw[8:40].hex()!=meta['directory_sha256'] or
            hashlib.sha256(raw).hexdigest()!=meta['index_sha256']['experts.ncidx']):
        raise ValueError('Invalid expert directory')
    pointers={}
    for layer,down,shard,kind,offset,stride in rows.iter_unpack(raw[40:]):
        if down>1 or shard>=len(parts):raise ValueError('Invalid expert shard')
        side='down' if down else 'up'
        name=f'blk.{layer}.ffn_{side}_exps.weight'
        tensor=parts[shard][1].get(name)
        if (name in pointers or not tensor or tensor['type']!=kind or tensor['bytes']!=512*stride
                or tensor['offset']!=offset or stride%16):
            raise ValueError('Stale Auto Pack entry '+name)
        pointers[name]=offset
    return pointers

def _prepare_row(logits,history,penalty,freq,presence,k):
    # Each verifier row belongs to just one thread. Only the caller samples.
    if history:
        last,counts=np.unique(history,return_counts=True)
        v=logits[last]
        logits[last]=np.where(v>0,v/penalty,v*penalty)-freq*counts-presence
    if 0<k<len(logits):
        return np.argpartition(logits,-k)[-k:]

def _worker_budget(width):
    cores=getattr(os,'process_cpu_count',os.cpu_count)() or 1
    limit=min(3,max(0,cores-1),max(0,width-1))
    override=os.getenv('WIZZA_NEMO_CPU_WORKERS','auto')
    return min(limit,int(override)) if override in ('0','1','2','3') else limit

class Decoder:
    def __init__(self,target,context=131072,draft=None):
        self.context=context
        self.target=Path(target).resolve()
        folder=pack.pack_folder(self.target,root)
        pack.ensure_pack(self.target,folder)
        a,t,h,info=pack.scan(self.target)
        verify_architecture(h,info['metadata'])
        self.draft=draft
        parts=[]
        identity=pack.target_id(self.target,catalog=parts)
        validate(parts)
        experts=pack_offsets(folder,parts)
        if not 1<=context<=min(a['nemochonk.context_length'],1048576):
            raise ValueError('Context outside the GGUF range')
        drafts=[]
        if draft:
            if draft=='pack':
                file=root/pack.COMPACT
                if not file.is_file():file=root/pack.BUILTIN
            else:file=Path(draft).resolve()
            pack.verify(file,identity, draft=='pack')
            meta,weights,_,_=pack.scan(file)
            if context>meta['dflash.context_length']:raise ValueError('Draft context too short')
            drafts=[(file,weights)]
            validate(drafts,True)
        if os.name=='nt':
            status=(c.c_ulonglong*8)()
            status[0]=c.sizeof(status)
            if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):
                pinned=sum(w['bytes'] for _,ws in parts for k,w in ws.items() if '_exps.weight' in k or k=='token_embd.weight')
                if pinned+(1<<30)>status[2]:
                    raise MemoryError('Not enough physical RAM for pinned Nemo experts')
        self.t,self.v=tokenizer(h,info["metadata"])
        self.lib=L=c.CDLL(str(root/pack.NATIVE))
        ptr=c.c_void_p
        L.nc_open.restype=ptr
        L.nc_error.restype=c.c_char_p
        L.nc_add.argtypes=[ptr,c.c_char_p,c.c_int,c.c_int,c.c_int,ptr,c.c_size_t,c.c_int]
        L.nc_cache.argtypes=[ptr]
        L.nc_cache.restype=c.c_size_t
        L.nc_logits.argtypes=[ptr,ptr]
        L.nc_plan.argtypes=[ptr,c.c_int,c.c_size_t,c.c_int]
        L.nc_propose.argtypes=[ptr,c.c_int,ptr,c.c_int]
        L.nc_predict.argtypes=L.nc_propose.argtypes
        self.confidence=False
        self.window=self.current_window=2
        self.windows=[0]*4
        self.adaptive=False
        L.nc_draft.argtypes=[ptr,c.c_int,ptr]
        L.nc_init.argtypes=[ptr,c.c_int]
        L.nc_run.argtypes=[ptr,c.c_int,c.c_int]
        L.nc_reset.argtypes=[ptr]
        for fn in (L.nc_width, L.nc_slots):
            fn.argtypes=[ptr]
        L.nc_stats.argtypes=[ptr,ptr]
        L.nc_batch.argtypes=[ptr,ptr,c.c_int,c.c_int,ptr,ptr]
        L.nc_commit.argtypes=[ptr,c.c_int]
        L.nc_close.argtypes=[ptr]
        L.nc_close.restype=None
        minimum=sum(w['bytes']//512*10 for _,ws in parts for name,w in ws.items() if '_exps.weight' in name)
        offsets={r[0]:int(r[-1]) for line in (folder/'index.txt').read_text().splitlines()[1:] if (r:=line.split())}
        dense=np.memmap(folder/'dense.bin',mode='r',dtype='u1')
        self.workers=None
        self.worker_count=0
        self.wait_policy='spin' if os.getenv('WIZZA_NEMO_WAIT')=='spin' else 'block'
        self.p=L.nc_open()
        start=time.perf_counter()
        try:
            L.nc_wait_policy.argtypes=[ptr,c.c_int]
            self.check(L.nc_wait_policy(self.p,int(self.wait_policy=='block')))
            self.check(L.nc_plan(self.p,context,minimum,int(bool(draft))))
            for prefix,files in [('',parts),('d.',drafts)]:
                for file,ws in files:
                    src=np.memmap(file,mode='r',dtype='u1')
                    for name,w in ws.items():
                        n,m=(w['shape']+[1])[:2]
                        offset=-1 if prefix else offsets.get(name,-1)
                        b,ty=w['bytes'],w['type']
                        if '_exps.weight' in name:
                            buf,idx=src,experts[name]
                        else:
                            buf,idx=(dense,offset) if offset>=0 else (src,w['offset'])
                        if idx<0 or idx+b>buf.size:raise ValueError('Invalid offset '+name)
                        addr=buf.ctypes.data+idx
                        if (math.prod(w['shape'])==n or 'conv1d' in name or 'conv_base' in name) and ty in (1,30):
                            raw=buf[idx:idx+b]
                            tmp=raw.view('f2').astype('f4') if ty==1 else (raw.view('u2').astype('u4')<<16).view('f4')
                            addr,b,ty=tmp.ctypes.data,tmp.nbytes,0
                        self.check(L.nc_add(self.p,(prefix+name).encode(),ty,n,m,addr,b,int('_exps.weight' in name)))
            self.check(L.nc_init(self.p,context))
            self.width=L.nc_width(self.p)
            if draft:self.worker_count=_worker_budget(self.width)
            self.slots=L.nc_slots(self.p)
            self.spare_slots=self.spare_bytes=0
            self._spare=getattr(L,'nc_spare',None)
            if self._spare:
                self._spare.argtypes=[ptr,c.POINTER(c.c_size_t)]
                self._spare.restype=c.c_int
                self._refresh_spares()
            self.hits=self.lookups=self.prefilled=self.accepted=self.offered=0
            self.prefill_batches=self.verify_batches=0
        except BaseException:
            self.close()
            raise
        print('loaded in',round(time.perf_counter()-start,2),'s',file=sys.stderr,flush=True)
    def _refresh_spares(self):
        # Read the native cursor only from the inference thread, never the UI.
        if self._spare:
            size=c.c_size_t()
            self.spare_slots=self._spare(self.p,c.byref(size))
            self.spare_bytes=size.value
    def check(self,r):
        if r<0:raise RuntimeError(self.lib.nc_error().decode())
        return r
    def close(self):
        if self.workers is not None:
            self.workers.shutdown(wait=True)
            self.workers=None
        if self.p:self.lib.nc_close(self.p);self.p=None
    def encode(self,text,effort='low',tools=None):
        messages=[dict(role='user',content=text)] if isinstance(text,str) else list(text)
        if effort not in ('low','high','max'):raise ValueError('Unknown reasoning effort')
        ids=[1]
        encode=self.t.encode
        first=True
        pending={}
        for i,m in enumerate(messages):
            role=m['role']
            value=m.get('content') or ''
            if not isinstance(value,str):raise ValueError('Expected text messages')
            tokens=encode(value)
            if role=='system':
                ids.extend([17,*tokens,18])
            elif role=='user':
                if first:
                    if tools:
                        spec=[]
                        for tool in tools:
                            fn=tool['function']
                            spec.append(dict(type='function',function=dict(name=fn['name'],
                                description=fn.get('description') or '',parameters=fn.get('parameters') or {})))
                        ids.extend([5,*encode(json.dumps(spec,ensure_ascii=False)),6])
                    settings=json.dumps(dict(reasoning_effort=effort))
                    ids.extend([self.v['[MODEL_SETTINGS]'],*encode(settings),self.v['[/MODEL_SETTINGS]']])
                    first=False
                if i==0 or messages[i-1]['role']!='user':ids.append(3)
                elif tokens:ids.extend(encode('\n\n'))
                ids.extend(tokens)
                if i+1==len(messages) or messages[i+1]['role']!='user':ids.append(4)
            elif role=='assistant':
                ids.extend(tokens)
                pending={}
                for j,call in enumerate(m.get('tool_calls') or []):
                    fn=call['function']
                    args=fn.get('arguments') or {}
                    if not isinstance(args,str):args=json.dumps(args,ensure_ascii=False)
                    ids.extend([9,*encode(fn['name']),self.v['[ARGS]'],*encode(args)])
                    pending[call.get('id')]=j
                if not m.get('prefix'):ids.append(2)
            elif role=='tool':
                if i and messages[i-1]['role']=='tool':continue
                group=[]
                for result in messages[i:]:
                    if result['role']!='tool':break
                    group.append(result)
                for result in sorted(group,key=lambda r:pending.get(r.get('tool_call_id'),len(pending))):
                    ids.extend([7,*encode(result['content']),8])
            else:raise ValueError('Unsupported role '+str(role))
        return ids
    def tokens(self,ids,params=None,limit=None,cancel=None):
        if len(ids)>=self.context:raise ValueError('No generation space in context')
        params={k:v for k,v in (params or {}).items() if v is not None}
        temp=float(params.get('temperature',0))
        k=int(params.get('top_k',0))
        p=float(params.get('top_p',1))
        minimum=float(params.get('min_p',0))
        penalty=float(params.get('repeat_penalty',1))
        if penalty<=0:raise ValueError('repeat_penalty must be positive')
        freq=float(params.get('frequency_penalty',0))
        presence=float(params.get('presence_penalty',0))
        seed=params.get('seed')
        rng=np.random.default_rng(seed if seed is not None and int(seed)>=0 else None)
        sampled=(temp>0 and k!=1) or penalty!=1 or freq or presence
        penalties=freq or presence or penalty!=1
        repeat_n=int(params.get('repeat_last_n',64)) if penalties else 64
        jobs={}
        parallel=self.worker_count and temp>0 and 1<k<262144 and repeat_n>0
        logits=np.empty(262144,dtype='f4')
        width=self.width
        batch_logits=np.empty((4,262144),dtype='f4') if sampled and self.draft else None
        proposed=(c.c_int*3)()
        winners=(c.c_int*4)()
        counters=(c.c_int*2)()
        def refresh():
            self.check(self.lib.nc_stats(self.p,counters))
            self.hits,self.lookups=counters
            self._refresh_spares()
        self.accepted=self.offered=self.prefilled=self.hits=self.lookups=0
        self.prefill_batches=self.verify_batches=0
        pending=[]
        out=[]
        self.check(self.lib.nc_reset(self.p))
        start=time.perf_counter()
        self.ttft=0.
        self.finish='length'
        j=0
        while j<len(ids):
            if cancel and cancel.is_set():
                self.finish='cancelled'
                return
            # Leave the final prompt token for the LM head. Never cross
            # the sparse-attention transition inside a captured graph.
            if width>1 and j+width<len(ids) and not j<2048<j+width:
                batch=(c.c_int*width)(*ids[j:j+width])
                self.check(self.lib.nc_batch(self.p,batch,width,0,None,None))
                self.prefill_batches+=1
                j+=width
            else:
                tok=self.check(self.lib.nc_run(self.p,ids[j],int(j==len(ids)-1)))
                j+=1
            self.prefilled=j
            if j%32==0:refresh()
        refresh()
        verifying=False
        window=self.current_window=self.window
        blocks=matches=offered=0
        self.windows=[0]*4
        cursor=0
        while True:
            if cancel and cancel.is_set():
                self.finish='cancelled'
                break
            if verifying:
                tok=winners[cursor]
                if sampled:logits=batch_logits[cursor]
            if sampled:
                if not verifying:
                    self.check(self.lib.nc_logits(self.p,logits.ctypes.data))
                if verifying and cursor in jobs:
                    top=jobs.pop(cursor).result()
                else:
                    history=out[-repeat_n:] if penalties else None
                    top=_prepare_row(logits,history,penalty,freq,presence,k if temp>0 and k!=1 else 0)
                if temp<=0 or k==1:tok=int(logits.argmax())
                else:
                    if top is None:top=np.arange(len(logits))
                    if p<1:top=top[np.argsort(-logits[top])]
                    a=np.exp((logits[top].astype(float)-float(logits[top].max()))/temp)
                    if p<1:a[(a.cumsum()-a)>=max(1e-8,p)*a.sum()]=0
                    if minimum>0:a[a<min(1,minimum)]=0
                    tok=int(rng.choice(top,p=a/a.sum()))
            if not out:self.ttft=time.perf_counter()-start
            if verifying:
                match=cursor<count and proposed[cursor]==tok
                if match:self.accepted+=1
                cursor+=1
                # A mismatch commits only the inputs preceding it. A fully
                # matched block also supplies one ordinary target bonus token.
                if not match:
                    self.check(self.lib.nc_commit(self.p,cursor))
                    verifying=False
                    if self.adaptive and not self.confidence and count==window:
                        # Count only complete, unshortened blocks. Do not include
                        # network wait time or mutate the target sampler.
                        blocks+=1
                        matches+=cursor-1
                        offered+=count
                        if blocks==16:
                            ratio=matches/offered
                            if window>1 and ratio < (.35 if window==2 else .52):
                                window-=1
                            elif window<3 and ratio > (.60 if window==1 else .80):
                                window+=1
                            self.current_window=window
                            blocks=matches=offered=0
            elif pending:
                if pending.pop(0)==tok:self.accepted+=1
                else:pending.clear()
            if tok==2:
                self.finish='stop'
                break
            out.append(tok)
            if len(out)%16==0:refresh()
            yield tok
            if len(ids)+len(out)>=self.context or (limit is not None and len(out)>=limit):break
            if verifying:continue
            pos=len(ids)+len(out)-1
            if self.draft and not pending:
                room=min(2048 if pos<2048 else self.context,self.context)-pos
                if limit is not None:room=min(room,limit-len(out))
                if room<2:
                    tok=self.check(self.lib.nc_run(self.p,tok,1))
                    continue
                propose=self.lib.nc_predict if self.confidence else self.lib.nc_propose
                count=self.check(propose(self.p,tok,proposed,min(window,room-1)))
                if self.confidence:self.current_window=count
                self.windows[count]+=1
                if not count:
                    tok=self.check(self.lib.nc_run(self.p,tok,1))
                    continue
                self.offered+=count
                rows=count+1
                if (width>=rows and pos+rows<=self.context and not pos<2048<pos+rows
                        and (limit is None or limit-len(out)>=rows)):
                    inputs=(c.c_int*4)(tok,*proposed)
                    # A rejected prefix may leave unused CPU work. Finish it
                    # before reusing the same batch logits buffer.
                    for job in jobs.values():
                        if not job.cancel():job.result()
                    jobs.clear()
                    self.check(self.lib.nc_batch(self.p,inputs,rows,1,winners,
                                                 batch_logits.ctypes.data if sampled else None))
                    if parallel:
                        if self.workers is None:
                            from concurrent.futures import ThreadPoolExecutor
                            self.workers=ThreadPoolExecutor(self.worker_count,thread_name_prefix='nemo-topk')
                        # Row i can only be used after all i preceding draft
                        # tokens matched. Do not advance RNG on rejected rows.
                        for i in range(1,rows):
                            history=(out[-repeat_n:]+proposed[:i])[-repeat_n:] if penalties else None
                            jobs[i]=self.workers.submit(_prepare_row,batch_logits[i],history,penalty,freq,presence,k)
                    self.verify_batches+=1
                    verifying=True
                    cursor=0
                    continue
                pending=list(proposed[:count])
            tok=self.check(self.lib.nc_run(self.p,tok,1))
        refresh()
    def generate(self,text,effort='low'):
        ids=self.encode(text,effort)
        start=time.perf_counter()
        out=list(self.tokens(ids))
        elapsed=time.perf_counter()-start
        return dict(accepted=self.accepted,offered=self.offered,prompt_tokens=len(ids),output_tokens=len(out),
                    finish=self.finish,seconds=elapsed,decode=len(out)/max(1e-9,elapsed-self.ttft),
                    ttft=self.ttft,text=self.t.decode(out))
