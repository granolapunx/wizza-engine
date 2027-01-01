"""Two-slot cooperative decode on one native handle.

Each turn ends at a generator yield after target verification. Snapshots
cover GDN/conv, PLE, sparse attention, and draft state. This is time
slicing, not a multi-sequence CUDA kernel. A penalized stream owns the
decoder until completion because d_counts is not part of a prefix.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Request:
    key: str
    prompt: list[int]
    params: dict[str, Any] = field(default_factory=dict)
    max_tokens: int | None = None
    cancel: Any = None

    @property
    def exclusive(self):
        p = self.params
        return (float(p.get("repeat_penalty",1) or 1)!=1 or
                float(p.get("repetition_penalty",1) or 1)!=1 or
                float(p.get("frequency_penalty",0) or 0)!=0 or
                float(p.get("presence_penalty",0) or 0)!=0)


def continuous(decoder, requests, quantum=64):
    """Yield (key, token, None) and a final (key, None, finish) per job.

    The iterator must be the sole owner of the decoder while active.
    It can refill a vacant slot before another stream finishes.
    """
    if not isinstance(quantum,int) or quantum<=0:
        raise ValueError("quantum must be positive")
    if getattr(decoder,"_multiplexing",False):
        raise RuntimeError("Decoder already in use")
    lane_state=getattr(decoder.lib,"q4_lane_state",None)
    if lane_state is None:
        raise RuntimeError("Continuous decoding requires the Wizza pipeline library")
    if lane_state(decoder.handle,2,1):
        raise RuntimeError("Cannot snapshot the initial expert cache")
    class Lane(type(decoder)):
        def close(self):
            # The parent, not a request, owns the library and CUDA allocations.
            self.handle=None

    source=iter(requests)
    queue=deque()
    free=[1,0]
    pending=None
    exhausted=False
    decoder._multiplexing=True
    decoder._snap_tokens=[[],[]]
    decoder._snap_lru=0
    try:
        while True:
            while free and not exhausted and not (queue and queue[0][0].exclusive):
                if pending is None:
                    pending=next(source,None)
                    if pending is None:
                        exhausted=True
                        break
                if not isinstance(pending,Request) or not pending.prompt:
                    raise ValueError("Expected a Request with a nonempty prompt")
                if pending.exclusive and queue:
                    break
                if any(pending.key==entry[0].key for entry in queue):
                    raise ValueError("Duplicate active request key")
                lane=object.__new__(Lane)
                lane.__dict__.update(vars(decoder))
                lane._multiplexing=False
                lane._batch_lane=True
                lane._persist=None
                lane._verify_history={}
                lane._snap_tokens=[[],[]]
                stream=lane.tokens(pending.prompt,pending.params,pending.max_tokens,pending.cancel)
                queue.append((pending,lane,stream,free.pop(),False))
                pending=None
            if not queue:
                break
            req,lane,gen,slot,resume=queue[0]
            if not resume and lane_state(decoder.handle,2,0):
                raise RuntimeError("Cannot initialize lane expert placement")
            if resume:
                if lane_state(decoder.handle,slot,0):
                    raise RuntimeError("Failed to restore active sequence")
                k=int(req.params.get("top_k",0) or 0)
                shortlist=k if 0<k<=64 and float(req.params.get("temperature",0) or 0)>1e-6 else 0
                if decoder.lib.q4_prepare_sampling(decoder.handle,shortlist,0)!=0:
                    raise RuntimeError("Failed to restore target sampling")
            for _ in range(quantum):
                try:
                    tok=next(gen)
                except StopIteration:
                    queue.popleft()
                    free.append(slot)
                    yield req.key,None,lane.finish
                    break
                yield req.key,tok,None
            else:
                switching=len(queue)>1
                if switching and lane_state(decoder.handle,slot,1):
                    raise RuntimeError("Failed to save active sequence")
                queue.popleft()
                queue.append((req,lane,gen,slot,switching))
    finally:
        for _,_,gen,_,_ in queue:
            gen.close()
        decoder._multiplexing=False
        decoder.lib.q4_reset(decoder.handle)
        if lane_state(decoder.handle,2,0):
            raise RuntimeError("Cannot release lane expert placement")
