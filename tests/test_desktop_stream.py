"""Exercise the real Qwen stream and HTTP encoder with deterministic token boundaries."""
from pathlib import Path
import json
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('server','native-v2/qwen4')]
import qwen4_native_bridge as bridge
import wizza_server as server

class LiveTelemetry(unittest.TestCase):
    def test_host_progress_and_reset(self):
        from wizza_host_worker import live_counters
        d=SimpleNamespace(_hc_active=True, _hc_last_done=None, accepted=17, offered=29, prefilled=40)
        engine=SimpleNamespace(max_context=32768,decoder=d)
        d._hc_progress=SimpleNamespace(expert_hits=39,expert_lookups=50,draft_accepted=3,draft_offered=8)
        self.assertEqual(live_counters(engine,dict(generated=70)),dict(
            context_used=110,expert_cache_hits=39,expert_cache_lookups=50,
            expert_hit_rate_pct=78,draft_accepted=3,draft_offered=8))
        d._hc_progress=None
        fresh=live_counters(engine,dict(generated=0))
        self.assertEqual((fresh["expert_cache_lookups"],fresh["draft_offered"]),(0,0))

    def test_host_direct_and_pipeline_counters(self):
        from wizza_host_worker import live_counters
        d=SimpleNamespace(accepted=0,offered=0,prefilled=10,hits=0,lookups=22)
        engine=SimpleNamespace(max_context=100,decoder=d)
        self.assertEqual(live_counters(engine,dict(generated=12))["expert_hit_rate_pct"],0)
        del d.lookups
        d._live_experts=(30,40)
        self.assertEqual(live_counters(engine,dict(generated=99))["context_used"],100)
        self.assertEqual(live_counters(engine,dict(generated=99))["expert_hit_rate_pct"],75)


class DesktopStream(unittest.TestCase):
    def stream(self, parts, progress, stops=None):
        engine=bridge.NativeQwen4.__new__(bridge.NativeQwen4)
        engine.live={'gen':0}
        engine.lock=threading.Lock()
        engine.loaded=True
        engine.max_context=8192
        engine.logger=Mock()
        engine.history=[]
        engine.data={}
        tok=SimpleNamespace(encode=lambda *a,**kw:[11,12],id_think_open=-1,id_think_close=-2,
                            vocab={},special_ids=set(),piece=lambda i:parts[i].encode('utf8'))
        def tokens(*args):
            try:
                yield from range(len(parts))
            finally:
                # Completion metrics belong to this generation, after the last poll.
                engine.decoder._hc_last_done=SimpleNamespace(decode_ms=456,prompt_ms=50)
        engine.decoder=SimpleNamespace(family='qwen4',tok=tok,tokens=tokens,
            reused=0,ttft=0.001,finish='stop',_hc_active=True,
            _hc_last_done=None,telemetry=lambda:{},
            window_stats=lambda:{},accepted=0,offered=0,prefill_batches=0,verify_batches=0)
        rt=server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
        rt.engine=engine
        rt.engine_kind='qwen4_native'
        rt.model='qwen4'
        events=[]
        handler=Mock()
        handler._sse_send=lambda s:events.append(s)
        body={'messages':[{'role':'user','content':'Test'}],'reasoning_effort':'none','stream':True,
              'stream_options':{'include_usage':True,'wizza_progress':progress},'stop':stops,
              'tools':[{'type':'function','function':{'name':'create_file','parameters':{'type':'object',
                        'properties':{'path':{'type':'string'},'content':{'type':'string'}}}}}]}
        with patch.object(bridge,'format_qwen4_chat',return_value='test'),patch.object(bridge,'request_start'),patch.object(bridge,'record_request'):
            server.WizzaHTTPHandler._handle_openai_chat(handler,rt,body)
        self.assertEqual(events[-1],'data: [DONE]\n\n')
        packets=[json.loads(s[6:]) for s in events[:-1]]
        return [c['delta'] for p in packets for c in p['choices']], packets[-1]['usage']

    def test_opt_in_drafts_then_single_complete_call(self):
        parts=['กำลัง','เขียน','<to','ol_call>','<function=create_file>','<parameter=path>\na.html\n</parameter>',
               '<parameter=content>\n','<main>ไทย</main>','\n</parameter></function></tool_call>']
        for enabled in (True,False):
            deltas,usage=self.stream(parts,enabled)
            self.assertEqual([d['content'] for d in deltas if 'content' in d],parts[:2])
            chunks=[d['wizza_tool_delta'] for d in deltas if 'wizza_tool_delta' in d]
            self.assertEqual(''.join(chunks),''.join(parts[2:]) if enabled else '')
            calls=[c for d in deltas for c in d.get('tool_calls',[])]
            self.assertEqual(len(calls),1)
            self.assertEqual(json.loads(calls[0]['function']['arguments']),{'path':'a.html','content':'<main>ไทย</main>'})
            if enabled:
                self.assertEqual(usage['wizza_decode'],{'tokens':len(parts),'ms':456})
                self.assertLess(next(i for i,d in enumerate(deltas) if 'wizza_tool_delta' in d),
                                next(i for i,d in enumerate(deltas) if 'tool_calls' in d))
            else:
                self.assertNotIn('wizza_decode',usage)

    def test_immediate_prose_html_and_stop(self):
        deltas,_=self.stream(['First',' second','<','b>hi</b>','ST','OP','never'],True,['STOP'])
        tokens=[d['content'] for d in deltas if 'content' in d]
        self.assertEqual(tokens[0],'First')
        self.assertEqual(''.join(tokens),'First second<b>hi</b>')

if __name__=='__main__':
    unittest.main()
