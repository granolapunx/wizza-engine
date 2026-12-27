"""Run from the repository or from a Windows/Linux runtime."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools")]
import wizza_worker_tune as w
import wizza_autotune as tune


def result(speed=1):
    return dict(slots=3000, checks=[True]*len(w._CHECKS), free=12, rows=[
        dict(task=task, n=n, output=w._SAMPLE, digest='e'*64, prefill_ms=p*speed, decode_ms=1000*speed,
             graph_ms=g, stage_ms=.1) for task,(n,p,g) in zip(w._TASKS, [(40, 100, 0), (80, 180, 0), (70, 160, 0), (16384, 5000, 50)])])


class WorkerTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        gpu=tune.GpuDeviceInfo(0,'Unknown',8,9,12288,10900)
        self.hw=tune.HardwareProfile(gpus=[gpu],ram_total_gib=64,ram_avail_gib=40)
        self.report=SimpleNamespace(enabled=True,multi_gpu_indices=[],hardware=self.hw,
                                    primary_gpu_index=0,changes=[],warnings=[])
        self.base=dict(exe='bin/wizza-engine-direct',_auto_ada=True,env={},
                       args=['--draft','dflash2','--native','a.gguf','--pack','pack',
                             '--max-context','262144','--ple-io','mmap'],
                       max_tokens=32000,reasoning_budget_tokens=4096,temperature=.6)
        self.alt=dict(self.base,exe='bin/wizza-engine-allbits')
        self.path=self.root/'worker-test.json'
        self.tests=[[result(),result(.93)] for _ in range(2)]
        for ctx in (patch.dict(os.environ,{},clear=True),
                    patch.object(w.tune,'_probe_ram',return_value=(64,40)),
                    patch.object(w,'verified_worker',side_effect=lambda *a,allbits: self.alt['exe'] if allbits else self.base['exe']),
                    patch.object(w,'_path',return_value=self.path)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def select(self,cfg=None):
        cfg=cfg or self.base
        return w.select(cfg,cfg,self.report,self.root,lambda msg: None)

    def test_expert_large_page_telemetry(self):
        from wizza_engine import WizzaLogParser
        prefix = 'wizza generate: expert arena: cudaHostRegister PORTABLE ok; '
        for note, pct in [('large pages (2097152 B)', 100.0),
                          ('chunked large pages (16768 of 17764 MiB, 94.4% on 2097152 B pages)', 94.4),
                          ('normal pages', 0.0)]:
            parser = WizzaLogParser(self.root/'engine.log')
            parser._ingest(prefix + note)
            self.assertEqual(parser.state['large_pages_pct'], pct)

    def test_generations_and_modes(self):
        for cc in (75,86,87,89,120,121):
            self.hw.gpus[0].cc_major,self.hw.gpus[0].cc_minor=divmod(cc,10)
            for mode in ('auto','trial'):
                with self.subTest(cc=cc, mode=mode),patch.dict(os.environ,WIZZA_RTX_MODE=mode):
                    pair=w._pair(self.base,self.base,self.report,self.root)
                    if cc in (87,121):
                        self.assertIsNone(pair)  # shared-memory profiles
                    else:
                        self.assertEqual(pair,(self.base,self.alt))

    def test_promotion_preserves_request_policy_and_cache(self):
        original=copy.deepcopy(self.base)
        with patch.object(w,'_compare',return_value=self.tests) as run:
            self.assertEqual(self.select().config,self.alt)
            chosen=self.select()
            self.assertEqual(chosen.config,self.alt)
            self.assertEqual(run.call_count,1)
            self.assertEqual(chosen.restore(self.report,print),original)
            self.assertIsNone(chosen.fallback)
            self.assertEqual(self.select().config,original)
        self.assertEqual(self.base,original)

    def test_quality_and_timing_guards(self):
        for field,value in [('graph_ms',1332),('stage_ms',22.46),('decode_ms',1120),
                            ('decode_ms',float('nan')),('prefill_ms',6500),('digest','invalid'),
                            ('n',17), ('output',12)]:
            for i in range(len(w._TASKS)):
                a,b=result(),result(.9)
                b['rows'][i][field]=value
                self.assertFalse(w._decision([[a,b],[a,b]],16384)[0], (field,i))
        for k in range(len(w._CHECKS)):
            trials=copy.deepcopy(self.tests)
            trials[1][1]['checks'][k]=False
            self.assertFalse(w._decision(trials,16384)[0])

    def test_noise_and_different_valid_text(self):
        trials=copy.deepcopy(self.tests)
        trials[0][1]['rows'][0].update(digest='f'*64,prefill_ms=108,decode_ms=1020)
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][1]['rows'][-1]['decode_ms']=1199
        self.assertFalse(w._decision(trials,16384)[0])

    def test_exclude_lucky_pass_and_slow_prefill(self):
        trials=[[result(),result(.75)],[result(),result(1.04)]]
        self.assertFalse(w._decision(trials,16384)[0])
        trials=copy.deepcopy(self.tests)
        for _,b in trials:b['rows'][-1]['prefill_ms']=5450
        self.assertFalse(w._decision(trials,16384)[0])
        self.assertFalse(w._decision([[result(),result(.99)]]*2,16384)[0])

    def test_quality_checker(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.encode.return_value=[]
        tok.render_chat_prompt.return_value=('',[1,2,3])
        engine.last_done=dict(prompt_tokens=3,finish='stop',reused=0)
        tok.decode.side_effect=['**B**\nExplanation','584','73','16','[2, 9, 14, 31]','A','140','74','16 extra','[2, 9, 14, true]']
        self.assertEqual(w._quality(engine,tok),[True]*len(w._CHECKS))
        self.assertEqual(w._quality(engine,tok),[False]*len(w._CHECKS))
        engine.last_done['reused']=2
        with self.assertRaises(ValueError):w._quality(engine,tok)

    def test_tied_speed_with_consistent_quality_difference(self):
        trials=[[result(),result()],[result(),result()]]
        trials[0][0]['checks'][1]=False
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1][0]['checks'][1]=False
        self.assertTrue(w._decision(trials,16384)[0])

    def test_repeated_advantage_with_order_noise(self):
        trials=[[result(),result(1.05)],[result(),result(.97)]]
        for a,b in trials:a['checks'][0]=False
        self.assertFalse(w._decision(trials,16384)[0])  # slower despite quality win
        trials[1][0]['checks'][:2]=[True,False]
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1]=[result(),result(1.03)]
        trials[1][0]['checks'][0]=False
        self.assertFalse(w._decision(trials,16384)[0])

    def test_no_regression_per_reference_item(self):
        trials=copy.deepcopy(self.tests)
        for a,b in trials:
            a['checks'][0]=b['checks'][0]=False
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][1]['checks'][:2]=[True,False]
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1][1]['checks'][:2]=trials[1][0]['checks'][:2]=[False,False]
        self.assertFalse(w._decision(trials,16384)[0])

    def test_explicit_quality_field_and_finish(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.render_chat_prompt.return_value=('',[1])
        tok.encode.return_value=[2]
        engine.last_done=dict(prompt_tokens=2,finish='stop',reused=0)
        def generated(ids, *args, **kwargs):
            engine.last_done['prompt_tokens'] = len(ids)
            return [1]
        engine.generate.side_effect = generated
        tok.decode.side_effect=['C\\nActually B', '**584**', '173', '16x', '[2,9,14,31] extra']
        self.assertEqual(w._quality(engine,tok),[False,True,False,False,False])
        self.assertEqual(tok.encode.call_count, 4)
        self.assertEqual(engine.generate.call_args.args[0], [1])
        self.assertEqual(engine.generate.call_args.kwargs['prompt_tail_text'], w._CHECKS[-1][0])
        engine.last_done['finish']='length'
        tok.decode.side_effect=[answer for _,answer in w._CHECKS]
        self.assertFalse(any(w._quality(engine,tok)))

    def test_flash_uses_native_answer_template(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.render_chat_prompt.return_value=('',[1,2])
        engine.last_done=dict(prompt_tokens=2,finish='stop',reused=0)
        tok.decode.side_effect=[answer for _,answer in w._CHECKS]
        self.assertTrue(all(w._quality(engine,tok,answer_field=False)))
        tok.encode.assert_not_called()
        for call in engine.generate.call_args_list:
            self.assertEqual(call.args[0],[1,2])

    def test_missing_worker_or_corrupt_cache(self):
        for field in ('checks','rows','slots','free'):
            trials=copy.deepcopy(self.tests)
            del trials[0][1][field]
            self.path.write_text(json.dumps(dict(key=self.path.stem,trials=trials)))
            self.assertEqual(self.select().config,self.base)
        self.assertTrue(self.report.warnings)

    def test_reverse_order_required(self):
        for runs in (self.tests[:1], [self.tests[0],[result(),result(1.2)]]):
            self.path.unlink(missing_ok=True)
            with patch.object(w,'_compare',return_value=runs):
                self.assertEqual(self.select(self.alt).config,self.base)

    def test_skip(self):
        for key,value in [('WIZZA_RTX_MODE','consistent'),('WIZZA_RTX_MODE','off'),
                          ('WIZZA_CALIBRATION','0'),('WIZZA_WORKER_TUNE','0')]:
            with patch.dict(os.environ,{key:value}):
                self.assertIs(self.select().config,self.base)
        with patch.object(w,'verified_worker',return_value=None):
            self.assertIs(self.select(self.alt).config,self.alt)
        self.report.multi_gpu_indices=[0,1]
        self.assertIs(self.select(self.alt).config,self.alt)

    def test_memory(self):
        with patch.object(w,'_compare') as run:
            self.hw.ram_avail_gib=5.5
            self.assertEqual(self.select(self.alt).config,self.base)
            self.hw.ram_avail_gib=37
            self.alt['_flash_layout']=dict(expert_bytes=33*2**30)
            self.assertEqual(self.select(self.alt).config['exe'],self.base['exe'])
            run.assert_not_called()
        b=result(.9)
        b['free']=.5
        self.assertFalse(w._decision([[result(),b]]*2,16384)[0])

    def test_fail_closed(self):
        with patch.object(w,'_compare',side_effect=TimeoutError()):
            self.assertEqual(self.select(self.alt).config,self.base)
        for obj in ({'key':'unrelated','trials':self.tests}, {'key':self.path.stem,'trials':[[],[]]}):
            self.path.write_text(json.dumps(obj))
            self.assertEqual(self.select(self.alt).config,self.base)

    def test_real_order_and_early_exit(self):
        import wizza_tokenizer
        self.base['tokenizer']='tok'
        pair=(self.base, self.alt)
        def run(fast):
            order=[]
            def measure(cfg,*args):
                order.append(cfg['exe'])
                return result(fast if cfg is self.alt else 1)
            with patch.object(wizza_tokenizer,'WizzaTokenizer'), patch.object(w,'_prompts'), \
                    patch.object(w,'_measure',side_effect=measure):
                trials=w._compare(pair,self.root,16384,lambda s: None)
                return order,len(trials)
        a,b=self.base['exe'],self.alt['exe']
        self.assertEqual(run(.9),([a,b,b,a],2))
        self.assertEqual(run(1.25),([a,b],1))

    def test_controller_skips_manual_or_target_only(self):
        for cfg in (dict(self.base,_auto_ada=False),dict(self.base,args=['--spec','2']),
                    dict(self.base,exe='bin/user-worker')):
            self.assertIs(self.select(cfg).config,cfg)

    def test_worker_cache_clock_skew(self):
        with patch.object(w, '_compare', return_value=self.tests) as run:
            self.assertEqual(self.select().config, self.alt)
            stamp = self.path.stat().st_mtime
            with patch.object(w.time, 'time', return_value=stamp - 2):
                self.assertEqual(self.select().config, self.alt)
            self.assertEqual(run.call_count, 1)
            with patch.object(w.time, 'time', return_value=stamp - 60):
                self.assertEqual(self.select().config, self.alt)
            self.assertEqual(run.call_count, 2)

    def test_flash_direct_io_with_room_and_cache_expiry(self):
        self.base['exe']='bin/wizza-flashnext'
        self.alt['exe']='bin/wizza-flashnext-allbits'
        self.base['_flash_layout']=dict(expert_bytes=33*2**30)
        tune._set_arg(self.base['args'],'--ple-io','direct')
        with patch.object(w,'_compare',return_value=self.tests) as run:
            self.assertEqual(self.select().config['exe'],self.alt['exe'])
            os.utime(self.path,(1,1))
            self.assertEqual(self.select().config['exe'],self.alt['exe'])
            self.assertEqual(run.call_count,2)

    def test_streaming_and_stage(self):
        args=self.base['args']+['--kv-resident','32768']
        self.assertEqual(w._length(args),32768+4096)
        tune._set_arg(args,'--max-context','8192')
        self.assertLess(w._length(args)+w._SAMPLE,8192)
        self.assertEqual(w._timing('captured the 2-token window (sync no error) in 12.5 ms\n+ stage 0.08)'),
                         dict(graph_ms=12.5,stage_ms=.08))
        with self.assertRaises(ValueError):
            w._timing('incomplete')


    def test_split_quality_miss_is_not_a_veto(self):
        # Both workers miss exactly the same check once, in opposite orders.
        runs=copy.deepcopy(self.tests)
        runs[0][0]['checks'][-1]=runs[1][1]['checks'][-1]=False
        self.assertTrue(w._decision(runs,16384)[0])
        runs[0][0]['checks'][-1]=True
        runs[0][0]['checks'][0]=False
        self.assertFalse(w._decision(runs,16384)[0])

    def test_measured_speed_wins_both_directions(self):
        for ratio, expected in ((.89, True),(.995,False),(1.09,False)):
            trials=[[result(),result(ratio)] for _ in range(2)]
            self.assertIs(w._decision(trials,16384)[0],expected)
        # Accuracy cannot compensate for lost decode throughput.
        trials=[[result(),result(1.01)] for _ in range(2)]
        for a,b in trials:a['checks'][-1]=False
        self.assertFalse(w._decision(trials,16384)[0])

    def test_early_stop_only_retries_the_synthetic_probe(self):
        from unittest.mock import MagicMock
        engine=MagicMock()
        log=self.root/'timing.log'
        log.touch()
        ids=list(range(42))
        def generate(seq,count,params,**kwargs):
            self.assertEqual(seq,ids)
            self.assertEqual(count,w._SAMPLE)
            self.assertFalse(kwargs['thinking_on'])
            first=params['seed']==42
            with log.open('a') as f:
                f.write('+ stage 1.75' if first else '+ stage 0.22')
            engine.last_done=dict(reused=0,prompt_tokens=len(ids),finish='stop' if first else 'length',
                                  produced=71 if first else count,prompt_ms=100.,decode_ms=550 if first else 3100.)
            return range(engine.last_done['produced'])
        engine.generate.side_effect=generate
        row=w._timed_row(engine,ids,False,log,'code')
        self.assertEqual([c.args[2]['seed'] for c in engine.generate.call_args_list],[42,43])
        self.assertEqual((row['retries'],row['output'],row['decode_ms'],row['stage_ms']),(1,w._SAMPLE,3100.,.22))
        engine.generate.reset_mock()
        engine.generate.side_effect=None
        engine.generate.return_value=list(range(71))
        engine.last_done.update(finish='stop',produced=71)
        with self.assertRaisesRegex(ValueError,'early EOS'):
            w._timed_row(engine,ids,False,log,'code')
        self.assertEqual(engine.generate.call_count,3)
        engine.last_done.update(reused=3)
        with self.assertRaisesRegex(ValueError,'reused'):
            w._timed_row(engine,ids,False,log,'code')

    def test_calibration_cooldown(self):
        with patch.object(w,'_compare',side_effect=[TimeoutError(), self.tests]) as fn:
            self.assertEqual(self.select().config,self.base)
            self.assertEqual(self.select().config,self.base)
            self.assertEqual(fn.call_count,1)
            os.utime(self.path,(1,1))
            self.assertEqual(self.select().config,self.alt)

    def test_no_mixed_workloads(self):
        runs=copy.deepcopy(self.tests)
        runs[1][1]['rows'][1]['task']='reasoning'
        self.assertFalse(w._decision(runs,16384)[0])

    def test_pooled_win_in_both_task_types_under_noise(self):
        trials=[[result(),result(.90)],[result(),result(1.04)]]
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1][1]['rows'][2]['decode_ms']=970
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][1]['rows'][0]['decode_ms']=1180
        self.assertFalse(w._decision(trials,16384)[0])

    def test_locality_and_fallback(self):
        self.hw.l3_cores = 6
        args = self.base['args']
        args.extend(['--pool-workers','6','--host-core','last','--draft-conf','0.32','--draft-cap','8'])
        raw = dict(self.base, args=[])
        alt = dict(self.alt, args=args)
        pair=(self.base,alt)
        self.assertEqual(w._lineup(pair,self.base,self.report),pair)
        with patch.dict(os.environ,WIZZA_HOST_CORE='first'):
            self.assertEqual(w._lineup(pair,raw,self.report),pair)
        trials=[[result(),result(.96),result(.9)] for _ in range(2)]
        with patch.object(w,'_compare',return_value=trials) as fn:
            for _ in range(2):
                choice=w.select(self.base,raw,self.report,self.root,lambda s:None)
                self.assertEqual(self.report.pool_workers,5)
                self.assertEqual(choice.config['exe'],alt['exe'])
                self.assertEqual(w.decode._arg(choice.config['args'],'--host-core'),'first')
                self.assertEqual(w.decode._arg(choice.config['args'],'--draft-conf'),'0.20')
                self.assertEqual(choice.config['max_tokens'],self.base['max_tokens'])
            self.assertEqual(fn.call_count,1)
            self.assertEqual(choice.restore(self.report,lambda s:None),self.base)
            self.assertEqual(self.report.pool_workers,6)
        self.assertEqual(w.decode._arg(args,'--draft-conf'),'0.32')

    def test_fastest_valid_candidate(self):
        trials=[[result(),result(.90),result(.95)] for _ in range(2)]
        self.assertEqual(w._fastest(trials,16384,3)[0],1)
        trials[1][1]['checks'][0]=False
        self.assertEqual(w._fastest(trials,16384,3)[0],2)
        self.assertEqual(w._fastest(trials,16384,2)[0],0)

    def test_veto_reused_without_promotion(self):
        with patch.object(w,'_compare',return_value=[[result(),result(1.35)]]) as run:
            for _ in range(2):
                self.assertEqual(self.select().config,self.base)
            self.assertEqual(run.call_count,1)

    def test_api_phase_and_code_context(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.think_end_id=42
        tok.eos_ids=[43]
        tok.decode.return_value="Please write Python"
        log=self.root/'phase.log'
        log.touch()
        def gen(ids,n,sample,**kw):
            self.assertEqual(kw['meter'].end_id,42)
            self.assertEqual(kw['prompt_tail_text'],tok.decode.return_value)
            self.assertTrue(kw['thinking_on'])
            self.assertNotIn('thinking_limit',kw)
            engine.last_done=dict(reused=0,prompt_tokens=len(ids),finish='length',produced=n,
                                  prompt_ms=320.,decode_ms=2800.)
            log.write_text('+ stage 0.1')
            return range(n)
        engine.generate.side_effect=gen
        w._timed_row(engine,[100,101],True,log,'code',tok)
        tok.decode.assert_called_once_with([100,101])

    def test_fixed_cost_candidate_is_guarded_and_optional(self):
        self.report.preset_kind='focus'
        self.hw.l3_cores=6
        self.base['args'].extend(['--pool-workers','6','--host-core','last','--draft-conf','0.32',
                                  '--draft-cap','8','--spec','8','--ple-gguf','rows.gguf'])
        tune._set_arg(self.base['args'],'--native','model-IQ4_XS.gguf')
        self.alt['args']=self.base['args']
        raw=dict(self.base,args=['--ple-io','mmap'])
        for n in ('model-IQ4_XS.gguf','rows.gguf'):
            (self.root/n).write_bytes(b'abc')
        pair=w._lineup((self.base,self.alt),raw,self.report)
        def profiles(available):
            return w._profiles(pair,raw,self.report,self.root,available)
        with patch.object(tune,'_stable_qwen4_schedule',return_value=None), patch.object(w,'_can_lock',return_value=False):
            self.assertIs(profiles(40),pair)
        def stable(cfg,*args):
            cfg['env']['WIZZA_SPEC_FIXED_TABLE']='12,14'
        with patch.object(tune,'_stable_qwen4_schedule',side_effect=stable), patch.object(w,'_can_lock',return_value=True):
            lo=profiles(9)
            hi=profiles(40)
            self.assertEqual(len(hi),4)
            self.assertEqual(w.decode._arg(lo[3]['args'],'--ple-io'),'mmap')
            self.assertEqual(w.decode._arg(hi[3]['args'],'--ple-io'),'ram')
            self.assertEqual(w.decode._arg(pair[2]['args'],'--ple-io'),'mmap')
            self.assertNotIn('WIZZA_SPEC_FIXED_TABLE',pair[2]['env'])
            self.assertEqual(hi[3]['max_tokens'],self.base['max_tokens'])
            self.assertEqual(hi[3]['reasoning_budget_tokens'],self.base['reasoning_budget_tokens'])
            with patch.dict(os.environ,WIZZA_PLE_AUTO_RAM='0'):
                self.assertEqual(w.decode._arg(profiles(40)[3]['args'],'--ple-io'),'mmap')
            trials=[[result(),result(.97),result(.96),result(.87)] for _ in range(2)]
            self.assertEqual(w._fastest(trials,16384,4)[0],3)
            trials[0][-1]['checks'][2]=False
            self.assertEqual(w._fastest(trials,16384,4)[0],2)
            trials[0][0]['checks'][2] = False
            self.assertTrue(w._decision([[t[0],t[3]] for t in trials],16384)[0])
            self.assertEqual(w._fastest(trials,16384,4)[0],2)
            self.report.preset_kind='turbo'
            self.assertEqual(profiles(40)[-1]['_worker_label'],'Allbits-ram')

    def test_no_l3_and_lock_limits(self):
        for name in ('a.gguf', 'rows.gguf'):
            (self.root/name).write_bytes(b'weights')
        pair = (self.base, self.alt)
        self.alt['args'].extend(['--ple-gguf','rows.gguf'])
        def lineup(available=50):
            return w._profiles(pair,self.base,self.report,self.root,available)
        with patch.object(w, '_can_lock', return_value=False):
            self.assertIs(lineup(),pair)
        with patch.object(w, '_can_lock', return_value=True):
            self.assertIs(lineup(8),pair)
            for method in ('direct','mmap'):
                tune._set_arg(self.alt['args'],'--ple-io',method)
                prof = lineup()[-1]
                self.assertEqual(w.decode._arg(prof['args'],'--ple-io'),'ram')
                self.assertEqual(w.decode._arg(self.alt['args'],'--ple-io'),method)
                self.assertEqual(prof['max_tokens'], self.alt['max_tokens'])
            with patch.dict(os.environ, WIZZA_PLE_AUTO_RAM='0'):
                self.assertIs(lineup(),pair)
            tune._set_arg(self.alt['args'],'--ple-gguf','a.gguf')
            self.assertIs(lineup(),pair)

    def test_linux_topology_and_cgroup(self):
        for i in range(8):
            p=self.root/f'cpu{i}'
            cache=p/'cache/index3'
            cache.mkdir(parents=True)
            (cache/'level').write_text('3')
            (cache/'shared_cpu_list').write_text('0-3' if i<4 else '4-7')
            (p/'topology').mkdir()
            (p/'topology/core_id').write_text(str(i//2))
            (p/'topology/physical_package_id').write_text('0')
        self.assertEqual(tune._linux_l3_cores(range(8),self.root),2)
        self.assertEqual(tune._linux_l3_cores(range(6),self.root),0)
        self.assertEqual(tune._linux_l3_cores(range(4),self.root),0)
        member=self.root/'membership'
        member.write_text('0::/child')
        for p,limit,used in [(self.root,32,28),(self.root/'child',16,4)]:
            p.mkdir(exist_ok=True)
            (p/'memory.max').write_text(str(limit<<30))
            (p/'memory.current').write_text(str(used<<30))
        self.assertEqual(tune._linux_memory_budget(64,55,self.root,member),(16,4))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux lock limits")
    def test_linux_lock_limit(self):
        import resource
        with patch.object(resource,'getrlimit',return_value=(1024,8192)):
            self.assertTrue(w._can_lock(8192))
            self.assertFalse(w._can_lock(8193))
        with patch.object(resource,'getrlimit',return_value=(1024,resource.RLIM_INFINITY)):
            self.assertTrue(w._can_lock(12<<30))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux packaged workers")
    def test_linux_worker_resolution(self):
        import wizza_router as router
        (self.root/'bin').mkdir()
        def caps(path):
            return {'direct-gu-v1'} if path.name.endswith('-direct') else {'split-gu-v2'}
        with patch.object(router.flash, 'inspect_target'):
            for flash in (True,False):
                name='bin/wizza-flashnext' if flash else 'bin/wizza-engine'
                for path in (name,name+'-direct'):
                    p=self.root/path
                    p.write_bytes(b'bin')
                    p.chmod(0o755)
                with patch.object(router.q4,'view_capability',return_value='ple-q4_1'), \
                        patch.object(router.q4,'pack_features',side_effect=lambda p: caps(p)|{'ple-q4_1'}), \
                        patch.object(router.q4,'locate_ple',return_value=True), patch.object(router.q4,'_table',return_value=()), \
                        patch.object(router.q4.pack,'resolve_shards',return_value=[]), patch.object(router.q4,'can_map_ple',return_value=True), \
                        patch.object(router.q4,'expert_support',return_value=''):
                    for alt in (False,True):
                        self.assertEqual(router.verified_worker(self.root,self.root/'x',flash,allbits=alt),
                                         name if alt else name+'-direct')

    def test_optional_ple_failure(self):
        pair = [dict(self.base, tokenizer='tokenizer', index=i) for i in range(4)]
        for fail_pass in (1, 2):
            calls = []
            def measure(cfg, *args):
                calls.append(cfg['index'])
                if cfg['index'] == 3 and calls.count(3) == fail_pass:
                    raise RuntimeError('PLE lock unavailable')
                return result(1 - cfg['index'] * .04)
            with patch('wizza_tokenizer.WizzaTokenizer'), patch.object(w, '_prompts'), \
                    patch.object(w, '_measure', side_effect=measure):
                trials = w._compare(pair, self.root, 16384, lambda _: None)
            self.assertEqual([len(t) for t in trials], [3, 3])
            self.assertEqual(calls, [0, 1, 2] + [3] * fail_pass + [2, 1, 0])
            self.assertEqual(w._fastest(trials, 16384, 3)[0], 2)

    def test_unbranded_matrix(self):
        for cc in (75,86,89,120):
            gpu=self.hw.gpus[0]
            gpu.cc_major,gpu.cc_minor=divmod(cc,10)
            for gb in (6,8,12,16,24,32,48,96):
                gpu.vram_total_mib,gpu.vram_free_mib=gb*1024,gb*900
                for name in ('wizza-engine-direct','wizza-flashnext'):
                    self.base['exe']='bin/'+name
                    self.alt['exe']='bin/'+name.split('-direct')[0]+'-allbits'
                    for ratio in (.90,1.05):
                        self.path.unlink(missing_ok=True)
                        trials=[[result(),result(ratio)] for _ in range(2)]
                        with self.subTest(cc=cc,gb=gb,name=name,ratio=ratio), patch.object(w,'_compare',return_value=trials):
                            self.assertEqual(self.select().config,self.alt if ratio<1 else self.base)

if __name__=='__main__':
    unittest.main()
