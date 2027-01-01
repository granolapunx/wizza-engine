"""Nemo mixed GGUF memory and layout checks. No model download required."""
import unittest
from unittest.mock import patch
import nemo_native_decoder as d

GIB=1<<30


class Storage(unittest.TestCase):
    def setUp(self):
        self.parts=[(None,{'blk.3.ffn_down_exps.weight':{'bytes':2*GIB},
                           'blk.4.ffn_down_exps.weight':{'bytes':GIB},
                           'token_embd.weight':{'bytes':GIB}}),
                    (None,{'blk.3.ffn_up_exps.weight':{'bytes':GIB},
                           'blk.4.ffn_up_exps.weight':{'bytes':GIB}})]

    def test_keep_pairs_across_shards(self):
        self.assertEqual(d.expert_storage(self.parts,10*GIB), (set(),6*GIB,0))
        self.assertEqual(d.expert_storage(self.parts,8*GIB), ({3},3*GIB,3*GIB))
        self.assertEqual(d.expert_storage(self.parts,5*GIB), ({3,4},GIB,5*GIB))
        with self.assertRaises(MemoryError):
            d.expert_storage(self.parts,2*GIB)

    def test_profiled_pressure(self):
        hot=[0]*40
        hot[3]=2000
        hot[4]=500
        self.assertEqual(d.expert_storage(self.parts,8*GIB,hot),({4},4*GIB,2*GIB))
        self.assertEqual(d.expert_storage(self.parts,10*GIB,hot),(set(),6*GIB,0))

    def test_corrupt_profile(self):
        from unittest.mock import Mock
        file=Mock()
        for data in ([1]*39, [False]*40, [10001]*40, [-1]*40, 'bad'):
            file.read_bytes.return_value=d.json.dumps(data).encode()
            self.assertEqual(d.read_layout(file),[0]*40)

    def test_hc_types(self):
        layout=[{'blk.hc_attn_mix.weight 3,3':[0]},{}]
        with patch.object(d.json,'loads',return_value=layout):
            tensor={'shape':[3,3,1,1]}
            parts=[(None,{'blk.0.hc_attn_mix.weight':tensor})]
            for kind in (0,1):
                tensor['type']=kind
                d.validate(parts)
            tensor['type']=8
            with self.assertRaisesRegex(ValueError,'mixing'):
                d.validate(parts)


if __name__=='__main__':
    unittest.main()
