import copy
import gzip
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/lib'))
from single_layer_training_features import encode,features

class SingleLayerFeatureContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT/'output/single-layer-actions/v1/state-action-examples.jsonl.gz','rt',encoding='utf-8') as stream:
            cls.example=json.loads(next(stream))['features']

    def test_capacity_mapping_is_explicit_identical_and_does_not_mutate_raw_state(self):
        raw=copy.deepcopy(self.example);before=copy.deepcopy(raw)
        actual=encode('action',raw);legacy=copy.deepcopy(raw);legacy['state']['task']['maxLayers']=4
        self.assertEqual(actual,encode('action',legacy));self.assertEqual(raw,before)
        self.assertEqual(actual['globalRaw'][features.GLOBAL_FIELDS.index('max_layers')],4)

    def test_layer_and_physics_scope_are_not_relaxed(self):
        raised=copy.deepcopy(self.example);raised['action']['newEntities'][0]['center_mm'][2]=72
        with self.assertRaises(AssertionError):encode('action',raised)
        changed=copy.deepcopy(self.example);changed['state']['task']['physics']['gravity_mps2']=[0,0,-1]
        with self.assertRaises(ValueError):encode('action',changed)

    def test_outcome_or_future_fields_cannot_enter_feature_input(self):
        leaked=copy.deepcopy(self.example);leaked['successfulTime_s']=2
        with self.assertRaises(AssertionError):encode('action',leaked)

if __name__=='__main__':unittest.main()
