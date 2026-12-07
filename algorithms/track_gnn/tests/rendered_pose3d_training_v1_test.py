"""Training boundaries and actual graph/network behavior, without changing frozen data."""
import copy
import io
import sys
import unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ml'))
from rendered_pose3d_features_v1 import graph_from_route
from rendered_pose3d_gnn_v1 import Pose3DGNN, batch_graphs, decoded, supervised_loss
from train_rendered_pose3d_v1 import prepare, eligible, physical_weights, evaluate, DATA, read, rows


class TrainingBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.samples,cls.pairs,cls.audit=prepare(ROOT/DATA)

    def test_demonstrations_never_become_classification_targets(self):
        self.assertEqual(self.audit['demonstrationClassificationDisabled'],729)
        self.assertEqual(self.audit['explicitDecisionClassification'],57)
        for task in ('route-class','route-time','action-class','action-time'):
            ids=eligible(self.samples,task)
            self.assertTrue(ids)
            self.assertTrue(all(self.samples[i]['role']=='fit' for i in ids))
            if task.endswith('class'):
                self.assertTrue(all(self.samples[i]['classificationMask'] for i in ids))
            else:
                self.assertTrue(all(self.samples[i]['y']==1 and self.samples[i]['time']>0 for i in ids))

    def test_physical_duplicates_do_not_increase_task_weight(self):
        samples=[dict(physical='a',y=1),dict(physical='a',y=1),dict(physical='b',y=0)]
        weights=physical_weights(samples,[0,1,2])
        self.assertAlmostEqual(weights[0]+weights[1],weights[2])
        weights=physical_weights(samples,[0,1,2],balance=True)
        self.assertAlmostEqual(weights[0]+weights[1],.5)
        self.assertAlmostEqual(weights[2],.5)

    def test_no_cross_role_physical_or_tensor_alias(self):
        self.assertEqual(self.audit['crossRolePhysicalAliases'],0)
        self.assertEqual(self.audit['crossRoleFeatureAliases'],0)
        self.assertEqual(self.audit['physicalByRole'],{'fit':64,'internal-development':9})
        self.assertEqual(len(self.pairs),22)

    def test_reject_target_leaking_into_static_input(self):
        inp=copy.deepcopy(rows(ROOT/DATA/'routes.inputs.jsonl')[0]['input'])
        inp['successfulMovingTime_s']=.5
        with self.assertRaises(ValueError):
            graph_from_route(inp)

    def test_disjoint_batch_does_not_change_prediction(self):
        torch.manual_seed(19)
        net=Pose3DGNN();net.eval()
        graphs=[self.samples[0]['graph'],next(s['graph'] for s in self.samples if s['kind']=='decisions')]
        with torch.no_grad():
            batch=net(batch_graphs(graphs))
            separate=torch.cat([net(batch_graphs([g])) for g in graphs])
        torch.testing.assert_close(batch,separate,rtol=1e-5,atol=1e-6)

    def test_node_permutation_preserves_full_graph_prediction(self):
        torch.manual_seed(23)
        g=next(s['graph'] for s in self.samples if s['kind']=='decisions')
        order=torch.randperm(len(g['x']));inverse=torch.argsort(order)
        perm=dict(g,x=g['x'][order],edges=inverse[g['edges']],candidate=int(inverse[g['candidate']]))
        net=Pose3DGNN();net.eval()
        with torch.no_grad():
            a=net(batch_graphs([g]));b=net(batch_graphs([perm]))
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_actual_backward_update_and_checkpoint_roundtrip(self):
        torch.manual_seed(29)
        net=Pose3DGNN();before={k:v.clone() for k,v in net.state_dict().items()}
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        b=batch_graphs([self.samples[0]['graph']]);out=net(b)
        loss=supervised_loss(out,torch.tensor([1.]),'route-class')
        loss.backward();opt.step()
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in net.state_dict().items()))
        handle=io.BytesIO();torch.save(net.state_dict(),handle);handle.seek(0)
        other=Pose3DGNN();other.load_state_dict(torch.load(handle,weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(net(b),other(b),rtol=0,atol=0)
            self.assertGreaterEqual(float(decoded(net(b))['routeMovingTime_s'][0]),0)

    def test_positive_only_development_cannot_report_balanced_accuracy(self):
        pred=[dict(routeProbability=.8,actionProbability=.8,routeMovingTime_s=.2,
                   actionWitnessMovingTime_s=.2) for s in self.samples]
        result=evaluate(pred,self.samples,'internal-development')['routes']
        self.assertEqual(result['classLabels'],[1])
        self.assertIsNone(result['balancedAccuracy'])
        self.assertIsNone(result['accuracy'])
        self.assertIsNone(result['failureRecall'])


if __name__=='__main__':
    unittest.main()
