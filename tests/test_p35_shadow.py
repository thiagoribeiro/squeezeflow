"""Distinguish layer differences from runlist integration and incomplete probes."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.p35_shadow_run import layer_contract, validate_shadow
from scripts import p35_shadow_run as shadow


class ShadowEvidenceTests(unittest.TestCase):
    def test_selected_later_trial_reaches_real_collector_without_benchmark_minimum(self):
        with patch.object(shadow.baseline,'version',return_value='0.1.0'), \
             patch.object(shadow.baseline.Path,'is_char_device',return_value=False), \
             patch.object(shadow.baseline,'parse_args',wraps=shadow.baseline.parse_args) as parser:
            with self.assertRaisesRegex(RuntimeError,'host terminal'):
                shadow.collect_engine(Path('/tmp/bundle'),Path('/tmp/shadow-test'),target_trial=6,max_steps=4)
            argv=parser.call_args.args[0]
            self.assertEqual(argv[argv.index('--iterations')+1],'6')
            self.assertEqual(argv[argv.index('--max-tokens')+1],'5')
            self.assertTrue(parser.call_args.kwargs['diagnostic_only'])

    def test_corrected_RMS_probe_checks_vendor_equality_with_explicit_configuration(self):
        report,types,caches=self.fixture()
        config={'target_trial':6,'max_steps':4,'include_stock':False,'rms_variant':'expression'}
        report['probe_config']=config
        for step in report['steps']:
            step['request_trial']=6
            for row in step['layers']:
                row['dispatches_completed']=2
                row.pop('vendor_vs_stock');row.pop('stock_vs_mixed')
        result=validate_shadow(report,types,caches,expected_config=config)
        self.assertEqual(result['completed_private_layer_dispatches'],280)
        self.assertFalse(result['engine_passthrough_accepted'])
        with self.assertRaisesRegex(ValueError,'configuration differs'):
            validate_shadow(report,types,caches,expected_config=dict(config,target_trial=1))
        report['steps'][0]['layers'][0]['vendor_vs_mixed']['x']={
            'bits_equal':False,'mismatched_elements':1,'first_indices':[2]}
        with self.assertRaises(ValueError):validate_shadow(report,types,caches,expected_config=config)

    def test_real_collector_call_reaches_device_guard_without_parser_rejection(self):
        # Exercise the actual shadow -> baseline.main -> parser boundary.
        # No device or server is opened; the former bug exited in argparse.
        with patch.object(shadow.baseline,'version',return_value='0.1.0'), \
             patch.object(shadow.baseline.Path,'is_char_device',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'host terminal'):
                shadow.collect_engine(Path('/tmp/bundle'),Path('/tmp/shadow-test'))

    def fixture(self):
        types,caches = layer_contract({'hidden_size':1536,'num_hidden_layers':35,'num_kv_shared_layers':20})
        exact = lambda:{'bits_equal':True,'mismatched_elements':0,'first_indices':[]}
        steps = []
        for number in range(1,5):
            rows = []
            for index,(kind,cache) in enumerate(zip(types,caches)):
                rows.append({'index':index,'type':kind,'cache_index':cache,'dispatches_completed':3,
                    **{pair:{'x':exact(),'kv':exact()} for pair in ('vendor_vs_stock','vendor_vs_mixed','stock_vs_mixed')}})
            steps.append({'step':number,'request_trial':1,'token_id':100+number,'context_len':82+number,'max_l':4096,'layers':rows,
                'actual_runlist_vs_shadow_vendor':{'context_len':82+number,'x':exact(),
                    'kv':[{'cache_index':i,'comparison':exact()} for i in sorted(set(caches))]}})
        return {'status':'no_difference_in_probed_steps','IQ2_enabled':False,
                'engine_passthrough_accepted':False,'steps':steps},types,caches

    def test_all_four_types_and_shared_cache_contract(self):
        report,types,caches = self.fixture()
        self.assertEqual(set(types),{0,1,2,3})
        self.assertEqual(types[4],1)
        self.assertEqual(types[15],2)
        self.assertEqual(types[19],3)
        self.assertEqual(caches[15],13)
        self.assertEqual(caches[19],14)
        result = validate_shadow(report,types,caches)
        self.assertIsNone(result['first_difference'])
        self.assertEqual(result['completed_private_layer_dispatches'],420)
        self.assertFalse(result['engine_passthrough_accepted'])

    def test_first_layer_difference_stops_at_exact_record(self):
        report,types,caches = self.fixture()
        report['steps'] = report['steps'][:1]
        step = report['steps'][0]
        step['layers'] = step['layers'][:5]
        step.pop('actual_runlist_vs_shadow_vendor')
        step['layers'][-1]['vendor_vs_mixed']['x'] = {'bits_equal':False,'mismatched_elements':1,'first_indices':[2]}
        report.update(status='layer_difference_found',first_difference=copy.deepcopy(step['layers'][-1]))
        result = validate_shadow(report,types,caches)
        self.assertEqual(result['first_difference'],{'step':1,'index':4,'type':1})
        self.assertEqual(result['completed_private_layer_dispatches'],15)
        report['first_difference']['index'] = 3
        with self.assertRaises(ValueError): validate_shadow(report,types,caches)

    def test_exact_layers_can_still_expose_runlist_difference(self):
        report,types,caches = self.fixture()
        report['steps'] = report['steps'][:1]
        report['status'] = 'runlist_difference_found'
        report['steps'][0]['actual_runlist_vs_shadow_vendor']['kv'][3]['comparison'] = {
            'bits_equal':False,'mismatched_elements':2,'first_indices':[8,9]}
        self.assertEqual(validate_shadow(report,types,caches)['first_difference'],{'step':1,'stage':'runlist'})
        report['status'] = 'no_difference_in_probed_steps'
        with self.assertRaises(ValueError): validate_shadow(report,types,caches)

    def test_missing_layers_caches_contexts_and_false_pass_are_rejected(self):
        base,types,caches = self.fixture()
        for mutation in (
            lambda r:r['steps'][0]['layers'].pop(),
            lambda r:r['steps'][0]['actual_runlist_vs_shadow_vendor']['kv'].pop(),
            lambda r:r['steps'][0]['layers'][15].update(cache_index=15),
            lambda r:r['steps'][0]['layers'][4].update(type=0),
            lambda r:r['steps'][1].update(context_len=85),
            lambda r:r['steps'][0].update(request_trial=0),
            lambda r:r.update(engine_passthrough_accepted=True),
            lambda r:r['steps'].pop(),
            lambda r:r['steps'][0]['layers'][0]['stock_vs_mixed']['x'].update(mismatched_elements=1),
        ):
            report = copy.deepcopy(base)
            mutation(report)
            with self.assertRaises(ValueError): validate_shadow(report,types,caches)
