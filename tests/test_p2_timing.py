"""Keep exact NPU checks independent of noisy empty-dispatch subtraction."""

import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np

path = Path(__file__).resolve().parents[1] / 'scripts/p2_npu.py'
spec = importlib.util.spec_from_file_location('p2_npu', path)
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)

from aie.utils.benchmark import BenchmarkResult, Stats
from aie.utils import set_current_device
from aie.iron.device import NPU2
import sys
sys.path.insert(0, str(path.parents[1] / 'src'))
from iq2.operator import IQ2Decode
from iq2.stream import IQ2Stream


def measured(dispatch=(90.0, 100.0, 110.0), overhead=(140.0, 150.0, 160.0)):
    actual = Stats.from_samples(list(dispatch))
    empty = Stats.from_samples(list(overhead)) if overhead is not None else None
    net = Stats.from_samples([t - empty.median_us for t in dispatch]) if empty is not None else None
    return BenchmarkResult(e2e=actual, dispatch=actual, dispatch_overhead=empty, npu=net)


class P2TimingTests(unittest.TestCase):
    def test_negative_subtraction_retained_without_invented_calibrated_rate(self):
        summary = p2.timing_summary(measured(), 3, weights=1024)
        self.assertEqual(summary['calibration_status'], 'unresolved')
        self.assertEqual(summary['npu_samples_us'], [-60.0, -50.0, -40.0])
        self.assertEqual(summary['empty_dispatch_samples_us'], [140.0, 150.0, 160.0])
        self.assertEqual(summary['primary_timing'], 'dispatch')
        self.assertAlmostEqual(summary['million_weights_per_s_dispatch'], 10.24)
        self.assertNotIn('million_weights_per_s_calibrated', summary)

    def test_zero_subtraction_does_not_divide_by_zero(self):
        summary = p2.timing_summary(measured(overhead=(90.0, 100.0, 110.0)), 3, weights=1024)
        self.assertEqual(summary['calibration_status'], 'unresolved')
        self.assertNotIn('million_weights_per_s_calibrated', summary)

    def test_missing_empty_dispatch_keeps_real_dispatch_measurement(self):
        summary = p2.timing_summary(measured(overhead=None), 3, weights=1024)
        self.assertEqual(summary['calibration_status'], 'unavailable')
        self.assertEqual(summary['dispatch_samples_us'], [90.0, 100.0, 110.0])
        self.assertNotIn('npu', summary)
        self.assertNotIn('million_weights_per_s_calibrated', summary)

    def test_missing_actual_npu_dispatch_is_rejected(self):
        result = measured()
        result.dispatch = None
        with self.assertRaisesRegex(RuntimeError, 'refusing CPU-only'):
            p2.timing_summary(result, 3)

    def test_invalid_or_incomplete_actual_dispatch_is_rejected(self):
        for samples, count in [((90.0, 100.0, 110.0), 4), ((0.0, 100.0, 110.0), 3),
                               ((float('inf'), 100.0, 110.0), 3)]:
            with self.assertRaisesRegex(RuntimeError, 'invalid NPU dispatch'):
                p2.timing_summary(measured(dispatch=samples), count)

    def test_positive_calibration_is_labelled_as_an_estimate(self):
        summary = p2.timing_summary(measured(overhead=(9.0, 10.0, 11.0)), 3, weights=1024)
        self.assertEqual(summary['calibration_status'], 'positive_estimate')
        self.assertAlmostEqual(summary['million_weights_per_s_calibrated'], 1024 / 90)

    def test_transfer_control_never_reports_weight_throughput(self):
        summary = p2.timing_summary(measured(overhead=(9.0, 10.0, 11.0)), 3)
        self.assertFalse(any(key.startswith('million_weights') for key in summary))


class P2BufferBindingTests(unittest.TestCase):
    def test_standalone_operator_keeps_input_then_output(self):
        with set_current_device(NPU2()):
            op = IQ2Decode(nblocks=4, weight_layout='ggml66', variant='vector')
            packed = SimpleNamespace(data=np.zeros(264, np.uint8))
            output = SimpleNamespace(data=np.zeros(1024, np.uint16))
            args = p2.buffer_arguments(op, {'packed': packed, 'output': output})
            self.assertIs(args[0], packed)
            self.assertIs(args[1], output)

    def test_inherited_override_places_stream_output_before_input(self):
        with set_current_device(NPU2()):
            op = IQ2Stream(nblocks=4, weight_layout='ggml66', variant='vector')
            packed = SimpleNamespace(data=np.zeros(264, np.uint8))
            output = SimpleNamespace(data=np.zeros(8, np.uint32))
            self.assertEqual([b.name for b in op.buffers], ['output', 'packed'])
            args = p2.buffer_arguments(op, {'packed': packed, 'output': output})
            self.assertIs(args[0], output)
            self.assertIs(args[1], packed)

    def test_swapped_or_wrong_dtype_is_rejected_before_dispatch(self):
        with set_current_device(NPU2()):
            op = IQ2Stream(nblocks=4, weight_layout='ggml66', variant='vector')
            packed = SimpleNamespace(data=np.zeros(264, np.uint8))
            output = SimpleNamespace(data=np.zeros(8, np.uint32))
            for tensors in ({'packed': output, 'output': packed},
                            {'packed': packed, 'output': SimpleNamespace(data=np.zeros(8, np.uint16))}):
                with self.assertRaisesRegex(ValueError, 'Buffer output'):
                    p2.buffer_arguments(op, tensors)

    def test_missing_named_buffer_is_rejected(self):
        with set_current_device(NPU2()):
            op = IQ2Stream(nblocks=4, weight_layout='ggml66', variant='vector')
            with self.assertRaisesRegex(ValueError, 'Expected buffers'):
                p2.buffer_arguments(op, {'packed': SimpleNamespace(data=np.zeros(264, np.uint8))})


if __name__ == '__main__':
    unittest.main()
