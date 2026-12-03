"""Regression for W&B rebinding its public logging method during init."""
import tempfile
import types
import unittest

import wandb
from train_posttrain import wrap_metrics_initializer


class MetricsIntegrationTest(unittest.TestCase):
    def test_real_offline_init_keeps_exact_metric_mirror(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            native = types.SimpleNamespace(init_wandb=lambda: wandb.init(
                project='context-vla-cpu-audit', mode='offline', dir=directory,
                settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True)))
            wrap_metrics_initializer(native, wandb,
                lambda values, **kwargs: seen.append((dict(values), kwargs.get('step'))))
            native.init_wandb()
            try:
                wandb.log({'loss': 0.123456789, 'grad_norm': 0.25}, step=10)
            finally:
                wandb.finish()
        self.assertEqual(seen, [({'loss': 0.123456789, 'grad_norm': 0.25}, 10)])


if __name__ == '__main__':
    unittest.main()
