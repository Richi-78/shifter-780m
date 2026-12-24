import unittest
from unittest.mock import patch

from shifter_serve.chat import chat_html
from shifter_serve.dashboard import Stats, dashboard_html


class DashboardTests(unittest.TestCase):
    def test_self_contained_pages(self):
        for render in (chat_html, dashboard_html):
            with self.subTest(page=render.__name__):
                html = render()
                self.assertIs(html, render())
                self.assertIn('<style>', html)
                self.assertIn('<script>', html)
                self.assertNotIn('<script src=', html)
                self.assertNotIn('rel="stylesheet"', html)

    @patch('shifter_serve.dashboard.HWMON', None)
    @patch('shifter_serve.dashboard.GPU_BUSY_PATHS', [])
    def test_engine_counters_and_missing_sensors(self):
        stats = Stats('test', 4096)
        base = dict(prompt_tokens=20, prefilled=12, completion_tokens=8,
                    prefill_s=0.1, decode_s=0.4, tok_s=20)
        stats.record(dict(base, spec_rounds=3, spec_drafted=8, spec_accepted=4,
                          ttft_s=0.122, content='private'), 'stop')
        stats.record(base, 'length')
        snap = stats.snapshot()
        first, second = snap['recent']
        self.assertNotIn('content', first)
        self.assertEqual(first['ttft_s'], 0.122)
        self.assertIsNone(second['ttft_s'])
        self.assertEqual(first['spec_rounds'], 3)
        self.assertEqual(snap['totals']['spec_accept'], 0.5)
        self.assertEqual(snap['totals']['cached_tokens'], 16)
        for key in ('gpu_busy_percent', 'temperature_c', 'power_w'):
            self.assertIsNone(snap[key])

    @patch('shifter_serve.dashboard.sensor')
    def test_sensors_only_on_snapshot(self, sensor):
        stats = Stats('test', 4096)
        stats.begin()
        stats.live_start()
        stats.live_token()
        stats.live_end()
        stats.end()
        sensor.assert_not_called()
        stats.snapshot()
        self.assertTrue(sensor.called)
