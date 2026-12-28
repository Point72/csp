import time
import unittest
from datetime import datetime, timedelta

import csp
from csp import PushMode, ts
from csp.impl.wiring import input_adapter_def
from csp.lib import _csptestlibimpl


class Stats:
    max_size = None
    full_count = None


class StreamTestManager:
    """Feeds keyed PushPullInputAdapters through bounded PushPullStreams, each key is bound to the stream of its first event.
    events are ( stream_id, key, time, value )"""

    def __init__(self, num_streams, capacity, blocking, events, stats):
        self._properties = {
            "num_streams": num_streams,
            "capacity": capacity,
            "blocking": blocking,
            "stream_ids": [e[0] for e in events],
            "keys": [e[1] for e in events],
            "times": [e[2] for e in events],
            "values": [e[3] for e in events],
            "stats": stats,
        }

    def subscribe(self, key, push_mode=PushMode.NON_COLLAPSING, adjust_out_of_order_time=False):
        properties = {"key": key, "adjust_out_of_order_time": adjust_out_of_order_time}
        return _stream_test_adapter_def(self, int, properties, push_mode=push_mode)

    def _create(self, engine, memo):
        return _csptestlibimpl._pushpull_stream_test_manager(engine, self._properties)


_stream_test_adapter_def = input_adapter_def(
    "stream_test_adapter",
    _csptestlibimpl._pushpull_stream_test_adapter,
    ts["T"],
    StreamTestManager,
    typ="T",
    properties=dict,
)

START = datetime(2024, 1, 1)


@csp.node
def slow(x: ts[int]) -> ts[int]:
    # slow down the engine so producers fill up their streams
    time.sleep(0.0005)
    return x


def run_streams(
    events,
    keys,
    num_streams,
    capacity,
    blocking,
    push_mode=PushMode.NON_COLLAPSING,
    endtime=None,
    adjust_out_of_order_time=False,
):
    stats = Stats()

    def graph():
        mgr = StreamTestManager(num_streams, capacity, blocking, events, stats)
        for key in keys:
            csp.add_graph_output(key, slow(mgr.subscribe(key, push_mode, adjust_out_of_order_time)))

    res = csp.run(graph, starttime=START, endtime=endtime or timedelta(days=1))
    return res, stats


class TestPushPullStream(unittest.TestCase):
    def _skewed_events(self):
        # stream 0 is dense on key a, stream 1 has a sparse key b spanning the whole replay, stream 2 interleaves c and d
        # A single producer pushing all three would deadlock if the engine had to wait on key b's next event while stream 0 is full
        events = []
        for i in range(500):
            events.append((0, "a", START + timedelta(seconds=i), i))
        events.append((1, "b", START + timedelta(seconds=5), 0))
        events.append((1, "b", START + timedelta(seconds=2000), 1))
        for i in range(200):
            events.append((2, "c" if i % 2 else "d", START + timedelta(seconds=i * 3 + 0.5), 1000 + i))
        return events

    def _expected(self, events, key):
        return sorted((t, v) for _, k, t, v in events if k == key)

    def _check(self, res, events, keys):
        for key in keys:
            self.assertEqual(sorted(res[key]), self._expected(events, key))

    def test_single_producer_non_blocking(self):
        events = self._skewed_events()
        res, stats = run_streams(events, ["a", "b", "c", "d"], num_streams=3, capacity=5, blocking=False)
        self._check(res, events, ["a", "b", "c", "d"])
        self.assertLessEqual(stats.max_size, 5)
        self.assertGreater(stats.full_count, 0)

    def test_producer_per_stream_blocking(self):
        events = self._skewed_events()
        res, stats = run_streams(events, ["a", "b", "c", "d"], num_streams=3, capacity=3, blocking=True)
        self._check(res, events, ["a", "b", "c", "d"])
        self.assertLessEqual(stats.max_size, 3)
        self.assertGreater(stats.full_count, 0)

    def test_out_of_order_stream(self):
        """out of order times within a stream throw, unless adjust_out_of_order_time moves them up to engine time"""
        events = [
            (0, "a", START + timedelta(seconds=2), 1),
            (0, "b", START + timedelta(seconds=1), 2),
            (0, "a", START + timedelta(seconds=3), 3),
        ]
        with self.assertRaisesRegex(ValueError, "Cannot schedule event in the past"):
            run_streams(events, ["a", "b"], num_streams=1, capacity=2, blocking=False)

        res, _ = run_streams(
            events, ["a", "b"], num_streams=1, capacity=2, blocking=False, adjust_out_of_order_time=True
        )
        self.assertEqual(res["a"], [(START + timedelta(seconds=2), 1), (START + timedelta(seconds=3), 3)])
        self.assertEqual(res["b"], [(START + timedelta(seconds=2), 2)])

    def test_non_collapsing_same_time(self):
        """multiple ticks at the same time on adapters sharing a stream, and on another stream, all get delivered"""
        t = START + timedelta(seconds=1)
        events = []
        for i in range(10):
            events.append((0, "a", t, i))
            events.append((0, "b", t, 100 + i))
            events.append((1, "c", t, 200 + i))
        events.append((0, "a", t + timedelta(seconds=1), 50))

        res, _ = run_streams(events, ["a", "b", "c"], num_streams=2, capacity=3, blocking=False)
        self._check(res, events, ["a", "b", "c"])
        self.assertEqual([v for _, v in res["a"]], list(range(10)) + [50])
        self.assertEqual(res["a"][-1], (t + timedelta(seconds=1), 50))

    def test_last_value(self):
        t = START + timedelta(seconds=1)
        events = [(0, "a", t, i) for i in range(10)] + [(0, "a", t + timedelta(seconds=1), 10)]
        res, _ = run_streams(events, ["a"], num_streams=1, capacity=2, blocking=True, push_mode=PushMode.LAST_VALUE)
        self.assertEqual(res["a"], [(t, 9), (t + timedelta(seconds=1), 10)])

    def test_stop_with_blocked_producer(self):
        """engine stopping before the stream is drained releases blocked producers"""
        events = [(0, "a", START + timedelta(seconds=i), i) for i in range(1000)]
        res, stats = run_streams(events, ["a"], num_streams=1, capacity=2, blocking=True, endtime=timedelta(seconds=10))
        self.assertEqual(res["a"], [(START + timedelta(seconds=i), i) for i in range(11)])

    def test_empty_streams(self):
        events = [(1, "a", START + timedelta(seconds=1), 1)]
        res, _ = run_streams(events, ["a", "b"], num_streams=3, capacity=2, blocking=False)
        self.assertEqual(res["a"], [(START + timedelta(seconds=1), 1)])
        self.assertEqual(res["b"], [])


if __name__ == "__main__":
    unittest.main()
