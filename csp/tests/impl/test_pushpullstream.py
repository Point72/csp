import threading
import time
import unittest
from datetime import datetime, timedelta

import csp
from csp import PushMode, ts
from csp.impl.adaptermanager import AdapterManagerImpl
from csp.impl.pushpulladapter import PushPullInputAdapter, PushPullStream
from csp.impl.wiring import py_pushpull_adapter_def


class Stats:
    max_size = 0
    full_count = 0


class StreamTestManager:
    """Feeds keyed PushPullInputAdapters through bounded PushPullStreams, each key is bound to the stream of its first event.
    events are ( stream_id, key, time, value )"""

    def __init__(self, num_streams, capacity, blocking, events, stats, bind_at_start=False):
        self.bind_at_start = bind_at_start
        self.num_streams = num_streams
        self.capacity = capacity
        self.blocking = blocking
        self.events = events
        self.stats = stats

    def subscribe(self, key, push_mode=PushMode.NON_COLLAPSING):
        return _stream_test_adapter(self, int, key, push_mode=push_mode)

    def _create(self, engine, memo):
        return StreamTestManagerImpl(engine, self)


class StreamTestManagerImpl(AdapterManagerImpl):
    """Blocking streams get one producer thread per stream.  Non-blocking streams share a single producer thread that stops
    pushing to full streams until they drain to half capacity ( like the kafka adapter pausing partitions )"""

    def __init__(self, engine, rep):
        super().__init__(engine)
        self._rep = rep
        self._streams = [PushPullStream(engine, rep.capacity, rep.blocking) for _ in range(rep.num_streams)]
        self._stream_events = [[] for _ in range(rep.num_streams)]
        for stream_id, key, t, v in rep.events:
            self._stream_events[stream_id].append((key, t, v))
        self._adapters = {}
        self._threads = []
        self._running = False
        self._exc = None

    def register(self, key, adapter):
        self._adapters.setdefault(key, []).append(adapter)

    def process_next_sim_timeslice(self, now):
        return None

    def start(self, starttime, endtime):
        # streams are either set before start, or bound on the first event of each key like kafka keys on partitions
        key_streams = {}
        for stream_id, key, _, _ in self._rep.events:
            key_streams.setdefault(key, stream_id)
        for key, adapters in self._adapters.items():
            for adapter in adapters:
                if self._rep.bind_at_start and key in key_streams:
                    adapter.set_stream(self._streams[key_streams[key]])
                else:
                    adapter.enable_stream()

        self._running = True
        stream_ids = list(range(len(self._streams)))
        groups = [[i] for i in stream_ids] if self._rep.blocking else [stream_ids]
        for group in groups:
            thread = threading.Thread(target=self._run, args=(group,))
            thread.start()
            self._threads.append(thread)

        # waits for each stream's first event, so needs to happen after producers start
        for stream in self._streams:
            stream.start()

    def stop(self):
        # stopping the streams releases any blocked producers
        for stream in self._streams:
            stream.stop()

        self._running = False
        for thread in self._threads:
            thread.join()

        if self._exc:
            raise self._exc

    def _run(self, stream_ids):
        try:
            self._produce(stream_ids)
        except Exception as exc:
            self._exc = exc

    def _produce(self, stream_ids):
        stats = self._rep.stats
        pos = {i: 0 for i in stream_ids}
        paused = set()
        remaining = set(stream_ids)
        bound = set()
        while self._running and remaining:
            progressed = False
            for i in stream_ids:
                if i not in remaining:
                    continue

                stream = self._streams[i]
                if i in paused:
                    if stream.size() > self._rep.capacity // 2:
                        continue
                    paused.discard(i)

                events = self._stream_events[i]
                if pos[i] == len(events):
                    stream.flag_replay_complete()
                    remaining.discard(i)
                    continue

                key, t, v = events[pos[i]]
                pos[i] += 1
                for adapter in self._adapters.get(key, []):
                    if key not in bound and not self._rep.bind_at_start:
                        adapter.set_stream(stream)
                    adapter.push_tick(False, t, v)
                bound.add(key)
                progressed = True

                stats.max_size = max(stats.max_size, stream.size())
                if stream.full():
                    stats.full_count += 1
                    if not self._rep.blocking:
                        paused.add(i)

            if not progressed:
                time.sleep(0.0001)


class StreamTestAdapter(PushPullInputAdapter):
    def __init__(self, mgr_impl, typ, key):
        mgr_impl.register(key, self)


_stream_test_adapter = py_pushpull_adapter_def(
    "stream_test_adapter", StreamTestAdapter, ts["T"], StreamTestManager, typ="T", key=str
)

START = datetime(2024, 1, 1)


@csp.node
def slow(x: ts[int]) -> ts[int]:
    # slow down the engine so producers fill up their streams
    time.sleep(0.0005)
    return x


def run_streams(
    events, keys, num_streams, capacity, blocking, push_mode=PushMode.NON_COLLAPSING, endtime=None, bind_at_start=False
):
    stats = Stats()

    def graph():
        mgr = StreamTestManager(num_streams, capacity, blocking, events, stats, bind_at_start)
        for key in keys:
            csp.add_graph_output(key, slow(mgr.subscribe(key, push_mode)))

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

    def test_set_stream_before_start(self):
        """setting the stream before start doesnt need enable_stream"""
        events = self._skewed_events()
        res, stats = run_streams(
            events, ["a", "b", "c", "d"], num_streams=3, capacity=3, blocking=True, bind_at_start=True
        )
        self._check(res, events, ["a", "b", "c", "d"])
        self.assertLessEqual(stats.max_size, 3)

    def test_out_of_order_stream(self):
        """out of order times within a stream throw"""
        events = [
            (0, "a", START + timedelta(seconds=2), 1),
            (0, "b", START + timedelta(seconds=1), 2),
            (0, "a", START + timedelta(seconds=3), 3),
        ]
        with self.assertRaisesRegex(ValueError, "Cannot schedule event in the past"):
            run_streams(events, ["a", "b"], num_streams=1, capacity=2, blocking=False)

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
        res, _ = run_streams(events, ["a"], num_streams=1, capacity=2, blocking=True, endtime=timedelta(seconds=10))
        self.assertEqual(res["a"], [(START + timedelta(seconds=i), i) for i in range(11)])

    def test_empty_streams(self):
        events = [(1, "a", START + timedelta(seconds=1), 1)]
        res, _ = run_streams(events, ["a", "b"], num_streams=3, capacity=2, blocking=False)
        self.assertEqual(res["a"], [(START + timedelta(seconds=1), 1)])
        self.assertEqual(res["b"], [])

    def test_enable_stream_from_init_raises(self):
        class BadAdapter(PushPullInputAdapter):
            def __init__(self, typ):
                self.enable_stream()

        bad_adapter = py_pushpull_adapter_def("bad_adapter", BadAdapter, ts["T"], typ="T")
        with self.assertRaisesRegex(RuntimeError, "enable_stream can not be called from __init__"):
            csp.run(bad_adapter(int), starttime=START, endtime=timedelta(seconds=1))


if __name__ == "__main__":
    unittest.main()
