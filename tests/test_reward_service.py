import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from multiprocessing import current_process, get_context
from queue import Empty, Queue
from threading import Event, Thread

import numpy as np
from PIL import Image

from reward_server.reward_3d import MultiGPUReward3DManager
from reward_server.reward_3d_backend import Reward3DBackend


class RewardServiceTest(unittest.TestCase):
    def setUp(self):
        os.makedirs("logs", exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir="logs")
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.manager = MultiGPUReward3DManager()
        self.manager.num_gpus = 1
        self.manager.task_queues = [Queue()]
        self.manager.result_queue = Queue()
        # This process handles the queue using only the CPU pose scorer.
        self.manager.processes = [current_process()]
        self.tasks = self.manager.task_queues[0]
        jpeg = BytesIO()
        Image.fromarray(np.eye(16, dtype=np.uint8) * 255).save(jpeg, "JPEG")
        self.video = [jpeg.getvalue()] * 2
        self.fixed = np.stack([np.eye(4), np.eye(4)])
        self.push = self.fixed.copy()
        self.push[1, 2, 3] = 1

    def result(self, index, target):
        backend = Reward3DBackend.__new__(Reward3DBackend)
        score = backend._compute_motion_profile_scores(self.fixed, target)
        return index, 0., 0., score, score, "", "", ""

    def test_reverse_completion_and_bad_frame(self):
        push, fixed = self.result(2, self.push), self.result(0, self.fixed)
        self.manager.result_queue.put(push)
        self.manager.result_queue.put(fixed)
        bad_frame = self.video[0][:32]
        scores, details = self.manager.compute_batch_scores_with_details(
            [self.video, [bad_frame], self.video], ["fixed", "bad", "push"], [self.fixed, None, self.push]
        )
        self.assertEqual([self.tasks.get_nowait()[0] for _ in range(2)], [0, 2])
        self.assertNotEqual(fixed[4], push[4])
        self.assertEqual(scores, [fixed[4], 0., push[4]])
        self.assertEqual([row["video_id"] for row in details], [0, 1, 2])
        self.assertEqual([row["camera_motion_score"] for row in details], scores)

    def test_overlapping_requests(self):
        fixed, push = self.result(0, self.fixed), self.result(0, self.push)
        started = Event()
        submit = self.manager.compute_batch_scores_with_details

        def second_request():
            started.set()
            return submit([self.video], ["push"], [self.push])

        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(submit, [self.video], ["fixed"], [self.fixed])
            try:
                self.assertEqual(self.tasks.get(timeout=5)[2], "fixed")
                second = pool.submit(second_request)
                self.assertTrue(started.wait(timeout=5))
                with self.assertRaises(Empty):
                    self.tasks.get(timeout=0.1)
            finally:
                # Release both requests even if an assertion or a timeout interrupts the test.
                self.manager.result_queue.put(fixed)
                self.manager.result_queue.put(push)
            for request, value, prompt in ((first, fixed, "fixed"), (second, push, "push")):
                scores, details = request.result(timeout=5)
                self.assertEqual((scores, details[0]["prompt"]), ([value[4]], prompt))

    def test_interrupted_batch_cannot_leak_results(self):
        first = self.result(0, self.fixed)
        self.manager.result_queue.put(first)
        self.manager.result_queue.put(first)
        self.manager.result_queue.put(self.result(1, self.push))
        with self.assertRaises(KeyError):
            self.manager.compute_batch_scores([self.video] * 2, ["fixed", "push"], [self.fixed, self.push])
        with self.assertRaisesRegex(RuntimeError, "outstanding results"):
            self.manager.compute_batch_scores([self.video], ["fixed"], [self.fixed])
        self.assertEqual(self.manager.result_queue.get_nowait()[0], 1)

    def test_startup_error_stops_remaining_worker(self):
        worker = Thread(target=self.tasks.get, kwargs={"timeout": 5})
        worker.start()
        self.manager.processes = [worker]
        self.manager.num_gpus = 2
        self.manager.result_queue.put(("READY", 0))
        self.manager.result_queue.put(("ERROR", 1, "initialization failed"))
        with self.assertRaisesRegex(RuntimeError, "worker 1 failed: initialization failed"):
            self.manager._wait_for_workers()
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.manager.processes, [])
        self.assertEqual(self.manager.task_queues, [])
        self.assertEqual(self.manager.compute_batch_scores([self.video], ["fixed"]), [0.0])
        self.assertTrue(self.tasks.empty())

    def test_worker_exits_before_signalling_ready(self):
        worker = get_context("spawn").Process(target=sys.exit, args=(1,))
        worker.start()
        worker.join(timeout=10)
        self.assertEqual(worker.exitcode, 1)
        self.manager.processes = [worker]
        with self.assertRaisesRegex(RuntimeError, "worker 0 exited"):
            self.manager._wait_for_workers()
