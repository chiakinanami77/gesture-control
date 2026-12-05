"""Safety checks for known misfire and camera interruption paths."""

import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from src.controller import GestureController
from src.detector import Detection
from src.main import choose_hand, main
from src.smoother import NoFilter

ROI = (0.18, 0.15, 0.82, 0.82)
SHAPE = (100, 100)


def hand(label, center=(50, 50)):
    return Detection(0, label, 0.99, (25, 25, 75, 75), center)


class ControlSafetyTests(unittest.TestCase):
    def setUp(self):
        self.mouse = Mock()
        with patch("src.controller.MouseController", return_value=self.mouse):
            self.controller = GestureController({}, ROI, NoFilter())

    def step(self, label, at):
        return self.controller.update(hand(label) if label else None, SHAPE, at)

    def test_short_spike_does_not_click(self):
        for release_label in (None, "palm", "one"):
            with self.subTest(release_label=release_label):
                self.controller.cleanup()
                self.mouse.reset_mock()
                self.step("ok", 1.00)
                self.step("ok", 1.06)
                self.step(release_label, 1.10)  # held=0.10 < click_min_hold(0.15)
                self.step(release_label, 1.20)
                self.mouse.click.assert_not_called()

    def test_short_ok_release_to_any_state_clicks_once(self):
        for release_label in ("one", None, "palm"):
            with self.subTest(release_label=release_label):
                self.controller.cleanup()
                self.mouse.reset_mock()
                self.step("ok", 1.00)
                self.step("ok", 1.20)
                self.step(release_label, 1.25)  # 刚开始松手，尚未满 0.08s 确认
                self.mouse.click.assert_not_called()
                fb = self.step(release_label, 1.35)  # 满 0.08s 确认松手 -> 单击
                self.assertEqual(fb.state, "SINGLE_CLICK")
                self.mouse.click.assert_called_once()

    def test_long_ok_double_click_stays_latched(self):
        self.step("ok", 1.0)
        self.step(None, 1.04)  # 蓄力中途闪断 < 0.08s 不应触发单击或清零
        self.step("ok", 1.08)
        fb_fire = self.step("ok", 1.95)
        fb_hold = self.step("ok", 2.05)  # 冷却期内仍应保持满格锁定而非跳回 COOLDOWN
        self.assertEqual(fb_fire.state, "DOUBLE_CLICK")
        self.assertEqual(fb_hold.state, "CLICK_LOCKED")
        self.assertEqual(fb_hold.charge_progress, 1.0)
        self.step("one", 2.5)
        self.step("one", 2.65)
        self.assertEqual([call.args[1] for call in self.mouse.click.call_args_list], [2])

    def test_palm_releases_drag_immediately(self):
        self.step("fist", 1.0)
        self.step("fist", 1.18)
        self.mouse.press.assert_called_once()
        feedback = self.step("palm", 1.19)
        self.mouse.release.assert_called_once()
        self.assertFalse(feedback.is_dragging)

    def test_camera_hiccup_releases_drag_without_crashing(self):
        self.step("fist", 1.0)
        self.step("fist", 1.2)
        stream = Mock()
        stream.snapshot.return_value = ((10.0 - 0.6, None), None)
        with (
            patch("sys.argv", ["main", "--dry-run"]),
            patch("src.main.os.path.exists", return_value=True),
            patch("src.main.ONNXGestureDetector"),
            patch("src.main.GestureController", return_value=self.controller),
            patch("src.main.CameraStream", return_value=stream),
            patch("src.main.time.perf_counter", return_value=10.0),
            patch("src.main.cv2.waitKey", return_value=ord("q")),
            patch("src.main.cv2.destroyAllWindows"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main()
        self.mouse.release.assert_called_once()
        stream.close.assert_called_once()

    def test_camera_failure_releases_drag(self):
        for camera_error, frame_age in (("camera disconnected", 0.0), (None, 3.5)):
            with self.subTest(camera_error=camera_error):
                self.mouse.reset_mock()
                self.step("fist", 1.0)
                self.step("fist", 1.2)
                stream = Mock()
                stream.snapshot.return_value = ((10.0 - frame_age, None), camera_error)
                with (
                    patch("sys.argv", ["main", "--dry-run"]),
                    patch("src.main.os.path.exists", return_value=True),
                    patch("src.main.ONNXGestureDetector"),
                    patch("src.main.GestureController", return_value=self.controller),
                    patch("src.main.CameraStream", return_value=stream),
                    patch("src.main.time.perf_counter", return_value=10.0),
                    patch("src.main.cv2.destroyAllWindows"),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as failure,
                ):
                    main()
                self.assertEqual(failure.exception.code, 1)
                self.mouse.release.assert_called_once()
                stream.close.assert_called_once()

    def test_right_click_does_not_repeat_after_brief_detection_loss(self):
        for label, at in (("peace", 1.0), ("peace", 1.25), (None, 2.15),
                          ("peace", 2.2), ("peace", 2.5), ("palm", 2.6),
                          ("palm", 2.9), ("peace", 3.0), ("peace", 3.25)):
            self.step(label, at)
            expected = 2 if at == 3.25 else int(at >= 1.25)
            self.assertEqual(self.mouse.click.call_count, expected)
        self.assertEqual([call.args[0].name for call in self.mouse.click.call_args_list],
                         ["right", "right"])

    def test_right_click_rearms_after_sustained_hand_removal(self):
        for label, at in (("peace", 1.0), ("peace", 1.25), (None, 1.5),
                          (None, 2.2), ("peace", 2.3), ("peace", 2.55)):
            self.step(label, at)
        self.assertEqual(self.mouse.click.call_count, 2)

    def test_scrolling_requires_stable_direction_and_stops_on_loss(self):
        for label, at, count in (
            ("like", 1.0, 0), (None, 1.08, 0), ("like", 1.16, 0),
            ("like", 1.35, 1), ("like", 1.45, 2),
            ("dislike", 1.53, 2), ("dislike", 1.72, 3), (None, 1.8, 3),
            ("dislike", 1.90, 3), ("palm", 2.10, 3),
        ):
            self.step(label, at)
            self.assertEqual(self.mouse.scroll.call_count, count)
        self.assertEqual([call.args for call in self.mouse.scroll.call_args_list],
                         [(0, 3), (0, 3), (0, -3)])

    def test_roi_rejects_outside_and_ambiguous_hands(self):
        outside = hand("like", (5, 50))
        inside = hand("one")
        self.assertIsNone(choose_hand([outside], SHAPE, ROI))
        self.assertIs(choose_hand([outside, inside], SHAPE, ROI), inside)
        self.assertIsNone(choose_hand([inside, hand("fist", (70, 50))], SHAPE, ROI))

    def test_relative_move_continues_from_existing_cursor_position(self):
        self.mouse.position = (500, 400)
        self.controller.update(hand("one", (40, 50)), SHAPE, 1.0)
        self.controller.update(hand("one", (50, 50)), SHAPE, 1.05)
        pos_after_first = self.mouse.position
        self.assertGreater(pos_after_first[0], 500)

        # 抬手/张掌后把手移回画面左侧重新比 one，光标不得重置跳回
        self.controller.update(hand("palm", (50, 50)), SHAPE, 1.10)
        self.controller.update(hand("one", (25, 50)), SHAPE, 1.15)
        self.assertEqual(self.mouse.position, pos_after_first)

        # 继续向右推，光标应在上次位置基础上继续右移
        self.controller.update(hand("one", (35, 50)), SHAPE, 1.20)
        self.assertGreater(self.mouse.position[0], pos_after_first[0])


if __name__ == "__main__":
    unittest.main()
