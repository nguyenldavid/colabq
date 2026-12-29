from helpers import Case

from colabq import progress
from colabq import vm_runner as vm


class Collapse(Case):
    def test_collapse(self):
        for raw, want in (
            (b"a\nb", b"a\nb"), (b"a\r\nb\r\n", b"a\nb\n"),
            (b"x\n\r1%\r2%\r3%\ny\n", b"x\n3%\ny\n"),
            (b"\r1%\r    \rdone\n", b"done\n"), (b"\r1%\r    \r", b""),
            (b"\router 1\n\rinner 1\x1b[A\n\rinner 2\x1b[A\router 2\n\n", b"outer 2\ninner 2\n"),
        ):
            self.assertEqual(progress.collapse(raw), want, raw)
        self.assertEqual(progress.collapse(b"\ro\n\ri\x1b[A", live=True), b"o\ni\x1b[A")


class Read(Case):
    def test_formats(self):
        own = "[colab] "
        for line, want in (
            (" 42%|####  | 42/100 [01:00<1:02:03,  1.0it/s]", ("42%, 1:02:03 left", 3723)),
            ("  0%|      | 0/100 [00:00<?, ?it/s]", ("0%", None)),
            ("100%|######| 100/100 [01:00<00:00,  1.0it/s]", ("", None)),
            ("  12/100 ━━━━ 5s 30ms/step - loss: 0.3", ("12%, 00:05 left", 5)),
            (" 12/100 [==>...] - ETA: 1:05 - loss: 0.3", ("12%, 01:05 left", 65)),
            ("Epoch 3/10", ("epoch 3/10", None)), ("Step [20 of 50] loss 1", ("step 20/50", None)),
            ("loss 0.3 on 2026/12/29", None), ("epoch 1/1", None), ("[colab] Machine ready", None),
            (own + vm.bar("Uploading", 10, 5e6, 20e6), ("uploading 25%, 00:30 left", 30)),
            (own + vm.bar("Copying back", 10, 5e6), ("copying back 5MB", None)),
            (own + vm.bar("Saving", 10, None, 2e9), ("saving 2.0GB", None)),
        ):
            self.assertEqual(progress.read(line), want, line)

    def test_latest(self):
        f = self.folder() / "out"
        self.assertEqual(progress.latest(f), ("", None))
        bar = "\r\x1b[32m 50%\x1b[0m|# | 1/2 [00:01<00:09, 1s/it]"
        for text, want in (
            ("x" * 9000 + "\nstep 1/9\n" + bar + "\nsaved\n", "50%, 00:09 left"),
            ("[colab] Uploading: 5MB [00:01, 1MB/s]\n[colab] ready\n", ""), ("", ""),
        ):
            f.write_text(text)
            self.assertEqual(progress.latest(f)[0], want)


class Draw(Case):
    def test_sizes_and_times(self):
        self.assertEqual([vm.size(n) for n in (5, 1500, 12.34e6, 3e9)], ["5B", "1.5kB", "12.3MB", "3.0GB"])
        self.assertEqual([vm.interval(s) for s in (5, 3723)], ["00:05", "1:02:03"])
        self.assertIn("100%|██████████| 10B/10B", vm.bar("x", 1, 12, 10))
        self.assertIn("<?", vm.bar("x", 1, 0, 10))

    def test_short_steps_are_quiet(self):
        out = []
        m = vm.Meter(out.append, "x", lambda: 1)
        m.tick()
        m.end()
        self.assertEqual(out, [])
        m.next = 0
        m.tick()
        m.end()
        self.assertEqual((len(out), out[-1]), (3, "\n"))
