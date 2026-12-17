# -*- coding: utf-8 -*-
"""Offline unit tests for the July validation lane. No engine, no market data, no network."""
import os, sys, json, copy, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import july_validate as JV
import seal_guard as SG
import refine_tighten_study as RT

GRID = json.load(open(os.path.join(HERE, "july_validate_cells.json"), encoding="utf-8"))
CFG = SG.load_config()
SC = GRID["primary_fee_screen"]


def good_agg():
    return dict(trades=20, net13_total=100.0, timing_alpha_total=10.0,
                ex_best_day_net13=50.0, ex_best_trade_net13=40.0,
                worst_day_net13=-100.0, top_trade_share_of_total_gross=0.30)


class TestFeeScreen(unittest.TestCase):
    def test_pass(self):
        self.assertTrue(JV.fee_screen(good_agg(), SC))

    def test_each_criterion(self):
        for k, v in [("trades", 14), ("net13_total", 0.0), ("timing_alpha_total", 0.0),
                     ("ex_best_day_net13", 0.0), ("ex_best_trade_net13", 0.0),
                     ("worst_day_net13", -150.01), ("top_trade_share_of_total_gross", 0.51),
                     ("worst_day_net13", None), ("top_trade_share_of_total_gross", None)]:
            a = good_agg(); a[k] = v
            self.assertFalse(JV.fee_screen(a, SC), "%s=%r should fail" % (k, v))

    def test_budget_boundary(self):
        a = good_agg(); a["worst_day_net13"] = -150.0
        self.assertTrue(JV.fee_screen(a, SC))
        sens = dict(SC); sens["worst_day_net13_gte"] = -190.0
        a["worst_day_net13"] = -180.0
        self.assertFalse(JV.fee_screen(a, SC))
        self.assertTrue(JV.fee_screen(a, sens))


class TestZeroFeeLadder(unittest.TestCase):
    def test_arithmetic_fail(self):
        days = ["d1", "d2"]
        pd_ = {"d1": dict(n=2, gross=100.0, net13=94.8), "d2": dict(n=1, gross=-20.0, net13=-22.6)}
        rbd = {"d1": [dict(gross=60.0), dict(gross=40.0)], "d2": [dict(gross=-20.0)]}
        agg = dict(trades=3, gross_total=80.0, timing_alpha_total=10.0, best_day="d1")
        z = JV.zero_fee_ladder(agg, pd_, rbd, days, [0, 1, 2, 3])
        self.assertEqual(z["alpha0"], 17.8)
        self.assertEqual(z["ex_best_day_gross"], -20.0)
        self.assertEqual(z["ex_best_trade_gross"], 20.0)
        self.assertEqual(z["ladder"]["2"], dict(net=74.0, ex_best_day=-22.0, ex_best_trade=16.0))
        self.assertFalse(z["pass"])

    def test_arithmetic_pass(self):
        days = ["d1", "d2"]
        pd_ = {"d1": dict(n=2, gross=30.0, net13=24.8), "d2": dict(n=1, gross=50.0, net13=47.4)}
        rbd = {"d1": [dict(gross=20.0), dict(gross=10.0)], "d2": [dict(gross=50.0)]}
        agg = dict(trades=3, gross_total=80.0, timing_alpha_total=10.0, best_day="d2")
        z = JV.zero_fee_ladder(agg, pd_, rbd, days, [0, 1, 2, 3])
        self.assertEqual(z["ex_best_day_gross"], 30.0)
        self.assertEqual(z["ladder"]["2"], dict(net=74.0, ex_best_day=26.0, ex_best_trade=26.0))
        self.assertTrue(z["pass"])


class TestValidateGrid(unittest.TestCase):
    def test_real_grid_passes(self):
        self.assertEqual(len(JV.validate_grid(GRID, CFG)), 5)

    def _mut(self, fn):
        g = copy.deepcopy(GRID); fn(g)
        with self.assertRaises(RuntimeError):
            JV.validate_grid(g, CFG)

    def test_dup_id(self):
        self._mut(lambda g: g["cells"][1].__setitem__("id", g["cells"][0]["id"]))

    def test_short_tighten_refused(self):
        self._mut(lambda g: g["cells"][0].__setitem__("buffers_bps", [None, 10]))

    def test_buffers_need_none(self):
        self._mut(lambda g: g["cells"][2].__setitem__("buffers_bps", [20]))

    def test_bad_warning_cell(self):
        self._mut(lambda g: g["tighten_spec"]["warning_cell"].__setitem__("th", 0.07))

    def test_focus_dup_needs_replay(self):
        self._mut(lambda g: g["cells"][3].__setitem__("focus_replay", False))

    def test_anchor_missing_key(self):
        self._mut(lambda g: g["aug_anchor_cells"][0]["anchor"].pop("stops_total"))

    def test_passive_anchor_31(self):
        self._mut(lambda g: g["july_corpus_gate"]["passive_long_anchor"].pop("2026-07-31"))

    def test_bad_role(self):
        self._mut(lambda g: g["cells"][1].__setitem__("role", "argmax_loser"))

    def test_row_cap(self):
        self._mut(lambda g: g["cells"][1].__setitem__("buffers_bps", [None, 1, 2, 3, 4, 5, 6, 7]))

    def test_screen_missing_key(self):
        self._mut(lambda g: g["primary_fee_screen"].pop("min_trades"))


class StubA:
    STOP = 0.006


class TestTightenMechanics(unittest.TestCase):
    def _arrays(self):
        O = [100, 100, 100, 100, 100.6, 100, 100, 100]
        H = [100, 100, 100, 101.5, 101, 101, 101, 101]
        L = [100, 100, 100, 100, 100.5, 100, 100, 100]
        C = [100, 100, 100, 101, 100.8, 100, 100, 100.2]
        return O, H, L, C

    def _run(self, buf, warn_dn, C=None, L=None, O=None, exit_dn=None, exit_up=None):
        A = StubA()
        O0, H0, L0, C0 = self._arrays()
        O = O or O0; L = L or L0; C = C or C0
        n = 8
        ent_up = [False, True] + [False] * 6
        ent_dn = [False] * 8
        ex_dn = exit_dn or [False] * 8
        ex_up = exit_up or [False] * 8
        wu = [False] * 8
        wd = warn_dn
        return RT.sim_tighten(A, ent_dn, ent_up, ex_dn, ex_up, wu, wd, O, H0, L, C, buf, 0, n)

    def test_long_ratchet_rm_stop(self):
        wd = [False] * 8; wd[3] = True
        tr = self._run(10, wd)
        self.assertEqual(len(tr), 1)
        t = tr[0]
        self.assertEqual((t["entry"], t["exit"], t["reason"], t["gross"], t["hold"]), (2, 4, "rm_stop", 60.0, 2))

    def test_none_equals_no_ratchet(self):
        wd = [False] * 8; wd[3] = True
        tr = self._run(None, wd)
        t = tr[0]
        self.assertEqual((t["exit"], t["reason"], t["gross"]), (7, "end", 20.0))

    def test_adverse_ratchet_ignored(self):
        # bar3 dips BELOW entry but stays ABOVE the hard stop 99.4 (L=99.42), so the
        # warning fires and the candidate stop 99.45*0.999=99.3506 < 99.4 is ADVERSE
        # -> ignored. bar4 then gaps through the untouched hard stop: fill at OPEN.
        wd = [False] * 8; wd[3] = True
        C = [100, 100, 100, 99.45, 97.8, 100, 100, 100]
        L = [100, 100, 100, 99.42, 97.5, 100, 100, 100]
        O = [100, 100, 100, 100, 97.6, 100, 100, 100]
        tr = self._run(10, wd, C=C, L=L, O=O)
        t = tr[0]
        self.assertEqual(t["reason"], "stop")
        self.assertEqual(t["exit"], 4)
        self.assertEqual(t["xp"], 97.6)

    def test_signal_exit_precedes_tighten(self):
        # LONG signal-exit mask lives in the exit_up_on slot (jd position in the real
        # call). Signal at bar3 must exit at bar4 open BEFORE any ratchet applies.
        wd = [False] * 8; wd[3] = True
        ex = [False] * 8; ex[3] = True
        tr = self._run(10, wd, exit_up=ex)
        t = tr[0]
        self.assertEqual((t["exit"], t["reason"], t["xp"]), (4, "signal", 100.6))

    def test_short_ratchet_rm_stop(self):
        A = StubA()
        O = [100, 100, 100, 100, 99.2, 100, 100, 100]
        H = [100, 100, 100, 100, 99.3, 100, 100, 100]
        L = [99, 99, 99, 99, 99, 99, 99, 99]
        C = [100, 100, 100, 99, 99.2, 100, 100, 100]
        ent_dn = [False, True] + [False] * 6
        ent_up = [False] * 8
        wu = [False] * 8; wu[3] = True
        wd = [False] * 8
        tr = RT.sim_tighten(A, ent_dn, ent_up, [False] * 8, [False] * 8, wu, wd, O, H, L, C, 10, 0, 8)
        t = tr[0]
        self.assertEqual((t["side"], t["entry"], t["exit"], t["reason"], t["gross"]), (-1, 2, 4, "rm_stop", 80.0))

    def test_trades_equal_detects_diff(self):
        wd = [False] * 8; wd[3] = True
        a = self._run(10, wd); b = self._run(None, wd)
        ok, why = RT.trades_equal(a, b)
        self.assertFalse(ok)
        ok, why = RT.trades_equal(a, copy.deepcopy(a))
        self.assertTrue(ok)


def _src(name):
    """Anchor source copies live IN kit/ (committed) so tests also run on the GH runner."""
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        p = os.path.join(os.path.dirname(os.path.dirname(HERE)), name)
    return p


class TestEmbeddedAnchors(unittest.TestCase):
    def test_aug_anchors_match_sources(self):
        aug3 = json.load(open(_src("july_lane_aug_anchors.json"), encoding="utf-8"))
        by = {a["id"]: a["anchor"] for a in GRID["aug_anchor_cells"]}
        for cid, a in aug3.items():
            self.assertEqual(by[cid], a)
        r2 = json.load(open(os.path.join(HERE, "refine_cells_r2.json"), encoding="utf-8"))
        champ = [c for c in r2["cells"] if c["id"] == "T10_15_20_K5_TH7"][0]["focus_anchor"]
        self.assertEqual(by["T10_15_20_K5_TH7"], {k: champ[k] for k in RT.ANCHOR_KEYS})

    def test_passive_anchor_matches_census(self):
        pl = json.load(open(_src("july_lane_passive_anchor.json"), encoding="utf-8"))
        self.assertEqual(GRID["july_corpus_gate"]["passive_long_anchor"], pl)


if __name__ == "__main__":
    unittest.main(verbosity=2)
