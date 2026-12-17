# -*- coding: utf-8 -*-
import unittest,os,json
import numpy as np
import seal_guard as SG
from aug_exit_management import simulate_trade_ohlc,validate_grid,run_cell

def make_day(n):
    p=np.full(n,100.0)
    return {"O":p.copy(),"H":p.copy(),"L":p.copy(),"C":p.copy()}

def trade(side=1,end=4,reason="end",xp=100.0):
    return {"sig":0,"entry":1,"exit":end,"side":side,"gross":0.0,"reason":reason,
            "hold":end-1,"ep":100.0,"xp":xp}

class TestAugExitManagement(unittest.TestCase):
    def test_grid_and_source_hashes(self):
        here=os.path.dirname(os.path.abspath(__file__))
        grid_path=os.path.join(here,"aug_exit_management.json")
        engine_path=os.path.join(here,"..","engine","analyze_locked.py")
        with open(grid_path,encoding="utf-8") as f: g=json.load(f)
        self.assertTrue(validate_grid(g,engine_path,grid_path))

    def test_break_even_stop_activates_next_bar(self):
        d=make_day(5); d["H"][1]=100.30; d["C"][1]=100.15
        d["L"][2]=99.95; d["O"][2]=100.02
        v={"id":"BE_A30_L0","family":"BE","activation":30.0,"lock":0.0}
        r=simulate_trade_ohlc(d,trade(),v,0.006)
        self.assertEqual(r["reason"],"break_even")
        self.assertEqual(r["exit"],2)
        self.assertAlmostEqual(r["xp"],100.0,places=6)

    def test_short_fee_adjusted_break_even(self):
        d=make_day(5); d["L"][1]=99.70; d["C"][1]=99.85
        d["H"][2]=100.00; d["O"][2]=99.95
        v={"id":"BE_A30_L2p6","family":"BE","activation":30.0,"lock":2.6}
        r=simulate_trade_ohlc(d,trade(side=-1),v,0.006)
        self.assertEqual(r["reason"],"break_even")
        self.assertEqual(r["exit"],2)
        self.assertAlmostEqual(r["xp"],99.974,places=5)

    def test_partial_target_weighted_pnl(self):
        d=make_day(5); d["H"][1]=100.40; d["C"][1]=100.20
        v={"id":"PT_T30_Q25","family":"PT","target":30.0,"fraction":0.25}
        r=simulate_trade_ohlc(d,trade(end=3,reason="end",xp=100.20),v,0.006)
        self.assertTrue(r["partial_taken"])
        self.assertAlmostEqual(r["gross"],22.5,places=3)

    def test_stop_wins_when_stop_and_target_cross_same_candle(self):
        d=make_day(5); d["H"][1]=100.50; d["L"][1]=99.30
        v={"id":"PT_T30_Q50","family":"PT","target":30.0,"fraction":0.50}
        r=simulate_trade_ohlc(d,trade(),v,0.006)
        self.assertFalse(r["partial_taken"])
        self.assertEqual(r["reason"],"stop")
        self.assertAlmostEqual(r["xp"],99.40,places=6)

    def test_trailing_stop_activates_next_bar(self):
        d=make_day(5); d["H"][1]=100.50; d["C"][1]=100.30
        d["L"][2]=100.20; d["O"][2]=100.40
        v={"id":"TR_A20_D20","family":"TR","activation":20.0,"distance":20.0}
        r=simulate_trade_ohlc(d,trade(),v,0.006)
        self.assertEqual(r["reason"],"trailing")
        self.assertEqual(r["exit"],2)
        self.assertAlmostEqual(r["xp"],100.299,places=5)

    def test_synthetic_cell_keeps_fixed_trade_count_for_all_21_variants(self):
        here=os.path.dirname(os.path.abspath(__file__))
        engine_path=os.path.join(here,"..","engine","analyze_locked.py")
        cfg=SG.load_config(); A=SG.load_engine(engine_path,cfg)
        n=1440; t=np.arange(n,dtype=float); px=0.5+0.0000005*t
        buy=np.full((n,4),100.0); sell=np.full((n,4),100.0)
        buy[100:200,:]=200.0; sell[100:200,:]=100.0
        buy[200:300,:]=100.0; sell[200:300,:]=200.0
        d={"O":px.copy(),"H":px*1.0001,"L":px*0.9999,"C":px.copy(),
           "cb":buy,"cs":sell,"mins":1785542400000+(np.arange(n,dtype=np.int64)*60000)}
        with open(os.path.join(here,"aug_exit_management.json"),encoding="utf-8") as f: g=json.load(f)
        cell=g["cells"][0]
        base,rows=run_cell(A,{"2026-08-01":d},["2026-08-01"],cfg,cell,g["variants"],cfg["frozen"]["LO"],n)
        self.assertEqual(len(rows),21)
        for r in rows:
            self.assertEqual(r["trades"],base["trades"])
            self.assertEqual(r["improved_trades"]+r["worsened_trades"]+r["unchanged_trades"],base["trades"])

if __name__=="__main__":
    unittest.main(verbosity=2)
