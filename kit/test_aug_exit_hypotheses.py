# -*- coding: utf-8 -*-
import unittest, os, json
import numpy as np
import seal_guard as SG
from aug_exit_hypotheses import simulate_trade_ohlc, true_range_and_atr20, validate_grid, run_one_cell

def day(n, open_=100.0, high=100.0, low=100.0, close=100.0):
    return {"O":np.full(n,open_,dtype=float),"H":np.full(n,high,dtype=float),
            "L":np.full(n,low,dtype=float),"C":np.full(n,close,dtype=float)}

def base_trade(side=1,end=4,reason="end"):
    return {"sig":0,"entry":1,"exit":end,"side":side,"gross":0.0,"reason":reason,
            "hold":end-1,"ep":100.0,"xp":100.0}

class TestAugExitOHLC(unittest.TestCase):
    def test_predeclared_grid_and_source_hashes(self):
        here=os.path.dirname(os.path.abspath(__file__))
        grid_path=os.path.join(here,"aug_exit_hypotheses.json")
        engine_path=os.path.join(here,"..","engine","analyze_locked.py")
        with open(grid_path,encoding="utf-8") as f:
            grid=json.load(f)
        self.assertTrue(validate_grid(grid,SG.load_config(),engine_path,grid_path))

    def test_synthetic_cell_replay_keeps_fixed_entry_cohort(self):
        here=os.path.dirname(os.path.abspath(__file__))
        engine_path=os.path.join(here,"..","engine","analyze_locked.py")
        cfg=SG.load_config()
        A=SG.load_engine(engine_path,cfg)
        n=1440; t=np.arange(n,dtype=float)
        px=0.5+0.0000005*t
        buy=np.full((n,4),100.0); sell=np.full((n,4),100.0)
        buy[100:200,:]=200.0; sell[100:200,:]=100.0
        buy[200:300,:]=100.0; sell[200:300,:]=200.0
        d={"O":px.copy(),"H":px*1.0001,"L":px*0.9999,"C":px.copy(),
           "cb":buy,"cs":sell,"mins":1785542400000+(np.arange(n,dtype=np.int64)*60000)}
        with open(os.path.join(here,"aug_exit_hypotheses.json"),encoding="utf-8") as f:
            grid=json.load(f)
        cell={"id":"SYNTHETIC_D10_20","rank":1,"windows":[10,20],"k":3,"th":0.07,"side":"both"}
        base,rows=run_one_cell(A,{"2026-08-01":d},["2026-08-01"],cfg,cell,grid["variants"],cfg["frozen"]["LO"],n)
        self.assertEqual(len(rows),11)
        for r in rows:
            self.assertEqual(r["trades"],base["trades"])
            self.assertEqual(r["improved_trades"]+r["worsened_trades"]+r["unchanged_trades"],base["trades"])

    def test_fee_step_stop_activates_next_bar(self):
        d=day(5)
        d["H"][1]=100.10
        d["C"][1]=100.05
        d["L"][2]=99.95
        d["O"][2]=100.02
        v={"id":"step","family":"fee_step","step":10.0}
        tr=simulate_trade_ohlc(d,base_trade(),v,0.006,np.full(5,45.0))
        self.assertEqual(tr["exit"],2)
        self.assertEqual(tr["reason"],"dynamic_stop")
        self.assertAlmostEqual(tr["xp"],100.0,places=6)

    def test_gap_through_stop_fills_at_open(self):
        d=day(5)
        d["H"][1]=100.10
        d["C"][1]=100.05
        d["O"][2]=99.80
        d["L"][2]=99.70
        v={"id":"step","family":"fee_step","step":10.0}
        tr=simulate_trade_ohlc(d,base_trade(),v,0.006,np.full(5,45.0))
        self.assertEqual(tr["reason"],"dynamic_stop")
        self.assertAlmostEqual(tr["xp"],99.80,places=6)

    def test_short_fee_step_uses_adverse_high_and_stop(self):
        d=day(5)
        d["L"][1]=99.80
        d["C"][1]=99.90
        d["O"][2]=99.95
        d["H"][2]=100.05
        v={"id":"step","family":"fee_step","step":10.0}
        tr=simulate_trade_ohlc(d,base_trade(side=-1),v,0.006,np.full(5,45.0))
        self.assertEqual(tr["exit"],2)
        self.assertEqual(tr["reason"],"dynamic_stop")
        self.assertAlmostEqual(tr["xp"],99.95,places=6)

    def test_stall_8m_asrun_control(self):
        d=day(30,open_=100.11,high=100.30,low=100.05,close=100.11)
        d["H"][1]=100.40
        d["C"][1]=100.20
        d["H"][2:]=100.30
        v={"id":"stall8","family":"stall_retrace","activation":30.0,"stale":8,"giveback":0.60}
        tr=simulate_trade_ohlc(d,base_trade(end=25),v,0.006,np.full(30,45.0))
        self.assertEqual(tr["reason"],"stall_exit")
        self.assertEqual(tr["exit"],9)

    def test_corrected_15m_gate_is_not_8m(self):
        d=day(30,open_=100.11,high=100.30,low=100.05,close=100.11)
        d["H"][1]=100.40
        d["C"][1]=100.20
        d["H"][2:]=100.30
        v={"id":"stall15","family":"stall_retrace","activation":30.0,"stale":15,"giveback":0.60}
        tr=simulate_trade_ohlc(d,base_trade(end=25),v,0.006,np.full(30,45.0))
        self.assertEqual(tr["reason"],"stall_exit")
        self.assertEqual(tr["exit"],16)

    def test_corrected_20m_gate_uses_20_completed_minutes(self):
        d=day(32,open_=100.11,high=100.30,low=100.05,close=100.11)
        d["H"][1]=100.40
        d["C"][1]=100.20
        d["H"][2:]=100.30
        v={"id":"stall20","family":"stall_retrace","activation":40.0,"stale":20,"giveback":0.70}
        tr=simulate_trade_ohlc(d,base_trade(end=27),v,0.006,np.full(32,45.0))
        self.assertEqual(tr["reason"],"stall_exit")
        self.assertEqual(tr["exit"],21)

    def test_atr_uses_only_prior_completed_bars(self):
        d=day(4)
        d["H"][:]=[101.0,110.0,103.0,104.0]
        d["L"][:]=[99.0,90.0,101.0,102.0]
        d["C"][:]=[100.0,100.0,102.0,103.0]
        tr,dist=true_range_and_atr20(d)
        self.assertAlmostEqual(tr[0],2.0)
        # dist[1] uses only tr[0], not the large range of minute 1.
        self.assertAlmostEqual(dist[1],2.0/100.0*10000.0)
        self.assertAlmostEqual(dist[2],(2.0+20.0)/2.0/100.0*10000.0)

if __name__=="__main__":
    unittest.main(verbosity=2)
