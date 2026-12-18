# -*- coding: utf-8 -*-
"""Offline C4 formula and causal-history tests. No market data, network or Bybit inputs."""
import os,sys,socket,numpy as np
def blocked(*a,**k): raise RuntimeError("offline C4 tests forbid network access")
socket.socket.connect=blocked
socket.socket.connect_ex=blocked
socket.create_connection=blocked
socket.getaddrinfo=blocked
socket.gethostbyname=blocked
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import big_extra_c4_study as C
assert abs(C.c4_scalar([0.3,0.3,0.3,0.3],1)-1.0)<1e-12
assert abs(C.c4_scalar([0.1,0.3,0.3,0.3],1)-0.4)<1e-12
assert abs(C.c4_scalar([-0.1,-0.3,-0.3,-0.3],-1)-0.4)<1e-12
assert C.c4_scalar([-0.1,0.3,0.3,0.3],1)==0.0

# Four prior active days form the threshold; today's decision cannot train itself.
hist=[0.1,0.2,0.3]
dn=np.zeros(4,bool);up=np.zeros(4,bool);up[1]=True
rate=np.full((4,4),0.4)
first=C.apply_c4_day_gate(dn,up,rate,hist)
assert first["warmup"] and first["accepted_count"]==1 and len(hist)==4

# Below-q25 entry is rejected.
prior=[0.6,0.7,0.8,0.9]
dn[:]=False;up[:]=False;up[2]=True
rate[:]=[0.01,0.4,0.4,0.4]
second=C.apply_c4_day_gate(dn,up,rate,prior)
assert abs(second["prior_q25"]-np.quantile([0.6,0.7,0.8,0.9],0.25))<1e-12
assert second["rejected_count"]==1 and second["accepted_count"]==0

# Even if q25 is exactly zero, absence of 5m same-direction support is rejected post-warm-up.
zero_prior=[0.0,0.0,0.0,0.0]
dn[:]=False;up[:]=False;up[0]=True
rate[:]=[-0.1,0.3,0.3,0.3]
zero=C.apply_c4_day_gate(dn,up,rate,zero_prior)
assert zero["prior_q25"]==0.0 and zero["rejected_count"]==1 and zero["accepted_count"]==0

# No-signal days do not enter the active-day history.
empty_h=[0.2,0.3,0.4,0.5]
empty=C.apply_c4_day_gate(np.zeros(4,bool),np.zeros(4,bool),rate,empty_h)
assert empty["signal_count"]==0 and len(empty_h)==4

# Every event on one UTC day sees the same frozen threshold.
same_h=[0.1,0.2,0.3,0.4]
dn[:]=False;up[:]=False;up[[0,1]]=True;rate[:]=0.5
same=C.apply_c4_day_gate(dn,up,rate,same_h)
assert same["accepted_count"]==2 and len(same_h)==5
print("ALL C4 TESTS PASS",flush=True)
