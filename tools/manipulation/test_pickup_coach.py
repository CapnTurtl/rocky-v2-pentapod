"""Small deterministic checks with the original box and no GPU dependency."""
from types import SimpleNamespace
from pickup_coach import Coach
from pickup_session import scene
from rocky_skills import Proposal
from grasp_recovery import shift,Motion
import numpy as np

def test_memory():
    a=Coach(77)
    g=Proposal(np.array([.04,-.28,.03]),np.array([0,0,-1]),.04,.9,'test')
    a.c=SimpleNamespace(chosen=[g])
    a.remember('test',False)
    other=Proposal(g.center+[.025,0,0],g.axis,.04,.8,'test')
    assert len(a.filter([g,other]))==1 and a.filter([g,other])[0] is other

def test_view_and_limits():
    c,_,width,_=scene(50000)
    a=Coach(77)
    a.start(c,width)
    before=c.lab.d.camera('a075v_rgb').xpos.copy()
    shift(Motion(c),np.array([-.006,.008,0]))
    moved=np.linalg.norm(before-c.lab.d.camera('a075v_rgb').xpos)
    assert moved>.001 and c.lab.robot.info()['tilt_deg']<15
    a.prev=c.lab.d.ctrl.copy()
    for sign in [1,-1]:
        for _ in range(25):
            prev=a.prev.copy()
            cmd=a.command(sign*np.full(17,10.),'test')
            assert np.all(abs(cmd-prev)<=.02*a.speed+1e-8)
            assert np.all(cmd[:15]>=a.limits[:,0]) and np.all(cmd[:15]<=a.limits[:,1])
            assert np.all(cmd[15:]>=0) and np.all(cmd[15:]<=np.pi/3)
    print('Active view movement (mm)',moved*1000)

if __name__=='__main__':
    test_memory()
    test_view_and_limits()
    print('Checks passed')
