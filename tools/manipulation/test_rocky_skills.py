from rocky_skills import *
from pickup_session import scene
from unittest.mock import patch

def test_skills():
    c,_,width,_=scene(50000)
    table=openings(c.lab)
    assert np.all(np.diff(table)>0)
    assert strategies(table,.018,.018)[0]=='fingertip pinch'
    assert strategies(table,.22,.11)[0]=='closed-hand squeeze'
    assert strategies(table,.04,.09)==['enclose','tip and regrasp']
    assert strategies(table,.08,.008)[0]=='scoop and support'
    assert strategies(table,.05,.04,2)==['paired handles']
    p=c.pick[2].copy()
    camera=c.lab.d.camera('a075v_depth')
    R=camera.xmat.reshape(3,3)@np.diag([1,-1,-1])
    class Fake:
        def get_grasp(self,points,opts):
            assert points.shape[1]==3 and np.all(points[:,2]>0)
            return [SimpleNamespace(translation=R.T@(p-camera.xpos),
                rotation_matrix=R.T@np.array([[0,0,1],[0,1,0],[-1,0,0]]),
                width=.05,score=.9)]
    assert plan(c,width,Fake())[1]
    assert np.allclose(c.pick[2],p)
    with patch('rocky_skills.detect',return_value=[]):
        assert not plan(c,width,Fake())[1]
    print('routing and mock detector checks passed')

if __name__=='__main__':test_skills()
