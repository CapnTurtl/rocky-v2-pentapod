"""Cosmetic bracket dimensions in mm in the gripper-facing frame."""
import numpy as np

def parts(turn, optical, pos):
    metal = '.55 .61 .69 1'
    dark = '.09 .13 .18 1'
    blue = '.10 .33 .47 1'
    def box(p,size,rot=np.eye(3),color=metal):
        return 'box', turn@np.array(p)/1000, turn@rot, np.array(size)/1000,color
    def beam(x,a,b,width):
        dy,dz=np.subtract(b,a)
        length=np.hypot(dy,dz)
        rot=np.array([[1,0,0],[0,dz/length,dy/length],[0,-dy/length,dz/length]])
        return box([x,*np.mean([a,b],axis=0)],[3,width,length+2],rot)
    yield box([0,-53,57],[54,50,4])
    yield box([0,-53,60],[42,38,3],color=dark)
    for side in (-1,1):
        x=21*side
        front=[(-75,59),(-80,86),(-86,113),(-92,140),(-99,173)]
        rear=[(-32,59),(-42,86),(-52,113),(-62,140),(-73,173)]
        for i in range(4):
            for edge in (front,rear):
                yield beam(x,edge[i],edge[i+1],5)
            a,b=(front,rear) if i%2==0 else (rear,front)
            yield beam(x,a[i],b[i+1],4)
            yield beam(x,front[i],rear[i],4)
        yield beam(x,front[-1],rear[-1],10)
        for y in (-70,-36):
            yield 'cylinder',turn@np.array([side*15,y,62])/1000,turn,[.003,.003],dark
        for offset,radius,height,color in [(20,10,4,blue),(24,7,3,metal),(26,4,2,dark)]:
            center=pos-.017*optical[:,2]+turn[:,0]*side*offset/1000
            yield 'cylinder',center,turn[:,[1,2,0]],[radius/1000,height/1000],color
    for y,z in [(-53,86),(-73,140)]:
        yield box([0,y,z],[42,5,4])
    for x,y,r in [(-8,4,5),(7,4,5),(7,-8,3)]:
        for depth,rad,col in [(-3,r+1,metal),(-2,r,dark),(-1,r*.62,blue)]:
            yield 'cylinder',pos+optical@np.array([x,y,depth])/1000,optical,[rad/1000,.001],col
