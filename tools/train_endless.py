"""Three-hour terrain fine tuning, atomic checkpoints and iteration heartbeat."""
import os
from pathlib import Path
import json
import time
from dataclasses import replace

ROOT=Path(__file__).resolve().parent
os.environ['WARP_CACHE_PATH']=str(ROOT/'warp_cache')
os.environ['PYTHONIOENCODING']='utf-8'
import torch
torch.set_num_threads(2)
import mjlab.tasks
from rocky_endless_terrain import TASK, EXPERIMENT
from mjlab.tasks.velocity.config.rocky_v2.imitation import WaveRunner
from mjlab.scripts.train import TrainConfig,launch_training
from rsl_rl.utils.logger import Logger

Logger._store_code_state=lambda self: []
seed=Path(os.environ['ROCKY_SEED'])
window=ROOT/'endless_window.json'
heartbeat=ROOT/'endless_heartbeat.json'
original_learn=WaveRunner.learn
original_save=WaveRunner.save

def replace_with_retry(temp,target):
    for attempt in range(20):
        try:
            os.replace(temp,target)
            return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05)

def atomic_save(self,path,infos=None):
    target=Path(path)
    temp=target.with_suffix('.partial')
    original_save(self,str(temp),infos)
    replace_with_retry(temp,target)

class Finished(Exception):
    pass

def timed_learn(self,*args,**kwargs):
    logger=self.logger.log
    def log_and_check(*a,**kw):
        logger(*a,**kw)
        now=time.time()
        if not window.exists():
            window.write_text(json.dumps({'start':now,'deadline':now+10800,'hours':3},indent=2))
        deadline=json.loads(window.read_text())['deadline']
        record={'updated':now,'iteration':int(self.current_learning_iteration),
                'log_dir':str(self.logger.log_dir),'worker_pid':os.getpid(),'deadline':deadline,
                'collection_seconds':kw.get('collect_time'),'learning_seconds':kw.get('learn_time')}
        temp=heartbeat.with_suffix('.tmp')
        try:
            temp.write_text(json.dumps(record,indent=2))
            replace_with_retry(temp,heartbeat)
        except OSError as exc:
            # Telemetry must never abort a valid optimizer update on Windows.
            print(f'Progress file busy, will retry next iteration: {exc}',flush=True)
        if now>=deadline or (ROOT/'STOP_ENDLESS').exists():
            self.save(str(Path(self.logger.log_dir)/f'model_{self.current_learning_iteration}.pt'))
            self.logger.stop_logging_writer()
            print('Training window finished and checkpoint saved',flush=True)
            raise Finished()
    self.logger.log=log_and_check
    try:original_learn(self,*args,**kwargs)
    except Finished:pass
    finally:self.logger.log=logger

WaveRunner.learn=timed_learn
WaveRunner.save=atomic_save
cfg=TrainConfig.from_task(TASK)
cfg=replace(cfg,log_root=str(ROOT/'logs'))
cfg.agent.resume=True
cfg.agent.load_run=seed.parent.name
cfg.agent.load_checkpoint=seed.name
cfg.agent.max_iterations=100000
cfg.agent.run_name='periodic_terrain'
cfg.env.scene.num_envs=int(os.environ.get('ROCKY_NUM_ENVS','128'))
cfg.env.sim.nan_guard.enabled=True
launch_training(TASK,cfg)
