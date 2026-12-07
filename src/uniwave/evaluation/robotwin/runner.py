"""Run official RoboTwin tasks with independent simulator workers and local GPU servers."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import secrets

import yaml


def load_config(path):
    text=os.path.expandvars(Path(path).read_text())
    if '${' in text:raise ValueError('Unresolved environment variable in evaluation configuration')
    value=yaml.safe_load(text)
    for field in ('robotwin_root','output_root','model_python','simulator_python','source_root'):
        if not value['runtime'].get(field):raise ValueError('Explicit runtime.'+field+' required')
    return value


def thread_environment(threads):
    if int(threads)<1:raise ValueError('Positive CPU thread limit required')
    env=dict(os.environ)
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[name]=str(int(threads))
    env['PYTHONUNBUFFERED']='1'
    return env


def _stop(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait()


def attempt_outcome(directory, expected_episodes):
    """Use durable accepted/outcome ledgers; never retry an accepted population."""
    directory=Path(directory)
    def rows(name):
        path=directory/name
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    accepted=rows('accepted_episodes.jsonl');outcomes=rows('episodes.jsonl')
    for values in (accepted,outcomes):
        if len(values)>expected_episodes or [r['episode'] for r in values]!=list(range(len(values))):
            raise ValueError('Native episode ledger is duplicated, reordered or oversized')
    if any(type(row.get('success')) is not bool for row in outcomes):raise ValueError('Native success must be Boolean')
    if len(outcomes)>len(accepted) or any(a['seed']!=b['seed'] for a,b in zip(accepted,outcomes)):
        raise ValueError('Native outcomes differ from accepted seeds')
    if len(outcomes)==expected_episodes:
        return dict(status='COMPLETE',retryable=False,success_rate=sum(r['success'] for r in outcomes)/expected_episodes,
            accepted_episodes=len(accepted),completed_episodes=len(outcomes),policy_failures=sum(r.get('termination')=='policy_action_rejected' for r in outcomes))
    return dict(status='FAILED',retryable=not accepted,success_rate=None,accepted_episodes=len(accepted),
        completed_episodes=len(outcomes),policy_failures=sum(r.get('termination')=='policy_action_rejected' for r in outcomes),
        failure_kind='infrastructure_before_acceptance' if not accepted else 'incomplete_accepted_population')


def _task(root,output,python,server,task,task_config,evaluation,env,max_attempts,timeout,episode_id=None):
    if task_config not in ('demo_clean','demo_randomized'):raise ValueError('Expected official Clean/Randomized test config')
    suffix='clean' if task_config=='demo_clean' else 'random'
    task_output=output/task/task_config
    if episode_id is not None:task_output=task_output/f'episode_{episode_id:06d}'
    task_output.mkdir(parents=True,exist_ok=False)
    attempts=[]
    for attempt in range(max_attempts):
        directory=task_output/f'attempt_{attempt+1}';directory.mkdir()
        config={**evaluation,'task_name':task,'task_config':task_config,'policy_name':'uniwave_remote',
            'ckpt_setting':'uniwave','eval_output_dir':str(directory),'policy_server_host':'127.0.0.1',
            'policy_server_port':server['port'],'policy_server_authkey':server['authkey']}
        config['seed']=int(evaluation.get('environment_seed',42)) if episode_id is None else 7+episode_id
        if episode_id is not None:config['eval_num_episodes']=1
        path=directory/'policy.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        command=[str(python),'-u',str(root/'script/eval_policy.py'),'--config',str(path)]
        started=time.monotonic()
        with (directory/'worker.log').open('wb') as log:
            process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:_stop(process);code=-signal.SIGTERM
            except BaseException:_stop(process);raise
        record={'attempt':attempt+1,'exit_code':code,'seconds':time.monotonic()-started,'log':str(directory/'worker.log')}
        attempts.append(record)
        result=directory/f'_result_{suffix}.txt'
        outcome=attempt_outcome(directory,int(config.get('eval_num_episodes',100)))
        record.update(outcome)
        if outcome['status']=='COMPLETE':
            if code==0 and result.is_file():
                score=float(result.read_text().strip().splitlines()[-1])
                if abs(score-outcome['success_rate'])>1e-12:raise ValueError('Official success fraction differs from episode ledger')
            return dict(task=task,task_config=task_config,**outcome,
                episodes=config.get('eval_num_episodes',100),episode_id=episode_id,start_seed=100000*(1+config['seed']),
                episode_results=str(directory/'episodes.jsonl'),accepted_episode_results=str(directory/'accepted_episodes.jsonl'),
                result=str(result) if result.is_file() else None,finalization_failed=code!=0,attempts=attempts)
        if not outcome['retryable']:
            return dict(task=task,task_config=task_config,**outcome,episode_id=episode_id,
                episode_results=str(directory/'episodes.jsonl'),accepted_episode_results=str(directory/'accepted_episodes.jsonl'),attempts=attempts)

    return dict(task=task,task_config=task_config,status='FAILED',success_rate=None,episode_id=episode_id,attempts=attempts)


def run(config):
    from uniwave.evaluation.robotwin.server import rpc_call
    from uniwave.evaluation.runner import _sha
    runtime=config['runtime'];evaluation=config['evaluation'];batch=config.get('batch',{})
    root=Path(runtime['robotwin_root']).expanduser().resolve(strict=True)
    source=Path(runtime['source_root']).expanduser().resolve(strict=True)
    for path in (root/'script/eval_policy.py',root/'policy/uniwave_remote/__init__.py',root/'policy/uniwave_rollout.py',root/'uniwave_installation.json',source/'src/uniwave/evaluation/robotwin/server.py'):
        if not path.is_file():raise FileNotFoundError(path)
    from uniwave.evaluation.robotwin.assets import verify_native_assets
    verify_native_assets(root,evaluation['target_protocol'])
    output=Path(runtime['output_root']).expanduser().resolve();output.mkdir(parents=True,exist_ok=False)
    for key in ('model_python','simulator_python'):
        if not Path(runtime[key]).is_file():raise FileNotFoundError(runtime[key])
    tasks=evaluation['tasks'];task_configs=evaluation.get('task_configs',['demo_clean','demo_randomized'])
    if not tasks or len(set(tasks))!=len(tasks):raise ValueError('Explicit nonempty unique official task list required')
    for task in tasks:
        if Path(task).name!=task or not (root/'envs'/f'{task}.py').is_file():raise ValueError('Unknown official task '+task)
    gpu_ids=batch.get('gpu_ids',[0]);workers=int(batch.get('workers_per_gpu',5));max_attempts=int(runtime.get('max_attempts',2))
    if not gpu_ids or len(set(gpu_ids))!=len(gpu_ids) or workers<1 or max_attempts<1:raise ValueError('Invalid GPU/worker/attempt configuration')
    env=thread_environment(runtime.get('worker_cpu_threads',1));servers=[];logs=[];results=[]
    report={'schema':'uniwave-robotwin-native-evaluation-v1','status':'RUNNING','configuration':config,
        'workers_per_gpu':workers,'official_evaluator':'script/eval_policy.py','results':results,
        'identities':{'checkpoint_sha256':_sha(evaluation['checkpoint']),
            'model_config_sha256':_sha(evaluation['uniwave_config']),
            'target_protocol_sha256':_sha(evaluation['target_protocol']),
            'native_evaluator_sha256':_sha(root/'script/eval_policy.py'),
            'rollout_sha256':_sha(root/'policy/uniwave_rollout.py'),
            'native_base_task_sha256':_sha(root/'envs/_base_task.py')}}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    bank=evaluation.get('episode_seedbank')
    if bank is not None and bank!={'schema':'physical-wm-episode-seedbank-v1','base_seed':800000,'stride':100000}:
        raise ValueError('Unsupported fixed episode seedbank')
    episodes=int(evaluation.get('eval_num_episodes',100))
    if episodes<1:raise ValueError('Positive episode count required')
    jobs=[(task,cfg,ep) for task in tasks for cfg in task_configs for ep in (range(episodes) if bank else [None])]
    manifest=[dict(task=t,task_config=c,episode_id=e,start_seed=800000+e*100000 if e is not None else 100000*(1+int(evaluation.get('environment_seed',42)))) for t,c,e in jobs]
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    try:
        for index,gpu in enumerate(gpu_ids):
            server={'host':'127.0.0.1','port':int(batch.get('base_port',8765))+index,'authkey':secrets.token_hex(24),
                'max_batch_size':int(batch.get('max_batch_size',workers)),'max_wait_ms':float(batch.get('max_wait_ms',100)),
                'policy':{k:evaluation[k] for k in ('uniwave_config','checkpoint','target_protocol','decoder')}}
            for key in ('num_inference_steps','decoder_checkpoint'):
                if key in evaluation:server['policy'][key]=evaluation[key]
            server['policy'].update(seed=int(evaluation.get('policy_seed',42)),device='cuda:0')
            path=output/f'server_{index}.yaml';path.write_text(yaml.safe_dump(server));path.chmod(0o600)
            log=(output/f'server_{index}.log').open('wb');logs.append(log)
            child_env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu))
            process=subprocess.Popen([runtime['model_python'],'-u','-m','uniwave.evaluation.robotwin.server','--config',str(path)],
                cwd=source,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            servers.append((process,server,child_env))
            deadline=time.monotonic()+float(runtime.get('server_start_timeout_s',1800))
            while True:
                if process.poll() is not None:raise RuntimeError(f'Model server {index} exited; see server log')
                try:
                    if rpc_call(host=server['host'],port=server['port'],authkey=server['authkey'],request={'op':'ping'},timeout_s=1)['status']=='ready':break
                except (OSError,EOFError,TimeoutError):pass
                if time.monotonic()>deadline:raise TimeoutError('Model server start timed out')
                time.sleep(0.2)
        # Dedicated pool per GPU bounds native workers without changing task ordering/seeds.
        pools=[ThreadPoolExecutor(max_workers=workers) for _ in servers]
        try:
            futures=[]
            for i,(task,cfg,episode_id) in enumerate(jobs):
                lane=i%len(servers);process,server,child_env=servers[lane]
                futures.append(pools[lane].submit(_task,root,output,Path(runtime['simulator_python']),server,task,cfg,
                    evaluation,child_env,max_attempts,float(runtime.get('task_timeout_s',14400)),episode_id))
            for future in as_completed(futures):
                row=future.result();results.append(row)
                print(row['task'],row['task_config'],row['status'],flush=True)
                (output/'report.json').write_text(json.dumps(report,indent=2))
        finally:
            for pool in pools:pool.shutdown(wait=True,cancel_futures=True)
        report['status']='COMPLETE' if all(r['status']=='COMPLETE' for r in results) else 'FAILED'
        report['summary']={cfg:sum(r['success_rate'] for r in results if r['task_config']==cfg)/sum(r['task_config']==cfg for r in results)
            for cfg in task_configs} if report['status']=='COMPLETE' else None
    except BaseException as error:
        report.update(status='FAILED',error_type=type(error).__name__,error=str(error));raise
    finally:
        for process,server,_ in servers:_stop(process)
        for log in logs:log.close()
        (output/'report.json').write_text(json.dumps(report,indent=2))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path)
    args=parser.parse_args(argv)
    if run(load_config(args.config))['status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
