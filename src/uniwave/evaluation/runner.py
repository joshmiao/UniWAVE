"""Fixed raw-source Policy, ACWM and IDM evaluation with complete-population metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback


def _write(path, value):
    from uniwave.evaluation.metrics.stage_evaluation import json_ready
    with Path(path).open('w') as stream:
        json.dump(json_ready(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def decode_actions(pixels, codec, decoder, target, *, decoders=('rule','cnn'), raw_predictions=None, glyph_valid=None):
    """Decode the same generated pixels; preserve all raw outputs before scoring."""
    import torch
    from uniwave.evaluation.metrics.stage_evaluation import summarize_eef
    if raw_predictions is None:
        decoded, diagnostics=codec.decode(pixels.movedim(1,2),normalized=True,return_diagnostics=True)
        glyph=diagnostics['valid_arm'][:,1:].reshape(32,2).cpu()
        values={'rule':decoded[:,1:].flatten(1,2)[0].detach().float().cpu()}
        if 'cnn' in decoders:
            if decoder is None:raise ValueError('CNN scoring requires the selected checkpoint decoder')
            values['cnn']=decoder.decode_video(pixels)[0].detach().float().cpu()
    else:
        if glyph_valid is None:raise ValueError('Raw prediction audit requires glyph validity')
        values=raw_predictions;glyph=glyph_valid.cpu()
    results={};validity={}
    for name in decoders:
        prediction=values[name]
        if prediction.shape!=(32,16):raise ValueError('Full32 raw decoder output required')
        arms=prediction.reshape(32,2,8)
        validity[name]=glyph & torch.isfinite(arms).all(-1) & ((arms[...,3:7].norm(dim=-1)-1).abs()<1e-3) & (arms[...,7]>=0) & (arms[...,7]<=1)
        results[name]=summarize_eef(prediction,target,validity[name])
    return results,values,validity


def evaluate(args):
    import numpy as np
    import torch
    from uniwave.inference.loader import read_config,load_model,timing
    from uniwave.evaluation.datasets.evaluation_dataset import evaluation_dataset,context_for_window
    from uniwave.evaluation.datasets.manifests import prepare_manifest
    from uniwave.evaluation.datasets.evaluation_memory import raw_memory_inputs,attach_memory_protocol
    from uniwave.evaluation.metrics.stage_evaluation import (encode_stage_conditions,assert_conditions_preserved,
        stage_contract,aggregate_idm,aggregate_rgb,future_rgb_metrics,json_ready)
    from uniwave.evaluation.metrics.stage_metrics import RGBMetrics
    from uniwave.evaluation.metrics.pointmap_evaluation import GeneratedPointMapScorer
    from uniwave.evaluation.metrics.fvd_metrics import make_fvd_panel

    config=read_config(args.config)
    stage='joint' if args.stage=='policy' else args.stage
    domain=timing(config)
    if domain['horizon']!=32 or domain['action_video_freq_ratio']!=4 or domain['action_keyframe_stride']!=1:
        raise ValueError('Fixed protocol requires full32/pack4, nine RGB frames and keyframe stride1')
    from uniwave.training.contracts import pure_method
    trained=pure_method(config['model'])
    if trained not in (args.stage, stage):
        raise ValueError(f'Evaluation method {args.stage} differs from pure trained method {trained}')
    output=Path(args.output).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    report={'schema':'uniwave-fixed-evaluation-v1','status':'RUNNING','stage':args.stage,
        'config':str(Path(args.config).resolve()),'checkpoint':str(Path(args.checkpoint).resolve()),
        'config_sha256':_sha(args.config),'checkpoint_sha256':_sha(args.checkpoint),
        'steps':args.steps,'seed':args.generation_seed,'device':args.device,
        'closed_loop_policy_performance_validated':False,'pointmap_ground_truth_passed_to_model':False,
        'action_estimator':'All complete GT commands and both arms; prediction quaternion unit normalization and gripper clamp [0,1] in CPU FP32; raw predictions and validity retained separately',
        'units':{'translation_mm':'millimeters','rotation_deg':'degrees, shortest quaternion angle','gripper_abs':'absolute normalized opening ratio'},
        'windows':[],'summary':None}
    _write(output/'report.json',report)
    dataset=None
    try:
        if args.benchmark_root:
            if args.pointmap_source_root or args.bind_depth_sources:raise ValueError('Raw source flags require the raw dataset route')
            from uniwave.evaluation.datasets.benchmark import FixedBenchmarkDataset
            dataset=FixedBenchmarkDataset(args.benchmark_root,config,subset=args.benchmark_subset,stage=args.stage,
                action_condition=args.action_condition,sample_ids=args.sample_ids)
            manifest=dataset.manifest(args.manifest,count=args.num_windows)
        else:
            if args.sample_ids or args.action_condition!='requested':raise ValueError('Sample IDs/achieved conditioning require --benchmark-root')
            dataset=evaluation_dataset(config,pointmap=bool(config['model'].get('enable_pointmap')),bind_depth_sources=args.bind_depth_sources,
                **({'pointmap_require_owned_sources':str(args.pointmap_source_root.resolve(strict=True))} if args.pointmap_source_root else {}))
            manifest=prepare_manifest(dataset,args.manifest,count=args.num_windows,seed=args.selection_seed)
        score_pointmap=bool(config['model'].get('enable_pointmap')) and getattr(dataset,'pointmap_ground_truth_available',True)
        (output/'manifest.json').write_bytes(Path(args.manifest).read_bytes())
        report.update(manifest_sha256=_sha(args.manifest),source_identity=manifest['source_identity'],num_windows=len(manifest['windows']),
            contract=stage_contract(stage,pointmap=bool(config['model'].get('enable_pointmap')),
                score_pointmap=score_pointmap,
                attention_contract=config['model'].get('attention_contract'),
                conditional_attention_contract=config['model'].get('conditional_attention_contract')))
        if hasattr(dataset,'result_source_binding'):report.update(dataset.result_source_binding(manifest['windows']))
        attach_memory_protocol(report,config)
        if hasattr(dataset,'memory_protocol') and config['model'].get('memory_frames',0):
            report['memory_protocol']=dataset.memory_protocol()
        model=load_model(config,args.checkpoint,device=args.device,external_decoder=args.decoder_checkpoint,model_root=args.model_root,
            load_text_encoder=bool(args.benchmark_root and args.stage=='policy'))
        if hasattr(dataset,'bind_model'):dataset.bind_model(model)
        codec=dataset.codec
        from uniwave.representation.action_codec_factory import codec_renderer_config
        if codec_renderer_config(codec)!=model.renderer_config:raise ValueError('Dataset/model action renderer differs')
        decoder=getattr(model,'action_decoder',None)
        metric=RGBMetrics(args.alexnet_weights,device=model.device) if stage!='idm' else None
        if metric:report['rgb_metric_provenance']=metric.provenance
        count=len(manifest['windows'])
        fvd=None
        if args.fvd_weights:
            if stage=='idm':raise ValueError('FVD is defined for predicted RGB only')
            if count<140:raise ValueError('FVD requires at least140 fixed windows (per cohort for RoboTwin)')
            fvd=make_fvd_panel(model,manifest,report['manifest_sha256'],
                {k:report[k] for k in ('checkpoint_sha256','stage','steps','seed')},args.fvd_weights,
                cache_root=output/'fvd_features',expected_windows=count,source_fps=dataset.info['fps'])
        pm=GeneratedPointMapScorer(dataset,model,manifest['windows']) if score_pointmap else None
        if config['model'].get('enable_pointmap') and not score_pointmap:
            report['pointmap']={'status':'NOT_SCORED_NO_GROUND_TRUTH','all_pointmaps_predicted':True,'ground_truth_passed_to_model':False}
        predictions={d:[] for d in args.decoders};validity={d:[] for d in args.decoders};targets=[]
        generic=None
        if stage in ('acwm','idm'):
            from uniwave.data.mode_prompts import load_generic_contexts
            if not config['model'].get('mode_prompt_contract'):
                raise ValueError('Conditional evaluation requires the checkpoint generic mode prompt contract')
            generic=load_generic_contexts(config['model']['mode_prompt_cache'])[stage]
        with (output/'windows.jsonl').open('x') as stream, torch.inference_mode():
            for index,window in enumerate(manifest['windows']):
                row=dict(window,index=index,seed=args.generation_seed+window.get('generation_seed_index',index))
                started=time.monotonic();outputs=None;pm_added=False
                try:
                    command,states=dataset.numeric_window(window['episode_index'],window['frame_index'])
                    rgb=dataset._rgb(window['episode_index'],window['frame_index']).unsqueeze(0)
                    action=codec.encode_video(states[:1],command.unsqueeze(0))
                    context,mask=generic if generic is not None else context_for_window(dataset,window['episode_index'],window['frame_index'])
                    rgb_condition,action_condition=encode_stage_conditions(model,stage,rgb,action)
                    memory=(dataset.memory_inputs(model,window['episode_index'],window['frame_index']) if hasattr(dataset,'memory_inputs') else
                        raw_memory_inputs(model,dataset,window['episode_index'],window['frame_index']))
                    outputs=model.infer_latents(condition_video_latents=rgb_condition,condition_action_latents=action_condition,
                        context=context.unsqueeze(0),context_mask=mask.unsqueeze(0),num_latent_frames=3,stage=stage,
                        num_inference_steps=args.steps,seed=row['seed'],**memory)
                    assert_conditions_preserved(outputs,rgb_condition,action_condition)
                    row['conditions_preserved_exactly']=True
                    arrays={'commands_gt':command.cpu().numpy(),'initial_state':states[0].cpu().numpy()}
                    if config['model'].get('enable_pointmap'):
                        arrays['pointmap_latents']=outputs['pointmap_latents'][0].float().cpu().numpy()
                    if stage!='idm':
                        predicted=model.vae.decode(outputs['video_latents'],device=model.device)
                        roundtrip=model.vae.decode(model._encode(rgb),device=model.device)
                        row['rgb_metrics']={name:future_rgb_metrics(metric,value,rgb) for name,value in
                            (('prediction',predicted),('gt_vae_roundtrip',roundtrip),('hold_current_rgb',rgb[:,:,:1].expand_as(rgb)))}
                        if fvd is not None:fvd.update(index,prediction=predicted,real=rgb,roundtrip=roundtrip)
                        if args.save_media:arrays.update(rgb_gt=rgb[0].cpu().numpy(),rgb_prediction=predicted[0].float().cpu().numpy())
                    if stage!='acwm':
                        pixels=model.vae.decode(outputs['action_image_latents'],device=model.device)
                        # Raw decoder outputs are saved before any metric validation.
                        decoded,diag=codec.decode(pixels.movedim(1,2),normalized=True,return_diagnostics=True)
                        arrays['rule_prediction']=decoded[:,1:].flatten(1,2)[0].float().cpu().numpy()
                        arrays['glyph_valid_arm']=diag['valid_arm'][:,1:].reshape(32,2).cpu().numpy()
                        if 'cnn' in args.decoders:
                            if decoder is None:raise ValueError('CNN evaluation requires trained decoder bound to checkpoint')
                            arrays['cnn_prediction']=decoder.decode_video(pixels)[0].float().cpu().numpy()
                        if args.save_media:arrays.update(action_gt=action[0].cpu().numpy(),action_prediction=pixels[0].float().cpu().numpy())
                        np.savez_compressed(output/f'window_{index:06d}.npz',**arrays)
                        row['decoders'],pred,valid=decode_actions(pixels,codec,decoder,command,decoders=args.decoders,
                            raw_predictions={name:torch.from_numpy(arrays[name+'_prediction']) for name in args.decoders},
                            glyph_valid=torch.from_numpy(arrays['glyph_valid_arm']))
                        for name in args.decoders:predictions[name].append(pred[name]);validity[name].append(valid[name])
                        targets.append(command.cpu())
                    else:np.savez_compressed(output/f'window_{index:06d}.npz',**arrays)
                    if pm:
                        row['pointmap']=pm.add(index,outputs);pm_added=True
                        if row['pointmap']['status']!='COMPLETE':raise ValueError('Generated Point Map scoring failed')
                    row['status']='COMPLETE'
                except Exception as error:
                    row.update(status='FAILED',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
                    if pm and not pm_added:row['pointmap']=pm.add(index,outputs or {},inference_error=error)
                row['seconds']=time.monotonic()-started
                report['windows'].append(row)
                stream.write(json.dumps(json_ready(row),allow_nan=False)+'\n');stream.flush()
                print(f"{index+1}/{count} {row['status']}",flush=True)
        failures=[r['index'] for r in report['windows'] if r['status']!='COMPLETE']
        report.update(status='FAILED' if failures else 'COMPLETE',failed_window_indices=failures)
        if not failures:
            summary={}
            if metric:summary['rgb']=aggregate_rgb(report['windows'])
            if targets:summary['action']=aggregate_idm({d:torch.stack(v) for d,v in predictions.items()},torch.stack(targets),
                {d:torch.stack(v) for d,v in validity.items()},[w['episode_index'] for w in manifest['windows']],decoders=args.decoders)
            report['summary']=summary
            report['summary_population']='All selected windows pooled; see cohort_summary for source-specific comparisons'
            cohorts=list(dict.fromkeys(w.get('cohort') for w in manifest['windows']))
            if cohorts!=[None]:
                report['cohort_summary']={}
                for cohort in cohorts:
                    indices=[i for i,w in enumerate(manifest['windows']) if w.get('cohort')==cohort]
                    rows=[report['windows'][i] for i in indices];group={}
                    if metric:group['rgb']=aggregate_rgb(rows)
                    if targets:group['action']=aggregate_idm({d:torch.stack([predictions[d][i] for i in indices]) for d in args.decoders},
                        torch.stack([targets[i] for i in indices]),{d:torch.stack([validity[d][i] for i in indices]) for d in args.decoders},
                        [manifest['windows'][i]['episode_index'] for i in indices],decoders=args.decoders)
                    report['cohort_summary'][cohort]=group
            if fvd:report['fvd']=fvd.finish()
        if pm:report['pointmap']=pm.report()
        _write(output/'report.json',report)
        return report
    except Exception as error:
        report.update(status='FAILED',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        _write(output/'report.json',report)
        raise
    finally:
        if dataset is not None and hasattr(dataset,'close'):dataset.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','manifest','output'):parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--stage',choices=('policy','acwm','idm'),required=True)
    parser.add_argument('--benchmark-root',type=Path,help='Published RoboDojo fixed NPZ benchmark root; bypasses raw training dataset paths')
    parser.add_argument('--benchmark-subset',choices=('training_full700','collected680'),default='training_full700')
    parser.add_argument('--action-condition',choices=('requested','achieved'),default='requested')
    parser.add_argument('--sample-ids',nargs='+',help='Explicit diagnostic subset; full benchmark is the default')
    parser.add_argument('--num-windows',type=int)
    parser.add_argument('--selection-seed',type=int,default=0)
    parser.add_argument('--generation-seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=10)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--model-root',type=Path)
    parser.add_argument('--bind-depth-sources',action='store_true',help='Bind raw RoboTwin depth files for an explicitly paired RGB/PM benchmark even with a no-PM model')
    parser.add_argument('--pointmap-source-root',type=Path,help='Explicit allowed raw Dojo depth-source root when an archived config requires ownership validation')
    parser.add_argument('--decoder-checkpoint',type=Path)
    parser.add_argument('--decoders',nargs='+',choices=('rule','cnn'),default=['rule','cnn'])
    parser.add_argument('--alexnet-weights',type=Path)
    parser.add_argument('--fvd-weights',type=Path)
    parser.add_argument('--save-media',action='store_true',help='Save RGB/Action Image tensors alongside per-window raw EEF arrays')
    args=parser.parse_args(argv)
    if args.steps<1 or (args.num_windows is not None and args.num_windows<1):parser.error('Positive steps/window count required')
    if len(set(args.decoders))!=len(args.decoders):parser.error('Decoder names must be unique')
    if args.stage!='idm' and args.alexnet_weights is None:parser.error('Policy/ACWM RGB metrics require --alexnet-weights')
    report=evaluate(args)
    if report['status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
