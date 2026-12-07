"""Score generated P from an existing inference output; never call inference."""
import numpy as np
import torch
from uniwave.representation.pointmap_decode import decode_pointmap,POINTMAP_DECODE_CONTRACT
from uniwave.evaluation.metrics.pointmap_metrics import evaluate_pointmap,aggregate_pointmap_windows

class GeneratedPointMapScorer:
    def __init__(self,dataset,model,windows):
        self.dataset,self.model,self.windows=dataset,model,windows
        self.records=[];self.visual_candidates={};self.visual_scores=[]
        self.progress={'status':'INCOMPLETE','planned_windows':len(windows),'scored_windows':0,
            'missing_manifest_indices':list(range(len(windows))),'windows':self.records,'summary':None}

    @torch.inference_mode()
    def add(self,index,output,*,inference_error=None):
        if index!=len(self.records):raise ValueError('Point Map scores require original complete manifest order')
        window=self.windows[index];error=inference_error
        try:
            if error is not None:raise ValueError(str(error))
            latent=output['pointmap_latents']
            if tuple(latent.shape)!=(1,48,3,24,20):raise ValueError('Expected generated P [1,48,3,24,20]')
            if not bool(torch.isfinite(latent).all()):raise ValueError('Nonfinite generated P')
            pixels=decode_pointmap(self.model.vae,latent,device=self.model.device)
            if tuple(pixels.shape)!=(1,3,9,384,320):raise ValueError('Expected decoded P [1,3,9,384,320]')
            prediction=pixels[0].float().cpu().numpy()
        except Exception as exc:
            error={'type':type(exc).__name__,'message':str(exc)}
            prediction=np.full((3,9,384,320),np.nan,dtype=np.float32)
        # Labels enter the scorer only after the existing inference has returned.
        if hasattr(self.dataset,'source_geometry'):
            xyz,valid=self.dataset.source_geometry(window['episode_index'],window['frame_index'])
        else:
            from uniwave.evaluation.datasets.pointmap_source import source_geometry
            xyz,valid=source_geometry(self.dataset,window['episode_index'],window['frame_index'])
        result=evaluate_pointmap(prediction,xyz,valid,self.dataset.pointmap_contract,
            episode_index=window['episode_index'],start_frame=window['frame_index'])
        result.update(manifest_index=index,task_name=window.get('task_name',window['task']),
            cohort=window.get('cohort'),inference_error=error,status='FAILED' if error or result['window_failed'] else 'COMPLETE')
        self.records.append(result)
        self.progress.update(scored_windows=len(self.records),missing_manifest_indices=list(range(len(self.records),len(self.windows))))
        from uniwave.evaluation.metrics.stage_evaluation import REPRESENTATIVE_INDICES
        errors=[result['scopes']['future_frames']['all_valid_raw_gt'][c]['metrics']['depth_rmse_m']
                for c in self.dataset.pointmap_contract['cameras']]
        self.visual_scores.append(float(np.mean(errors)) if all(v is not None for v in errors) else float('inf'))
        fixed=set(REPRESENTATIVE_INDICES)&set(range(len(self.windows)))
        worst=sorted((i for i in range(len(self.visual_scores)) if i not in fixed),
            key=lambda i:(-self.visual_scores[i],i))[:2]
        chosen=fixed|set(worst)
        if index in chosen:self.visual_candidates[index]=(prediction,xyz,valid,window)
        self.visual_candidates={i:v for i,v in self.visual_candidates.items() if i in chosen}
        return {'status':result['status'],'manifest_index':index,'error':error}

    def report(self):
        complete=len(self.records)==len(self.windows)
        value={'status':'COMPLETE' if complete else 'INCOMPLETE',
            'planned_windows':len(self.windows),'scored_windows':len(self.records),
            'missing_manifest_indices':list(range(len(self.records),len(self.windows))),
            'decoder_contract':dict(POINTMAP_DECODE_CONTRACT),'same_inference_output':True,
            'pointmap_ground_truth_passed_to_model':False,'initial_pointmap_is_predicted':True,
            'summary':aggregate_pointmap_windows(self.records) if complete else None,'windows':self.records}
        if complete and hasattr(self.dataset,'context_for_window'):
            value['cohorts']={c:aggregate_pointmap_windows([r for r in self.records if r.get('cohort')==c])
                for c in dict.fromkeys(r.get('cohort') for r in self.records) if c is not None}
        return value

    def write_previews(self,output):
        from pathlib import Path
        from uniwave.evaluation.visualization.pointmap_preview import render_preview
        root=Path(output)/'pointmap_previews';root.mkdir(parents=True,exist_ok=True)
        visuals=[]
        for index,(prediction,xyz,valid,window) in sorted(self.visual_candidates.items()):
            path=root/f'window_{index:04d}.png'
            try:
                if path.exists() or path.with_suffix('.npz').exists():raise FileExistsError(path)
                np.savez_compressed(path.with_suffix('.npz'),prediction=prediction,source_xyz_m=xyz,valid=valid)
                render_preview(path,prediction,xyz,valid,self.dataset.pointmap_contract,
                    f"same inference | ep{window['episode_index']} start{window['frame_index']}")
                visuals.append({'manifest_index':index,'path':str(path),'tensors':str(path.with_suffix('.npz'))})
            except Exception as exc:
                visuals.append({'manifest_index':index,'error':str(exc),'error_type':type(exc).__name__})
        self.visual_candidates.clear()
        return visuals
