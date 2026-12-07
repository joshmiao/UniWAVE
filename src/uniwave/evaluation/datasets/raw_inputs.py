"""Shared evaluation input/visualization helper."""

def dataset_kwargs(config, *, require_text=True):
    from uniwave.inference.loader import timing
    from uniwave.evaluation.datasets.evaluation_config import evaluation_leaf
    train=evaluation_leaf(config);domain=timing(config)
    result=dict(dataset_root=train['dataset_root'],split='all',val_set_proportion=0.0,
        horizon=domain['horizon'],action_video_freq_ratio=domain['action_video_freq_ratio'],
        action_keyframe_stride=domain['action_keyframe_stride'],sample_stride=1,
        boundary_policy='error',require_text=require_text,renderer_config=train.get('renderer_config'))
    if train.get('text_embedding_cache_dir'):result['text_embedding_cache_dir']=train['text_embedding_cache_dir']
    for key in ('tail_policy','source_identity_path'):
        if train.get(key) is not None:result[key]=train[key]
    return result
