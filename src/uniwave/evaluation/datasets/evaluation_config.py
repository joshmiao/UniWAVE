"""Read explicit training dataset wrappers without constructing training datasets."""
MEMORY = 'uniwave_v2.window_memory.RoboDojoWindowMemoryDataset'
HUE_MEMORY = 'uniwave_v2.robodojo_hue.RoboDojoHueWindowMemoryDataset'
VARIANTS = 'uniwave_v2.robodojo_variants.RoboDojoWindowVariantDataset'
HUE_LEAVES = {
    'uniwave_v2.robodojo_hue.RoboDojoHueObservationDataset',
    'uniwave_v2.robodojo_hue.RoboDojoHueObservationPointmapDataset',
}
LEGACY_DOJO_LEAVES = {
    'uniwave_v2.dataset.RoboDojoActionImageDataset',
    'uniwave_v2.robodojo_rgb_color.RoboDojoColorDataset',
    'uniwave_v2.pointmap_dataset.RoboDojoPointmapDataset',
    'uniwave_v2.robodojo_rgb_color.RoboDojoColorPointmapDataset',
    'uniwave_v2.window_observation.RoboDojoWindowObservationDataset',
    'uniwave_v2.window_observation.RoboDojoWindowObservationPointmapDataset',
}

# Exact relocated identities only; comparisons never rewrite caller config mappings.
MOVED_DATA_TARGETS = {'uniwave_v2.dataset.RoboDojoActionImageDataset': 'uniwave.data.robodojo.dataset.RoboDojoActionImageDataset',
 'uniwave_v2.pointmap_dataset.RoboDojoPointmapDataset': 'uniwave.data.pointmap_dataset.RoboDojoPointmapDataset',
 'uniwave_v2.robodojo_hue.RoboDojoHueObservationDataset': 'uniwave.data.robodojo.robodojo_hue.RoboDojoHueObservationDataset',
 'uniwave_v2.robodojo_hue.RoboDojoHueObservationPointmapDataset': 'uniwave.data.robodojo.robodojo_hue.RoboDojoHueObservationPointmapDataset',
 'uniwave_v2.robodojo_hue.RoboDojoHueWindowMemoryDataset': 'uniwave.data.robodojo.robodojo_hue.RoboDojoHueWindowMemoryDataset',
 'uniwave_v2.robodojo_rgb_color.RoboDojoColorDataset': 'uniwave.data.robodojo.robodojo_rgb_color.RoboDojoColorDataset',
 'uniwave_v2.robodojo_rgb_color.RoboDojoColorPointmapDataset': 'uniwave.data.robodojo.robodojo_rgb_color.RoboDojoColorPointmapDataset',
 'uniwave_v2.robodojo_variants.RoboDojoWindowVariantDataset': 'uniwave.data.robodojo.robodojo_variants.RoboDojoWindowVariantDataset',
 'uniwave_v2.robotwin_appearance_training.RoboTwinAppearanceLatentDataset': 'uniwave.data.robotwin.robotwin_appearance_training.RoboTwinAppearanceLatentDataset',
 'uniwave_v2.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset': 'uniwave.data.robotwin.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset',
 'uniwave_v2.robotwin_spatial_training.RoboTwinSpatialLatentDataset': 'uniwave.data.robotwin.robotwin_spatial_training.RoboTwinSpatialLatentDataset',
 'uniwave_v2.robotwin_training.RoboTwinLatentDataset': 'uniwave.data.robotwin.robotwin_training.RoboTwinLatentDataset',
 'uniwave_v2.robotwin_training.RoboTwinSelectedLatentDataset': 'uniwave.data.robotwin.robotwin_training.RoboTwinSelectedLatentDataset',
 'uniwave_v2.window_memory.RoboDojoWindowMemoryDataset': 'uniwave.data.robodojo.window_memory.RoboDojoWindowMemoryDataset',
 'uniwave_v2.window_observation.RoboDojoWindowObservationDataset': 'uniwave.data.augmentation.window_observation.RoboDojoWindowObservationDataset',
 'uniwave_v2.window_observation.RoboDojoWindowObservationPointmapDataset': 'uniwave.data.augmentation.window_observation.RoboDojoWindowObservationPointmapDataset',
 'uniwave_v2.window_observation_training.RoboTwinWindowObservationLatentDataset': 'uniwave.data.augmentation.window_observation_training.RoboTwinWindowObservationLatentDataset'}

def target_matches(target, legacy):
    public = MOVED_DATA_TARGETS[legacy]
    historical_moved = public.replace("uniwave.", "uniwave_v2.", 1)
    return target in (legacy, historical_moved, public)


def target_in(target, legacy_targets):
    return any(target_matches(target, legacy) for legacy in legacy_targets)


def evaluation_source(config):
    """Return original mappings; callers must not mutate this view of the config."""
    data = config['data']['train']
    if not isinstance(data, dict):
        raise ValueError('Explicit training dataset mapping required')
    variants = None
    if target_matches(data.get('_target_'), VARIANTS):
        variants = data
        if set(data) != {'_target_', 'dataset', 'rgb_variant_cache_dirs', 'memory_variant_cache_dirs'}:
            raise ValueError('Unknown window variant wrapper fields')
        if not isinstance(data.get('dataset'), dict) or not target_matches(data['dataset'].get('_target_'), HUE_MEMORY):
            raise ValueError('Six variants require the explicit Hue memory reader')
        for stream in ('rgb', 'memory'):
            roots = data[stream + '_variant_cache_dirs']
            if (not isinstance(roots, list) or len(roots) != 6
                    or any(not isinstance(p, str) or not p for p in roots) or len(set(roots)) != 6):
                raise ValueError('Six distinct explicit Hue variant caches required')
        data = data['dataset']
    memory = None
    if target_in(data.get('_target_'), (MEMORY, HUE_MEMORY)):
        memory = data
        if set(data) - {'_target_', 'dataset', 'memory_cache_dir', 'max_open_shards'}:
            raise ValueError('Unknown memory wrapper fields')
        leaf = data.get('dataset')
        accepted = HUE_LEAVES if target_matches(data['_target_'], HUE_MEMORY) else LEGACY_DOJO_LEAVES
        if not isinstance(leaf, dict) or not target_in(leaf.get('_target_'), accepted):
            raise ValueError('Memory requires one explicit matching Dojo dataset leaf')
        if not isinstance(data.get('memory_cache_dir'), str) or not data['memory_cache_dir']:
            raise ValueError('Explicit complete memory cache required')
        data = leaf
    if variants is not None:
        if (variants['rgb_variant_cache_dirs'][0] != data.get('rgb_cache_dir')
                or variants['memory_variant_cache_dirs'][0] != memory['memory_cache_dir']):
            raise ValueError('Hue variant zero binding differs')
    # New Hue readers always declare their actual horizon; never default silently.
    if target_in(data.get('_target_'), HUE_LEAVES) and 'horizon' not in data and 'num_frames' not in data:
        raise ValueError('Hue evaluation requires the explicit configured horizon')
    return dict(leaf=data, memory=memory, variants=variants)


def evaluation_leaf(config):
    from uniwave.evaluation.datasets.evaluation_config import evaluation_source
    return evaluation_source(config)['leaf']


ROBOTWIN_APPEARANCE_FACTORIES={
 'uniwave_v2.robotwin_appearance_training.RoboTwinAppearanceLatentDataset',
 'uniwave_v2.robotwin_rand_appearance_training.RoboTwinRandGeometryAllLatentDataset'}
ROBOTWIN_FACTORIES=ROBOTWIN_APPEARANCE_FACTORIES | {
 'uniwave_v2.robotwin_training.RoboTwinLatentDataset',
 'uniwave_v2.robotwin_training.RoboTwinSelectedLatentDataset',
 'uniwave_v2.robotwin_spatial_training.RoboTwinSpatialLatentDataset',
 'uniwave_v2.window_observation_training.RoboTwinWindowObservationLatentDataset'}
DOJO_FACTORIES={
 'uniwave_v2.robodojo_hue.RoboDojoHueObservationDataset',
 'uniwave_v2.robodojo_hue.RoboDojoHueObservationPointmapDataset',
 'uniwave_v2.dataset.RoboDojoActionImageDataset',
 'uniwave_v2.robodojo_rgb_color.RoboDojoColorDataset',
 'uniwave_v2.pointmap_dataset.RoboDojoPointmapDataset',
 'uniwave_v2.robodojo_rgb_color.RoboDojoColorPointmapDataset',
 'uniwave_v2.window_observation.RoboDojoWindowObservationDataset',
 'uniwave_v2.window_observation.RoboDojoWindowObservationPointmapDataset'}



def evaluation_domain(config):
    """Resolve the exact registered training domain without importing datasets."""
    if not isinstance(config, dict) or not isinstance(config.get('data'), dict) or 'train' not in config['data']:
        raise ValueError('An explicit training dataset is required to identify the model domain')
    target = evaluation_leaf(config).get('_target_')
    if target_in(target, ROBOTWIN_FACTORIES):
        return 'robotwin'
    if target_in(target, DOJO_FACTORIES):
        return 'robodojo'
    raise ValueError('Unknown evaluation dataset factory: ' + str(target))
