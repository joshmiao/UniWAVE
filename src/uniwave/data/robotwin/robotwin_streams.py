"""LeRobot v2.1 RGB/PM source factory for the existing independent-stream cache."""
from uniwave.data.source_layout import source_path
from collections import OrderedDict
from pathlib import Path
import hashlib, json, os
import av, numpy as np, torch
from uniwave.data.robodojo.dataset import episode_frame_indices, digest_json, compose_rgb_frames, TAIL_POLICY
from uniwave.data.latent_cache import publish_json
from uniwave.representation.pointmap_geometry import SLOT_SHAPES, compose_camera_xyz
from uniwave.data.robotwin.robotwin_adapter import CAMERAS, camera_xyz
from uniwave.data.augmentation.robotwin_color_jitter import parameters, apply


def stat_identity(path):
    s=Path(path).stat()
    return [s.st_size,s.st_mtime_ns]


def create_identity(root, output, stream, episodes=None):
    """One explicit CPU inventory of derived expected paths; no recursive walk."""
    root=Path(root).resolve();info=json.loads((root/'meta/info.json').read_text())
    if info['codebase_version']!='v2.1' or info['fps']!=50:
        raise ValueError('Expected LeRobotv2.1/50Hz source')
    if stream not in ('rgb','pointmap','action'):raise ValueError('Unsupported stream')
    wanted=set(episodes)if episodes else None;rows=[];count=frames=0;metadata={}
    for name in ('meta/info.json','meta/camera_intrinsics.json','meta/episodes.jsonl'):
        p=root/name;s=stat_identity(p);digest=hashlib.sha256()
        with p.open('rb')as handle:
            if name.endswith('.jsonl'):
                for line in handle:
                    digest.update(line);r=json.loads(line)
                    if r['episode_index']!=count or r['length']<1:raise ValueError('Episode metadata order/length mismatch')
                    count+=1;frames+=r['length']
                    if wanted is None or r['episode_index']in wanted:rows.append({'episode_index':r['episode_index'],'length':r['length']})
            else:
                for block in iter(lambda:handle.read(1<<20),b''):digest.update(block)
        if s!=stat_identity(p):raise ValueError('Metadata changed while making source inventory')
        metadata[name]={'sha256':digest.hexdigest(),'identity':s}
    if count!=info['total_episodes']or frames!=info['total_frames']:raise ValueError('Episode counts differ from info')
    if wanted is not None and wanted!={r['episode_index']for r in rows}:raise ValueError('Requested episode missing')
    files={};numeric_sha={};kind,ext=('images','mp4')if stream=='rgb'else('depth_ffv1','mkv')
    for r in rows:
        ep=r['episode_index']
        if stream=='action':
            key=f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet';p=root/key;before=stat_identity(p);numeric_sha[key]=hashlib.sha256(p.read_bytes()).hexdigest()
            if stat_identity(p)!=before:raise ValueError('Numeric source changed during identity')
            files[key]=before;continue
        for camera in CAMERAS:
            key=f'videos/chunk-{ep//1000:03d}/observation.{kind}.{camera}/episode_{ep:06d}.{ext}'
            files[key]=stat_identity(root/key)
    value={'source_format':'lerobot-v21','dataset_root':str(root),'stream':stream,'metadata':metadata,'episodes':rows,'source_files':files,'declared_total_episodes':count,'declared_total_frames':frames,'video_fps':50}
    if stream=='action':value['source_parquet_sha256']=numeric_sha
    publish_json(Path(output),value);return value


class NativeDecoder:
    """Per-worker open FD and monotone decode reuse; immutable-stat input binding."""
    def __init__(self,path,expected,depth):
        self.handle=Path(path).open('rb');s=os.fstat(self.handle.fileno())
        if [s.st_size,s.st_mtime_ns]!=expected:
            self.handle.close();raise ValueError('Source video identity changed')
        self.expected=expected;self.open_identity=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns];self.container=av.open(self.handle);self.stream=self.container.streams.video[0];self.stream.codec_context.thread_count=1
        if float(self.stream.average_rate)!=50:raise ValueError('Unexpected source video rate')
        self.iterator=iter(self.container.decode(video=0));self.frames=OrderedDict();self.last=-1;self.depth=depth

    def get(self,requested):
        requested=list(map(int,requested));missing=[i for i in requested if i not in self.frames]
        if missing and min(missing)<=self.last:
            self.container.seek(int(min(missing)/50/float(self.stream.time_base)),stream=self.stream,backward=True);self.iterator=iter(self.container.decode(video=0));self.last=min(missing)-1
        if missing:
            for frame in self.iterator:
                index=round(float(frame.pts*self.stream.time_base)*50)
                value=frame.to_ndarray()if self.depth else frame.to_ndarray(format='rgb24')
                shape=(240,320)if self.depth else(240,320,3);dtype=np.uint16 if self.depth else np.uint8
                if value.shape!=shape or value.dtype!=dtype:raise ValueError('Native camera source shape/dtype mismatch')
                self.frames[index]=value;self.last=index
                if index>=max(missing):break
        if not all(i in self.frames for i in requested):raise ValueError('Requested frame absent')
        result=[self.frames[i]for i in requested]
        while len(self.frames)>128:self.frames.popitem(last=False)
        return result

    def close(self):
        s=os.fstat(self.handle.fileno());actual=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns];self.container.close();self.handle.close()
        if actual!=self.open_identity:raise ValueError('Source video changed while decoding')


class RoboTwinStreamDataset(torch.utils.data.Dataset):
    """All real starts, independent RGB or PM clips; no EEF/clean split inference."""
    def __init__(self,dataset_root,source_identity,stream,*,variant=0,pointmap_contract=None,max_samples=None,sample_stride=1,tail_policy=TAIL_POLICY):
        if stream not in ('rgb','pointmap')or tail_policy!=TAIL_POLICY or sample_stride<1:raise ValueError('Unsupported source stream/sampling policy')
        self.root=Path(dataset_root).resolve();self.identity_path=Path(source_identity).resolve();identity=json.loads(self.identity_path.read_text())
        if identity['source_format']!='lerobot-v21'or identity['dataset_root']!=str(self.root)or identity['stream']!=stream:raise ValueError('Foreign source inventory')
        for name,ref in identity['metadata'].items():
            if stat_identity(self.root/name)!=ref['identity']:raise ValueError('Source metadata changed')
        if variant not in range(5):raise ValueError('Color variant must be 0..4')
        self.stream=stream;self.variant=variant;self.domain=pointmap_contract;self.horizon=32;self.ratio=4;self.rows=identity['episodes'];self.episode_ids=[r['episode_index']for r in self.rows];self.excluded_episode_ids=[]
        self.stride=sample_stride;self.counts=np.array([(r['length']-1)//sample_stride+1 for r in self.rows]);self.ends=np.cumsum(self.counts);self.samples=int(self.ends[-1])if len(self.ends)else 0
        if max_samples is not None:self.samples=min(self.samples,max_samples)
        if self.samples<1:raise ValueError('Empty source selection')
        self.source_files=identity['source_files'];self.intrinsics=json.loads((self.root/'meta/camera_intrinsics.json').read_text());self.decoders=OrderedDict();self.recipe_cache={};self.prepared_frames=OrderedDict()
        sampling={'metadata_sha256':{k:v['sha256']for k,v in identity['metadata'].items()},'episodes':self.rows,'horizon':32,'ratio':4,'sample_stride':sample_stride,'tail_policy':tail_policy,'padding_mask_basis':'requested_frame_index_outside_episode','max_samples':max_samples}
        source={**sampling,'source_format':'lerobot-v21','dataset_root':str(self.root),'stream':stream,'source_files':self.source_files,'video_fps':50,'camera_order':list(CAMERAS)}
        if stream=='rgb':source['rgb_preprocess']={'color_variant':variant,'recipe':'B/C/S.3 hue.05, seeded episode factors/order shared3cams, before compose','implementation_sha256':hashlib.sha256(source_path('robotwin_color_jitter').read_bytes()).hexdigest(),'composition':'normal compose_rgb_frames384x320'}
        else:
            if pointmap_contract is None or pointmap_contract['source_shape_hw']!=[240,320]or pointmap_contract['cameras']!=list(CAMERAS)or pointmap_contract['coordinate_frame']!='opencv_camera_xyz_m':raise ValueError('Explicit native camera PM contract required')
            source['pointmap_contract']=pointmap_contract
        source['implementation_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.contract={'source_format':'lerobot-v21','dataset_root':str(self.root),'source_identity':str(self.identity_path),'stream':stream,'variant':variant,'pointmap_contract':pointmap_contract,'max_samples':max_samples,'sample_stride':sample_stride,'tail_policy':tail_policy,'stream_source':source,'sampling_fingerprint':digest_json(sampling)}
        self.fingerprint=digest_json(self.contract)

    def __len__(self):return self.samples
    def locate(self,index):
        if not 0<=index<self.samples:raise IndexError(index)
        row=int(np.searchsorted(self.ends,index,side='right'));prior=0 if row==0 else self.ends[row-1]
        return row,int(index-prior)*self.stride
    def frames(self,ep,camera,indices):
        kind,ext=('images','mp4')if self.stream=='rgb'else('depth_ffv1','mkv');key=f'videos/chunk-{ep//1000:03d}/observation.{kind}.{camera}/episode_{ep:06d}.{ext}'
        if key not in self.decoders:
            self.decoders[key]=NativeDecoder(self.root/key,self.source_files[key],self.stream=='pointmap')
            if len(self.decoders)>6:self.decoders.popitem(last=False)[1].close()
        self.decoders.move_to_end(key);return self.decoders[key].get(indices)
    def __getitem__(self,index):
        row,start=self.locate(index);ep=self.rows[row]['episode_index'];indices,pad=episode_frame_indices(self.rows[row]['length'],start,range(0,33,4));result={'idx':int(index),'episode_index':ep,'frame_index':start,'image_is_pad':torch.from_numpy(pad)}
        # Cache the exact prepared native tick, not a window approximation.
        # 128 float32 composite frames bound each worker to 180 MiB.
        missing = [int(t) for t in dict.fromkeys(indices) if (ep,int(t)) not in self.prepared_frames]
        if missing:
            frames = {c:self.frames(ep,c,missing) for c in CAMERAS}
            recipe = self.recipe_cache.setdefault(ep,parameters('uniwave_robotwin_v1',ep,self.variant))
            for ordinal,tick in enumerate(missing):
                if self.stream == 'rgb':
                    views = [torch.from_numpy(apply(frames[c][ordinal],recipe).copy()).permute(2,0,1).unsqueeze(0) for c in CAMERAS]
                    prepared = compose_rgb_frames(torch.stack(views))[:,0].contiguous()
                else:
                    near,far = self.domain['valid_depth_m_exclusive'];slots=[]
                    for camera,(h,w) in zip(CAMERAS,SLOT_SHAPES):
                        xyz,_=camera_xyz(frames[camera][ordinal],self.intrinsics[camera]);valid=(xyz[...,2]>near)&(xyz[...,2]<far)
                        ys=np.floor(np.arange(h)*240/h).astype(int);xs=np.floor(np.arange(w)*320/w).astype(int)
                        slots.append((xyz[ys[:,None],xs[None,:]].transpose(2,0,1),valid[ys[:,None],xs[None,:]]))
                    prepared = torch.from_numpy(compose_camera_xyz(slots,self.domain))
                self.prepared_frames[(ep,tick)] = prepared
        clips=[]
        for tick in indices:
            key=(ep,int(tick));clips.append(self.prepared_frames[key]);self.prepared_frames.move_to_end(key)
        result['video' if self.stream=='rgb' else 'pointmap_video'] = torch.stack(clips,dim=1)
        while len(self.prepared_frames)>128:self.prepared_frames.popitem(last=False)
        return result
    def close(self):
        for decoder in self.decoders.values():decoder.close()
        self.decoders.clear();self.prepared_frames.clear()
    def __getstate__(self):
        value=self.__dict__.copy();value['decoders']=OrderedDict();value['prepared_frames']=OrderedDict();return value
