"""Explicit official-URDF-derived world EEF target windows; no split inference."""
from uniwave.data.source_layout import source_path
from pathlib import Path
from collections import OrderedDict
import json,hashlib
import numpy as np,torch
from uniwave.data.robotwin.robotwin_adapter import URDFKinematics,NumericEpisodeReader,read_target_protocol
from uniwave.representation.action_codec_factory import make_action_codec, codec_renderer_config
class RoboTwinActionWindowDataset(torch.utils.data.Dataset):
    def __init__(self,dataset_root,episode_lengths,target_protocol,renderer_config):
        self.root=Path(dataset_root).resolve();self.rows=list(episode_lengths);self.protocol=read_target_protocol(target_protocol);self.readers=OrderedDict()
        # Explicit fixed official asset protocol; original dataset collection revision
        # remains independently stated, rather than silently promoted by a match.
        self.fk=URDFKinematics(self.protocol['reference_files'][1]['path']);self.codec=make_action_codec(renderer_config);self.ends=np.cumsum([r['length']for r in self.rows])
        if self.codec.pack_size!=4:raise ValueError('This normal33/32 path requires Action pack4')
        self.contract={'target_protocol':self.protocol,'renderer_config':self.codec.metadata(),'target_protocol_sha256':hashlib.sha256(Path(target_protocol).read_bytes()).hexdigest(),'sampling':'all real starts, fastwam_repeat_last','state_semantics':'FK current sampled drive target','action_semantics':'FK next sampled drive target','coordinate_frame':'world','endpoint':'RoboTwin get_ee_pose; not TCP','quaternion':'wxyz','gripper':'original0..1 ratio','declared_timestamp_rate':50,'physical_timestamp_rate_verified':False,'source_population':'original training data; no collected scoring trajectories'}
    def __len__(self):return int(self.ends[-1])
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        ordinal=int(np.searchsorted(self.ends,index,side='right'));row=self.rows[ordinal];ep=row['episode_index'];start=int(index-(self.ends[ordinal-1]if ordinal else 0))
        if ep not in self.readers:
            p=self.root/f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet';r=NumericEpisodeReader(p,self.fk,self.protocol['arms'])
            if len(r.state)!=row['length']:raise ValueError('Declared episode length differs')
            if not np.array_equal(r.targets[:-1],r.state[1:])or not np.array_equal(r.targets[-1],r.state[-1]):raise ValueError('Source shift contract differs')
            self.readers[ep]=r
            if len(self.readers)>2:self.readers.popitem(last=False)
        self.readers.move_to_end(ep);w=self.readers[ep].window(start);state=torch.from_numpy(w['proprio'][0]);action=torch.from_numpy(w['action']);video=self.codec.encode_video(state[None],action[None])[0]
        return {'idx':index,'episode_index':ep,'frame_index':start,'action_video':video,'eef_state':state,'eef_action':action,'image_is_pad':torch.from_numpy(w['image_is_pad']),'action_is_pad':torch.from_numpy(w['action_is_pad'])}
    def __getstate__(self):v=self.__dict__.copy();v['readers']=OrderedDict();return v

class RoboTwinActionStreamDataset(RoboTwinActionWindowDataset):
    """Normal independent-action latent producer factory with exact numeric SHA."""
    def __init__(self,dataset_root,source_identity,target_protocol,renderer_config,*,max_samples=None,sample_stride=1,tail_policy='fastwam_repeat_last'):
        from dataclasses import asdict
        from uniwave.data.robodojo.dataset import digest_json
        from uniwave.data.robotwin.robotwin_streams import stat_identity
        if target_protocol is None or sample_stride<1 or tail_policy!='fastwam_repeat_last':raise ValueError('Explicit action target protocol and normal tail policy required')
        source=Path(source_identity).resolve();inventory=json.loads(source.read_text());root=Path(dataset_root).resolve()
        if inventory['source_format']!='lerobot-v21' or inventory['stream']!='action' or inventory['dataset_root']!=str(root):raise ValueError('Foreign numeric source identity')
        for name,ref in inventory['metadata'].items():
            if stat_identity(root/name)!=ref['identity']:raise ValueError('Metadata changed')
        super().__init__(root,inventory['episodes'],target_protocol,renderer_config);self.stream='action';self.episode_ids=[r['episode_index']for r in self.rows];self.excluded_episode_ids=[];self.sample_stride=sample_stride;self.counts=np.array([(r['length']-1)//sample_stride+1 for r in self.rows]);self.ends=np.cumsum(self.counts);self.samples=int(self.ends[-1]);self.numeric_inventory=inventory
        if max_samples is not None:self.samples=min(self.samples,max_samples)
        if self.samples<1:raise ValueError('Empty action source selection')
        sampling={'metadata_sha256':{k:v['sha256']for k,v in inventory['metadata'].items()},'episodes':self.rows,'horizon':32,'ratio':4,'sample_stride':sample_stride,'tail_policy':tail_policy,'padding_mask_basis':'requested_frame_index_outside_episode','max_samples':max_samples}
        domain={**sampling,'source_format':'lerobot-v21','dataset_root':str(root),'stream':'action','source_files':inventory['source_files'],'source_parquet_sha256':inventory['source_parquet_sha256'],'target_protocol_sha256':hashlib.sha256(Path(target_protocol).read_bytes()).hexdigest(),'target_protocol':self.protocol,'renderer_config':self.codec.metadata(),'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()+source_path('robotwin_adapter').read_bytes()).hexdigest(),'target_semantics':self.contract['action_semantics'],'coordinate_frame':'world','quaternion':'wxyz','gripper':'original0..1','pack_size':4}
        self.contract={'source_format':'lerobot-v21','dataset_root':str(root),'source_identity':str(source),'stream':'action','action_target_protocol':str(Path(target_protocol).resolve()),'renderer_config':codec_renderer_config(self.codec),'max_samples':max_samples,'sample_stride':sample_stride,'tail_policy':tail_policy,'sampling_fingerprint':digest_json(sampling),'stream_source':domain};self.fingerprint=digest_json(self.contract)
    def __len__(self):return self.samples
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        ordinal=int(np.searchsorted(self.ends,index,side='right'));row=self.rows[ordinal];ep=row['episode_index'];start=int(index-(self.ends[ordinal-1]if ordinal else 0))*self.sample_stride
        if ep not in self.readers:
            rel=f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet';p=self.root/rel
            r=NumericEpisodeReader(p,self.fk,self.protocol['arms'],expected_sha256=self.numeric_inventory['source_parquet_sha256'][rel],expected_stat=self.numeric_inventory['source_files'][rel])
            if len(r.state)!=row['length']:raise ValueError('Numeric length differs')
            self.readers[ep]=r
            if len(self.readers)>2:self.readers.popitem(last=False)
        self.readers.move_to_end(ep);w=self.readers[ep].window(start);state=torch.from_numpy(w['proprio'][0]);action=torch.from_numpy(w['action']);video=self.codec.encode_video(state[None],action[None])[0]
        return {'idx':index,'episode_index':ep,'frame_index':start,'action_video':video,'image_is_pad':torch.from_numpy(w['image_is_pad']),'action_is_pad':torch.from_numpy(w['action_is_pad'])}
