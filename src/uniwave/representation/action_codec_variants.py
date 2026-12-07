"""Isolated geometry ablations; production codec defaults stay unchanged."""
from uniwave.representation.action_codec import ActionImageCodec
import torch


class CyclicActionImageCodec(ActionImageCodec):
    """XY/YZ/ZX ensures each world axis appears on each image dimension once.

    With equal marker localization variance measured in pixels, physical
    coordinate variance is (world_span / pixel_span)**2. Inverse-variance
    fusion therefore weights a coordinate by squared pixel span. This gives
    the longer tile dimension more influence without consulting action labels.
    """
    projections=((0,1),(1,2),(2,0))

    def __init__(self, config=None, *, fusion='weighted', **kwargs):
        super().__init__(config,**kwargs)
        if fusion not in ('equal','weighted'):
            raise ValueError('fusion must be equal or weighted')
        self.fusion=fusion

    def metadata(self):
        return {**super().metadata(),'projection_variant':f'cyclic_{self.fusion}',
                'projection_order':self.projections,
                'coordinate_fusion':'inverse_pixel_variance' if self.fusion=='weighted' else 'equal'}

    def points_from_centres(self, centres):
        lo,hi=self._bounds(centres)
        span=centres.new_tensor((self.tile_width-1,self.tile_height-1))
        normalized=centres/span
        coordinates=[]
        for axis in range(3):
            observations=[];weights=[]
            for view,axes in enumerate(self.projections):
                if axis in axes:
                    dim=axes.index(axis)
                    observations.append(normalized[...,view,:,dim])
                    weights.append(span[dim].square() if self.fusion=='weighted' else span.new_tensor(1.))
            value=sum(x*w for x,w in zip(observations,weights))/sum(weights)
            coordinates.append(value*(hi-lo)[:,None,axis]+lo[:,None,axis])
        return torch.stack(coordinates,-1)
