"""Stateless batching for the released zero-Memory RoboTwin Policy checkpoints."""
import torch
from uniwave.evaluation.robotwin.online_predictor import OnlinePredictor
from uniwave.evaluation.robotwin.eef_policy import EEFPolicy


class BatchPredictor:
    def __init__(self,args):
        self.predictor=OnlinePredictor.from_config(args['uniwave_config'],args['checkpoint'],
            decoder=args['decoder'],decoder_checkpoint=args.get('decoder_checkpoint'),
            steps=int(args.get('num_inference_steps',10)),seed=int(args.get('seed',42)),device=args.get('device','cuda'))
        self.boundary=EEFPolicy(self.predictor,args['target_protocol'])

    def predict_chunks(self,observations,instructions):
        states=[self.boundary.state(obs) for obs in observations]
        generators=[torch.Generator(device='cpu').manual_seed(self.predictor.seed) for _ in observations]
        return self.predictor.predict_batch_isolated(observations,states,instructions,generators)


def get_model(args):
    return BatchPredictor(args)
