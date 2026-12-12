"""Offline FG-CLIP2-Base. Only the pinned, inspected Python files are allowed."""
from pathlib import Path

import hashlib
import torch


class FG:
    model_id='fg-clip2-base'

    def unload(self):
        self.model=None
        self.processor=None
        self.tokenizer=None

    def __init__(self,device='cuda'):
        self.device=device

    def load(self):
        path=Path('outputs/GateC/fg').resolve()
        hashes={'modeling_fgclip2.py':'190fd0710336a885b74a1a2b3a7054824cd095d28348833ff45f5c0a3458c2d1',
                'configuration_fgclip2.py':'a554895ce535aacb123cbca527376b8bf97186201f80130d4925b44895674187',
                'model.safetensors':'5328bf1538afb4b7f4aa844f749655285d0d79490f31a25aeefc5603d9b173fe'}
        for file,expected in hashes.items():
            with (path/file).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                    raise ValueError(file)
        if (path/'__init__.py').exists():
            raise ValueError('Unexpected initialization code')
        from transformers import AutoTokenizer, AutoImageProcessor
        from outputs.GateC.fg.modeling_fgclip2 import Fgclip2Model
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=True)
        self.model,info=Fgclip2Model.from_pretrained(path,local_files_only=True,use_safetensors=True,output_loading_info=True)
        if any(info.values()):
            raise ValueError(info)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def encode_images(self,images):
        if len(images)!=1:
            import numpy as np
            return np.vstack([self.encode_images([im]) for im in images])
        image=images[0]
        count=(image.width//16)*(image.height//16)
        limit=next((v for v in (128,256,576,784) if count<=v),1024)
        inputs=self.processor(images=image,max_num_patches=limit,return_tensors='pt').to(self.device)
        return torch.nn.functional.normalize(self.model.get_image_features(**inputs)).cpu().numpy()

    @torch.inference_mode()
    def encode_texts(self,texts):
        inputs=self.tokenizer(texts,padding='max_length',max_length=64,truncation=True,return_tensors='pt').to(self.device)
        return torch.nn.functional.normalize(self.model.get_text_features(**inputs,walk_type='short')).cpu().numpy()
